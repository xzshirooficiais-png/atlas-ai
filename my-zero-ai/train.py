#!/usr/bin/env python3
"""Train your from-scratch Mini-Transformer on data/corpus.txt."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from model import (
    BOT_ID,
    END_ID,
    PAD_ID,
    USER_ID,
    MiniTransformer,
    WordTokenizer,
)

USER_PREFIX_RE = re.compile(r"^(?:user|you|me)\s*:\s*(.+)$", re.IGNORECASE)
BOT_PREFIX_RE = re.compile(r"^(?:atlas|ai|bot|assistant)\s*:\s*(.+)$", re.IGNORECASE)


def parse_corpus(path: Path) -> list[tuple[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Training corpus not found: {path}")

    pairs: list[tuple[str, str]] = []
    pending_user: str | None = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_user = USER_PREFIX_RE.match(line)
        if m_user:
            pending_user = m_user.group(1).strip()
            continue
        m_bot = BOT_PREFIX_RE.match(line)
        if m_bot and pending_user:
            bot_text = m_bot.group(1).strip()
            if bot_text:
                pairs.append((pending_user, bot_text))
            pending_user = None

    if not pairs:
        raise ValueError(
            f"No valid 'User: ...' / 'Atlas: ...' pairs found in {path}."
        )
    return pairs


def encode_examples(
    pairs: list[tuple[str, str]], tok: WordTokenizer, block_size: int
) -> list[tuple[list[int], list[int]]]:
    """Build (input_ids, target_ids) with target masked to PAD before BOT reply."""
    examples: list[tuple[list[int], list[int]]] = []
    max_words = block_size - 2  # leaves space for <user>, <bot>, <end>

    for user_text, bot_text in pairs:
        u_ids = tok.encode(user_text)
        b_ids = tok.encode(bot_text)
        if not b_ids:
            continue

        if len(u_ids) + len(b_ids) > max_words:
            max_u = max(1, max_words // 2 - 1)
            u_ids = u_ids[:max_u]
            b_ids = b_ids[: max_words - len(u_ids)]
        if not b_ids:
            continue

        seq = [USER_ID] + u_ids + [BOT_ID] + b_ids + [END_ID]
        bot_pos = 1 + len(u_ids)  # index of BOT_ID in seq

        inp = seq[:-1]
        tgt = seq[1:]
        # Mask user prompt and <bot> token out of the loss (assistant-only loss).
        for j in range(bot_pos):
            tgt[j] = PAD_ID
        examples.append((inp, tgt))

    return examples


def make_batch(
    examples: list[tuple[list[int], list[int]]],
    batch_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if len(examples) >= batch_size:
        chosen = rng.choice(len(examples), size=batch_size, replace=False)
    else:
        chosen = rng.integers(0, len(examples), size=batch_size)

    batch = [examples[int(i)] for i in chosen]
    max_t = max(len(inp) for inp, _ in batch)

    xs = np.full((batch_size, max_t), PAD_ID, dtype=np.int64)
    ys = np.full((batch_size, max_t), PAD_ID, dtype=np.int64)
    for row_i, (inp, tgt) in enumerate(batch):
        xs[row_i, : len(inp)] = inp
        ys[row_i, : len(tgt)] = tgt
    return xs, ys


def clip_grad_norm(grads: dict[str, np.ndarray], max_norm: float) -> None:
    sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = math.sqrt(sq)
    if norm > max_norm:
        coef = np.float32(max_norm / (norm + 1e-6))
        for k in grads:
            grads[k] = grads[k] * coef


def get_lr(step: int, total_steps: int, max_lr: float) -> float:
    warmup = max(10, total_steps // 10)
    min_lr = max_lr * 0.1
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_lr + (max_lr - min_lr) * cosine


def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/corpus.txt"))
    parser.add_argument("--out", type=Path, default=Path("model"))
    parser.add_argument("--steps", type=int, default=int(os.getenv("AI_STEPS", "650")))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=48)
    parser.add_argument("--max-vocab", type=int, default=2000)
    parser.add_argument("--max-seconds", type=int, default=150)
    parser.add_argument("--seed", type=int, default=int(os.getenv("AI_SEED", "42")))
    parser.add_argument("--if-missing", action="store_true")
    args = parser.parse_args()

    weights_path = args.out / "weights.npz"
    vocab_path = args.out / "vocab.json"
    meta_path = args.out / "meta.json"

    if args.if_missing and weights_path.is_file() and vocab_path.is_file() and meta_path.is_file():
        print(f"Found existing model in '{args.out}'; skipping training.")
        return

    pairs = parse_corpus(args.data)
    all_texts = [t for pair in pairs for t in pair]
    tok = WordTokenizer.build(all_texts, max_vocab=args.max_vocab)
    examples = encode_examples(pairs, tok, block_size=args.block_size)

    model = MiniTransformer(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        block_size=args.block_size,
        seed=args.seed,
    )

    print(
        f"Training from random weights | examples={len(examples)} "
        f"| vocab={tok.vocab_size} | params={model.num_params:,} | steps={args.steps}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    one_m_b1 = np.float32(0.1)
    one_m_b2 = np.float32(0.001)
    eps = np.float32(1e-8)
    weight_decay = 0.01

    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}

    start = time.monotonic()
    initial_loss: float | None = None
    final_loss = 0.0
    steps_done = 0

    for step in range(args.steps):
        if step > 0 and (time.monotonic() - start) >= args.max_seconds:
            print(f"Reached time budget ({args.max_seconds}s) at step {step}; stopping.", flush=True)
            break

        xb, yb = make_batch(examples, args.batch_size, rng)
        loss, grads = model.loss_and_grads(xb, yb, pad_id=PAD_ID)
        clip_grad_norm(grads, max_norm=1.0)

        if initial_loss is None:
            initial_loss = loss
        final_loss = loss
        steps_done = step + 1

        lr = get_lr(step, args.steps, args.lr)
        bc1 = np.float32(1.0 - (0.9 ** steps_done))
        bc2 = np.float32(1.0 - (0.999 ** steps_done))
        lr32 = np.float32(lr)
        wd32 = np.float32(lr * weight_decay)

        for k, param in model.params.items():
            g = grads[k]
            m[k] = beta1 * m[k] + one_m_b1 * g
            v[k] = beta2 * v[k] + one_m_b2 * (g * g)
            m_hat = m[k] / bc1
            v_hat = v[k] / bc2
            if param.ndim >= 2 and k not in {"tok_emb", "pos_emb"}:
                param -= wd32 * param
            param -= lr32 * (m_hat / (np.sqrt(v_hat) + eps))

        if step == 0 or steps_done % 100 == 0 or steps_done == args.steps:
            elapsed = time.monotonic() - start
            print(
                f"  step {steps_done:4d}/{args.steps} | loss={loss:.4f} "
                f"| lr={lr:.5f} | elapsed={elapsed:.1f}s",
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(weights_path)
    tok.save(vocab_path)

    meta = {
        "config": model.config(),
        "num_params": model.num_params,
        "examples": len(examples),
        "steps": steps_done,
        "initial_loss": round(initial_loss or 0.0, 4),
        "final_loss": round(final_loss, 4),
        "trained_seconds": round(time.monotonic() - start, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model to '{args.out}' ({meta['trained_seconds']}s).", flush=True)


if __name__ == "__main__":
    train()
