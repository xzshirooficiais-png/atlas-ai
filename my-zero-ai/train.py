#!/usr/bin/env python3
"""From-scratch trainer with multi-turn windows, <unk> dropout, and val checkpointing."""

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
    UNK_ID,
    USER_ID,
    MiniTransformer,
    WordTokenizer,
    softmax,
)

USER_PREFIX_RE = re.compile(r"^(?:user|you|me)\s*:\s*(.+)$", re.IGNORECASE)
BOT_PREFIX_RE = re.compile(r"^(?:atlas|ai|bot|assistant)\s*:\s*(.+)$", re.IGNORECASE)


def parse_conversations(path: Path) -> list[list[tuple[str, str]]]:
    """Parse blank-line-separated multi-turn conversations of User:/Atlas: pairs."""
    if not path.is_file():
        raise FileNotFoundError(f"Training corpus not found: {path}")

    conversations: list[list[tuple[str, str]]] = []
    current: list[tuple[str, str]] = []
    pending_user: str | None = None

    def flush() -> None:
        nonlocal current, pending_user
        if current:
            conversations.append(current)
            current = []
        pending_user = None

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            flush()
            continue
        if line.startswith("#"):
            continue
        m_user = USER_PREFIX_RE.match(line)
        if m_user:
            pending_user = m_user.group(1).strip()
            continue
        m_bot = BOT_PREFIX_RE.match(line)
        if m_bot and pending_user:
            bot_text = m_bot.group(1).strip()
            if bot_text:
                current.append((pending_user, bot_text))
            pending_user = None

    flush()
    if not conversations:
        raise ValueError(f"No valid 'User:' / 'Atlas:' conversations found in {path}.")
    return conversations


def build_examples(
    conversations: list[list[tuple[str, str]]],
    tok: WordTokenizer,
    block_size: int,
) -> list[tuple[list[int], list[int], list[bool], bool]]:
    """Return (inp, tgt, user_word_mask, force_train) tuples."""
    examples: list[tuple[list[int], list[int], list[bool], bool]] = []
    max_seq = block_size + 1

    for conv in conversations:
        seq: list[int] = []
        is_bot: list[bool] = []
        is_user_word: list[bool] = []
        all_unk = True

        for u_text, b_text in conv:
            u_ids = tok.encode(u_text)
            b_ids = tok.encode(b_text)
            if not u_ids or not b_ids:
                continue
            if any(tid != UNK_ID for tid in u_ids):
                all_unk = False

            seq.append(USER_ID)
            is_bot.append(False)
            is_user_word.append(False)

            seq.extend(u_ids)
            is_bot.extend([False] * len(u_ids))
            is_user_word.extend([True] * len(u_ids))

            seq.append(BOT_ID)
            is_bot.append(False)
            is_user_word.append(False)

            seq.extend(b_ids)
            is_bot.extend([True] * len(b_ids))
            is_user_word.extend([False] * len(b_ids))

            seq.append(END_ID)
            is_bot.append(True)
            is_user_word.append(False)

        if len(seq) < 4:
            continue

        if len(seq) <= max_seq:
            windows = [(0, len(seq))]
        else:
            stride = max(8, block_size // 2)
            windows = []
            pos = 0
            while pos + max_seq < len(seq):
                windows.append((pos, pos + max_seq))
                pos += stride
            windows.append((len(seq) - max_seq, len(seq)))

        for start, end in windows:
            w_seq = seq[start:end]
            w_bot = is_bot[start:end]
            w_uword = is_user_word[start:end]
            inp = w_seq[:-1]
            tgt = [w_seq[j + 1] if w_bot[j + 1] else PAD_ID for j in range(len(w_seq) - 1)]
            u_mask = w_uword[:-1]
            if any(t != PAD_ID for t in tgt):
                examples.append((inp, tgt, u_mask, all_unk))

    return examples


def pack_examples(
    batch: list[tuple[list[int], list[int], list[bool], bool]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_t = max(len(item[0]) for item in batch)
    bsz = len(batch)
    xs = np.full((bsz, max_t), PAD_ID, dtype=np.int64)
    ys = np.full((bsz, max_t), PAD_ID, dtype=np.int64)
    um = np.zeros((bsz, max_t), dtype=bool)
    for row_i, (inp, tgt, u_mask, _) in enumerate(batch):
        length = len(inp)
        xs[row_i, :length] = inp
        ys[row_i, :length] = tgt
        um[row_i, :length] = u_mask
    return xs, ys, um


def eval_loss(
    model: MiniTransformer,
    examples: list[tuple[list[int], list[int], list[bool], bool]],
) -> float:
    if not examples:
        return 0.0
    xs, ys, _ = pack_examples(examples)
    logits = model.forward(xs, training=False)
    probs = softmax(logits, axis=-1)
    valid = (ys != PAD_ID).astype(np.float32)
    n_valid = max(float(np.sum(valid)), 1.0)
    b_idx = np.arange(xs.shape[0])[:, None]
    t_idx = np.arange(xs.shape[1])[None, :]
    picked = probs[b_idx, t_idx, ys]
    return float(-np.sum(np.log(np.clip(picked, 1e-12, 1.0)) * valid) / n_valid)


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
    parser.add_argument("--steps", type=int, default=int(os.getenv("AI_STEPS", "380")))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--unk-dropout", type=float, default=0.18)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=96)
    parser.add_argument("--max-vocab", type=int, default=3000)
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

    conversations = parse_conversations(args.data)
    all_texts = [t for conv in conversations for pair in conv for t in pair]
    tok = WordTokenizer.build(all_texts, max_vocab=args.max_vocab)
    all_examples = build_examples(conversations, tok, block_size=args.block_size)

    rng = np.random.default_rng(args.seed)

    # Hold out ~10% of non-<unk>-only examples to catch overfitting.
    forced_train = [ex for ex in all_examples if ex[3]]
    regular = [ex for ex in all_examples if not ex[3]]
    perm = rng.permutation(len(regular))
    regular_shuffled = [regular[int(i)] for i in perm]

    if len(regular_shuffled) >= 24:
        n_val = max(4, len(regular_shuffled) // 10)
        val_examples = regular_shuffled[:n_val]
        train_examples = forced_train + regular_shuffled[n_val:]
    else:
        val_examples = []
        train_examples = forced_train + regular_shuffled

    model = MiniTransformer(
        vocab_size=tok.vocab_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        block_size=args.block_size,
        seed=args.seed,
    )

    print(
        f"Training from random weights | convs={len(conversations)} "
        f"| train={len(train_examples)} | val={len(val_examples)} "
        f"| vocab={tok.vocab_size} | params={model.num_params:,} "
        f"| block={args.block_size} | unk_dropout={args.unk_dropout}",
        flush=True,
    )

    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    one_m_b1 = np.float32(0.1)
    one_m_b2 = np.float32(0.001)
    eps = np.float32(1e-8)

    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}

    start = time.monotonic()
    initial_loss: float | None = None
    last_train_loss = 0.0
    best_val_loss: float | None = None
    best_params: dict[str, np.ndarray] | None = None
    best_step = 0
    steps_done = 0

    for step in range(args.steps):
        if step > 0 and (time.monotonic() - start) >= args.max_seconds:
            print(f"Reached time budget ({args.max_seconds}s) at step {step}; stopping.", flush=True)
            break

        if len(train_examples) >= args.batch_size:
            chosen = rng.choice(len(train_examples), size=args.batch_size, replace=False)
        else:
            chosen = rng.integers(0, len(train_examples), size=args.batch_size)
        batch = [train_examples[int(i)] for i in chosen]

        xb, yb, user_mask = pack_examples(batch)
        if args.unk_dropout > 0.0:
            flip = (rng.random(xb.shape) < args.unk_dropout) & user_mask
            xb = xb.copy()
            xb[flip] = UNK_ID

        loss, grads = model.loss_and_grads(xb, yb, pad_id=PAD_ID)
        clip_grad_norm(grads, max_norm=1.0)

        if initial_loss is None:
            initial_loss = loss
        last_train_loss = loss
        steps_done = step + 1

        lr = get_lr(step, args.steps, args.lr)
        bc1 = np.float32(1.0 - (0.9 ** steps_done))
        bc2 = np.float32(1.0 - (0.999 ** steps_done))
        lr32 = np.float32(lr)
        wd32 = np.float32(lr * args.weight_decay)

        for k, param in model.params.items():
            g = grads[k]
            m[k] = beta1 * m[k] + one_m_b1 * g
            v[k] = beta2 * v[k] + one_m_b2 * (g * g)
            m_hat = m[k] / bc1
            v_hat = v[k] / bc2
            if param.ndim >= 2 and k not in {"tok_emb", "pos_emb"}:
                param -= wd32 * param
            param -= lr32 * (m_hat / (np.sqrt(v_hat) + eps))

        if step == 0 or steps_done % 50 == 0 or steps_done == args.steps:
            elapsed = time.monotonic() - start
            if val_examples:
                v_loss = eval_loss(model, val_examples)
                if best_val_loss is None or v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_params = {k: arr.copy() for k, arr in model.params.items()}
                    best_step = steps_done
                print(
                    f"  step {steps_done:4d}/{args.steps} | train={loss:.4f} "
                    f"| val={v_loss:.4f} (best {best_val_loss:.4f} @ {best_step}) "
                    f"| elapsed={elapsed:.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"  step {steps_done:4d}/{args.steps} | train={loss:.4f} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    if best_params is not None:
        model.params = best_params
        print(f"Restored best validation checkpoint from step {best_step}.", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save(weights_path)
    tok.save(vocab_path)

    meta = {
        "config": model.config(),
        "num_params": model.num_params,
        "conversations": len(conversations),
        "examples": len(all_examples),
        "steps": steps_done,
        "best_step": best_step or steps_done,
        "initial_loss": round(initial_loss or 0.0, 4),
        "final_loss": round(last_train_loss, 4),
        "val_loss": round(best_val_loss, 4) if best_val_loss is not None else None,
        "trained_seconds": round(time.monotonic() - start, 2),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved model to '{args.out}' ({meta['trained_seconds']}s).", flush=True)


if __name__ == "__main__":
    train()
