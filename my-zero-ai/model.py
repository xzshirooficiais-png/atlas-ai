#!/usr/bin/env python3
"""Pure-NumPy Causal Mini-Transformer built completely from scratch."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

# Fixed special token IDs
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
USER_TOKEN = "<user>"
BOT_TOKEN = "<bot>"
END_TOKEN = "<end>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, USER_TOKEN, BOT_TOKEN, END_TOKEN]
PAD_ID, UNK_ID, USER_ID, BOT_ID, END_ID = range(len(SPECIAL_TOKENS))

TOKEN_RE = re.compile(
    r"<(?:pad|unk|user|bot|end)>|[a-z0-9]+(?:'[a-z]+)?|[^\s]",
    re.IGNORECASE,
)
NO_SPACE_BEFORE = {".", ",", "!", "?", ":", ";", ")", "]", "}", "%"}
NO_SPACE_AFTER = {"(", "[", "{", "$"}
SENTENCE_END = {".", "!", "?"}


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def gelu(x: np.ndarray) -> np.ndarray:
    c = np.float32(np.sqrt(2.0 / np.pi))
    k = np.float32(0.044715)
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(c * (x + k * x * x * x)))


def gelu_backward(x: np.ndarray, dy: np.ndarray) -> np.ndarray:
    c = np.float32(np.sqrt(2.0 / np.pi))
    k = np.float32(0.044715)
    u = c * (x + k * x * x * x)
    t = np.tanh(u)
    du_dx = c * (np.float32(1.0) + np.float32(3.0) * k * x * x)
    dgelu = np.float32(0.5) * (np.float32(1.0) + t) + np.float32(0.5) * x * (
        np.float32(1.0) - t * t
    ) * du_dx
    return dy * dgelu


def layer_norm_fwd(
    x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    inv = np.float32(1.0) / np.sqrt(var + np.float32(eps))
    x_hat = (x - mean) * inv
    return g * x_hat + b, (x_hat, inv, g)


def layer_norm_bwd(
    dy: np.ndarray, cache: tuple[np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv, g = cache
    d_dim = np.float32(x_hat.shape[-1])
    dg = np.sum(dy * x_hat, axis=(0, 1))
    db = np.sum(dy, axis=(0, 1))
    dx_hat = dy * g
    dx = (inv / d_dim) * (
        d_dim * dx_hat
        - np.sum(dx_hat, axis=-1, keepdims=True)
        - x_hat * np.sum(dx_hat * x_hat, axis=-1, keepdims=True)
    )
    return dx, dg, db


class WordTokenizer:
    def __init__(self, itos: list[str]) -> None:
        self.itos = list(itos)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return TOKEN_RE.findall(text.lower())

    @classmethod
    def build(cls, texts: list[str], max_vocab: int = 2000) -> "WordTokenizer":
        counts: Counter[str] = Counter()
        for t in texts:
            counts.update(cls.tokenize(t))
        for sp in SPECIAL_TOKENS:
            counts.pop(sp, None)
        sorted_tokens = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        limit = max(0, max_vocab - len(SPECIAL_TOKENS))
        itos = SPECIAL_TOKENS + [tok for tok, _ in sorted_tokens[:limit]]
        return cls(itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(tok, UNK_ID) for tok in self.tokenize(text)]

    def decode(self, ids: list[int]) -> str:
        pieces: list[str] = []
        cap_next = True
        prev_tok = ""
        for idx in ids:
            if idx < 0 or idx >= len(self.itos):
                continue
            tok = self.itos[idx]
            if tok in SPECIAL_TOKENS:
                continue
            if cap_next and tok[0].isalpha():
                out_tok = tok[0].upper() + tok[1:]
                cap_next = False
            elif tok == "i":
                out_tok = "I"
            else:
                out_tok = tok

            if not pieces or tok in NO_SPACE_BEFORE or prev_tok in NO_SPACE_AFTER:
                pieces.append(out_tok)
            else:
                pieces.append(" " + out_tok)

            if tok in SENTENCE_END:
                cap_next = True
            prev_tok = tok
        return "".join(pieces).strip()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"itos": self.itos}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WordTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(data["itos"])


class MiniTransformer:
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        block_size: int = 48,
        seed: int = 42,
    ) -> None:
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_layers = int(n_layers)
        self.block_size = int(block_size)
        self.d_ff = self.d_model * 2

        rng = np.random.default_rng(seed)

        def randn(shape: tuple[int, ...], std: float) -> np.ndarray:
            return rng.normal(0.0, std, size=shape).astype(np.float32)

        inv_sqrt_d = 1.0 / np.sqrt(self.d_model)
        res_scale = 1.0 / np.sqrt(2.0 * self.n_layers)

        self.params: dict[str, np.ndarray] = {
            "tok_emb": randn((self.vocab_size, self.d_model), 0.05),
            "pos_emb": randn((self.block_size, self.d_model), 0.05),
            "ln_f_g": np.ones(self.d_model, dtype=np.float32),
            "ln_f_b": np.zeros(self.d_model, dtype=np.float32),
            "lm_w": randn((self.d_model, self.vocab_size), inv_sqrt_d),
            "lm_b": np.zeros(self.vocab_size, dtype=np.float32),
        }

        for i in range(self.n_layers):
            self.params[f"l{i}_ln1_g"] = np.ones(self.d_model, dtype=np.float32)
            self.params[f"l{i}_ln1_b"] = np.zeros(self.d_model, dtype=np.float32)
            self.params[f"l{i}_qkv_w"] = randn((self.d_model, 3 * self.d_model), inv_sqrt_d)
            self.params[f"l{i}_proj_w"] = randn(
                (self.d_model, self.d_model), res_scale * inv_sqrt_d
            )
            self.params[f"l{i}_ln2_g"] = np.ones(self.d_model, dtype=np.float32)
            self.params[f"l{i}_ln2_b"] = np.zeros(self.d_model, dtype=np.float32)
            self.params[f"l{i}_fc1_w"] = randn((self.d_model, self.d_ff), inv_sqrt_d)
            self.params[f"l{i}_fc1_b"] = np.zeros(self.d_ff, dtype=np.float32)
            self.params[f"l{i}_fc2_w"] = randn(
                (self.d_ff, self.d_model), res_scale / np.sqrt(self.d_ff)
            )
            self.params[f"l{i}_fc2_b"] = np.zeros(self.d_model, dtype=np.float32)

    @property
    def num_params(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def config(self) -> dict[str, int]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "block_size": self.block_size,
        }

    def forward(self, idx: np.ndarray, training: bool = False):
        B, T = idx.shape
        if T > self.block_size:
            raise ValueError(f"Sequence length {T} exceeds block_size {self.block_size}")

        p = self.params
        x = p["tok_emb"][idx] + p["pos_emb"][:T]
        mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        scale = np.float32(1.0 / np.sqrt(self.head_dim))
        caches = []

        for i in range(self.n_layers):
            h1, ln1_c = layer_norm_fwd(x, p[f"l{i}_ln1_g"], p[f"l{i}_ln1_b"])
            qkv = h1 @ p[f"l{i}_qkv_w"]
            q, k, v = np.split(qkv, 3, axis=-1)
            q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

            scores = (q @ k.transpose(0, 1, 3, 2)) * scale + mask
            att = softmax(scores, axis=-1)
            out_h = att @ v
            out = out_h.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            x = x + (out @ p[f"l{i}_proj_w"])

            h2, ln2_c = layer_norm_fwd(x, p[f"l{i}_ln2_g"], p[f"l{i}_ln2_b"])
            z = h2 @ p[f"l{i}_fc1_w"] + p[f"l{i}_fc1_b"]
            a = gelu(z)
            x = x + (a @ p[f"l{i}_fc2_w"] + p[f"l{i}_fc2_b"])

            if training:
                caches.append((ln1_c, h1, q, k, v, att, out, ln2_c, h2, z, a))

        hf, lnf_c = layer_norm_fwd(x, p["ln_f_g"], p["ln_f_b"])
        logits = hf @ p["lm_w"] + p["lm_b"]
        if training:
            return logits, (idx, caches, hf, lnf_c)
        return logits

    def loss_and_grads(
        self, idx: np.ndarray, targets: np.ndarray, pad_id: int = PAD_ID
    ) -> tuple[float, dict[str, np.ndarray]]:
        B, T = idx.shape
        D = self.d_model
        H = self.n_heads
        d = self.head_dim
        V = self.vocab_size
        d_ff = self.d_ff

        logits, (idx, caches, hf, lnf_c) = self.forward(idx, training=True)
        probs = softmax(logits, axis=-1)
        valid = (targets != pad_id).astype(np.float32)
        n_valid = np.float32(max(float(np.sum(valid)), 1.0))

        b_idx = np.arange(B)[:, None]
        t_idx = np.arange(T)[None, :]
        picked = probs[b_idx, t_idx, targets]
        loss = float(-np.sum(np.log(np.clip(picked, 1e-12, 1.0)) * valid) / n_valid)

        dlogits = probs.copy()
        dlogits[b_idx, t_idx, targets] -= np.float32(1.0)
        dlogits *= valid[:, :, None] / n_valid

        p = self.params
        grads: dict[str, np.ndarray] = {}
        grads["lm_w"] = hf.reshape(-1, D).T @ dlogits.reshape(-1, V)
        grads["lm_b"] = np.sum(dlogits, axis=(0, 1))
        dhf = dlogits @ p["lm_w"].T

        dx, grads["ln_f_g"], grads["ln_f_b"] = layer_norm_bwd(dhf, lnf_c)
        scale = np.float32(1.0 / np.sqrt(d))

        for i in reversed(range(self.n_layers)):
            ln1_c, h1, q, k, v, att, out, ln2_c, h2, z, a = caches[i]

            dff = dx
            grads[f"l{i}_fc2_w"] = a.reshape(-1, d_ff).T @ dff.reshape(-1, D)
            grads[f"l{i}_fc2_b"] = np.sum(dff, axis=(0, 1))
            da = dff @ p[f"l{i}_fc2_w"].T
            dz = gelu_backward(z, da)
            grads[f"l{i}_fc1_w"] = h2.reshape(-1, D).T @ dz.reshape(-1, d_ff)
            grads[f"l{i}_fc1_b"] = np.sum(dz, axis=(0, 1))
            dh2 = dz @ p[f"l{i}_fc1_w"].T
            dx_ln2, grads[f"l{i}_ln2_g"], grads[f"l{i}_ln2_b"] = layer_norm_bwd(dh2, ln2_c)
            dx = dx + dx_ln2

            dproj = dx
            grads[f"l{i}_proj_w"] = out.reshape(-1, D).T @ dproj.reshape(-1, D)
            dout = dproj @ p[f"l{i}_proj_w"].T
            dout_h = dout.reshape(B, T, H, d).transpose(0, 2, 1, 3)

            dv = att.transpose(0, 1, 3, 2) @ dout_h
            datt = dout_h @ v.transpose(0, 1, 3, 2)
            dscores = att * (datt - np.sum(datt * att, axis=-1, keepdims=True))
            ds = dscores * scale
            dq = ds @ k
            dk = ds.transpose(0, 1, 3, 2) @ q

            dq_flat = dq.transpose(0, 2, 1, 3).reshape(B, T, D)
            dk_flat = dk.transpose(0, 2, 1, 3).reshape(B, T, D)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(B, T, D)
            dqkv = np.concatenate([dq_flat, dk_flat, dv_flat], axis=-1)

            grads[f"l{i}_qkv_w"] = h1.reshape(-1, D).T @ dqkv.reshape(-1, 3 * D)
            dh1 = dqkv @ p[f"l{i}_qkv_w"].T
            dx_ln1, grads[f"l{i}_ln1_g"], grads[f"l{i}_ln1_b"] = layer_norm_bwd(dh1, ln1_c)
            dx = dx + dx_ln1

        grads["pos_emb"] = np.zeros_like(p["pos_emb"])
        grads["pos_emb"][:T] = np.sum(dx, axis=0)
        grads["tok_emb"] = np.zeros_like(p["tok_emb"])
        np.add.at(grads["tok_emb"], idx, dx)
        return loss, grads

    def generate(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 24,
        temperature: float = 0.7,
        top_k: int = 12,
        repetition_penalty: float = 1.15,
        seed: int | None = None,
    ) -> list[int]:
        rng = np.random.default_rng(seed)
        ids = list(prompt_ids)
        if not ids:
            ids = [BOT_ID]

        generated: list[int] = []
        banned = [PAD_ID, UNK_ID, USER_ID, BOT_ID]

        for step in range(max_new_tokens):
            ctx = ids[-self.block_size :]
            arr = np.asarray([ctx], dtype=np.int64)
            logits = self.forward(arr, training=False)[0, -1].astype(np.float64)

            for bad_id in banned:
                logits[bad_id] = -1e9
            if step == 0:
                # Avoid stopping empty on the very first token.
                logits[END_ID] = -1e9

            for prev_id in generated[-12:]:
                if logits[prev_id] > 0:
                    logits[prev_id] /= repetition_penalty
                else:
                    logits[prev_id] *= repetition_penalty

            if temperature <= 0.05:
                next_id = int(np.argmax(logits))
            else:
                scaled = logits / float(temperature)
                if 0 < top_k < self.vocab_size:
                    keep = np.argpartition(scaled, -top_k)[-top_k:]
                    mask = np.full(self.vocab_size, -1e9, dtype=np.float64)
                    mask[keep] = scaled[keep]
                    scaled = mask
                probs = softmax(scaled, axis=-1)
                probs = probs / np.sum(probs)
                next_id = int(rng.choice(self.vocab_size, p=probs))

            if next_id == END_ID:
                break
            ids.append(next_id)
            generated.append(next_id)

        return generated

    def save(self, weights_path: Path) -> None:
        np.savez_compressed(str(weights_path), **self.params)

    @classmethod
    def load(cls, weights_path: Path, config: dict[str, int]) -> "MiniTransformer":
        model = cls(
            vocab_size=config["vocab_size"],
            d_model=config["d_model"],
            n_heads=config["n_heads"],
            n_layers=config["n_layers"],
            block_size=config["block_size"],
        )
        with np.load(weights_path, allow_pickle=False) as data:
            for k in model.params:
                model.params[k] = data[k].astype(np.float32)
        return model
