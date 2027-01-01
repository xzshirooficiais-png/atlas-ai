#!/usr/bin/env python3
"""Render-ready Flask server with multi-turn context for your from-scratch model."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from model import (
    BOT_ID,
    END_ID,
    SPECIAL_TOKENS,
    USER_ID,
    MiniTransformer,
    WordTokenizer,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB max body

MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))
APP_NAME = os.getenv("APP_NAME", "Atlas")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
MAX_MSG_CHARS = 400


def load_artifacts(model_dir: Path):
    meta_path = model_dir / "meta.json"
    vocab_path = model_dir / "vocab.json"
    weights_path = model_dir / "weights.npz"
    if not (meta_path.is_file() and vocab_path.is_file() and weights_path.is_file()):
        raise FileNotFoundError(
            f"Trained model not found in '{model_dir}'. Run `python train.py` first."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok = WordTokenizer.load(vocab_path)
    model = MiniTransformer.load(weights_path, meta["config"])
    return model, tok, meta


MODEL, TOKENIZER, META = load_artifacts(MODEL_DIR)

_rate_lock = threading.Lock()
_request_times: dict[str, deque[float]] = defaultdict(deque)


def get_client_ip() -> str:
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.remote_addr or "unknown"


def is_rate_limited(client_id: str) -> bool:
    if RATE_LIMIT_PER_MIN <= 0:
        return False
    now = time.monotonic()
    cutoff = now - 60.0
    with _rate_lock:
        if len(_request_times) > 1000:
            stale = [ip for ip, dq in _request_times.items() if not dq or dq[-1] < cutoff]
            for ip in stale:
                del _request_times[ip]
        bucket = _request_times[client_id]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= RATE_LIMIT_PER_MIN:
            return True
        bucket.append(now)
        return False


def build_prompt_ids(
    raw_messages: list[dict[str, str]],
) -> tuple[list[int], list[str]]:
    """Pack as many recent complete turns as fit inside block_size - 20."""
    cleaned: list[tuple[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        text = content.strip()[:MAX_MSG_CHARS]
        if text:
            cleaned.append((role, text))

    if not cleaned or cleaned[-1][0] != "user":
        raise ValueError("Last message must be a non-empty user message.")

    latest_user = cleaned[-1][1]
    latest_tokens = TOKENIZER.tokenize(latest_user)
    unknown_words: list[str] = []
    seen: set[str] = set()
    for t in latest_tokens:
        if t not in SPECIAL_TOKENS and t not in TOKENIZER.stoi and t not in seen:
            unknown_words.append(t)
            seen.add(t)

    budget = max(8, MODEL.block_size - 20)
    latest_ids = TOKENIZER.encode(latest_user)[: max(1, budget - 2)]
    prompt_tail = [USER_ID] + latest_ids + [BOT_ID]

    # Collect prior (user, assistant) pairs walking backwards from newest to oldest.
    prefix_chunks: list[list[int]] = []
    used = len(prompt_tail)
    idx = len(cleaned) - 2
    while idx >= 1:
        if cleaned[idx][0] == "assistant" and cleaned[idx - 1][0] == "user":
            u_ids = TOKENIZER.encode(cleaned[idx - 1][1])
            b_ids = TOKENIZER.encode(cleaned[idx][1])
            chunk = [USER_ID] + u_ids + [BOT_ID] + b_ids + [END_ID]
            if used + len(chunk) <= budget:
                prefix_chunks.append(chunk)
                used += len(chunk)
                idx -= 2
                continue
            break
        idx -= 1

    prompt_ids: list[int] = []
    for chunk in reversed(prefix_chunks):
        prompt_ids.extend(chunk)
    prompt_ids.extend(prompt_tail)
    return prompt_ids, unknown_words


@app.route("/health", methods=["GET", "HEAD"])
def health():
    if request.method == "HEAD":
        return "", 200
    return jsonify({"status": "ok", "app": APP_NAME, "params": META["num_params"]}), 200


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", app_name=APP_NAME, meta=META)


@app.route("/api/chat", methods=["POST"])
def api_chat():
    if is_rate_limited(get_client_ip()):
        return jsonify({"error": "Slow down a bit (rate limit reached)."}), 429

    data = request.get_json(silent=True) or {}
    raw_messages = data.get("messages")
    if not isinstance(raw_messages, list):
        single = data.get("message", "")
        raw_messages = [{"role": "user", "content": single}] if isinstance(single, str) else []

    try:
        prompt_ids, unknown_words = build_prompt_ids(raw_messages)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    raw_temp = data.get("temperature", 0.3)
    try:
        temperature = max(0.0, min(1.5, float(raw_temp)))
    except (TypeError, ValueError):
        temperature = 0.3

    out_ids = MODEL.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=28,
        temperature=temperature,
        top_k=10,
    )
    reply = TOKENIZER.decode(out_ids) or "..."
    return jsonify(
        {
            "reply": reply,
            "unknown_words": unknown_words,
            "context_tokens": len(prompt_ids),
            "block_size": MODEL.block_size,
        }
    )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
