#!/usr/bin/env python3
"""Render-ready Flask server for your 100%-from-scratch Mini-Transformer."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from model import BOT_ID, USER_ID, MiniTransformer, WordTokenizer

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB max body

MODEL_DIR = Path(os.getenv("MODEL_DIR", "model"))
APP_NAME = os.getenv("APP_NAME", "Atlas")
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "30"))
MAX_USER_CHARS = 400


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
    text = data.get("message", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Message cannot be empty."}), 400
    text = text.strip()[:MAX_USER_CHARS]

    raw_temp = data.get("temperature", 0.6)
    try:
        temperature = max(0.0, min(1.5, float(raw_temp)))
    except (TypeError, ValueError):
        temperature = 0.6

    user_ids = TOKENIZER.encode(text)
    max_prompt = max(1, MODEL.block_size - 16)
    prompt_ids = [USER_ID] + user_ids[:max_prompt] + [BOT_ID]

    out_ids = MODEL.generate(
        prompt_ids=prompt_ids,
        max_new_tokens=24,
        temperature=temperature,
        top_k=12,
    )
    reply = TOKENIZER.decode(out_ids) or "..."
    return jsonify({"reply": reply})


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
