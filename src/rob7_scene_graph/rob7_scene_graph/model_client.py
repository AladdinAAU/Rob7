"""Shared bounded transport. Conversation state belongs to each agent, not this client."""

import base64
import io
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from jsonschema import Draft7Validator
from PIL import Image

from .adapters import HASH
from .engine import canonical, sha

def resolve_endpoint(explicit=None, endpoint_file=None):
    """Qwen base URL from the argument, env, or endpoint file (never cached); validates it has no credentials."""
    value = explicit
    filename = endpoint_file
    if not value and not filename:
        value = os.environ.get("QWEN_BASE_URL")
        filename = os.environ.get("QWEN_ENDPOINT_FILE")
    if not value and filename:
        value = json.loads(Path(filename).read_text(encoding="utf-8-sig"))["base_url"]
    value = (value or "http://127.0.0.1:8010/v1").rstrip("/")
    parsed = urlsplit(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("Invalid Qwen base URL; credentials must be separate")
    return value


# Separate agent threads/conversations share one local inference slot by default.
MODEL_SLOT = threading.Semaphore(1)


def images(refs, memory_root, image_size):
    """Load evidence JPEGs by hash, verify them, shrink them and return chat message parts."""
    parts = []
    for evidence_id, (directory, blob) in refs.items():
        if (
            directory not in ("frames", "crops")
            or not isinstance(blob, str)
            or not HASH.fullmatch(blob)
        ):
            raise ValueError("invalid evidence reference")
        file = Path(memory_root) / directory / (blob + ".jpg")
        if file.stat().st_size > 8 * 1024 * 1024:
            raise ValueError("evidence image exceeds 8 MiB")
        raw = file.read_bytes()
        if sha(raw) != blob:
            raise ValueError("evidence hash mismatch")
        picture = Image.open(io.BytesIO(raw)).convert("RGB")
        picture.thumbnail((image_size, image_size))
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=80)
        parts.extend(
            [
                dict(type="text", text=evidence_id),
                dict(
                    type="image_url",
                    image_url=dict(
                        url="data:image/jpeg;base64,"
                        + base64.b64encode(buffer.getvalue()).decode()
                    ),
                ),
            ]
        )
    return parts


def chat(
    messages,
    schema,
    *,
    base_url="",
    endpoint_file="",
    model="qwen3-vl",
    timeout_s=10.0,
    max_tokens=256
):
    """One schema-constrained chat call: shared model slot, time budget, 256 KiB reply cap, schema validation."""
    body = dict(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
        stream=False,
        response_format=dict(
            type="json_schema",
            json_schema=dict(name="agent_result", strict=True, schema=schema),
        ),
    )
    headers = {"Content-Type": "application/json"}
    if os.environ.get("QWEN_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["QWEN_API_KEY"]
    request = urllib.request.Request(
        resolve_endpoint(base_url or None, endpoint_file or None) + "/chat/completions",
        data=canonical(body),
        headers=headers,
    )
    deadline = time.monotonic() + timeout_s
    if not MODEL_SLOT.acquire(timeout=max(0, timeout_s)):
        raise TimeoutError("model inference slot exceeded request budget")
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("model request budget reached before transport")
        with urllib.request.urlopen(request, timeout=remaining) as response:
            raw = response.read(262145)
    finally:
        MODEL_SLOT.release()
    if len(raw) > 262144:
        raise ValueError("model reply exceeds 256 KiB")
    reply = json.loads(raw)
    choice = reply["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete model reply")
    value = json.loads(choice["message"]["content"])
    Draft7Validator(schema).validate(value)
    return value, reply.get("usage", {})
