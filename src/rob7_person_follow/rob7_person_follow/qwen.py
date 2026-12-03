"""One schema-constrained chat call to an OpenAI-compatible Qwen server (the API key comes from QWEN_API_KEY)."""
import json
import os
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from jsonschema import Draft7Validator


def endpoint(base_url="", endpoint_file=""):
    """Base URL from the argument, the endpoint file or the environment; credentials in the URL are rejected."""
    if not base_url and not endpoint_file:
        base_url, endpoint_file = os.environ.get("QWEN_BASE_URL"), os.environ.get("QWEN_ENDPOINT_FILE")
    if not base_url and endpoint_file:
        base_url = json.loads(Path(endpoint_file).read_text(encoding="utf-8-sig"))["base_url"]
    url = (base_url or "http://127.0.0.1:8010/v1").rstrip("/")
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password or u.query or u.fragment:
        raise ValueError("Invalid Qwen base URL; credentials must be separate")
    return url


def chat(messages, schema, *, base_url="", endpoint_file="", model="qwen3-vl", timeout_s=60.0, max_tokens=500) -> dict:
    """Send the messages and return the reply as a dict that matches `schema`; raises on anything else."""
    body = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens, stream=False,
                response_format=dict(type="json_schema", json_schema=dict(name="answer", strict=True, schema=schema)))
    headers = {"Content-Type": "application/json"}
    if os.environ.get("QWEN_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["QWEN_API_KEY"]
    request = urllib.request.Request(endpoint(base_url, endpoint_file) + "/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        raw = response.read(262145)
    if len(raw) > 262144:
        raise ValueError("model reply exceeds 256 KiB")
    choice = json.loads(raw)["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete model reply")
    value = json.loads(choice["message"]["content"])
    Draft7Validator(schema).validate(value)
    return value
