import json
import math
import os
import re
from pathlib import Path

CONFIGS = Path(os.environ.get("ROB7_CONFIGS", "/rob7/configs")) / "qwen"
MAP_FILE = CONFIGS / "map_sim.json"
RULES_FILE = CONFIGS / "rules.txt"

ACTIONS = {"reach", "teach", "wait", "cancel", "follow"}


def parse_json(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    return json.loads(text)


def split_reply(result):
    """Separate user-facing text from executable fields before validation."""
    items = result if isinstance(result, list) else [result]
    commands, replies = [], []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError('each output must be a JSON object')
        item = dict(item)
        reply = item.pop('reply', '')
        if not isinstance(reply, str):
            raise ValueError('reply must be a string')
        if reply.strip():
            replies.append(reply.strip())
        commands.append(item)
    return (commands if isinstance(result, list) else commands[0]), ' '.join(replies)


def validate(cmd, map_data):
    if isinstance(cmd, list):
        if not cmd:
            raise ValueError("task list must not be empty")
        for task in cmd:
            validate_task(task, map_data)
        if len(cmd) > 1 and any("target" in task for task in cmd):
            raise ValueError("a scene-graph reach (target) must be the only task in its list")
        return cmd
    if not isinstance(cmd, dict):
        raise ValueError("output must be a task list or a standalone cancel/error object")
    action = cmd.get("action")
    if action == "error":
        if set(cmd) != {"action", "message"} or not isinstance(cmd["message"], str) or not cmd["message"].strip():
            raise ValueError("error requires only action and a non-empty message")
        return cmd
    if action == "cancel":
        if set(cmd) != {"action", "name"} or not isinstance(cmd["name"], str):
            raise ValueError("cancel requires only action and name")
        if cmd["name"] not in {"", "wait", "teach"} | {p["name"] for p in map_data}:
            raise ValueError(f"cancel name is not a known task: {cmd['name']}")
        return cmd
    if action == "follow":
        if set(cmd) != {"action", "enable"} or not isinstance(cmd["enable"], bool):
            raise ValueError("follow requires only action and a true/false enable")
        return cmd
    raise ValueError("only cancel, follow and error may be standalone objects; use a list for tasks")


def validate_task(cmd, map_data):
    if not isinstance(cmd, dict):
        raise ValueError("each task must be a JSON object")
    action = cmd.get("action")
    if not isinstance(action, str) or action not in ACTIONS:
        raise ValueError(f"unknown action: {action}")
    if action in ("cancel", "follow"):
        raise ValueError(f"{action} must be a standalone command outside the task list")
    expected_fields = {
        "reach": {"action", "target"} if "target" in cmd else {"action", "destination"},
        "teach": {"action", "name", "descriptor", "add"},
        "wait": {"action", "duration_seconds"},
    }[action]
    if set(cmd) != expected_fields:
        raise ValueError(f"{action} requires exactly these fields: {sorted(expected_fields)}")
    if action == "reach" and "target" in cmd:
        if not isinstance(cmd["target"], str) or not cmd["target"].strip():
            raise ValueError("reach target must be a non-empty string")
    elif action == "reach":
        dest = cmd["destination"]
        known = [{"name": p["name"], "x": p["x"], "y": p["y"]} for p in map_data]
        if (
            not isinstance(dest, dict)
            or set(dest) != {"name", "x", "y"}
            or type(dest["x"]) not in (int, float)
            or type(dest["y"]) not in (int, float)
            or not all(math.isfinite(float(dest[k])) for k in ('x', 'y'))
            or dest not in known
        ):
            raise ValueError(f"destination is not on map: {dest}")
    elif action == "teach":
        if not all(isinstance(cmd[k], str) and cmd[k].strip() for k in ("name", "descriptor")):
            raise ValueError("teach name and descriptor must be non-empty strings")
        if not isinstance(cmd["add"], bool):
            raise ValueError("teach add must be true or false")
        if not cmd["add"] and {"name": cmd["name"], "descriptor": cmd["descriptor"]} not in [
            {"name": p["name"], "descriptor": p["descriptor"]} for p in map_data
        ]:
            raise ValueError(f"teach removal is not on map: {cmd['name']}")
    elif action == "wait":
        duration = cmd["duration_seconds"]
        if type(duration) not in (int, float) or duration <= 0 or (
            isinstance(duration, float) and not math.isfinite(duration)
        ):
            raise ValueError("duration_seconds must be a positive finite number")
    return cmd


class QwenAgent:
    def __init__(
        self,
        base_url=None,
        model="qwen3-vl",
        retries=1,
        map_file=None,
        rules_file=None,
        timeout=180,
    ):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url or os.environ["QWEN_BASE_URL"], api_key=os.environ.get("QWEN_API_KEY", "none"), timeout=timeout)
        self.model = model
        self.retries = retries
        self.map_file = Path(map_file).expanduser() if map_file else MAP_FILE
        self.rules_file = Path(rules_file).expanduser() if rules_file else RULES_FILE

    def _system_prompt(self, map_data):
        rules = self.rules_file.read_text(encoding="utf-8-sig")
        return (
            rules.replace("{map}", json.dumps(map_data, indent=2))
            .replace("{actions}", str(sorted(ACTIONS)))
        )

    def _complete(self, messages):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=265000,
            temperature=0,
            stream=False,
        )
        return response.choices[0].message.content

    def ask(self, text):
        """Return commands only; ask_with_reply also exposes human-facing text."""
        return self.ask_with_reply(text)[0]

    def ask_with_reply(self, text):
        """Return (validated commands, reply), with no reply fields on ROS commands."""
        # re-read both files on every call so edits from other scripts apply immediately
        map_data = json.loads(self.map_file.read_text(encoding="utf-8-sig"))
        messages = [
            {"role": "system", "content": self._system_prompt(map_data)},
            {"role": "user", "content": text},
        ]
        error = None
        for _ in range(self.retries + 1):
            reply = self._complete(messages)
            try:
                commands, spoken = split_reply(parse_json(reply))
                return validate(commands, map_data), spoken
            except (ValueError, KeyError, AttributeError, TypeError, OverflowError, RecursionError) as e:
                error = e
                messages += [
                    {"role": "assistant", "content": reply},
                    {"role": "user", "content": f"Invalid output ({e}). Reply again with valid JSON only, following the rules."},
                ]
        return ({"action": "error", "message": f"invalid model output: {error}"},
                'I could not interpret that request. Please try again.')
