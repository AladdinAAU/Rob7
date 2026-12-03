"""Role-isolated Qwen threads with independent durable, bounded conversation memory."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .engine import atomic, sha
from .model_client import chat, images


class Agent:
    """One Qwen conversation for a role: its rules file, bounded history saved on disk, background submit()."""
    def __init__(self, role, directory, history_turns=3, client=chat):
        if role not in (
            "describer",
            "connector",
            "region_describer",
            "task_router",
            "task_selector",
        ):
            raise ValueError("unknown graph agent role")
        self.role = role
        self.rules = (
            Path(__file__)
            .with_name("rules")
            .joinpath(role + ".txt")
            .read_text(encoding="utf-8")
        )
        contract = (
            "directed-options-v2"
            if role == "connector"
            else "explicit-schema-contract-v1"
        )
        self.rules_hash = sha((self.rules + "\n" + contract).encode())
        self.file = Path(directory) / role / "conversation.json"
        saved = json.loads(self.file.read_bytes()) if self.file.exists() else None
        if saved and saved.get("role") != role:
            raise ValueError("agent conversation role mismatch")
        self.history = (
            saved["turns"]
            if saved and saved.get("rules_sha256") == self.rules_hash
            else []
        )
        if type(history_turns) is not int or not 1 <= history_turns <= 10:
            raise ValueError("agent history must retain 1..10 accepted turns")
        self.history_turns = history_turns
        self.client = client
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-" + role)
        self.future = None

    def submit(
        self,
        packet,
        refs,
        memory_root,
        schema,
        *,
        image_size=448,
        model_packet=None,
        include_history=True,
        system_rules=None,
        **options
    ):
        """Run one request on a worker thread and return its future."""
        if packet.get("role") != self.role:
            raise ValueError("packet is addressed to another agent role")
        if self.future is not None and not self.future.done():
            raise RuntimeError(self.role + " agent is already running")
        # Only this role's past accepted turns are included. Old photos are not
        # resent; current evidence and explicit graph memory ground every request.
        messages = [
            dict(
                role="system",
                content=(self.rules if system_rules is None else system_rules)
                + "\nReturn exactly this JSON schema; enum values are the only allowed choices:\n"
                + json.dumps(schema),
            )
        ]
        for turn in (self.history[-self.history_turns :] if include_history else []):
            previous = turn["packet"]
            # The graph and saved conversation retain the complete evidence.
            # Replaying old geometry/options wastes context and can anchor the
            # next decision to another scene. Keep identity and decision only.
            summary = {
                key: previous[key]
                for key in ("role", "request_id", "object_id", "region_id")
                if key in previous
            }
            if "objects" in previous:
                summary["object_ids"] = [obj["id"] for obj in previous["objects"]]
            messages.extend(
                [
                    dict(role="user", content=json.dumps(summary)),
                    dict(role="assistant", content=json.dumps(turn["result"])),
                ]
            )

        def run():
            current = [
                dict(
                    type="text",
                    text=json.dumps(
                        packet if model_packet is None else model_packet,
                        separators=(",", ":"),
                    ),
                )
            ]
            current.extend(images(refs, memory_root, image_size))
            return self.client(
                messages + [dict(role="user", content=current)], schema, **options
            )

        self.future = self.pool.submit(run)
        return self.future

    def accepted(self, packet, result):
        turn = dict(packet=packet, result=result)
        history = (self.history + [turn])[-self.history_turns :]
        atomic(
            self.file, dict(role=self.role, rules_sha256=self.rules_hash, turns=history)
        )
        self.history = history

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


# Small model-facing views; audit/dependency records stay in code and on disk.
def description(value):
    return {
        key: copy.deepcopy(value[key])
        for key in ("category", "description", "attributes", "extent", "confidence")
        if key in value
    }


def model_view(packet):
    role = packet.get("role")
    if role == "describer":
        return {
            key: copy.deepcopy(packet[key])
            for key in (
                "role",
                "object_id",
                "detector_hint",
                "identity_ambiguous",
                "image_quality",
            )
            if key in packet
        }
    if role == "connector" and packet.get("kind") == "functional":
        return dict(
            role=role,
            region_id=packet["region_id"],
            anchor_id=packet.get("anchor_id"),
            objects=[
                dict(
                    id=o["id"],
                    description=description(o["description"]),
                    upstream_ambiguous=o.get("upstream_ambiguous", False),
                    historical=o.get("historical", False),
                )
                for o in packet["objects"]
            ],
        )
    if role == "region_describer" and packet.get("kind") == "object_summary":
        context = packet["context"]
        return dict(
            role=role,
            context=copy.deepcopy(context["presented"]),
        )
    return copy.deepcopy(packet)
