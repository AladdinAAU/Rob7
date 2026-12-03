"""Append-only captured RGB evidence plus a replaceable representative index.
No room/tile gate. Capture and selection have independent workers in the ROS client.
"""

import json
import math
import threading
from pathlib import Path
from .contract import canonical, digest
from .store import atomic_write


class FrameArchive:
    def __init__(self, root, quota_bytes=8 * 1024**3):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.quota = quota_bytes
        self.lock = threading.RLock()
        self._selected = []
        self._processed = set()
        for name in ("frames", "records"):
            (self.root / name).mkdir(exist_ok=True)
        self.bytes = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def save(self, manifest, jpeg, objects=None, *, grounding_status=None):
        blob = digest(jpeg)
        key = digest(
            canonical(
                [manifest["robot_id"], manifest["session_id"], manifest["sequence"]]
            )
        )
        record = dict(
            id=key,
            blob=blob,
            observation_id=f"{manifest['robot_id']}/{manifest['session_id']}/{manifest['sequence']}",
            stamp_ns=manifest["stamp_ns"],
            acquisition_T_map_camera=manifest["T_map_camera"],
            calibration=manifest["calibration"],
            binding={
                k: manifest[k]
                for k in (
                    "robot_id",
                    "map_id",
                    "map_epoch",
                    "localization_revision",
                    "clock_domain",
                    "clock_epoch",
                )
            },
            objects=objects or [],
            association_status=(
                "associated" if objects is not None else "awaiting_detection"
            ),
        )
        if grounding_status is not None:
            # This is the state at camera-save time, not a claim of completed detection.
            record["grounding_status_at_capture"] = grounding_status
        data = canonical(record)
        with self.lock:
            path = self.root / "records" / (key + ".json")
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError("archive observation identity conflict")
                return key
            image = self.root / "frames" / (blob + ".jpg")
            added = len(data) + (0 if image.exists() else len(jpeg))
            if self.bytes + added > self.quota:
                raise ValueError(
                    "capture archive quota reached; no originals were deleted"
                )
            if not image.exists():
                atomic_write(image, jpeg)
            atomic_write(path, data)
            self.bytes += added
        return key

    def select(self, max_frames=None):
        """Separate filtering pass; selected.json never deletes original evidence."""
        import cv2
        import numpy as np
        from x30_semantic_map.attributes import ahash, sharpness

        # Records are append-only and atomically published. Read without the writer
        # lock so scanning a long recording cannot pause camera saves.
        paths = list((self.root / "records").glob("*.json"))
        records = [
            json.loads(p.read_bytes()) for p in paths if p.stem not in self._processed
        ]
        representatives = list(self._selected)
        for record in sorted(records, key=lambda r: (r["stamp_ns"], r["id"])):
            if record["id"] in self._processed:
                continue
            image = cv2.imdecode(
                np.frombuffer(
                    (self.root / "frames" / (record["blob"] + ".jpg")).read_bytes(),
                    np.uint8,
                ),
                cv2.IMREAD_COLOR,
            )
            if image is None:
                continue
            self._processed.add(record["id"])
            record.update(
                sharpness=float(sharpness(image[:, :, ::-1])),
                phash=int(ahash(image[:, :, ::-1])),
            )
            match = next(
                (
                    i
                    for i, old in enumerate(representatives)
                    if duplicate_view(record, old)
                ),
                None,
            )
            if match is None:
                representatives.append(record)
            elif record["sharpness"] > representatives[match]["sharpness"]:
                representatives[match] = record
        self._selected = representatives
        # Explicitly expose overflow; archive retains every valid saved capture.
        result = dict(
            schema_version=1,
            captured=len(paths),
            distinct_views=len(representatives),
            selected_ids=[r["id"] for r in representatives[:max_frames]],
            omitted_by_budget=(
                max(0, len(representatives) - max_frames)
                if max_frames is not None
                else 0
            ),
            policy="pose_direction_and_image_similarity_v1",
        )
        atomic_write(self.root / "selected.json", canonical(result))
        return result


def duplicate_view(a, b, distance_m=0.5, angle_degrees=20, hash_bits=6):
    if a.get("binding") != b.get("binding"):
        return False
    ma = a["acquisition_T_map_camera"]["matrix"]
    mb = b["acquisition_T_map_camera"]["matrix"]
    distance = math.dist([ma[i] for i in (3, 7, 11)], [mb[i] for i in (3, 7, 11)])
    # Optical +Z is the viewing direction, including pitch.
    dot = sum(ma[i] * mb[i] for i in (2, 6, 10))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    return (
        distance < distance_m
        and angle < angle_degrees
        and (int(a["phash"]) ^ int(b["phash"])).bit_count() <= hash_bits
    )
