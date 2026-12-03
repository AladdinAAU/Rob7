"""Translate existing room and object-memory products, without running perception."""

import json
import re
from pathlib import Path

import numpy as np

from .engine import encode_labels, sha

HASH = re.compile(r"[0-9a-f]{64}\Z")


def read_snapshot(root):
    """Read the immutable snapshot selected by the producer's atomic pointer."""
    root = Path(root)
    pointer = json.loads((root / "CURRENT.json").read_bytes())
    key = pointer["current"]
    if not isinstance(key, str) or not HASH.fullmatch(key):
        raise ValueError("Invalid memory snapshot hash")
    path = root / "snapshots" / (key + ".json")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Memory snapshot exceeds 16 MiB")
    raw = path.read_bytes()
    if sha(raw) != key:
        raise ValueError("Memory snapshot hash mismatch")
    snapshot = json.loads(raw)
    if snapshot.get("schema") != 1:
        raise ValueError("Unsupported object-memory schema")
    return key, snapshot


def observation(snapshot):
    objects = [
        dict(
            id=o["id"],
            position=o.get("position"),
            geometry_revision=o["geometry_revision"],
            detector_label=o.get("label", "unknown"),
            n_obs=o.get("n_obs", 0),
            upstream_ambiguous=o.get("ambiguous", False),
            upstream_status=o.get("status", "unknown"),
            **{
                key: o[key]
                for key in (
                    "size",
                    "position_source",
                    "dynamic",
                    "moving",
                    "historical",
                )
                if key in o
            },
            crop_blobs=list(
                dict.fromkeys(
                    v["blob"] for v in o.get("views", []) if v.get("available", True)
                )
            ),
            crop_observations=[
                dict(
                    blob=v["blob"],
                    observation_id=v.get("observation_id"),
                    stamp_ns=v.get("evidence", {}).get("stamp_ns"),
                    frame_blob=v.get("evidence", {}).get("source_rgb_sha256"),
                    box_xyxy=v.get("evidence", {}).get("source_box_xyxy"),
                    geometry_revision=v.get("evidence", {}).get("geometry_revision"),
                    size_px=v.get("size_px"),
                    low_resolution=bool(v.get("evidence", {}).get("low_resolution")),
                )
                for v in o.get("views", [])
                if v.get("available", True)
            ],
        )
        for o in snapshot["objects"]
    ]
    ids = {o["id"] for o in objects}
    viewpoints = []
    for frame in snapshot.get("frames", {}).values():
        if not frame.get("available", True):
            continue
        transform = frame["acquisition_T_map_camera"]
        matrix = transform["matrix"]
        if (
            transform.get("target", "map") != "map"
            or transform.get("stamp_ns", frame["stamp_ns"]) != frame["stamp_ns"]
        ):
            raise ValueError(
                "Frame transform target/time differs from the retained image"
            )
        calibration = frame.get("calibration")
        if calibration:
            if transform.get("source", calibration.get("frame")) != calibration.get(
                "frame"
            ):
                raise ValueError(
                    "Frame transform and camera calibration frames disagree"
                )
            if (
                not calibration.get("valid_from_ns", 0)
                <= frame["stamp_ns"]
                <= calibration.get("valid_to_ns", frame["stamp_ns"])
            ):
                raise ValueError(
                    "Frame camera calibration is outside its validity interval"
                )
        for key in ("map_epoch", "clock_epoch", "clock_domain"):
            if key in frame and frame[key] != snapshot["binding"][key]:
                raise ValueError("Retained image belongs to another " + key)
        if frame["stamp_ns"] > snapshot["last_stamp_ns"]:
            raise ValueError("Frame is newer than the producer snapshot watermark")
        if any(o["id"] not in ids for o in frame["objects"]):
            raise ValueError("Retained frame references a missing object candidate")
        boxes = dict(frame.get("object_boxes", {}))
        object_geometry = dict(frame.get("object_geometry", {}))
        for obj in snapshot["objects"]:
            if str(obj["id"]) in {str(o["id"]) for o in frame["objects"]}:
                for measured in obj.get("hist", []):
                    if abs(round(measured[0] * 1e9) - frame["stamp_ns"]) <= 1000:
                        object_geometry.setdefault(
                            str(obj["id"]),
                            dict(
                                position=measured[1],
                                size=measured[2],
                                stamp_ns=frame["stamp_ns"],
                                source="retained_detection_history_float_seconds",
                            ),
                        )
            for view in obj.get("views", []):
                evidence = view.get("evidence", {})
                if (
                    evidence.get("source_rgb_sha256") == frame["blob"]
                    and view.get("observation_id") == frame.get("observation_id")
                    and evidence.get("source_box_xyxy")
                ):
                    boxes.setdefault(str(obj["id"]), evidence["source_box_xyxy"])
        shown = {str(o["id"]) for o in frame["objects"]}
        boxes = {key: value for key, value in boxes.items() if key in shown}
        viewpoints.append(
            dict(
                id=frame["id"],
                stamp_ns=frame["stamp_ns"],
                camera_position=[matrix[k] for k in (3, 7, 11)],
                observed_candidate_ids=[o["id"] for o in frame["objects"]],
                observed_object_revisions={
                    str(o["id"]): o["geometry_revision"] for o in frame["objects"]
                },
                camera_pose_map=matrix,
                object_boxes=boxes,
                object_geometry=object_geometry,
                **(
                    {"visible_voxels": frame["visible_voxels"]}
                    if "visible_voxels" in frame
                    else {}
                ),
                **(
                    {"camera_calibration": frame["calibration"]}
                    if frame.get("calibration")
                    else {}
                ),
                frame_blob=frame["blob"],
                sharpness=frame.get("sharpness", 0),
            )
        )
    return dict(objects=objects, viewpoints=viewpoints)


def decode_labels(msg):
    """Preserve Image row padding, endian order and the segmenter's top row convention."""
    if msg.encoding != "32SC1" or msg.height < 1 or msg.width < 1:
        raise ValueError("Expected nonempty 32SC1 label image")
    if msg.width * msg.height > 1_000_000:
        raise ValueError("Label image exceeds 1M cells")
    if msg.step < msg.width * 4 or len(msg.data) != msg.step * msg.height:
        raise ValueError("Invalid label image stride/length")
    dtype = ">i4" if msg.is_bigendian else "<i4"
    return np.ndarray(
        (msg.height, msg.width),
        dtype=dtype,
        buffer=bytes(msg.data),
        strides=(msg.step, 4),
    ).copy()


def geometry(report, labels):
    if report.get("schema_version") != 1 or report["frame_id"] != "map":
        raise ValueError("Expected schema-v1 regions in map frame")
    grid = report["label_image"]
    if grid["row_zero"] != "top" or list(labels.shape) != grid["shape"]:
        raise ValueError("Region report and label image geometry differ")
    regions = []
    interfaces = set()
    for region in report["regions"]:
        number = region["id"]
        regions.append(dict(region, id=f"room:{number}", display_id=number))
        for other in region.get("adjacent_proposal_ids", []):
            interfaces.add(tuple(sorted((number, other))))
    return dict(
        grid=dict(
            shape=list(labels.shape),
            resolution=grid["resolution"],
            origin=[*grid["origin_map_xy"], grid["origin_yaw"]],
        ),
        labels_rle=encode_labels(labels),
        regions=regions,
        interfaces=[
            dict(regions=[f"room:{a}", f"room:{b}"]) for a, b in sorted(interfaces)
        ],
        scope="prefix",
        source_cutoff_ns=report["stamp_ns"],
    )


class RoomPair:
    """Join exact publication timestamps; never pair a new report with an old mask."""

    def __init__(self):
        self.images = {}
        self.reports = {}

    def add(self, kind, stamp, value):
        target = self.images if kind == "image" else self.reports
        target[stamp] = value
        if stamp in self.images and stamp in self.reports:
            result = geometry(self.reports.pop(stamp), self.images.pop(stamp))
        else:
            result = None
        for records in (self.images, self.reports):
            while len(records) > 4:
                del records[min(records)]
        return result


