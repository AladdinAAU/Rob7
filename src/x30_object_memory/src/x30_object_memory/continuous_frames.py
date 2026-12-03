"""Continuous scene retention without spatial tiles; originals live in an archive."""

import copy
import numpy as np
from .contract import canonical, digest
from .frame_archive import duplicate_view
from .sections import coverage
from x30_semantic_map.attributes import ahash, sharpness


def update_frames(
    previous,
    *,
    manifest,
    observation_id,
    jpeg,
    bgr,
    points_map,
    objects,
    max_frames=128,
    object_boxes=None,
    object_geometry=None
):
    if not 1 <= max_frames <= 128:
        raise ValueError("selected frame budget must be 1..128")
    frames = copy.deepcopy((previous or {}).get("frames", {}))
    pose = manifest["T_map_camera"]
    key = digest(canonical([observation_id, digest(jpeg), pose]))
    row = dict(
        id=key,
        blob=digest(jpeg),
        kind="scene",
        observation_id=observation_id,
        stamp_ns=manifest["stamp_ns"],
        acquisition_T_map_camera=pose,
        calibration=manifest["calibration"],
        available=True,
        objects=[
            dict(
                id=o["id"],
                geometry_revision=o["geometry_revision"],
                visual_revision=o["visual_revision"],
            )
            for o in objects
            if o["observation_id"] == observation_id
        ],
        sharpness=float(sharpness(bgr[:, :, ::-1])),
        phash=int(ahash(bgr[:, :, ::-1])),
        object_boxes=object_boxes or {},
        object_geometry=object_geometry or {},
        selection_reason="continuous_pose_direction_image_similarity",
    )
    try:
        row["visible_voxels"] = coverage(
            points_map, np.array(pose["matrix"])[[3, 7, 11]]
        )
    except ValueError:
        # Coverage limits must never reject an otherwise valid observation.
        row["coverage_unavailable"] = "visible surface budget exceeded"
    grounds_current_crop = any(
        v.get("observation_id") == observation_id
        for obj in objects
        for v in obj.get("views", [])
        if v.get("available", True)
    )
    same = next((fid for fid, old in frames.items() if duplicate_view(row, old)), None)
    # Keep a distinct frame when it grounds a newly seen candidate/revision,
    # even when the visual appearance is near-identical.
    old = frames.get(same, {})
    support = {(o["id"], o["geometry_revision"]) for o in row["objects"]}
    old_support = {(o["id"], o["geometry_revision"]) for o in old.get("objects", [])}
    if (
        same is None
        or support - old_support
        or grounds_current_crop
        or row["sharpness"] > old.get("sharpness", 0)
    ):
        if same is not None and not support - old_support and not grounds_current_crop:
            del frames[same]
        if grounds_current_crop:
            row["selection_reason"] = "object_evidence"
        frames[key] = row
    while (
        len(frames) > max_frames
        or sum(
            len(f.get("visible_voxels", {}).get("indices", [])) for f in frames.values()
        )
        > 80000
    ):
        del frames[min(frames, key=lambda fid: (frames[fid]["stamp_ns"], fid))]
    return dict(
        frames=frames,
        sections={},
        frame_stats=dict(
            policy="continuous",
            selected=len(frames),
            processed=(previous or {}).get("frame_stats", {}).get("processed", 0) + 1,
        ),
    ), ({row["blob"]: jpeg} if key in frames else {})
