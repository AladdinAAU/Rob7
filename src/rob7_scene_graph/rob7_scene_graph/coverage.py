"""Validate and summarize actual camera-visible voxel sets in the bound map."""

import math

import numpy as np


def validate(coverage):
    if (
        coverage.get("frame") != "map"
        or coverage.get("scope") != "camera_visible_surface_returns"
    ):
        raise ValueError("coverage must contain camera-visible map surface returns")
    size = coverage["voxel_size_m"]
    origin = coverage["origin_map_xyz"]
    cells = coverage["indices"]
    if type(size) not in (int, float) or not math.isfinite(size) or size <= 0:
        raise ValueError("invalid coverage voxel size")
    if (
        not isinstance(origin, list)
        or len(origin) != 3
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in origin)
    ):
        raise ValueError("invalid coverage origin")
    if (
        not isinstance(cells, list)
        or len(cells) > 4096
        or any(
            not isinstance(c, list)
            or len(c) != 3
            or any(type(v) is not int or abs(v) > 10000000 for v in c)
            for c in cells
        )
    ):
        raise ValueError("invalid/oversized visible voxel set")
    if len({tuple(c) for c in cells}) != len(cells):
        raise ValueError("duplicate visible voxel indices")
    return size, tuple(origin)


def in_room(coverage, geometry, labels, display_id):
    if not coverage["indices"]:
        return 0
    points = np.asarray(coverage["indices"], dtype=float) * coverage["voxel_size_m"]
    points += np.asarray(coverage["origin_map_xyz"]) + coverage["voxel_size_m"] / 2
    ox, oy, yaw = geometry["grid"]["origin"]
    delta = points[:, :2] - [ox, oy]
    c, s = math.cos(yaw), math.sin(yaw)
    xy = np.floor(
        delta @ np.array([[c, -s], [s, c]]) / geometry["grid"]["resolution"]
    ).astype(int)
    rows = labels.shape[0] - 1 - xy[:, 1]
    valid = (
        (xy[:, 0] >= 0)
        & (xy[:, 0] < labels.shape[1])
        & (rows >= 0)
        & (rows < labels.shape[0])
    )
    return int(np.count_nonzero(labels[rows[valid], xy[valid, 0]] == display_id))
