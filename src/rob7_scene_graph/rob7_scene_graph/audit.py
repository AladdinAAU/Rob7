"""Read-only checks of stored graph structure and referenced evidence."""

import argparse
import json
from pathlib import Path

from .adapters import HASH
from .engine import membership, raster, sha


def inspect(state, memory_root=None):
    errors = []
    warnings = []
    if state.get("schema_version") != 3:
        return dict(
            integrity_ok=False, errors=["Expected graph schema v3"], warnings=[]
        )
    rooms = state["regions"]
    objects = state["objects"]
    views = state["viewpoints"]
    geometry = state["geometry"]
    labels = None
    if geometry:
        try:
            labels = raster(geometry)
        except (ValueError, KeyError, TypeError) as exc:
            errors.append("Invalid room raster: " + str(exc))
    else:
        warnings.append("No room geometry has arrived")
    active = {r["id"] for r in (geometry or {}).get("regions", [])}
    expected = set()
    nodes = {"region:" + key for key in rooms} | {"object:" + key for key in objects}
    nodes |= {"viewpoint:" + key for key in views} | set(state.get("zones", {}))
    media = set()
    for key, obj in objects.items():
        if str(obj["id"]) != key:
            errors.append("Object key/ID mismatch: " + key)
        room = (
            membership(obj["position"], geometry, labels)
            if labels is not None
            else None
        )
        if obj.get("region_id") != room:
            errors.append("Object room membership disagrees with raster: " + key)
        if room:
            expected.add(("object:" + key, "in_region", "region:" + room))
        media.update(("crops", blob) for blob in obj.get("crop_blobs", []))
    for key, view in views.items():
        room = (
            membership(view["camera_position"], geometry, labels)
            if labels is not None
            else None
        )
        if view.get("region_id") != room:
            errors.append("Viewpoint room membership disagrees with raster: " + key)
        if room:
            expected.add(("viewpoint:" + key, "in_region", "region:" + room))
        for candidate in view["observed_candidate_ids"]:
            if str(candidate) not in objects:
                errors.append("Viewpoint references absent candidate: " + key)
            expected.add(
                ("viewpoint:" + key, "observed_candidate", "object:" + str(candidate))
            )
        if view.get("frame_blob"):
            media.add(("frames", view["frame_blob"]))
    for interface in (geometry or {}).get("interfaces", []):
        a, b = interface["regions"]
        if a == b or a not in active or b not in active:
            errors.append("Interface references a self/absent/retired room")
        expected.add(("region:" + a, "candidate_interface", "region:" + b))
    measured = set()
    for edge in state["edges"].values():
        if edge["subject"] not in nodes or edge["target"] not in nodes:
            errors.append("Edge has a missing endpoint")
        if edge["origin"] == "geometry":
            measured.add((edge["subject"], edge["predicate"], edge["target"]))
    if measured != expected:
        errors.append(
            f"Measured links differ from records: {len(expected-measured)} missing, {len(measured-expected)} extra"
        )
    ambiguous = [o["id"] for o in objects.values() if o.get("upstream_ambiguous")]
    unassigned = [o["id"] for o in objects.values() if o.get("region_id") is None]
    missing_pose = [key for key, view in views.items() if "camera_pose_map" not in view]
    if ambiguous:
        warnings.append(
            f"{len(ambiguous)} upstream candidates are ambiguous; identities are not verified"
        )
    if unassigned:
        warnings.append(
            f"{len(unassigned)} candidates are unassigned; do not snap them to nearby rooms"
        )
    if missing_pose:
        warnings.append(
            f"{len(missing_pose)} viewpoints lack camera orientation metadata"
        )
    checked = 0
    if memory_root:
        root = Path(memory_root)
        for directory, blob in sorted(media):
            if not isinstance(blob, str) or not HASH.fullmatch(blob):
                errors.append("Invalid media hash reference")
                continue
            path = root / directory / (blob + ".jpg")
            try:
                if (
                    path.stat().st_size > 8 * 1024 * 1024
                    or sha(path.read_bytes()) != blob
                ):
                    errors.append("Invalid media bytes: " + str(path))
                checked += 1
            except OSError:
                errors.append("Unavailable retained evidence: " + str(path))
    return dict(
        integrity_ok=not errors,
        scope="Stored structure/evidence checks; physical room boundaries and object identities require visual review.",
        errors=errors,
        warnings=warnings,
        counts=dict(
            active_rooms=len(active),
            retained_rooms=len(rooms),
            objects=len(objects),
            viewpoints=len(views),
            edges=len(state["edges"]),
            ambiguous_objects=len(ambiguous),
            unassigned_objects=len(unassigned),
            historical_objects=sum(
                o.get("upstream_status") == "historical" for o in objects.values()
            ),
        ),
        ambiguous_candidate_ids=ambiguous,
        unassigned_candidate_ids=unassigned,
        missing_camera_pose_ids=missing_pose,
        media=dict(
            references=len(media),
            checked=checked,
            verification_requested=bool(memory_root),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", required=True, type=Path)
    parser.add_argument("--memory-root", type=Path)
    args = parser.parse_args()
    result = inspect(json.loads(args.graph.read_bytes()), args.memory_root)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["integrity_ok"] else 1)


if __name__ == "__main__":
    main()
