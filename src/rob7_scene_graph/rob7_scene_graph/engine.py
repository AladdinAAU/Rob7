"""Measured graph construction followed by validated semantic enrichment.

One writer owns the JSON snapshot. Geometry/observation events can be ingested
without a model. Input producer owns association, calibration and stable IDs.
"""

import copy
import hashlib
import json
import math
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .coverage import in_room as coverage_in_room
from .coverage import validate as validate_coverage


def canonical(v):
    return json.dumps(
        v, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sha(v):
    return hashlib.sha256(v).hexdigest()


def atomic(path, value):
    """Write JSON atomically: temp file, fsync, replace (retries brief Windows locks), fsync the directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".tmp-" + uuid.uuid4().hex)
    try:
        with tmp.open("xb") as f:
            f.write(canonical(value))
            f.flush()
            os.fsync(f.fileno())
        # Windows readers/scanners may briefly deny replacement. Keep the old
        # snapshot intact and retry only these OS errors, with a bounded wait.
        for attempt in range(4):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 3:
                    raise
                time.sleep(0.025 * 2**attempt)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def vector(p):
    return (
        p is None
        or isinstance(p, list)
        and len(p) == 3
        and all(type(v) in (int, float) and math.isfinite(v) for v in p)
    )


def encode_labels(labels):
    a = np.asarray(labels).reshape(-1)
    if not len(a):
        raise ValueError("empty raster")
    cuts = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
    return [
        [int(a[left]), int(right - left)] for left, right in zip(cuts[:-1], cuts[1:])
    ]


def raster(geometry):
    """Decode room geometry to a grid; rejects non-map frames and grids over 1M cells."""
    grid = geometry["grid"]
    h, w = grid["shape"]
    if grid.get("frame", "map") != "map":
        raise ValueError("geometry must be in the bound map frame")
    if any(type(n) is not int or n < 1 for n in [h, w]) or h * w > 1_000_000:
        raise ValueError("raster capacity")
    origin = grid["origin"]
    res = grid["resolution"]
    if (
        not vector(origin)
        or origin is None
        or type(res) not in (int, float)
        or not math.isfinite(res)
        or res <= 0
    ):
        raise ValueError("grid transform")
    pairs = geometry["labels_rle"]
    if not isinstance(pairs, list) or len(pairs) > h * w:
        raise ValueError("raster RLE capacity")
    for pair in pairs:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or any(type(v) is not int for v in pair)
            or pair[0] < 0
            or pair[1] < 1
        ):
            raise ValueError("invalid raster RLE")
    if sum(p[1] for p in pairs) != h * w:
        raise ValueError("raster length")
    return np.repeat([p[0] for p in pairs], [p[1] for p in pairs]).reshape(h, w)


def membership(p, geometry, labels):
    """Exact raster-cell containment; row zero is top. Never nearest-room snap."""
    if p is None:
        return None
    grid = geometry["grid"]
    ox, oy, yaw = grid["origin"]
    res = grid["resolution"]
    h, w = labels.shape
    dx, dy = p[0] - ox, p[1] - oy
    c, s = math.cos(yaw), math.sin(yaw)
    x = math.floor((c * dx + s * dy) / res)
    y = h - 1 - math.floor((-s * dx + c * dy) / res)
    if not 0 <= x < w or not 0 <= y < h:
        return None
    label = int(labels[y, x])
    return next(
        (r["id"] for r in geometry["regions"] if r["display_id"] == label), None
    )


def region_signature(geometry, labels, display_id):
    """Exact room cells in map coordinates, independent of unrelated map growth."""
    rows, cols = np.where(labels == display_id)
    if not len(rows):
        return sha(canonical(None))
    top, bottom, left, right = (
        int(rows.min()),
        int(rows.max()),
        int(cols.min()),
        int(cols.max()),
    )
    grid = geometry["grid"]
    ox, oy, yaw = grid["origin"]
    resolution = grid["resolution"]
    x, y = left * resolution, (labels.shape[0] - 1 - bottom) * resolution
    c, s = math.cos(yaw), math.sin(yaw)
    # Rounding suppresses float addition noise when the mapper extends its grid.
    origin = [round(ox + c * x - s * y, 9), round(oy + s * x + c * y, 9), yaw]
    mask = labels[top : bottom + 1, left : right + 1] == display_id
    return sha(
        canonical(
            dict(
                origin=origin,
                resolution=resolution,
                shape=list(mask.shape),
                cells=encode_labels(mask),
            )
        )
    )


class SceneGraph:
    """Persistent graph state (rooms, objects, viewpoints, edges) with locked ingest and atomic saves."""
    def __init__(self, path, mode="online"):
        self.path = Path(path)
        self.lock = threading.RLock()
        if mode not in ("online", "retrospective"):
            raise ValueError("invalid graph mode")
        self.state = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else dict(
                schema_version=3,
                mode=mode,
                binding=None,
                revision=0,
                last_stamp_ns=-1,
                geometry=None,
                regions={},
                objects={},
                viewpoints={},
                zones={},
                edges={},
                claims=[],
                observations={},
                events={},
            )
        )
        if self.state.get("schema_version") != 3 or self.state["mode"] != mode:
            raise ValueError("graph schema/mode mismatch")

    def _commit(self, n):
        atomic(self.path, n)
        self.state = n

    def ingest(self, event):
        """Atomically apply one normalized geometry or mapped-observation event."""
        with self.lock:
            self._validate_envelope(event)
            binding = event["binding"]
            h = sha(canonical(event))
            s = self.state
            eid = event["event_id"]
            if s["binding"] is not None and s["binding"] != binding:
                raise ValueError("binding changed; use another graph")
            if eid in s["events"]:
                if s["events"][eid] != h:
                    raise ValueError("conflicting event replay")
                return False
            if event["stamp_ns"] < s["last_stamp_ns"]:
                raise ValueError("event time regressed")
            if len(s["events"]) >= 10000:
                raise ValueError("event capacity; archive/new graph required")
            n = copy.deepcopy(s)
            if event["kind"] == "geometry":
                self._apply_geometry(n, event)
            elif event["kind"] == "observation":
                self._apply_observation(n, event)
            else:
                raise ValueError("event kind")
            if len(n["objects"]) > 5000 or len(n["viewpoints"]) > 1000:
                raise ValueError("graph capacity")
            n.update(
                binding=copy.deepcopy(binding),
                revision=s["revision"] + 1,
                last_stamp_ns=event["stamp_ns"],
            )
            n["events"][eid] = h
            self._geometry_links(n)
            self._commit(n)
            return True

    @staticmethod
    def _validate_envelope(event):
        if set(event) != {"event_id", "stamp_ns", "binding", "kind", "payload"}:
            raise ValueError("event fields")
        if (
            not isinstance(event["event_id"], str)
            or not 1 <= len(event["event_id"]) <= 256
        ):
            raise ValueError("event id")
        if type(event["stamp_ns"]) is not int or event["stamp_ns"] < 0:
            raise ValueError("event time")
        binding = event["binding"]
        keys = {
            "robot_id",
            "map_id",
            "map_epoch",
            "localization_revision",
            "clock_domain",
            "clock_epoch",
        }
        if (
            not isinstance(binding, dict)
            or set(binding) != keys
            or any(not isinstance(v, str) or not v for v in binding.values())
        ):
            raise ValueError("binding fields")

    def _apply_geometry(self, n, event):
        payload = event["payload"]
        labels = raster(payload)
        definitions = payload["regions"]
        if (
            len(definitions) > 256
            or len({r["id"] for r in definitions}) != len(definitions)
            or len({r["display_id"] for r in definitions}) != len(definitions)
        ):
            raise ValueError("region ids")
        if any(
            not isinstance(r["id"], str)
            or not r["id"]
            or type(r["display_id"]) is not int
            or r["display_id"] < 1
            for r in definitions
        ):
            raise ValueError("region id/index")
        if not set(np.unique(labels)) <= {0} | {
            r["display_id"] for r in definitions
        }:
            raise ValueError("raster has undefined labels")
        if self.state["mode"] == "online" and (
            payload.get("scope") != "prefix"
            or type(payload.get("source_cutoff_ns")) is not int
            or payload["source_cutoff_ns"] > event["stamp_ns"]
        ):
            raise ValueError(
                "online geometry requires a nonfuture prefix cutoff"
            )
        material = dict(
            grid=payload["grid"],
            labels_rle=payload["labels_rle"],
            regions=[
                {
                    k: r[k]
                    for k in (
                        "id",
                        "display_id",
                        "area_m2",
                        "centroid_map_xy",
                        "polygons_map_xy",
                    )
                    if k in r
                }
                for r in definitions
            ],
            interfaces=[
                {k: v for k, v in i.items() if k not in ("stamp_ns", "status")}
                for i in payload.get("interfaces", [])
            ],
        )
        geometry_hash = sha(canonical(material))
        revision = (
            n["geometry"]["revision"]
            if n["geometry"] and n["geometry"]["sha256"] == geometry_hash
            else 1 + (n["geometry"]["revision"] if n["geometry"] else 0)
        )
        n["geometry"] = dict(
            copy.deepcopy(payload), revision=revision, sha256=geometry_hash
        )
        current = {r["id"] for r in definitions}
        for rid, r in n["regions"].items():
            if rid not in current:
                r["status"] = "retired"
        for r in definitions:
            n["regions"][r["id"]] = {
                **n["regions"].get(r["id"], {}),
                **copy.deepcopy(r),
                "revision": revision,
                "geometry_sha256": region_signature(
                    payload, labels, r["display_id"]
                ),
                "status": "geometric_proposal",
                "stamp_ns": event["stamp_ns"],
            }

    @staticmethod
    def _merge_objects(n, payload):
        if (
            set(payload) != {"objects", "viewpoints"}
            or len(payload["objects"]) > 5000
            or len(payload["viewpoints"]) > 1000
        ):
            raise ValueError("observation capacity/fields")
        if len({o["id"] for o in payload["objects"]}) != len(
            payload["objects"]
        ):
            raise ValueError("duplicate objects")
        for o in payload["objects"]:
            if (
                type(o["id"]) is not int
                or o["id"] < 1
                or not vector(o["position"])
                or type(o["geometry_revision"]) is not int
                or o["geometry_revision"] < 1
            ):
                raise ValueError("object fields")
            old = n["objects"].get(str(o["id"]))
            if "size" in o and (
                o["size"] is None
                or not vector(o["size"])
                or any(v < 0 for v in o["size"])
            ):
                raise ValueError(
                    "object size must be a finite nonnegative xyz extent"
                )
            if old and o["geometry_revision"] < old["geometry_revision"]:
                raise ValueError("object revision regressed")
            if (
                old
                and o["geometry_revision"] == old["geometry_revision"]
                and o["position"] != old["position"]
            ):
                raise ValueError("position changed without revision")
            if (
                old
                and o["geometry_revision"] == old["geometry_revision"]
                and "size" in old
                and "size" in o
                and o["size"] != old["size"]
            ):
                raise ValueError("size changed without revision")
            n["objects"][str(o["id"])] = dict(old or {}, **copy.deepcopy(o))

    @staticmethod
    def _inherit_viewpoint(n, v):
        """Carry forward metadata an older snapshot of this viewpoint already had."""
        prior = n["viewpoints"].get(v.get("id"))
        if prior:
            v = copy.deepcopy(v)
            for field in (
                "camera_pose_map",
                "camera_calibration",
                "observed_object_revisions",
                "visible_voxels",
            ):
                if field not in v and field in prior:
                    v[field] = copy.deepcopy(prior[field])
            for field in ("object_boxes", "object_geometry"):
                previous = prior.get(field, {})
                incoming = v.get(field, {})
                if not isinstance(incoming, dict) or any(
                    k in previous
                    and canonical(previous[k]) != canonical(value)
                    for k, value in incoming.items()
                ):
                    raise ValueError(
                        "known image grounding metadata is immutable"
                    )
                if previous or field in v:
                    v[field] = dict(previous, **incoming)
        return v

    @staticmethod
    def _check_viewpoint_ids(n, v, stamp_ns):
        if (
            not isinstance(v["id"], str)
            or not v["id"]
            or not vector(v["camera_position"])
            or type(v["stamp_ns"]) is not int
            or not 0 <= v["stamp_ns"] <= stamp_ns
        ):
            raise ValueError("viewpoint/time")
        if any(
            type(i) is not int or str(i) not in n["objects"]
            for i in v["observed_candidate_ids"]
        ):
            raise ValueError("viewpoint candidate ids")
        if len(v["observed_candidate_ids"]) != len(
            set(v["observed_candidate_ids"])
        ):
            raise ValueError("duplicate viewpoint candidate IDs")
        revisions = v.get("observed_object_revisions", {})
        if not isinstance(revisions, dict) or (
            "observed_object_revisions" in v
            and set(revisions)
            != {str(i) for i in v["observed_candidate_ids"]}
        ):
            raise ValueError(
                "observed revisions must match the frame's candidate IDs"
            )
        if any(
            type(rev) is not int
            or not 1 <= rev <= n["objects"][i]["geometry_revision"]
            for i, rev in revisions.items()
        ):
            raise ValueError("invalid/future observed object revision")
        if (
            type(v.get("sharpness", 0)) not in (int, float)
            or not math.isfinite(v.get("sharpness", 0))
            or v.get("sharpness", 0) < 0
        ):
            raise ValueError("invalid frame sharpness")

    @staticmethod
    def _check_camera(v):
        if "camera_pose_map" in v:
            pose = np.asarray(v["camera_pose_map"], dtype=float)
            if pose.shape != (16,) or not np.isfinite(pose).all():
                raise ValueError("camera pose must be a finite 4x4 matrix")
            pose = pose.reshape(4, 4)
            rotation = pose[:3, :3]
            if (
                not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(
                    rotation.T @ rotation, np.eye(3), atol=1e-5
                )
                or not math.isclose(
                    np.linalg.det(rotation), 1.0, abs_tol=1e-5
                )
            ):
                raise ValueError("camera pose is not rigid")
            if v["camera_position"] is None or not np.allclose(
                pose[:3, 3], v["camera_position"], atol=1e-6
            ):
                raise ValueError("camera pose and position disagree")
        if "camera_calibration" in v:
            calibration = v["camera_calibration"]
            if any(
                type(calibration.get(key)) is not int
                or calibration[key] <= 0
                for key in ("width", "height")
            ):
                raise ValueError("invalid camera calibration dimensions")
            intrinsics = np.asarray(calibration.get("K"), dtype=float)
            if (
                intrinsics.shape != (9,)
                or not np.isfinite(intrinsics).all()
                or intrinsics[0] <= 0
                or intrinsics[4] <= 0
            ):
                raise ValueError("invalid camera intrinsics")

    @staticmethod
    def _check_frame_evidence(v):
        if "visible_voxels" in v:
            validate_coverage(v["visible_voxels"])
        if "object_geometry" in v:
            if not isinstance(v["object_geometry"], dict) or not set(
                v["object_geometry"]
            ) <= {str(i) for i in v["observed_candidate_ids"]}:
                raise ValueError(
                    "acquisition geometry references unobserved objects"
                )
            for measured in v["object_geometry"].values():
                if (
                    not vector(measured.get("position"))
                    or measured.get("position") is None
                    or not vector(measured.get("size"))
                    or measured.get("size") is None
                    or any(x < 0 for x in measured["size"])
                    or measured.get("stamp_ns") != v["stamp_ns"]
                ):
                    raise ValueError("invalid acquisition object geometry")
        if "object_boxes" in v:
            calibration = v.get("camera_calibration")
            if not isinstance(v["object_boxes"], dict) or not set(
                v["object_boxes"]
            ) <= {str(i) for i in v["observed_candidate_ids"]}:
                raise ValueError("frame boxes reference unobserved objects")
            for box in v["object_boxes"].values():
                if (
                    not calibration
                    or not isinstance(box, list)
                    or len(box) != 4
                    or any(
                        type(x) not in (int, float) or not math.isfinite(x)
                        for x in box
                    )
                    or not (
                        0 <= box[0] < box[2] <= calibration["width"]
                        and 0 <= box[1] < box[3] <= calibration["height"]
                    )
                ):
                    raise ValueError("invalid frame object box")

    @staticmethod
    def _check_viewpoint_immutable(old, v):
        measured = (
            {
                k: value
                for k, value in old.items()
                if k not in ("semantic_summary", "region_id")
            }
            if old
            else None
        )
        if measured:
            # Older snapshots did not retain pose/calibration/revision
            # metadata. Attach missing metadata to the same image; never
            # replace any measurement that is already known.
            metadata = {
                "visible_voxels",
                "object_boxes",
                "object_geometry",
                "camera_pose_map",
                "camera_calibration",
                "observed_object_revisions",
            }
            old_base = {
                k: value
                for k, value in measured.items()
                if k not in metadata
            }
            new_base = {
                k: value for k, value in v.items() if k not in metadata
            }
            if canonical(old_base) != canonical(new_base) or any(
                canonical(measured[k]) != canonical(v[k])
                for k in metadata & measured.keys() & v.keys()
                if k not in ("object_boxes", "object_geometry")
            ):
                raise ValueError("viewpoint ID is immutable")
            if any(
                key
                not in v.get(
                    "object_boxes", measured.get("object_boxes", {})
                )
                or box
                != v.get("object_boxes", measured.get("object_boxes", {}))[
                    key
                ]
                for key, box in measured.get("object_boxes", {}).items()
            ):
                raise ValueError(
                    "known image grounding boxes are immutable"
                )

    def _apply_observation(self, n, event):
        payload = event["payload"]
        self._merge_objects(n, payload)
        for v in payload["viewpoints"]:
            v = self._inherit_viewpoint(n, v)
            self._check_viewpoint_ids(n, v, event["stamp_ns"])
            self._check_camera(v)
            old = n["viewpoints"].get(v["id"])
            self._check_frame_evidence(v)
            self._check_viewpoint_immutable(old, v)
            n["viewpoints"][v["id"]] = dict(old or {}, **copy.deepcopy(v))

    def _geometry_links(self, n):
        """Rebuild measured relationships regardless of Qwen availability."""
        n["edges"] = {k: e for k, e in n["edges"].items() if e["origin"] == "qwen"}

        def edge(subject, predicate, target, status, **metadata):
            key = sha(canonical([subject, predicate, target]))
            n["edges"][key] = dict(
                edge_type=(
                    "room_room"
                    if predicate == "candidate_interface"
                    else (
                        "viewpoint_object"
                        if predicate == "observed_candidate"
                        else (
                            "room_object"
                            if subject.startswith("object:")
                            else "room_viewpoint"
                        )
                    )
                ),
                subject=subject,
                predicate=predicate,
                target=target,
                status=status,
                origin="geometry",
                geometry_revision=n["geometry"]["revision"] if n["geometry"] else None,
                **metadata,
            )

        labels = raster(n["geometry"]) if n["geometry"] else None
        self._link_objects(n, labels, edge)
        representatives, voxel_union = self._link_viewpoints(n, labels, edge)
        self._set_representatives(n, representatives)
        n["coverage_summary"] = dict(
            visible_surface_voxels=len(voxel_union),
            viewpoints_with_voxels=sum(
                "visible_voxels" in v for v in n["viewpoints"].values()
            ),
            scope="Camera-visible measured surface returns; no free-space or panoramic coverage inference.",
        )
        self._interface_edges(n, edge)
        self._retire_functional_edges(n)
        self._retire_semantics(n)
        self._retire_qwen_edges(n)
        self._object_functional_relations(n)

    @staticmethod
    def _link_objects(n, labels, edge):
        """Assign each object to its containing room and link it."""
        for o in n["objects"].values():
            rid = (
                membership(o["position"], n["geometry"], labels)
                if labels is not None
                else None
            )
            o["region_id"] = rid
            description = o.get("visual_description")
            if description and description["evidence_blob"] not in o.get(
                "crop_blobs", []
            ):
                description["status"] = "historical"
            if rid:
                edge(
                    "object:" + str(o["id"]),
                    "in_region",
                    "region:" + rid,
                    "geometric containment proposal",
                )

    @staticmethod
    def _link_viewpoints(n, labels, edge):
        """Link views to objects and rooms; return the best view per room and visible voxels."""
        representatives = {}
        voxel_union = set()
        coverage_grid = None
        for vid, v in n["viewpoints"].items():
            coverage = v.get("visible_voxels")
            if coverage:
                grid = validate_coverage(coverage)
                if coverage_grid is not None and grid != coverage_grid:
                    raise ValueError(
                        "viewpoint coverage voxel grid changed within map epoch"
                    )
                coverage_grid = grid
                voxel_union.update(tuple(c) for c in coverage["indices"])
                if len(voxel_union) > 250000:
                    raise ValueError("graph visible voxel capacity exceeded")
            rid = (
                membership(v["camera_position"], n["geometry"], labels)
                if labels is not None
                else None
            )
            v["region_id"] = rid
            for i in v["observed_candidate_ids"]:
                edge(
                    "viewpoint:" + vid,
                    "observed_candidate",
                    "object:" + str(i),
                    "measurement association",
                    observed_stamp_ns=v["stamp_ns"],
                    observed_object_revision=v.get("observed_object_revisions", {}).get(
                        str(i)
                    ),
                )
            if rid:
                edge(
                    "viewpoint:" + vid,
                    "in_region",
                    "region:" + rid,
                    "geometric containment proposal",
                )
                score = (
                    bool(coverage),
                    (
                        coverage_in_room(
                            coverage,
                            n["geometry"],
                            labels,
                            n["regions"][rid]["display_id"],
                        )
                        if coverage
                        else sum(
                            n["objects"][str(i)]["region_id"] == rid
                            for i in v["observed_candidate_ids"]
                        )
                    ),
                    v.get("sharpness", 0),
                    v["stamp_ns"],
                )
                if v.get("frame_blob") and (
                    rid not in representatives or score > representatives[rid][0]
                ):
                    representatives[rid] = (score, vid)
        return representatives, voxel_union

    @staticmethod
    def _set_representatives(n, representatives):
        """Record each room's representative view."""
        for rid, region in n["regions"].items():
            vid = representatives[rid][1] if rid in representatives else None
            region["representative_viewpoint_id"] = vid
            region["representative_frame_blob"] = (
                n["viewpoints"][vid].get("frame_blob") if vid else None
            )
            region["representative_view_policy"] = (
                "In-room camera-visible room voxels when available; otherwise associated candidates. Sharpness and recency break ties."
            )

    @staticmethod
    def _interface_edges(n, edge):
        """Link regions that share a candidate interface."""
        for interface in (n["geometry"] or {}).get("interfaces", []):
            ids = interface["regions"]
            if (
                len(ids) != 2
                or ids[0] == ids[1]
                or any(
                    i not in {r["id"] for r in n["geometry"]["regions"]} for i in ids
                )
            ):
                raise ValueError("unknown interface region")
            edge(
                "region:" + ids[0],
                "candidate_interface",
                "region:" + ids[1],
                "candidate interface; not verified doorway",
            )

    @staticmethod
    def _retire_functional_edges(n):
        """Mark functional edges historical when their evidence changed."""
        for e in n["edges"].values():
            if e.get("relation_kind") == "functional":
                rid = e.get("region_id")
                region = n["regions"].get(rid, {})
                if (
                    region.get("status") == "retired"
                    or region.get("geometry_sha256") != e.get("region_geometry_sha256")
                    or any(
                        n["objects"].get(endpoint.split(":")[1], {}).get("region_id")
                        != rid
                        for endpoint in (e["subject"], e["target"])
                    )
                ):
                    e["status"] = "historical"
                endpoints = [
                    n["objects"].get(endpoint.split(":")[1], {})
                    for endpoint in (e["subject"], e["target"])
                ]
                descriptions = [o.get("visual_description") or {} for o in endpoints]
                if (
                    [d.get("request_id") for d in descriptions]
                    != e.get("description_request_ids")
                    or any(d.get("status") != "hypothesis" for d in descriptions)
                    or any(
                        e.get("identity_flags", {}).get(
                            str(o.get("id")),
                            [
                                bool(o.get("upstream_ambiguous")),
                                bool(o.get("historical")),
                            ],
                        )
                        != [
                            bool(o.get("upstream_ambiguous")),
                            bool(o.get("historical")),
                        ]
                        for o in endpoints
                    )
                ):
                    e["status"] = "historical"

    @staticmethod
    def _retire_semantics(n):
        """Geometry changes invalidate prior semantic claims without erasing history."""
        from .region_enrichment import CONTEXT_POLICY, inventory, region_job

        for r in n["regions"].values():
            sem = r.get("semantic_hypothesis")
            if sem and (
                r["status"] == "retired"
                or sem.get("region_geometry_sha256") != r.get("geometry_sha256")
            ):
                sem["status"] = "historical"
        for rid, region in n["regions"].items():
            sem = region.get("semantic_hypothesis") or {}
            if sem.get("context_policy") == CONTEXT_POLICY:
                fresh = region_job(n, rid, rerun_id="0" * 32)
                if (
                    fresh is None
                    or sem.get("context_sha256")
                    != sha(canonical(fresh[0]["context"]["presented"]))
                    or sem.get("context_dependencies")
                    != fresh[0]["context"]["presented_dependencies"]
                ):
                    sem["status"] = "historical"
            elif sem.get("inventory_sha256") and sem["inventory_sha256"] != sha(
                canonical(inventory(n, rid))
            ):
                sem["status"] = "historical"
        for o in n["objects"].values():
            sem = o.get("semantic_hypothesis")
            if sem and sem["object_geometry_revision"] != o["geometry_revision"]:
                sem["status"] = "historical"
        for z in n["zones"].values():
            if z["region_revision"] != n["geometry"]["revision"]:
                z["status"] = "historical"

    @staticmethod
    def _retire_qwen_edges(n):
        """Mark model relations historical after geometry or object revisions move."""
        for e in n["edges"].values():
            if (
                e["origin"] == "qwen"
                and e.get("relation_kind") != "functional"
                and (
                    (
                        e["geometry_revision"] is not None
                        and e["geometry_revision"]
                        != (n["geometry"] or {}).get("revision")
                    )
                    or any(
                        n["objects"][i]["geometry_revision"] != rev
                        for i, rev in e.get("object_revisions", {}).items()
                    )
                )
            ):
                e["status"] = "historical"

    @staticmethod
    def _object_functional_relations(n):
        """Mirror current functional edges onto their subject objects."""
        for obj in n["objects"].values():
            obj["functional_relations"] = [
                dict(
                    relation=e["predicate"],
                    target_id=int(e["target"].split(":")[1]),
                    confidence=e.get("confidence"),
                )
                for e in n["edges"].values()
                if e.get("relation_kind") == "functional"
                and e.get("status") == "hypothesis"
                and e["subject"] == "object:" + str(obj["id"])
            ]
