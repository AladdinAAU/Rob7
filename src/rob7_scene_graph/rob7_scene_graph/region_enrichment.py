"""Region descriptions from bounded, diverse object summaries and functional links."""

import copy
import re
from jsonschema import Draft7Validator
import math
import numpy as np
from .engine import canonical, raster, sha
from .enrichment import CONFIDENCE, attempt_key, schema_object, seen, text

REGION_SCHEMA = schema_object(
    dict(category=text(50), description=text(140), confidence=CONFIDENCE)
)

ROOM_GENERIC = {
    "object",
    "unknown",
    "background",
    "surface",
    "plank",
    "beam",
    "door",
    "window",
    "carpet",
    "area rug",
}
FIXTURES = {"toilet", "toilet bowl", "bidet", "urinal", "bathtub", "bath tub", "shower", "shower stall"}
BEDS = {"bed", "bunk bed", "bed frame", "mattress", "canopy bed"}
CONTEXT_POLICY = "compact-room-v1"
WALL_SNAP_M = 0.3  # wall-mounted objects sit on wall cells the room raster excludes; used as room EVIDENCE only, never as graph membership



def generic_surface(category):
    """Structural surfaces cannot establish a room's function.

    Match the category's head, so a wooden floor is ignored while a floor lamp,
    wall clock, work surface or countertop remains useful object evidence.
    """
    words = re.sub(r"[^a-z0-9]+", " ", category.casefold()).strip()
    return bool(
        re.search(
            r"\b(?:floor(?:ing|boards?)?|walls?|ceiling|ground)"
            r"(?: (?:surface|section|panels?|tiles?))?$",
            words,
        )
        or re.fullmatch(
            r"(?:(?:flat|smooth|rough|white|black|brown|gray|grey|wooden|wood|"
            r"metal|metallic|stone|concrete|tiled|reflective|horizontal|vertical) )*surface",
            words,
        )
    )


def wall_adjacent(state):
    """Unassigned object id -> the single room within WALL_SNAP_M of it (ambiguous or farther objects are left out)."""
    geometry = state.get("geometry")
    if not geometry:
        return {}
    labels = raster(geometry)
    ox, oy, yaw = geometry["grid"]["origin"]
    res = geometry["grid"]["resolution"]
    ids = {r["display_id"]: r["id"] for r in geometry["regions"]}
    h, w = labels.shape
    c, s, reach = math.cos(yaw), math.sin(yaw), math.ceil(WALL_SNAP_M / res)
    found = {}
    for o in state["objects"].values():
        if o.get("region_id") is not None or o.get("position") is None:
            continue
        dx, dy = o["position"][0] - ox, o["position"][1] - oy
        x = math.floor((c * dx + s * dy) / res)
        y = h - 1 - math.floor((-s * dx + c * dy) / res)
        ys, xs = np.mgrid[max(0, y - reach) : min(h, y + reach + 1), max(0, x - reach) : min(w, x + reach + 1)]
        near = (ys - y) ** 2 + (xs - x) ** 2 <= reach**2
        rooms = {int(v) for v in labels[ys, xs][near] if v in ids}
        if len(rooms) == 1:
            found[o["id"]] = ids[rooms.pop()]
    return found


def room_objects(state, rid):
    near = wall_adjacent(state)
    return [o for o in state["objects"].values() if o.get("region_id") == rid or near.get(o["id"]) == rid]


def inventory(state, rid):
    return sorted(
        [
            o["id"],
            bool(o.get("upstream_ambiguous")),
            bool(o.get("historical")),
            (o.get("visual_description") or {}).get("request_id"),
            (o.get("visual_description") or {}).get("status"),
        ]
        for o in room_objects(state, rid)
    )


def category_name(obj):
    value = obj["visual_description"]["category"].strip().lower()
    return {"couch": "sofa"}.get(value, value)[:50]


def confidence_value(obj):
    return {"high": 3, "medium": 2, "low": 1}.get(
        obj["visual_description"].get("confidence"), 0
    )


def description_quality(obj):
    return (
        confidence_value(obj) < 2,
        bool(obj.get("historical")),
        -confidence_value(obj),
        bool(obj.get("upstream_ambiguous")),
        obj["id"],
    )


def compact_context(objects, relations):
    """Group room evidence for the model; object identities remain in the audit."""
    groups = {}
    by_id = {"object:" + str(obj["id"]): obj for obj in objects}
    linked = {
        endpoint
        for relation in relations
        for endpoint in (relation["subject"], relation["target"])
    }
    for obj in objects:
        groups.setdefault(category_name(obj), []).append(obj)
    # Weak hypotheses do not fill spare slots beside usable evidence. They are
    # shown only when nothing stronger exists, explicitly forcing unknown.
    supported_names = [
        name
        for name, members in groups.items()
        if any(confidence_value(obj) >= 2 for obj in members)
    ]
    ordered = sorted(
        supported_names or groups,
        key=lambda name: (
            *description_quality(min(groups[name], key=description_quality))[:4],
            not any("object:" + str(obj["id"]) in linked for obj in groups[name]),
            -min(len(groups[name]), 10),
            name,
        ),
    )[: 8 if relations else 6]
    offered = []
    for name in ordered:
        members = groups[name]
        representative = min(members, key=description_quality)
        uncertainty = []
        if all(confidence_value(obj) < 2 for obj in members):
            uncertainty.append("weak")
        if any(obj.get("upstream_ambiguous") for obj in members):
            uncertainty.append("identity_ambiguous")
        if any(obj["visual_description"].get("extent") == "partial" for obj in members):
            uncertainty.append("partial_views")
        description = " ".join(
            representative["visual_description"].get("description", "").split()
        )
        if len(description) > 70:
            description = description[:70].rsplit(" ", 1)[0]
        offered.append(
            dict(
                category=name,
                count=len(members),
                description=description,
                uncertainty=uncertainty,
            )
        )
    functions, seen_links = [], set()
    for relation in sorted(
        relations,
        key=lambda rel: (
            rel.get("confidence") != "high",
            rel["subject"],
            rel["relation"],
            rel["target"],
        ),
    ):
        subject, target = category_name(by_id[relation["subject"]]), category_name(
            by_id[relation["target"]]
        )
        key = (subject, relation["relation"], target)
        if subject in ordered and target in ordered and key not in seen_links:
            functions.append(
                dict(
                    subject=subject,
                    relation=relation["relation"],
                    target=target,
                    confidence=relation.get("confidence"),
                )
            )
            seen_links.add(key)
        if len(functions) == 4:
            break
    support = [
        obj
        for obj in objects
        if category_name(obj) in ordered and confidence_value(obj) >= 2
    ]
    strength = (
        "weak"
        if not support
        else (
            "uncertain"
            if all(obj.get("upstream_ambiguous") for obj in support)  # "historical" only means not matched in the last frame; irrelevant to what a room is for
            else "supported"
        )
    )
    return dict(
        object_groups=offered, functional_links=functions, evidence_quality=strength
    )


def region_job(state, region_id, rules_hash="v1", *, rerun_id=None):
    region = state.get("regions", {}).get(region_id)
    if not region or region.get("status") == "retired" or not state.get("geometry"):
        return None
    candidates = [
        o
        for o in room_objects(state, region_id)
        if (o.get("visual_description") or {}).get("status") == "hypothesis"
        and o["visual_description"].get("extent") in ("whole", "partial")
        and not generic_surface(o["visual_description"].get("category", ""))
        and o["visual_description"].get("category", "").strip().lower()
        not in ROOM_GENERIC
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda o: (
            bool(o.get("upstream_ambiguous")),
            bool(o.get("historical")),
            o["visual_description"].get("confidence") != "high",
            -o.get("n_obs", 0),
            o["id"],
        )
    )
    # First represent different semantic categories, then fill remaining slots.
    unique = []
    rest = []
    categories = set()
    for obj in candidates:
        category = obj["visual_description"]["category"].strip().lower()
        if category in categories:
            rest.append(obj)
        else:
            unique.append(obj)
            categories.add(category)
    # Preserve all useful member dependencies on disk. The model gets eight
    # grouped summaries, independently of this audit list's length.
    selected = unique + rest
    objects = [
        dict(
            id=o["id"],
            region_id=region_id,
            visual_description=copy.deepcopy(o["visual_description"]),
            upstream_ambiguous=bool(o.get("upstream_ambiguous")),
            historical=bool(o.get("historical")),
        )
        for o in selected
    ]
    ids = {"object:" + str(o["id"]) for o in selected}
    relations = [
        dict(
            subject=e["subject"],
            relation=e["predicate"],
            target=e["target"],
            confidence=e.get("confidence"),
        )
        for e in state["edges"].values()
        if e.get("relation_kind") == "functional"
        and e.get("status") == "hypothesis"
        and e.get("confidence") in ("medium", "high")
        and e["subject"] in ids
        and e["target"] in ids
    ]
    presented = compact_context(objects, relations)
    offered_categories = {group["category"] for group in presented["object_groups"]}
    group_members = [
        dict(
            category=name,
            object_ids=sorted(
                obj["id"] for obj in objects if category_name(obj) == name
            ),
        )
        for name in sorted(offered_categories)
    ]
    representatives = [
        min(
            (obj for obj in objects if category_name(obj) == name),
            key=description_quality,
        )
        for name in sorted(offered_categories)
    ]
    presented_dependencies = sorted(
        [obj["id"], obj["visual_description"].get("request_id")]
        for obj in representatives
    )
    evidence = inventory(state, region_id)
    signature = [
        state["binding"],
        region_id,
        region["geometry_sha256"],
        objects,
        evidence,
        relations,
        rules_hash,
    ]
    key = attempt_key(state, "region:" + sha(canonical(signature)), rerun_id)
    if key is None:
        return None
    packet = dict(
        role="region_describer",
        kind="object_summary",
        request_id=key,
        binding=copy.deepcopy(state["binding"]),
        region_id=region_id,
        region_geometry_sha256=region["geometry_sha256"],
        rules_sha256=rules_hash,
        context=dict(
            region_id=region_id,
            area_m2=region.get("area_m2"),
            objects=objects,
            relations=relations,
            presented=presented,
            presented_dependencies=presented_dependencies,
            group_members=group_members,
            mapped_candidates=len(evidence),
            omitted_candidates=max(0, len(evidence) - len(objects)),
            scope="Partial observed object inventory; no unseen-space or complete-room claim.",
        ),
        inventory=evidence,
    )
    return packet, {}, REGION_SCHEMA


def fixture_rule(result, groups):
    """Plumbing fixtures decide a room's function; the model's own answer stays in the claim as model_result."""
    if re.search(r"bath|toilet|restroom|wc|ensuite|lavatory", result["category"], re.I):
        return result
    fixtures = [g for g in groups if g["category"] in FIXTURES and "weak" not in g["uncertainty"]]
    if not fixtures:
        return result
    count = sum(g["count"] for g in fixtures)
    solid_beds = sum(
        g["count"]
        for g in groups
        if g["category"] in BEDS and not {"weak", "identity_ambiguous"} & set(g["uncertainty"])
    )
    names = ", ".join(sorted({g["category"] for g in fixtures}))
    return dict(
        category="bedroom with ensuite bathroom" if solid_beds >= count else "bathroom",
        description=("Has " + names + "; set by the fixture rule (model said " + result["category"] + ").")[:140],
        confidence="medium" if count >= 2 else "low",
    )


def apply_region_result(graph, packet, result, spec=REGION_SCHEMA, usage=None):
    Draft7Validator(spec).validate(result)
    with graph.lock:
        s = graph.state
        rid = packet["region_id"]
        region = s["regions"].get(rid)
        if (
            s["binding"] != packet["binding"]
            or not region
            or region.get("status") == "retired"
            or region["geometry_sha256"] != packet["region_geometry_sha256"]
        ):
            raise ValueError("region geometry changed during inference")
        if seen(s, packet["request_id"]):
            return False
        # Unoffered arrivals can schedule the next job without discarding a reply
        # about the same presented meaning. Binding and exact geometry still gate it.
        fresh = region_job(s, rid, packet["rules_sha256"], rerun_id="0" * 32)
        if fresh is None or any(
            fresh[0]["context"][key] != packet["context"][key]
            for key in ("presented", "presented_dependencies")
        ):
            raise ValueError("region summary evidence changed during inference")
        if len(s["claims"]) >= 2000:
            raise ValueError("semantic claim capacity exceeded")
        n = copy.deepcopy(s)
        model_result = copy.deepcopy(result)
        if (
            packet["context"]["presented"]["evidence_quality"] == "weak"
            or generic_surface(result["category"])
            or result["category"].strip().lower() in ROOM_GENERIC
        ):
            result = dict(
                category="unknown",
                description="Room function is unclear from weak object evidence.",
                confidence="low",
            )
        result = fixture_rule(result, packet["context"]["presented"]["object_groups"])
        n["regions"][rid]["semantic_hypothesis"] = dict(
            copy.deepcopy(result),
            status="hypothesis",
            geometry_revision=n["geometry"]["revision"],
            region_geometry_sha256=region["geometry_sha256"],
            inventory_sha256=sha(canonical(packet["inventory"])),
            context_policy=CONTEXT_POLICY,
            context_sha256=sha(canonical(packet["context"]["presented"])),
            context_dependencies=copy.deepcopy(
                packet["context"]["presented_dependencies"]
            ),
            request_id=packet["request_id"],
            evidence_ids=[
                "description:" + request_id
                for _, request_id in packet["context"]["presented_dependencies"]
                if request_id
            ],
            note="Region function inferred from a filtered partial object inventory; descriptions are hypotheses.",
        )
        n["claims"].append(
            dict(
                observation_id=packet["request_id"],
                agent="region_describer",
                region_id=rid,
                status="hypothesis",
                evidence_packet=copy.deepcopy(packet),
                result=copy.deepcopy(result),
                model_result=model_result,
                usage=usage or {},
            )
        )
        n["revision"] += 1
        graph._commit(n)
        return True
