"""Functional object connections from descriptions, including observations at different times."""

import copy
import re
from .engine import canonical, sha
from .enrichment import CONFIDENCE, schema_object, text, seen


def validate_relation_phrase(phrase):
    """Reject known vague or spatial-only wording before it enters function edges.

    Schema-valid text is not necessarily a functional claim. This is a bounded
    lexical guard, not proof of the compatibility asserted by other wording.
    """
    normalized = re.sub(r"[^a-z0-9]+", " ", phrase.casefold()).strip()
    unqualified = re.sub(
        r"^(?:(?:can|could|may) (?:be )?|is |are )", "", normalized
    )
    if unqualified in {
        "fill", "related to", "associated with", "connected to",
        "used alongside", "used with", "used together", "used together with",
        "work with", "works with", "interact with", "interacts with",
    }:
        raise ValueError("functional relation is too vague")
    spatial = (
        r"(?:near|nearby|beside|next to|adjacent to|close to|in front of|behind|"
        r"above|below|under|underneath|inside|within|on(?: top of)?|in|around|"
        r"opposite|between|alongside|by)"
    )
    placement = (
        r"(?:is|are|be|being|lies?|sits?|stands?|rests?|located|situated|"
        r"positioned|placed|found|seen|standing|sitting|resting)"
    )
    if re.match(r"^" + spatial + r"\b", normalized) or re.search(
        r"\b" + placement + r" (?:directly |immediately |closely )?" + spatial + r"\b",
        normalized,
    ):
        raise ValueError("functional relation describes only spatial arrangement")


def usable(obj):
    d = obj.get("visual_description") or {}
    return d.get("status") == "hypothesis" and d.get("extent") in ("whole", "partial")


def relation_job(
    state,
    first,
    second,
    rules_hash="v1",
    geometry_tolerance_m=0.15,
    *,
    object_ids=None,
    anchor_id=None
):
    if first == second or any(str(i) not in state["objects"] for i in (first, second)):
        return None
    objects = [state["objects"][str(i)] for i in sorted(object_ids or (first, second))]
    rid = objects[0].get("region_id")
    region = state.get("regions", {}).get(rid)
    if (
        not rid
        or not region
        or region.get("status") == "retired"
        or any(o.get("region_id") != rid or not usable(o) for o in objects)
    ):
        return None
    compact = [
        dict(
            id=o["id"],
            geometry_revision=o["geometry_revision"],
            description=copy.deepcopy(o["visual_description"]),
            upstream_ambiguous=bool(o.get("upstream_ambiguous")),
            historical=bool(o.get("historical")),
        )
        for o in objects
    ]
    key = "functional:" + sha(
        canonical(
            [
                state["binding"],
                rid,
                region["geometry_sha256"],
                [
                    {k: v for k, v in o.items() if k != "geometry_revision"}
                    for o in compact
                ],
                rules_hash,
                anchor_id,
            ]
        )
    )
    if seen(state, key):
        return None
    ids = [o["id"] for o in objects]
    item = schema_object(
        dict(
            subject_id=dict(type="integer", enum=ids),
            target_id=dict(type="integer", enum=ids),
            relation=text(80),
            confidence=CONFIDENCE,
        )
    )
    spec = schema_object(
        dict(
            relations=dict(
                type="array",
                items=item,
                maxItems=(len(ids) - 1 if anchor_id is not None else 2),
            )
        )
    )
    packet = dict(
        role="connector",
        kind="functional",
        anchor_id=anchor_id,
        request_id=key,
        binding=copy.deepcopy(state["binding"]),
        region_id=rid,
        region_geometry_sha256=region["geometry_sha256"],
        objects=compact,
        rules_sha256=rules_hash,
    )
    # Text descriptions already link to their identifying visual evidence.
    return packet, {}, spec


def validate_dependencies(state, packet):
    rid = packet["region_id"]
    region = state["regions"].get(rid)
    if (
        state["binding"] != packet["binding"]
        or not region
        or region.get("status") == "retired"
        or region["geometry_sha256"] != packet["region_geometry_sha256"]
    ):
        raise ValueError("functional region changed during inference")
    for obj in packet["objects"]:
        current = state["objects"].get(str(obj["id"]), {})
        if (
            current.get("region_id") != rid
            or current.get("visual_description") != obj["description"]
            or bool(current.get("upstream_ambiguous"))
            != obj.get("upstream_ambiguous", False)
            or bool(current.get("historical")) != obj.get("historical", False)
        ):
            raise ValueError("functional object evidence changed during inference")


def apply_result(graph, packet, result, spec, usage=None):
    from jsonschema import Draft7Validator

    Draft7Validator(spec).validate(result)
    with graph.lock:
        validate_dependencies(graph.state, packet)
        if seen(graph.state, packet["request_id"]):
            return False
        if len(graph.state["claims"]) >= 2000:
            raise ValueError("semantic claim capacity exceeded")
        ids = {o["id"] for o in packet["objects"]}
        unique = set()
        for rel in result["relations"]:
            phrase = rel["relation"].strip()
            key = (rel["subject_id"], phrase, rel["target_id"])
            if packet.get("anchor_id") is not None and packet["anchor_id"] not in (
                rel["subject_id"],
                rel["target_id"],
            ):
                raise ValueError("relation must involve the requested anchor")
            if (
                rel["subject_id"] not in ids
                or rel["target_id"] not in ids
                or rel["subject_id"] == rel["target_id"]
            ):
                raise ValueError(
                    "functional relation has invalid/self object reference"
                )
            validate_relation_phrase(phrase)
            if not 2 <= len(phrase.split()) <= 12 or key in unique:
                raise ValueError(
                    "functional relation must be a unique short descriptive phrase"
                )
            unique.add(key)
        n = copy.deepcopy(graph.state)
        # Supersede this pair's earlier functional decisions, keeping history.
        endpoints = {"object:" + str(i) for i in ids}
        for edge in n["edges"].values():
            if (
                edge.get("relation_kind") == "functional"
                and {edge["subject"], edge["target"]} <= endpoints
                and (
                    packet.get("anchor_id") is None
                    or "object:" + str(packet["anchor_id"])
                    in (edge["subject"], edge["target"])
                )
            ):
                edge["status"] = "historical"
        for rel in result["relations"]:
            subject, target = "object:" + str(rel["subject_id"]), "object:" + str(
                rel["target_id"]
            )
            key = sha(
                canonical([packet["request_id"], subject, rel["relation"], target])
            )
            ordered = [
                next(o for o in packet["objects"] if o["id"] == oid)
                for oid in (rel["subject_id"], rel["target_id"])
            ]
            n["edges"][key] = dict(
                edge_type="object_object",
                subject=subject,
                target=target,
                predicate=rel["relation"].strip(),
                relation_kind="functional",
                status="hypothesis",
                origin="qwen",
                confidence=rel["confidence"],
                geometry_revision=None,
                region_id=packet["region_id"],
                region_geometry_sha256=packet["region_geometry_sha256"],
                identity_flags={
                    str(o["id"]): [
                        o.get("upstream_ambiguous", False),
                        o.get("historical", False),
                    ]
                    for o in ordered
                },
                object_revisions={
                    str(o["id"]): o["geometry_revision"] for o in ordered
                },
                description_request_ids=[
                    o["description"]["request_id"] for o in ordered
                ],
                evidence_ids=[
                    "description:" + o["description"]["request_id"] for o in ordered
                ],
                evidence_blobs=[o["description"]["evidence_blob"] for o in ordered],
                evidence_media_kind="crops",
                note="Potential functional use; no action or spatial arrangement is asserted.",
            )
        n["claims"].append(
            dict(
                observation_id=packet["request_id"],
                agent="connector",
                status="hypothesis",
                result=copy.deepcopy(result),
                evidence_packet=copy.deepcopy(packet),
                usage=usage or {},
            )
        )
        graph._geometry_links(n)
        n["revision"] += 1
        graph._commit(n)
        return True


def candidate_jobs(state, rules_hash="v1", batch_size=12):
    """Compare a newly described object with bounded region-local batches.
    Accepted no-link decisions also mark those description pairs checked.
    """
    if not 2 <= batch_size <= 12:
        raise ValueError("functional batch size must be 2..12")
    completed = set()

    def pair_key(a, b, packet):
        objects = {o["id"]: o for o in packet["objects"]}
        return (
            min(a, b),
            max(a, b),
            objects[min(a, b)]["description"]["request_id"],
            objects[max(a, b)]["description"]["request_id"],
            bool(objects[min(a, b)].get("upstream_ambiguous")),
            bool(objects[max(a, b)].get("upstream_ambiguous")),
            bool(objects[min(a, b)].get("historical")),
            bool(objects[max(a, b)].get("historical")),
            packet["region_id"],
            packet["region_geometry_sha256"],
            packet["rules_sha256"],
        )

    for claim in state["claims"]:
        packet = claim.get("evidence_packet", {})
        if packet.get("kind") != "functional":
            continue
        ids = [o["id"] for o in packet["objects"]]
        for index, a in enumerate(ids):
            for b in ids[index + 1 :]:
                if packet.get("anchor_id") is None or packet["anchor_id"] in (a, b):
                    completed.add(pair_key(a, b, packet))
    groups = {}
    for obj in state["objects"].values():
        if (
            usable(obj)
            and obj.get("region_id") in state["regions"]
            and state["regions"][obj["region_id"]].get("status") != "retired"
        ):
            groups.setdefault(obj["region_id"], []).append(obj["id"])
    for rid in sorted(groups):
        ids = sorted(groups[rid])
        for index, anchor in enumerate(ids):
            pending = []
            for other in ids[index + 1 :]:
                key = (
                    anchor,
                    other,
                    state["objects"][str(anchor)]["visual_description"]["request_id"],
                    state["objects"][str(other)]["visual_description"]["request_id"],
                    bool(state["objects"][str(anchor)].get("upstream_ambiguous")),
                    bool(state["objects"][str(other)].get("upstream_ambiguous")),
                    bool(state["objects"][str(anchor)].get("historical")),
                    bool(state["objects"][str(other)].get("historical")),
                    rid,
                    state["regions"][rid]["geometry_sha256"],
                    rules_hash,
                )
                if key not in completed:
                    pending.append(other)
            for offset in range(0, len(pending), batch_size - 1):
                batch = [anchor] + pending[offset : offset + batch_size - 1]
                job = relation_job(
                    state,
                    anchor,
                    batch[1],
                    rules_hash,
                    object_ids=batch,
                    anchor_id=anchor,
                )
                if job:
                    yield job
