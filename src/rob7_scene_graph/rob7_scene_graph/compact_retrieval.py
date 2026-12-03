"""Small deterministic task context; no model calls, graph writes or pagination."""

import re
from collections import Counter, defaultdict

from .region_enrichment import generic_surface

GENERIC = {"object", "unknown", "background", "surface", "carpet", "area rug"}


def normalized(value):
    value = re.sub(r"\bfridge\b", "refrigerator", str(value).casefold())
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def visual(obj):
    value = obj.get("visual_description") or {}
    return value if value.get("status") == "hypothesis" else {}


def useful(obj):
    value = visual(obj)
    category = normalized(value.get("category", ""))
    return bool(
        category
        and category not in GENERIC
        and not generic_surface(category)
        and value.get("extent") not in ("mixed", "background", "uncertain")
    )


def region_summary(region):
    value = region.get("semantic_hypothesis") or {}
    category = value.get("category", "unknown")
    current = (
        value.get("status") == "hypothesis"
        and value.get("region_geometry_sha256") == region.get("geometry_sha256")
        and normalized(category) not in GENERIC
        and not generic_surface(category)
    )
    return (
        (category, value.get("description", "")[:100]) if current else ("unknown", "")
    )


def room_index(state):
    """All active room names/descriptions, with at most four enriched category hints."""
    result = []
    for rid, region in sorted(state.get("regions", {}).items()):
        if region.get("status") == "retired":
            continue
        name, description = region_summary(region)
        counts = Counter(
            visual(o)["category"]
            for o in state.get("objects", {}).values()
            if o.get("region_id") == rid and useful(o)
        )
        hints = sorted(
            counts, key=lambda category: (-counts[category], normalized(category))
        )[:4]
        result.append(
            dict(id=rid, name=name, description=description, category_hints=hints)
        )
    return result


def category_match(category, term):
    category, term = normalized(category), normalized(term)
    return bool(term and (category == term or category.endswith(" " + term)))


def contains(text, term):
    return bool(
        normalized(term)
        and re.search(r"\b" + re.escape(normalized(term)) + r"\b", text)
    )


def property_evidence(value, terms):
    content = normalized(
        " ".join(
            [
                value.get("category", ""),
                value.get("description", ""),
                *value.get("attributes", []),
            ]
        )
    )
    missing, contradicted = [], []
    for term in terms:
        term = normalized(term)
        if not contains(content, term):
            missing.append(term)
        if re.search(
            r"\b(?:(?:no|without|lacks|does not contain) (?:\w+ ){0,2}|not )"
            + re.escape(term)
            + r"\b",
            content,
        ):
            contradicted.append(term)
        if term in {"water", "milk", "juice", "liquid"} and contains(content, "empty"):
            if not re.search(r"\b(?:not|partially) empty\b", content):
                contradicted.append(term)
    return missing, contradicted, content


def edge_endpoints(edge):
    try:
        if any(not edge[k].startswith("object:") for k in ("subject", "target")):
            return None
        return tuple(int(edge[k].split(":", 1)[1]) for k in ("subject", "target"))
    except (KeyError, ValueError, AttributeError):
        return None


def active_edge(state, edge):
    endpoints = edge_endpoints(edge)
    if (
        not endpoints
        or edge.get("status") != "hypothesis"
        or edge.get("confidence") not in ("medium", "high")
    ):
        return False
    for oid in endpoints:
        obj = state.get("objects", {}).get(str(oid))
        if obj is None:
            return False
        revision = edge.get("object_revisions", {}).get(str(oid))
        if (
            revision is not None
            and edge.get("relation_kind") != "functional"
            and revision != obj.get("geometry_revision")
        ):
            return False
    return True


def retrieve(state, intent, selected_region_ids, max_candidates=6):
    """Return tiny candidate rows plus a disk-only dependency/connection audit.

    Selected rooms are a soft retrieval prior. Explicit room and spatial requests
    are constraints. A weak semantic clue can be shown, but is never promoted to
    a verified target. The caller still owns current-evidence/waypoint validation.
    """
    if type(max_candidates) is not int or not 1 <= max_candidates <= 6:
        raise ValueError("compact candidates must be 1..6")
    regions, objects = state.get("regions", {}), state.get("objects", {})
    selected = [
        rid
        for rid in dict.fromkeys(selected_region_ids or [])
        if rid in regions and regions[rid].get("status") != "retired"
    ]
    restriction = normalized(intent.get("room") or "")
    restricted = {
        rid
        for rid, region in regions.items()
        if region.get("status") != "retired"
        and restriction in {normalized(rid), normalized(region_summary(region)[0])}
    }
    target = normalized(intent.get("target", ""))
    helpers = [normalized(term) for term in intent.get("search_targets", [])]
    terms = intent.get("target_terms", [])
    predicate, reference = intent.get("predicate"), intent.get("reference")
    anchors = {
        o["id"]
        for o in objects.values()
        if useful(o) and reference and category_match(visual(o)["category"], reference)
    }
    required, required_edges = set(), {}
    if predicate and reference:
        for eid, edge in state.get("edges", {}).items():
            ends = edge_endpoints(edge)
            if (
                not ends
                or edge.get("predicate") != predicate
                or not active_edge(state, edge)
            ):
                continue
            a, b = ends
            if b in anchors:
                required.add(a)
                required_edges[eid] = edge
            if predicate == "beside" and a in anchors:
                required.add(b)
                required_edges[eid] = edge
    ranked = []
    for obj in objects.values():
        if not useful(obj) or (restriction and obj.get("region_id") not in restricted):
            continue
        value, oid = visual(obj), obj["id"]
        category = value["category"]
        missing, contradicted, content = property_evidence(value, terms)
        _, goal_contradicted, _ = property_evidence(value, [target])
        water_goal = contains(target, "water") or any(
            normalized(t) == "water" for t in terms
        )
        if (
            water_goal
            and re.search(r"\b(?:broken|shattered)\b", content)
            and contains(content, "glass")
        ):
            continue
        direct = category_match(category, target)
        semantic = contains(content, target) and not direct and not goal_contradicted
        if goal_contradicted and direct:
            continue
        if predicate or reference:
            # Helpers cannot satisfy an explicit relationship; both halves are required.
            if not (
                predicate and reference and oid in required and (direct or semantic)
            ):
                continue
        helper = any(category_match(category, term) for term in helpers)
        if not (direct or semantic or helper) or contradicted:
            continue
        role = (
            "target_match"
            if direct and not missing
            else "possible_target" if direct or semantic else "helper_only"
        )
        tier = {"target_match": 0, "possible_target": 1, "helper_only": 2}[role]
        score = (100 if direct else 80 if semantic else 50) + (
            8 if obj.get("region_id") in selected else 0
        )
        score += {"high": 6, "medium": 3}.get(value.get("confidence"), 0)
        flags = [role]
        if missing:
            flags.append("properties_unverified")
        if value.get("confidence") not in ("medium", "high"):
            flags.append("weak")
        if value.get("extent") == "partial":
            flags.append("partial")
        if obj.get("historical"):
            flags.append("historical")
        if obj.get("upstream_ambiguous"):
            flags.append("ambiguous")
        if obj.get("region_id") is None:
            flags.append("unassigned")
        if obj.get("position") is None or obj.get("moving") or obj.get("dynamic"):
            flags.append("no_waypoint")
        if predicate and reference:
            flags.append("required_relation_supported")
        ranked.append((tier, -score, oid, obj, flags))
    # Include only required anchors or useful one-hop functional evidence; links
    # never change the neighbor's actual geometric membership.
    seeds = {entry[2] for entry in ranked}
    linked_dependencies = set()
    context_words = set(
        (target + " " + " ".join(helpers) + " " + " ".join(terms)).split()
    )
    for eid, edge in sorted(state.get("edges", {}).items()):
        ends = edge_endpoints(edge)
        if not ends or not active_edge(state, edge) or not set(ends) & seeds:
            continue
        required_link = eid in required_edges
        functional_link = edge.get("relation_kind") == "functional" and bool(
            context_words & set(normalized(edge.get("predicate", "")).split())
        )
        if not (required_link or functional_link):
            continue
        linked_dependencies.add(eid)
        for oid in ends:
            if oid in {entry[2] for entry in ranked}:
                continue
            obj = objects.get(str(oid))
            if (
                not obj
                or not useful(obj)
                or restriction
                and obj.get("region_id") not in restricted
            ):
                continue
            flags = ["reference_only" if required_link else "linked_only"]
            if obj.get("historical"):
                flags.append("historical")
            if obj.get("upstream_ambiguous"):
                flags.append("ambiguous")
            if visual(obj).get("confidence") not in ("medium", "high"):
                flags.append("weak")
            if visual(obj).get("extent") == "partial":
                flags.append("partial")
            ranked.append((3, 0, oid, obj, flags))
    ranked.sort(key=lambda row: row[:3])
    chosen = []
    # Reserve the best goal evidence and helper separately: weak food evidence must
    # not disappear behind many confident search locations, or vice versa.
    for role in ("goal", "helper"):
        for entry in ranked:
            if (
                role == "goal"
                and entry[4][0] in ("target_match", "possible_target")
                or role == "helper"
                and entry[4][0] == "helper_only"
            ):
                chosen.append(entry)
                break
    chosen = list({entry[2]: entry for entry in chosen}.values())[:max_candidates]
    buckets = defaultdict(list)
    for entry in ranked:
        if entry[2] not in {row[2] for row in chosen}:
            buckets[entry[3].get("region_id")].append(entry)
    order = sorted(buckets, key=lambda rid: buckets[rid][0][:3])
    while len(chosen) < max_candidates and any(buckets.values()):
        for rid in order:
            if buckets[rid] and len(chosen) < max_candidates:
                chosen.append(buckets[rid].pop(0))
    offered = {entry[2] for entry in chosen}
    task_words = set((target + " " + " ".join(helpers) + " " + " ".join(terms)).split())
    connections, dependencies = [], set(required_edges) | linked_dependencies
    for eid, edge in sorted(state.get("edges", {}).items()):
        ends = edge_endpoints(edge)
        if not ends or not active_edge(state, edge):
            continue
        relevant = eid in required_edges or (
            edge.get("relation_kind") == "functional"
            and bool(task_words & set(normalized(edge.get("predicate", "")).split()))
        )
        if relevant and set(ends) & offered:
            dependencies.add(eid)
            if set(ends) <= offered and len(connections) < 6:
                connections.append(
                    dict(
                        id=eid,
                        subject_id=ends[0],
                        target_id=ends[1],
                        relation=edge["predicate"],
                        kind=edge.get("relation_kind", "spatial_hypothesis"),
                        status=edge["status"],
                    )
                )
    rows = [
        dict(
            id=obj["id"],
            category=visual(obj)["category"],
            description=visual(obj).get("description", "")[:100],
            attributes=visual(obj).get("attributes", [])[:3],
            region_id=obj.get("region_id"),
            flags=flags,
        )
        for _, _, _, obj, flags in chosen
    ]
    audit = dict(
        connections=connections,
        source_revision=state.get("revision"),
        selected_region_ids=selected,
        explicit_room_ids=sorted(restricted) if restriction else [],
        # Rejected competitors also matter if their evidence later changes.
        # Full IDs stay in the audit; only the six rows reach a model.
        dependency_object_ids=sorted(obj["id"] for obj in objects.values()),
        dependency_edge_ids=sorted(dependencies),
        dependency_region_ids=sorted(regions),
        omitted_candidates=max(0, len(ranked) - len(rows)),
        truncated=len(ranked) > len(rows),
    )
    return rows, audit
