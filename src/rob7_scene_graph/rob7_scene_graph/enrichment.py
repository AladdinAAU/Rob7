"""Evidence-bound description jobs followed by sparse, co-observed relationship jobs."""

import copy
import re

from jsonschema import Draft7Validator

from .engine import canonical, sha


def schema_object(properties):
    return dict(
        type="object",
        properties=properties,
        required=list(properties),
        additionalProperties=False,
    )


def text(maximum):
    return dict(type="string", minLength=1, maxLength=maximum)


CONFIDENCE = dict(type="string", enum=["low", "medium", "high"])
DESCRIPTION_SCHEMA = schema_object(
    dict(
        category=text(80),
        description=text(180),
        attributes=dict(type="array", items=text(40), maxItems=4),
        extent=dict(
            type="string", enum=["whole", "partial", "mixed", "background", "uncertain"]
        ),
        confidence=CONFIDENCE,
    )
)


def seen(state, key):
    return any(
        claim["observation_id"] == key
        or claim["observation_id"].startswith(key + ":rerun:")
        for claim in state["claims"]
    )


def attempt_key(state, key, rerun_id):
    if rerun_id is not None:
        if not isinstance(rerun_id, str) or not re.fullmatch(r"[0-9a-f]{32}", rerun_id):
            raise ValueError("rerun ID must be a UUID hex string")
        return key + ":rerun:" + rerun_id
    return None if seen(state, key) else key


def description_job(state, object_id, rules_hash="v1", *, rerun_id=None):
    obj = state["objects"].get(str(object_id))
    if not obj or not obj.get("crop_blobs"):
        return None
    blob = obj["crop_blobs"][0]
    key = "describe:" + sha(canonical([state["binding"], object_id, blob, rules_hash]))
    key = attempt_key(state, key, rerun_id)
    if key is None:
        return None
    packet = dict(
        request_id=key,
        role="describer",
        binding=copy.deepcopy(state["binding"]),
        object_id=object_id,
        detector_hint=obj.get("detector_label", "unknown"),
        identity_ambiguous=obj.get("upstream_ambiguous", False),
        evidence_blob=blob,
        image_quality=next(
            (
                dict(
                    size_px=c.get("size_px"),
                    low_resolution=bool(c.get("low_resolution")),
                )
                for c in obj.get("crop_observations", [])
                if c.get("blob") == blob
            ),
            {},
        ),
        rules_sha256=rules_hash,
    )
    return packet, {"candidate_crop": ("crops", blob)}, DESCRIPTION_SCHEMA


def apply_result(graph, packet, result, spec, usage=None):
    Draft7Validator(spec).validate(result)
    model_result = copy.deepcopy(result)
    with graph.lock:
        state = graph.state
        if packet["binding"] != state["binding"]:
            raise ValueError("agent result belongs to another graph binding")
        if seen(state, packet["request_id"]):
            return False
        if len(state["claims"]) >= 2000:
            raise ValueError("semantic claim capacity exceeded")
        n = copy.deepcopy(state)
        if packet["role"] == "describer":
            obj = n["objects"][str(packet["object_id"])]
            if packet["evidence_blob"] not in obj.get("crop_blobs", []):
                raise ValueError("object evidence changed during description")
            if (
                packet.get("image_quality", {}).get("low_resolution")
                and result.get("confidence") == "high"
            ):
                result = dict(result, confidence="medium")
            obj["visual_description"] = dict(
                copy.deepcopy(result),
                status="hypothesis",
                request_id=packet["request_id"],
                evidence_blob=packet["evidence_blob"],
                identity_ambiguous=obj.get("upstream_ambiguous", False),
            )
            for edge in n["edges"].values():
                if edge.get("edge_type") == "object_object" and "object:" + str(
                    packet["object_id"]
                ) in (edge.get("subject"), edge.get("target")):
                    edge["status"] = "historical"
        else:
            raise ValueError("unknown agent role")
        n["claims"].append(
            dict(
                observation_id=packet["request_id"],
                agent=packet["role"],
                status="hypothesis",
                result=copy.deepcopy(result),
                model_result=model_result,
                evidence_packet=copy.deepcopy(packet),
                usage=usage or {},
            )
        )
        graph._geometry_links(n)
        n["revision"] += 1
        graph._commit(n)
        return True
