import copy

import pytest

from rob7_scene_graph.compact_retrieval import retrieve, room_index


def room(rid, category):
    return dict(id=rid, status="active", geometry_sha256=rid,
                semantic_hypothesis=dict(status="hypothesis", category=category,
                                         description="A " + category + " with storage.",
                                         region_geometry_sha256=rid))


def obj(oid, category, rid=None, description="", **changes):
    value = dict(id=oid, region_id=rid, geometry_revision=1, position=[oid, 0, 0],
                 detector_label="detector junk",
                 visual_description=dict(status="hypothesis", category=category,
                                          description=description, attributes=[],
                                          confidence="high", extent="whole",
                                          request_id=f"description:{oid}"))
    value.update(changes)
    return value


def graph(*objects):
    return dict(regions={"k": room("k", "kitchen"), "d": room("d", "dining room")},
                objects={str(o["id"]): o for o in objects}, edges={})


def intent(target, **changes):
    value = dict(target=target, target_terms=[], search_targets=[], room=None,
                 predicate=None, reference=None)
    value.update(changes)
    return value


def edge(a, b, predicate, **changes):
    value = dict(subject=f"object:{a}", target=f"object:{b}", predicate=predicate,
                 edge_type="object_object", status="hypothesis", confidence="medium")
    value.update(changes)
    return value


def test_room_index_is_small_enriched_and_does_not_use_detector_hints():
    state = graph(*(obj(i, f"useful category {i}", "k") for i in range(1, 9)),
                  obj(10, "wooden floor", "k"), obj(11, "background", "k"))
    state["regions"]["k"]["semantic_hypothesis"]["description"] = "x" * 300
    state["regions"]["retired"] = dict(room("retired", "old room"), status="retired")
    result = room_index(state)
    assert len(result) == 2
    kitchen = next(row for row in result if row["id"] == "k")
    assert len(kitchen["description"]) == 100 and len(kitchen["category_hints"]) == 4
    assert "detector junk" not in str(result) and "wooden floor" not in str(result)


def test_six_rows_cover_rooms_and_unassigned_without_graph_mutation():
    state = graph(*(obj(i, "bottle", "k" if i < 8 else "d" if i < 15 else None,
                        "A sealed bottle containing water.") for i in range(1, 20)))
    before = copy.deepcopy(state)
    rows, audit = retrieve(state, intent("bottle", target_terms=["water"]), ["k", "d"])
    assert len(rows) == 6 and {row["region_id"] for row in rows} == {"k", "d", None}
    assert audit["truncated"] and audit["omitted_candidates"] == 13
    assert len(audit["dependency_object_ids"]) == 19 and state == before
    assert all(len(row["description"]) <= 100 and len(row["attributes"]) <= 3 for row in rows)


def test_food_description_reserves_weak_unassigned_satay_and_real_fridge():
    food = obj(62, "satay", description="A blurred wooden satay skewer with food.", historical=True)
    food["visual_description"].update(confidence="low", extent="partial")
    state = graph(food, obj(205, "refrigerator", historical=True),
                  obj(208, "refrigerator door", "k"), obj(209, "refrigerator door"),
                  *(obj(i, "cabinet", "k") for i in range(1, 12)))
    rows, _ = retrieve(state, intent("food", search_targets=["refrigerator", "cabinet"]), ["k"])
    ids = [row["id"] for row in rows]
    assert 62 in ids and 205 in ids and 208 not in ids and 209 not in ids
    assert {"possible_target", "weak", "historical", "unassigned"} <= set(rows[0]["flags"])
    assert "helper_only" in next(row for row in rows if row["id"] == 205)["flags"]


@pytest.mark.parametrize("description", ["An empty water bottle.", "A bottle without water.",
                                         "A bottle does not contain water."])
def test_empty_or_negated_water_is_not_a_water_target(description):
    state = graph(obj(1, "bottle", "k", description))
    assert retrieve(state, intent("water"), ["k"])[0] == []
    assert retrieve(state, intent("bottle", target_terms=["water"]), ["k"])[0] == []


def test_shattered_glass_plate_is_not_a_drinking_water_helper():
    state = graph(obj(173, "glass plate", "k", "A shattered glass plate."),
                  obj(236, "laundry sink", description="A laundry sink with faucet."))
    rows, _ = retrieve(state, intent("water", search_targets=["glass", "sink"]), ["k"])
    assert [row["id"] for row in rows] == [236] and rows[0]["region_id"] is None
    assert "helper_only" in rows[0]["flags"]


def test_not_empty_is_not_misread_as_water_negation():
    state = graph(obj(1, "bottle", "k", "A not empty water bottle."))
    rows, _ = retrieve(state, intent("bottle", target_terms=["water"]), ["k"])
    assert [row["id"] for row in rows] == [1] and rows[0]["flags"][0] == "target_match"


def test_explicit_room_excludes_unassigned_and_links_never_transfer_membership():
    state = graph(obj(1, "bottle", "k", "Bottle of water."),
                  obj(2, "bottle", None, "Bottle of water."), obj(3, "glass", "d"))
    state["edges"]["function"] = edge(1, 3, "can pour water into", relation_kind="functional")
    rows, audit = retrieve(state, intent("bottle", target_terms=["water"]), ["k"])
    assert {row["id"]: row["region_id"] for row in rows}[3] == "d"
    assert audit["connections"][0]["target_id"] == 3
    restricted, restricted_audit = retrieve(
        state, intent("bottle", target_terms=["water"], room="kitchen"), ["k", "d"])
    assert [row["id"] for row in restricted] == [1]
    assert restricted_audit["connections"] == []


def test_required_spatial_relation_is_directional_and_has_no_helper_fallback():
    state = graph(obj(1, "chair", "k"), obj(2, "chair", "k"),
                  obj(3, "table", "k"), obj(4, "refrigerator", "k"))
    state["edges"]["supported"] = edge(1, 3, "on")
    state["edges"]["reversed"] = edge(3, 2, "on")
    query = intent("chair", predicate="on", reference="table", search_targets=["refrigerator"])
    rows, audit = retrieve(state, query, ["k"])
    assert {row["id"] for row in rows} == {1, 3}
    assert "reference_only" in next(row for row in rows if row["id"] == 3)["flags"]
    assert [link["id"] for link in audit["connections"]] == ["supported"]
    state["edges"]["supported"]["status"] = "historical"
    assert retrieve(state, query, ["k"])[0] == []


def test_connections_are_bounded_and_only_between_offered_ids():
    state = graph(*(obj(i, "bottle", "k", "Bottle of water.") for i in range(1, 10)))
    state["edges"] = {f"edge-{a}-{b}": edge(a, b, "can pour water into", relation_kind="functional")
                      for a in range(1, 10) for b in range(a + 1, 10)}
    rows, audit = retrieve(state, intent("bottle", target_terms=["water"]), ["k"])
    assert len(rows) == 6 and len(audit["connections"]) == 6
    ids = {row["id"] for row in rows}
    assert all({link["subject_id"], link["target_id"]} <= ids for link in audit["connections"])
    assert set(audit["dependency_edge_ids"]) <= set(state["edges"])


def test_exact_object_outside_likely_room_is_still_retrieved():
    state = graph(obj(1, "charger", "d", "A USB-C phone charger."),
                  obj(2, "desk", "k", "A desk."))
    rows, _ = retrieve(state, intent("charger", target_terms=["USB-C"], search_targets=["desk"]), ["k"])
    assert rows[0]["id"] == 1 and "target_match" in rows[0]["flags"]
