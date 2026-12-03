from rob7_scene_graph.audit import inspect
from test_engine import populated


def test_audit_distinguishes_structure_from_missing_media(tmp_path):
    graph = populated(tmp_path)
    result = inspect(graph.state)
    assert result["integrity_ok"] and not result["media"]["verification_requested"]
    assert result["counts"]["objects"] == 2
    result = inspect(graph.state, tmp_path / "missing")
    assert not result["integrity_ok"]
    assert any("Unavailable retained evidence" in error for error in result["errors"])


def test_audit_detects_wrong_membership_and_dangling_links(tmp_path):
    graph = populated(tmp_path)
    graph.state["objects"]["1"]["region_id"] = "B"
    graph.state["edges"]["wrong"] = dict(
        subject="object:999",
        target="region:A",
        predicate="in_region",
        origin="geometry",
    )
    result = inspect(graph.state)
    assert not result["integrity_ok"]
    assert any("membership" in error for error in result["errors"])
    assert any("missing endpoint" in error for error in result["errors"])
