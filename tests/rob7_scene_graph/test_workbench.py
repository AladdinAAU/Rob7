import json

import pytest

from rob7_scene_graph.agents import Agent
from rob7_scene_graph.workbench import Workbench
from test_engine import populated
from test_agents import describe


def test_workbench_region_button_reuses_pipeline_and_preserves_original(
    tmp_path, monkeypatch
):
    source = tmp_path / "source"
    source.mkdir()
    graph = populated(source)
    describe(graph,1)
    original = graph.path.read_bytes()
    calls = []
    monkeypatch.setattr("rob7_scene_graph.agents.images", lambda *args: [])

    def client(messages, schema, **options):
        calls.append(json.loads(messages[-1]["content"][0]["text"])["role"])
        return (
            dict(
                category="living room",
                description="A partial room view.",
                confidence="medium",
            ),
            {},
        )

    monkeypatch.setattr(
        "rob7_scene_graph.pipeline.Agent",
        lambda role, directory, **kw: Agent(role, directory, client=client, **kw),
    )
    view = Workbench(graph.path, tmp_path / "derived", tmp_path)
    try:
        assert view.tasks.options["timeout_s"] == 300
        assert view.enrichment.model_options["timeout_s"] == 60
        result = view.describe_regions("all")
        assert calls == ["region_describer"]
        assert {r["region_id"]: r["status"] for r in result["results"]} == {
            "A": "hypothesis_applied",
            "B": "need_observation",
        }
        assert (
            view.graph_store.state["regions"]["A"]["semantic_hypothesis"]["category"]
            == "living room"
        )
        view.describe_regions("all")
        assert calls == ["region_describer", "region_describer"]
        assert graph.path.read_bytes() == original
    finally:
        view.close()


def test_sources_switch_builds_each_run_once_and_rejects_unknown_names(tmp_path):
    from rob7_scene_graph.workbench import Sources

    class Fake:
        def __init__(self, name):
            self.name = name

    built = []
    runs = {"a": ("ga", "ma"), "b": ("gb", "mb")}
    sources = Sources(runs, tmp_path, lambda g, out, m: built.append(g) or Fake(g))
    assert sources.current == "b" and sources.name == "gb"  # newest first, attrs come from the selected run
    sources.select("a")
    sources.select("b")
    assert sources.name == "gb" and built == ["gb", "ga"]
    with pytest.raises(ValueError, match="unknown source"):
        sources.select("c")
