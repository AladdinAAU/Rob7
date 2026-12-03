import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from rob7_scene_graph_viewer.server import GraphView, encode_grid, handler, product_answer


def test_http_read_only_graph_media_and_requests(tmp_path):
    graph = tmp_path / "graph.json"
    raw = json.dumps(dict(schema_version=3, revision=1, objects={}))
    graph.write_text(raw)
    media = tmp_path / "memory"
    (media / "crops").mkdir(parents=True)
    (media / "crops" / ("a" * 64 + ".jpg")).write_bytes(b"JPEG fixture")
    requests = []
    enrich_requests = []
    view = GraphView(media, graph, requests.append, enrich_requests.append)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(view))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(url + "/api/graph") as response:
            assert json.load(response)["revision"] == 1
        with urllib.request.urlopen(url + "/api/objects") as response:
            assert json.load(response)==dict(revision=1,objects=[])
        with urllib.request.urlopen(url + "/") as response:
            assert b"Rob7 scene graph" in response.read()
        with urllib.request.urlopen(
            url + "/media/crops/" + "a" * 64 + ".jpg"
        ) as response:
            assert response.read() == b"JPEG fixture"
        request = urllib.request.Request(
            url + "/api/describe",
            data=b'{"region_id":"room:1"}',
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 202
        assert requests == ["room:1"]
        with urllib.request.urlopen(url + "/api/capabilities") as response:
            assert json.load(response) == dict(describe_room=True, enrich=True)
        request = urllib.request.Request(
            url + "/api/enrich",
            data=b'{"object_id":"all"}',
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 202
        assert enrich_requests == ["all"]
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "/media/crops/../../graph.json")
        assert graph.read_text() == raw
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_grid_runs_cover_every_cell_and_reject_wrong_size():
    grid = encode_grid([-1, -1, 0, 100, 100, 100], 3, 2, 0.05, (1.0, 2.0, 0.0))
    assert grid["rle"] == [[-1, 2], [0, 1], [100, 3]]
    with pytest.raises(ValueError):
        encode_grid([0], 3, 2, 0.05, (0.0, 0.0, 0.0))


def test_bad_graph_schema():
    view = GraphView()
    with pytest.raises(ValueError):
        view.update('{"schema_version":99}')


def test_task_endpoint_is_opt_in_and_validates_instruction():
    calls = []
    view = GraphView(request_task=calls.append)
    view.tasks = SimpleNamespace(reasoning_budget_s=42, max_region_pages=2)
    view.task_timeout_s = 120
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(view))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(url + "/api/capabilities") as response:
            capabilities = json.load(response)
            assert capabilities["task_query"] is True
            assert capabilities["task_reasoning_budget_s"] == 42
            assert capabilities["task_max_region_pages"] == 2
            assert capabilities["task_timeout_s"] == 120
        for instruction in ["", 7, "a" * 501]:
            request = urllib.request.Request(
                url + "/api/task",
                data=json.dumps(dict(instruction=instruction)).encode(),
                headers={"Content-Type": "application/json"},
            )
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(request)
        request = urllib.request.Request(
            url + "/api/task",
            data=b'{"instruction":"Find the chair"}',
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request) as response:
            assert response.status == 202
        assert calls == ["Find the chair"]
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


def test_product_answer_endpoint_is_small_and_preserves_full_diagnostics():
    view = GraphView(request_task=lambda instruction: None)
    view.tasks = SimpleNamespace(
        strategy="layered", reasoning_budget_s=15, max_model_calls=2, max_candidates=6
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(view))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    url = f"http://127.0.0.1:{server.server_port}"
    full = dict(
        outcome="search_suggested", reply="I can inspect the refrigerator for food.",
        candidate_id=None, target_position=None, search_candidate_id=205,
        search_recommendation=dict(
            candidate_id=205, action="inspect_for_goal", last_known_position=[-3.2, -2.27, -0.03],
            region_id=None, issues=["historical candidate", "ambiguous identity"],
        ),
        regional_plan=dict(inspected_object_ids=list(range(264))),
    )
    view.result = json.dumps(full).encode()
    try:
        with urllib.request.urlopen(url + "/api/answer") as response:
            answer = json.load(response)
        assert set(answer) == {"reply", "waypoint"}
        assert answer["reply"] == full["reply"]
        assert answer["waypoint"] == dict(
            frame_id="map", position=[-3.2, -2.27, -0.03], purpose="inspect",
            navigation_validated=False, dry_run=True,
        )
        with urllib.request.urlopen(url + "/api/result") as response:
            assert json.load(response) == full
        assert full["candidate_id"] is None and full["target_position"] is None
        with urllib.request.urlopen(url + "/api/capabilities") as response:
            caps = json.load(response)
        assert caps["task_strategy"] == "layered"
        assert caps["task_max_model_calls"] == 2 and caps["task_max_candidates"] == 6
        assert "task_max_region_pages" not in caps
        view.result = json.dumps(dict(outcome="need_clarification", reply="Which room should I check?")).encode()
        with urllib.request.urlopen(url + "/api/answer") as response:
            assert json.load(response) == dict(reply="Which room should I check?", waypoint=None)
        view.result = b'{"status":"running","stage":"inspect_region","total_pages":99}'
        with urllib.request.urlopen(url + "/api/answer") as response:
            assert json.load(response) == dict(status="running", reply="Thinking…", waypoint=None)
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=1)


@pytest.mark.parametrize("position", [None, [1, 2], [1, 2, float("nan")], [1, 2, float("inf")], [True, 2, 3]])
def test_product_answer_omits_unusable_point(position):
    full = dict(outcome="target_selected", candidate_id=1, target_position=position, reply="Check the bottle.")
    assert product_answer(full) == dict(reply="Check the bottle.", waypoint=None)


def test_product_answer_does_not_turn_a_question_or_error_into_a_point():
    assert product_answer(dict(status="rejected", error="raw transport diagnostics"))["waypoint"] is None
    question = dict(outcome="need_clarification", reply="Where should I check?", candidate_id=1, target_position=[1, 2, 3])
    assert product_answer(question) == dict(reply="Where should I check?", waypoint=None)
