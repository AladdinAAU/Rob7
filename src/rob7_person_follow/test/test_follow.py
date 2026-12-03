import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from rob7_person_follow.follow import PersonFollow, floor_point, to_map
from rob7_person_follow.qwen import chat, endpoint


def test_chat_returns_only_complete_answers_matching_the_schema():
    reply = {}

    class Server(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [reply]}).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    reply.update(finish_reason="stop", message={"content": '{"ok": true}'})
    assert chat([], schema, base_url=url) == {"ok": True}
    reply["finish_reason"] = "length"
    with pytest.raises(ValueError):
        chat([], schema, base_url=url)
    reply.update(finish_reason="stop", message={"content": '{"ok": "yes"}'})
    with pytest.raises(Exception, match="boolean"):
        chat([], schema, base_url=url)
    server.shutdown()
    with pytest.raises(ValueError):
        endpoint("http://user:secret@host/v1")


def test_to_map_rotates_and_clamps():
    x, y = to_map((1.0, 2.0, math.pi / 2), 2.0, 0.0, 5.0)  # robot faces +y: 2 m forward is +2 in y
    assert math.isclose(x, 1.0, abs_tol=1e-9) and math.isclose(y, 4.0)
    x, y = to_map((0.0, 0.0, 0.0), 30.0, 40.0, 5.0)  # 50 m away clamps to 5 m along the same bearing
    assert math.isclose(x, 3.0) and math.isclose(y, 4.0)


def test_floor_point_geometry():
    f, l = floor_point([500, 1000], 100, 640 / 480, 0.55, 50)  # bottom edge centre: nearest visible floor, straight ahead
    assert math.isclose(f, 0.55 / (math.tan(math.radians(50)) * 0.75), rel_tol=1e-6) and math.isclose(l, 0, abs_tol=1e-9)
    f2, l2 = floor_point([500, 750], 100, 640 / 480, 0.55, 50)  # halfway down: twice as far, same height
    assert f2 > f
    assert floor_point([100, 750], 100, 640 / 480, 0.55, 50)[1] > 0  # left of centre -> left positive
    assert floor_point([900, 750], 100, 640 / 480, 0.55, 50)[1] < 0
    assert floor_point([500, 400], 100, 640 / 480, 0.55, 50)[0] == 50  # above the horizon: clamped far


def test_search_goes_to_last_seen_then_looks_around():
    now, sent = [0.0], []
    clock = SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0] * 1e9))
    node = SimpleNamespace(misses=0, side=-1, last_seen=(3.0, 0.0), leg=None, pose=lambda: node.at, at=(0.0, 0.0, 0.0),
                           get_clock=lambda: clock, route=lambda point, yaw, header, force: sent.append((tuple(point), yaw)))
    PersonFollow.search(node, None)
    assert sent == []  # one miss: the last waypoint stays active
    PersonFollow.search(node, None)
    assert sent == [((3.0, 0.0), 0.0)]  # drive to where they were last seen
    now[0], node.at = 4.0, (1.5, 0.0, 0.0)
    PersonFollow.search(node, None)
    assert len(sent) == 1  # still on the way: further misses do not cancel it
    now[0], node.at = 8.0, (2.9, 0.0, 0.0)
    PersonFollow.search(node, None)
    assert sent[1][0] == (2.9, 0.0) and math.isclose(sent[1][1], -math.radians(55))  # arrived: look towards that side
    now[0] = 9.0
    PersonFollow.search(node, None)
    assert len(sent) == 2  # the turn is not finished yet
    now[0] = 30.0
    PersonFollow.search(node, None)
    assert len(sent) == 3  # timed out: next step
