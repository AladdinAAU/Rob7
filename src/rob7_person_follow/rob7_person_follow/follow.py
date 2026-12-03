"""Qwen3-VL follows a person; this node only feeds it images and routes the waypoint Qwen gives to /robot/goals.

Every cycle Qwen sees the reference photos of the target, the last two frames it was shown, and the newest camera frame. It
judges who the target is and marks where their feet touch the floor. The node turns that image point into a waypoint in the map
frame and publishes it. Safe motion stays with Nav2 and the cmd_vel mux.
"""
import base64
import io
import json
import math
import threading
import time
from collections import deque
from pathlib import Path

import rclpy
from PIL import Image as PILImage
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool, Header, String
from tf2_ros import Buffer, TransformException, TransformListener

from rob7_msgs.msg import CustomGoal, GoalArray
from rob7_person_follow.qwen import chat

# evidence comes first on purpose: Qwen has to look at who is who before it commits to a position
SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {"type": "string"},
        "target_visible": {"type": "boolean"},
        "target_feet_xy": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
    },
    "required": ["evidence", "target_visible", "target_feet_xy"],
    "additionalProperties": False,
}
PROMPT = (
    "You are the perception and navigation brain of a ground robot that must follow ONE specific person, the TARGET, through a "
    "hospital.\n\n"
    "TARGET: the next images show the target from different sides. Recognise them by clothing colours, hair, accessories and build "
    "together; the face is often not visible and the view differs from the photos.\n\n"
    "VIEWS: after the target photos come EARLIER views from the robot's forward camera (oldest first, each labelled with how many "
    "seconds ago it was taken) and then the CURRENT view. The robot may have moved between them. Use them to see how the target moves.\n\n"
    "IMAGE COORDINATES: 0-1000 relative to the image, x from left to right, y from top to bottom.\n\n"
    "Fill the JSON fields in this order:\n"
    "1. evidence: who in the CURRENT view matches the target and why (compare clothes, hair, accessories with the photos), where "
    "they are, and which other people are NOT the target. Never pick someone only because they are the only person; if nobody "
    "clearly matches, the target is not visible.\n"
    "2. target_visible: true only if the target is in the CURRENT view.\n"
    "3. target_feet_xy: [x, y] in the CURRENT view of the spot on the floor where the target's feet touch it (between the feet). "
    "If the feet are hidden by the bottom edge or by something in front, give the point on the floor right below the visible body. "
    "[0, 0] if the target is not visible.\n"
    "Answer only JSON."
)


def floor_point(feet, hfov_deg, aspect, cam_height_m, max_range):
    """Image point on the floor (0-1000 coords) -> (forward, left) metres from the camera, for a level camera cam_height_m above the floor.

    A floor point v below the image centre is v = y_offset * tan(vertical half-FOV) in tangent units: it lies cam_height / v ahead.
    The same tangent scaling sideways gives the left offset. No object height is needed, only the camera height."""
    tan_h = math.tan(math.radians(hfov_deg) / 2)
    u = (feet[0] - 500) / 500 * tan_h                     # right of centre, tangent units
    v = (feet[1] - 500) / 500 * tan_h / aspect            # below the horizon (image centre), tangent units; aspect = width / height
    forward = max_range if v < cam_height_m / max_range else cam_height_m / v  # at or above the horizon: as far as we allow
    return forward, -u * forward


def to_map(robot, x, y, max_range):
    """Robot-frame (x forward, y left) point -> map frame, with the range from the robot clamped to max_range."""
    r = math.hypot(x, y)
    if r > max_range:
        x, y = x * max_range / r, y * max_range / r
    rx, ry, yaw = robot
    return rx + x * math.cos(yaw) - y * math.sin(yaw), ry + x * math.sin(yaw) + y * math.cos(yaw)


def angle_diff(a, b):
    """a - b, wrapped to -pi..pi."""
    return math.atan2(math.sin(a - b), math.cos(a - b))


def part(jpeg: bytes, size: int) -> dict:
    """JPEG bytes -> an image part of a chat message, shrunk so its longest side is `size` px."""
    pic = PILImage.open(io.BytesIO(jpeg)).convert("RGB")
    pic.thumbnail((size, size))
    buf = io.BytesIO()
    pic.save(buf, format="JPEG", quality=80)
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}}


class PersonFollow(Node):
    """One cycle (about every 1-5 s, limited by Qwen's answer time):

    tick() starts ask() on a worker thread -> look(): Qwen gets target photos + 2 earlier frames + current frame and returns the
    point where the target's feet are -> act(): floor_point() -> waypoint in the map frame -> route() -> /robot/goals -> Nav2.
    If the target is not visible, search() drives to where they were last seen and then looks around.
    """

    def __init__(self):
        super().__init__("person_follow")
        defaults = dict(
            image_topic="/camera/color/image_raw", compressed=False,  # which camera topic, and whether it is CompressedImage
            map_frame="map", base_frame="base_link",                  # goals are published in map_frame; the robot is base_frame
            cam_x_m=0.5,        # the camera sits this far ahead of base_link (m)
            cam_height_m=0.55,  # the camera is this high above the floor and looks level (sim: 0.51 body + 0.04 mount)
            goals_topic="/robot/goals",
            refs_dir="",        # folder with the reference photos of the person (jpg/png), about 3 from different sides
            base_url="", endpoint_file="", model="qwen3-vl",          # where / which model to call
            period_s=0.2,       # how often tick() looks for a chance to start a Qwen call
            history=2,          # earlier frames shown to Qwen next to the current one
            stand_off_m=1.5,    # the waypoint stops this far short of the person (m)
            max_range_m=8.0,    # never send a waypoint further than this from the robot (m)
            min_move_m=0.5,     # only send a new goal if the waypoint moved at least this much (m)
            image_size=512, ref_size=256,                             # longest side in px of the live frames / the reference photos
            hfov_deg=100.0,     # horizontal field of view of the camera
            start_enabled=True)  # False: idle until a command sends true on /person_follow/enable
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = self.get_parameter

        files = sorted(f for f in Path(p("refs_dir").value).glob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not files:
            raise RuntimeError("refs_dir must hold reference photos of the person (jpg/png)")
        self.refs = [part(f.read_bytes(), p("ref_size").value) for f in files]

        self.pub = self.create_publisher(GoalArray, p("goals_topic").value, 10)  # waypoints for the task executor / Nav2
        self.log = self.create_publisher(String, "/person_follow/log", 10)       # JSON of every Qwen answer, for the playground
        self.create_subscription(CompressedImage if p("compressed").value else Image, p("image_topic").value, self.on_image, 1)
        self.enabled = p("start_enabled").value
        self.create_subscription(Bool, "/person_follow/enable", self.on_enable, 10)
        self.tf = Buffer()
        TransformListener(self.tf, self)

        self.frame = None   # newest camera frame as JPEG bytes
        self.past = deque(maxlen=p("history").value)  # (time, JPEG) of the frames Qwen was shown in earlier cycles
        self.sent = None    # last goal sent (x, y, yaw), to avoid re-sending near-identical goals
        self.side = 1       # +1 / -1: which way the target was last seen to be (left / right): the way to look when lost
        self.misses = 0     # consecutive answers in which the target was not visible
        self.last_seen = None  # map (x, y) of the target when last seen; cleared once the robot has set off to it
        self.leg = None     # search goal being driven now: (x, y, yaw, deadline); None while the target is being followed
        self.busy = threading.Event()  # set while a Qwen call is in flight
        self.create_timer(p("period_s").value, self.tick)

    # ---------------------------------------------------------------- inputs

    def on_image(self, m) -> None:
        """Keep only the newest frame, already as JPEG (the format Qwen is sent)."""
        if self.get_parameter("compressed").value:
            self.frame = bytes(m.data)
            return
        buf = io.BytesIO()
        PILImage.frombytes("RGB", (m.width, m.height), bytes(m.data)).save(buf, "JPEG", quality=85)
        self.frame = buf.getvalue()

    def on_enable(self, m) -> None:
        """Follow on/off from the task handler; switching on forgets where the target was last seen."""
        if m.data and not self.enabled:
            self.sent = self.last_seen = self.leg = None
            self.misses = 0
        self.enabled = m.data

    def pose(self):
        """Robot pose (x, y, yaw) in the map frame from TF, or None while TF is not up yet."""
        p = self.get_parameter
        try:
            t = self.tf.lookup_transform(p("map_frame").value, p("base_frame").value, rclpy.time.Time()).transform
        except TransformException:
            return None
        q = t.rotation  # quaternion -> yaw
        return t.translation.x, t.translation.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

    # ---------------------------------------------------------------- one cycle

    def tick(self) -> None:
        """Timer: if no Qwen call is running, start one on the newest frame and the robot pose at this moment."""
        robot = self.pose()
        if not self.enabled or self.busy.is_set() or self.frame is None or robot is None:
            return  # frames that arrive while Qwen is thinking are simply dropped
        self.busy.set()
        # a thread, because a Qwen call takes seconds and must not block the ROS executor (TF, images)
        threading.Thread(target=self.ask, args=(self.frame, robot, Header(frame_id=self.get_parameter("map_frame").value)),
                         daemon=True).start()

    def ask(self, frame, robot, header) -> None:
        """Worker thread: ask Qwen about this frame (plus history), act on the answer, remember the frame as history."""
        try:
            out = self.look(frame)
            self.past.append((time.monotonic(), frame))
            self.log.publish(String(data=json.dumps(self.act(out, frame, robot, header))))

        except Exception as ex:  # a failed call just skips this cycle; the robot keeps its last goal
            self.get_logger().warning(f"qwen call failed: {ex}")
        finally:
            self.busy.clear()

    def look(self, frame) -> dict:
        """The one Qwen call per cycle: prompt + target photos + earlier frames (oldest first) + current frame -> schema answer."""
        p = self.get_parameter
        size, now = p("image_size").value, time.monotonic()
        content = [{"type": "text", "text": PROMPT}, *self.refs]

        for t, old in self.past:
            content += [{"type": "text", "text": f"Earlier view, {now - t:.0f} s ago:"}, part(old, size)]

        content += [{"type": "text", "text": "CURRENT view:"}, part(frame, size)]
        return chat([{"role": "user", "content": content}], SCHEMA, max_tokens=500, base_url=p("base_url").value,
                    endpoint_file=p("endpoint_file").value, model=p("model").value, timeout_s=60.0)

    def act(self, out, frame, robot, header) -> dict:
        """Turn Qwen's answer into a goal. Returns the numbers for the log."""
        p = self.get_parameter
        note = dict(t=self.get_clock().now().nanoseconds * 1e-9, robot=robot, visible=out["target_visible"], evidence=out["evidence"])
        if not out["target_visible"]:
            self.search(header)
            return note
        was_searching, self.leg, self.misses = self.leg is not None, None, 0
        # Qwen marks where the person's feet touch the floor; the geometry turns that image point into metres from the camera
        w, h = PILImage.open(io.BytesIO(frame)).size
        tf, tl = floor_point(out["target_feet_xy"], p("hfov_deg").value, w / h, p("cam_height_m").value, p("max_range_m").value)
        dist = math.hypot(tf, tl)
        self.side = 1 if tl >= 0 else -1
        k = max(dist - p("stand_off_m").value, 0) / dist if dist > 0 else 0
        waypoint = to_map(robot, tf * k + p("cam_x_m").value, tl * k, p("max_range_m").value)  # camera is cam_x ahead of base_link
        note.update(waypoint=waypoint, dist=dist, bearing=math.degrees(math.atan2(tl, tf)), feet=out["target_feet_xy"])
        self.last_seen = to_map(robot, tf + p("cam_x_m").value, tl, p("max_range_m").value)  # the person, not the waypoint
        if k > 0:  # k == 0: already inside the stand-off distance, stay put
            # end the goal facing the person, so the camera keeps them in view
            self.route(waypoint, robot[2] + math.atan2(tl, tf), header, force=was_searching)
        elif was_searching:  # found again close by: replace the search goal, else the robot carries on past or away from them
            here = self.pose() or robot
            self.route(here[:2], math.atan2(self.last_seen[1] - here[1], self.last_seen[0] - here[0]), header, force=True)
        return note

    def search(self, header) -> None:
        """Target not visible: first drive to where they were last seen, then look around by turning on the spot.

        Each search goal is finished (or times out) before the next is sent, so further misses do not cancel it."""
        self.misses += 1
        robot = self.pose()  # where the robot is now, not where it was when the frame was taken
        if self.misses < 2 or robot is None:  # one miss can be a Qwen hiccup; the last waypoint stays active
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.leg is not None:
            x, y, yaw, deadline = self.leg
            arrived = math.dist(robot[:2], (x, y)) < 0.35 and abs(angle_diff(yaw, robot[2])) < 0.35
            if not arrived and now < deadline:
                return
        seen, self.last_seen = self.last_seen, None  # drive there only once
        if seen is not None and math.dist(robot[:2], seen) > 0.35:
            x, y = seen
            yaw = math.atan2(y - robot[1], x - robot[0])
            # shortcut: a time limit instead of Nav2's result (the spot may be unreachable); use the result if this is too slow
            deadline = now + math.dist(robot[:2], seen) / 0.1 + 10  # generous: the robot averaged about 0.16 m/s in the sim
        else:  # there already: look further round, towards the side they left on
            x, y = robot[:2]
            yaw = robot[2] + self.side * math.radians(55)
            deadline = now + 8
        self.leg = (x, y, yaw, deadline)
        self.route((x, y), yaw, header, force=True)

    # ---------------------------------------------------------------- output

    def route(self, point, yaw, header, force=False) -> None:
        """Publish a goal at `point` (map frame) with heading `yaw`.

        Every /robot/goals message cancels the active Nav2 goal, so a near-identical goal is not re-sent: only when the
        waypoint moved min_move_m or the heading changed by more than 0.35 rad (20 degrees). force=True skips that check."""
        if not self.enabled:  # a Qwen call that started before "stop following" must not send a late goal
            return
        if self.sent is not None and not force:
            turn = abs(angle_diff(yaw, self.sent[2]))
            if math.dist(point, self.sent[:2]) < self.get_parameter("min_move_m").value and turn < 0.35:
                return
        goal = CustomGoal(goalid="follow", wait_time=0)
        goal.goal.header = header
        goal.goal.pose.position.x, goal.goal.pose.position.y = point
        goal.goal.pose.orientation.z, goal.goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.pub.publish(GoalArray(header=header, goals=[goal]))
        self.sent = (point[0], point[1], yaw)


def main():
    rclpy.init()
    rclpy.spin(PersonFollow())
