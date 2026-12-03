"""Lightweight capture adapter. ROS imports are confined to main().

Archives RGB with its acquisition-time calibration and camera pose independently
of LiDAR readiness. Grounding pairs retained camera samples with bounded scans
after the save. Scan poses use a declared midpoint approximation, not deskew.
"""

from __future__ import annotations
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
import os
import struct
import threading
from x30_object_memory.contract import MAX_POINTS, MAX_PIXELS, canonical, validate_camera_manifest
from x30_object_memory.upload import Spool, Uploader
from x30_object_memory.frame_archive import FrameArchive


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def camera_info_for_image(infos, image):
    """Pair delayed images with their calibration, never a future CameraInfo."""
    stamp = stamp_ns(image.header.stamp)
    candidates = [
        info
        for info in infos
        if info.header.frame_id == image.header.frame_id
        and (info.width, info.height) == (image.width, image.height)
        and 0 <= stamp - stamp_ns(info.header.stamp) <= 1_000_000_000
    ]
    return (
        max(candidates, key=lambda info: stamp_ns(info.header.stamp))
        if candidates
        else None
    )


def matrix_from_transform(transform):
    """Same quaternion convention as X30 geometry, without a NumPy dependency."""
    q, p = transform.rotation, transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or abs(norm - 1) > 1e-3:
        raise ValueError("invalid TF quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return [
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        p.x,
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        p.y,
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
        p.z,
        0,
        0,
        0,
        1,
    ]


def keep_pose(last, pose, stamp_ns_, min_m, min_deg, max_idle_s):
    """Keep a frame only if the camera moved or turned enough since the last kept one, or has waited max_idle_s.

    last = (flat 4x4 pose, stamp_ns) of the last kept frame, or None. Frames from a robot that stands still or creeps
    along the same view add archive and upload load and no new evidence.
    """
    if last is None:
        return True
    old, old_stamp = last
    moved = math.dist((old[3], old[7], old[11]), (pose[3], pose[7], pose[11]))
    # trace(R_old^T R_new) = 1 + 2 cos(angle); rotation matrices are rows 0..2 of the flat 4x4
    trace = sum(old[4 * i + j] * pose[4 * i + j] for i in range(3) for j in range(3))
    turned = math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))
    return moved >= min_m or turned >= min_deg or (stamp_ns_ - old_stamp) / 1e9 >= max_idle_s


def packed_xyz(msg):
    """Validated PointCloud2 row/point strides, endianness, XYZ f32/f64 only.

    Point timing is declared by the capture configuration, never guessed from
    the old Livox field. Nonfinite returns are removed with an explicit count.
    """
    if not 0 < msg.width * msg.height <= MAX_POINTS or not 0 < msg.point_step <= 256:
        raise ValueError("invalid cloud bounds")
    if (
        msg.row_step < msg.width * msg.point_step
        or len(msg.data) != msg.height * msg.row_step
    ):
        raise ValueError("invalid cloud row layout")
    if len(msg.data) > 16 * 1024 * 1024:
        raise ValueError("cloud byte limit")
    by_name = {f.name: f for f in msg.fields}
    formats = []
    for name in ("x", "y", "z"):
        f = by_name[name]
        fmt = {7: "f", 8: "d"}.get(f.datatype)
        if (
            not fmt
            or f.count != 1
            or not 0 <= f.offset <= msg.point_step - struct.calcsize(fmt)
        ):
            raise ValueError("unsupported XYZ field")
        formats.append((f.offset, (">" if msg.is_bigendian else "<") + fmt))
    data, out, dropped = bytes(msg.data), bytearray(), 0
    for row in range(msg.height):
        for col in range(msg.width):
            offset = row * msg.row_step + col * msg.point_step
            xyz = [
                struct.unpack_from(fmt, data, offset + pos)[0] for pos, fmt in formats
            ]
            if all(math.isfinite(v) and abs(v) < 1e6 for v in xyz):
                out.extend(struct.pack("<fff", *xyz))
            else:
                dropped += 1
    if not out:
        raise ValueError("no finite LiDAR points")
    return bytes(out), dropped


def jpeg_from_image(msg):
    """Encode an rgb/bgr ROS image as JPEG after checking its size and encoding."""
    from PIL import Image

    if not 0 < msg.width * msg.height <= MAX_PIXELS or msg.encoding not in (
        "rgb8",
        "bgr8",
    ):
        raise ValueError("unsupported RGB image")
    if (
        not msg.width * 3 <= msg.step <= msg.width * 3 + 4096
        or len(msg.data) != msg.height * msg.step
    ):
        raise ValueError("invalid RGB stride")
    image = Image.frombytes(
        "RGB",
        (msg.width, msg.height),
        bytes(msg.data),
        "raw",
        "RGB" if msg.encoding == "rgb8" else "BGR",
        msg.step,
        1,
    )
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85)
    return output.getvalue()


def make_camera_manifest(
    binding,
    image,
    info,
    *,
    session_id,
    sequence,
    T_map_camera,
):
    """Camera-only acquisition metadata, independent of LiDAR readiness."""
    t, tc = (
        stamp_ns(image.header.stamp),
        stamp_ns(info.header.stamp),
    )
    if image.header.frame_id != info.header.frame_id or (image.width, image.height) != (
        info.width,
        info.height,
    ):
        raise ValueError("camera info/image mismatch")
    if not 0 <= t - tc <= 1_000_000_000:
        raise ValueError("stale camera info")
    # ROS fixed-size fields may expose NumPy scalars. Normalize before validating
    # the in-memory manifest; the wire JSON round trip previously did this for us.
    k, d = [float(value) for value in info.k], [float(value) for value in info.d]
    cal_hash = hashlib.sha256(
        canonical(
            [
                image.header.frame_id,
                info.width,
                info.height,
                k,
                d,
                info.distortion_model,
            ]
        )
    ).hexdigest()

    def tf(target, source, stamp, matrix):
        return dict(
            target=target,
            source=source,
            stamp_ns=stamp,
            valid_from_ns=stamp,
            valid_to_ns=stamp,
            matrix=matrix,
        )

    manifest = dict(
        schema_version=1,
        **binding,
        session_id=session_id,
        sequence=sequence,
        stamp_ns=t,
        expires_ns=t + 10_000_000_000,
        calibration=dict(
            id=cal_hash,
            revision=cal_hash,
            frame=image.header.frame_id,
            width=info.width,
            height=info.height,
            K=k,
            D=d,
            distortion_model=info.distortion_model,
            valid_from_ns=tc,
            valid_to_ns=tc + 1_000_000_000,
        ),
        rgb=dict(
            frame=image.header.frame_id,
            width=image.width,
            height=image.height,
            encoding="jpeg",
        ),
        T_map_camera=tf("map", image.header.frame_id, t, T_map_camera),
    )
    validate_camera_manifest(manifest)
    return manifest


def with_lidar_scan(camera_manifest, cloud, scan_duration_ns, T_camera_lidar):
    """Add grounding inputs without changing the saved camera identity or pose."""
    if not 0 <= scan_duration_ns <= 100_000_000:
        raise ValueError("unsupported scan duration")
    ts = stamp_ns(cloud.header.stamp)
    pose = ts + scan_duration_ns // 2
    return dict(camera_manifest, scans=[dict(
        id="scan-" + str(ts), frame=cloud.header.frame_id,
        start_ns=ts, end_ns=ts + scan_duration_ns, pose_ns=pose,
        timing="declared_midpoint", point_count=1,
        T_camera_lidar=dict(
            target=camera_manifest["rgb"]["frame"], source=cloud.header.frame_id,
            stamp_ns=pose, valid_from_ns=pose, valid_to_ns=pose,
            matrix=T_camera_lidar,
        ),
    )])


def make_manifest(binding, image, info, cloud, *, session_id, sequence,
                  scan_duration_ns, T_map_camera, T_camera_lidar):
    """Build the complete transport bundle when both sensor inputs are ready."""
    camera = make_camera_manifest(binding, image, info, session_id=session_id,
                                  sequence=sequence, T_map_camera=T_map_camera)
    return with_lidar_scan(camera, cloud, scan_duration_ns, T_camera_lidar)


def main(args=None):
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.duration import Duration
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, CameraInfo, PointCloud2
    from tf2_ros import Buffer, TransformListener

    class ObservationClient(Node):
        """Archives camera frames with their calibration and acquisition-time pose, pairs them with LiDAR scans, and uploads bundles."""
        def __init__(self):
            super().__init__("observation_client")

            def param(name, default):
                return self.declare_parameter(name, default).value

            # Explicit binding; no guessed map identity or localization quality.
            self.binding = {
                k: param(k, "")
                for k in (
                    "robot_id",
                    "map_id",
                    "map_epoch",
                    "localization_revision",
                    "clock_domain",
                    "clock_epoch",
                )
            }
            if not all(self.binding.values()) or not param(
                "acquisition_timing_confirmed", False
            ):
                raise ValueError(
                    "explicit epoch binding and confirmed acquisition timing required"
                )
            spool_path = param("spool_dir", "")
            if not spool_path:
                raise ValueError("explicit spool_dir required")
            self.spool = Spool(spool_path)
            self.uploader = Uploader(
                param("service_url", ""), os.environ.get("SEMANTIC_MEMORY_TOKEN", ""),
                timeout_s=param("upload_timeout_s", 5.0),
            )
            self.duration = int(param("scan_duration_s", 0.1) * 1e9)
            self.period = 1.0 / float(param("observation_rate_hz", 2.0))
            self.archive = FrameArchive(
                param("archive_dir", spool_path + "_archive"),
                int(param("archive_quota_bytes", 8 * 1024**3)),
            )
            self.capture_counts = dict(attempted=0, saved=0, busy=0, rejected=0)
            if not 0.1 <= self.period <= 60 or not 0 <= self.duration <= 100_000_000:
                raise ValueError("invalid capture rate/duration")
            self.info = None
            self.infos = deque(maxlen=8)
            self.latest_image = None
            self.scans = deque(maxlen=4)
            self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="capture")
            self.preparation_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="lidar-pack"
            )
            self.preparation_future = None
            self.capture_counts["inference_queue_dropped"] = 0
            self.capture_counts["grounding_rejected"] = 0
            self.pending_captures = deque()
            self.grounding_lock = threading.Lock()
            self.upload_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="upload"
            )
            self.filter_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="frame-filter"
            )
            self.upload_future = None
            self.filter_future = None
            self.future = None
            self.min_move_m = float(param("min_translation_m", 0.4))
            self.min_turn_deg = float(param("min_rotation_deg", 25.0))
            self.max_idle_s = float(param("max_idle_s", 30.0))
            self.last_kept = None
            self.next_capture = 0
            self.last_capture_stamp = 0
            self.first_image_stamp = None
            self.last_clock = 0
            self.halted = False
            self.tf = Buffer()
            self.listener = TransformListener(self.tf, self)
            self.create_subscription(
                CameraInfo,
                param("camera_info_topic", "/camera/color/camera_info"),
                self.on_info,
                qos_profile_sensor_data,
            )
            self.create_subscription(
                PointCloud2,
                param("lidar_topic", "/lidar_points"),
                self.on_scan,
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Image,
                param("rgb_topic", "/camera/color/image_raw"),
                self.capture,
                qos_profile_sensor_data,
            )
            self.create_timer(0.1, self.pump)
            self.create_timer(5.0, self.filter_frames)

        def on_info(self, info):
            self.info = info
            self.infos.append(info)
            if self.latest_image is not None:
                self.capture(self.latest_image)

        def on_scan(self, cloud):
            self.scans.append(cloud)
            self.prepare_grounding()

        def capture(self, image):
            """Image callback: remember the frame, detect a clock reset (halts capture) and archive it."""
            self.latest_image = image
            if self.first_image_stamp is None and stamp_ns(image.header.stamp) > 0:
                self.first_image_stamp = stamp_ns(image.header.stamp)
            now = self.get_clock().now().nanoseconds
            if now < self.last_clock:
                self.halted = True
                self.get_logger().error(
                    "clock rewind: capture halted; new epoch/store binding required"
                )
            self.last_clock = now
            if (
                self.halted
                or self.info is None
                or stamp_ns(image.header.stamp) < self.next_capture
            ):
                return
            if self.future is not None and not self.future.done():
                self.capture_counts["busy"] += 1
                return
            t = stamp_ns(image.header.stamp)
            if not 0 <= now - t < 1_000_000_000:
                return
            info = camera_info_for_image(self.infos, image)
            if info is None:
                return
            if t <= self.last_capture_stamp:
                return
            self.last_capture_stamp = t
            # Keep the original sampling phase when camera periods do not divide
            # the target interval (5 Hz camera / 2 Hz archive alternates 0.4/0.6 s).
            # Skip missed slots without creating a catch-up burst after an outage.
            period_ns = round(self.period * 1e9)
            anchor = self.next_capture or t
            self.next_capture = anchor + ((t - anchor) // period_ns + 1) * period_ns
            self.capture_counts["attempted"] += 1
            self.future = self.pool.submit(self.freeze, image, info)

        def freeze(self, image, info):
            """Look up the camera pose at the image's own stamp (never latest TF) and store the frame."""
            try:
                t = stamp_ns(image.header.stamp)
                timeout = Duration(seconds=0.05)
                # This requests the acquisition-time camera pose, never latest TF.
                tm = self.tf.lookup_transform(
                    "map", image.header.frame_id, Time(nanoseconds=t), timeout=timeout
                )
                pose = matrix_from_transform(tm.transform)
                if not keep_pose(self.last_kept, pose, t, self.min_move_m, self.min_turn_deg, self.max_idle_s):
                    self.capture_counts["redundant"] = self.capture_counts.get("redundant", 0) + 1
                    return  # before spool.reserve(): a skipped frame must not take a sequence number
                self.last_kept = (pose, t)
                session, seq = self.spool.reserve()
                m = make_camera_manifest(
                    self.binding,
                    image,
                    info,
                    session_id=session,
                    sequence=seq,
                    T_map_camera=pose,
                )
                jpeg = jpeg_from_image(image)
                self.archive.save(m, jpeg, grounding_status="deferred")
                self.capture_counts["saved"] += 1
                with self.grounding_lock:
                    # Bound only pending inference, never the camera archive.
                    if len(self.pending_captures) >= 4:
                        self.pending_captures.popleft()
                        self.capture_counts["inference_queue_dropped"] += 1
                    self.pending_captures.append((m, jpeg))
                self.prepare_grounding()
            except Exception as ex:
                self.capture_counts["rejected"] += 1
                self.get_logger().warning(f"observation rejected: {ex}")

        def prepare_grounding(self):
            """Pair retained camera captures with scans that arrived in time; expire the ones that did not."""
            if self.halted:
                return
            with self.grounding_lock:
                now = self.get_clock().now().nanoseconds
                while (self.pending_captures and
                       now - self.pending_captures[0][0]["stamp_ns"] > 1_000_000_000):
                    self.pending_captures.popleft()
                    self.capture_counts["inference_queue_dropped"] += 1
                if self.preparation_future is not None and not self.preparation_future.done():
                    return
                scans = tuple(self.scans)
                if not scans:
                    return
                for index, (manifest, jpeg) in enumerate(self.pending_captures):
                    cloud = min(scans, key=lambda scan: abs(
                        stamp_ns(scan.header.stamp) + self.duration // 2 - manifest["stamp_ns"]))
                    if abs(stamp_ns(cloud.header.stamp) + self.duration // 2 - manifest["stamp_ns"]) <= 100_000_000:
                        del self.pending_captures[index]
                        self.preparation_future = self.preparation_pool.submit(
                            self.enqueue_cloud, manifest, jpeg, cloud)
                        break

        def enqueue_cloud(self, m, jpeg, cloud):
            """Transform one scan using the pose at its mid-capture time and queue the bundle for upload."""
            try:
                t = m["stamp_ns"]
                pose = stamp_ns(cloud.header.stamp) + self.duration // 2
                tc = self.tf.lookup_transform_full(
                    m["rgb"]["frame"], Time(nanoseconds=t),
                    cloud.header.frame_id, Time(nanoseconds=pose), "odom",
                    timeout=Duration(seconds=0.05),
                )
                m = with_lidar_scan(m, cloud, self.duration,
                                    matrix_from_transform(tc.transform))
                xyz, dropped = packed_xyz(cloud)
                m["scans"][0]["point_count"] = len(xyz) // 12
                self.spool.enqueue(m, (jpeg, xyz))
                if dropped:
                    self.get_logger().warning(
                        f"dropped {dropped} nonfinite cloud returns"
                    )
            except Exception as ex:
                self.capture_counts["grounding_rejected"] += 1
                self.get_logger().warning(
                    f"inference bundle rejected; RGB preserved: {ex}"
                )

        def pump(self):
            self.prepare_grounding()
            if not self.halted and (
                self.upload_future is None or self.upload_future.done()
            ):
                self.upload_future = self.upload_pool.submit(self.send)

        def filter_frames(self):
            """Collect the result of background frame filtering and log a failure."""
            if self.filter_future is not None and self.filter_future.done():
                try:
                    self.filter_future.result()
                except Exception as ex:
                    self.get_logger().warning(f"frame filtering failed: {ex}")
            if self.filter_future is None or self.filter_future.done():
                self.filter_future = self.filter_pool.submit(self.archive.select)
            from x30_object_memory.store import atomic_write

            expected = (
                0
                if self.first_image_stamp is None
                else 1
                + max(
                    0,
                    int(
                        (
                            stamp_ns(self.latest_image.header.stamp)
                            - self.first_image_stamp
                        )
                        / (self.period * 1e9)
                    ),
                )
            )
            atomic_write(
                self.archive.root / "capture_stats.json",
                canonical(
                    dict(
                        self.capture_counts,
                        target_hz=1 / self.period,
                        expected_samples=expected,
                        missing_samples=max(0, expected - self.capture_counts["saved"]),
                        spool_dropped=self.spool.state["dropped"],
                    )
                ),
            )
            self.get_logger().info(
                f"Capture {self.capture_counts}; upload spool dropped={self.spool.state['dropped']}"
            )

        def send(self):
            try:
                self.spool.send_one(self.uploader, self.get_clock().now().nanoseconds)
            except Exception as ex:
                self.get_logger().warning(f"upload retained for retry: {ex}")

    rclpy.init(args=args)
    node = None
    try:
        node = ObservationClient()
        rclpy.spin(node)
    finally:
        if node is not None:
            node.pool.shutdown(wait=True, cancel_futures=True)
            node.preparation_pool.shutdown(wait=True, cancel_futures=True)
            node.upload_pool.shutdown(wait=True, cancel_futures=True)
            node.filter_pool.shutdown(wait=True, cancel_futures=True)
            node.destroy_node()
        rclpy.try_shutdown()
