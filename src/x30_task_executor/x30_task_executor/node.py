"""Turn robot/goals, robot/cancel and robot/teach into Nav2 actions on the simulated robot."""

import copy
import rclpy
from geometry_msgs.msg import PoseStamped
from robot_task_handler.commands import Goal, Teach, Wait, parse_command
from rob7_msgs.msg import CustomTeach, GoalArray
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from robot_task_handler import places
from .mapgeom import MapGeometry
from .goal_queue import GoalQueue


class TaskExecutor(Node):
    def __init__(self, **kwargs):
        super().__init__('x30_task_executor', **kwargs)
        self.declare_parameter('goals_topic', 'robot/goals')
        self.declare_parameter('cancel_topic', 'robot/cancel')
        self.declare_parameter('teach_topic', 'robot/teach')
        self.declare_parameter('status_topic', 'robot/status')
        self.declare_parameter('tasks_topic', 'robot/tasks')
        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('teach_max_pose_age', 1.0)
        # Same file the voice manager reads; teach requests edit it.
        self.declare_parameter('map_file', '')
        # Waypoints made with Map/Labeling.py are image pixels. With a map yaml they are converted to metres
        # for Nav2, and taught places are stored back as pixels. Without one, coordinates are taken as metres.
        self.declare_parameter('map_yaml', '')
        yaml_path = self.get_parameter('map_yaml').value
        self.geometry = MapGeometry(yaml_path) if yaml_path else None

        self.queue = GoalQueue()
        self._goal_handle = None
        self._cancelling = False
        self._cancel_sent = False
        self._replacing = False
        self._wait_timer = None
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.status = self.create_publisher(String, self.get_parameter('status_topic').value, 10)
        self.create_subscription(GoalArray, self.get_parameter('goals_topic').value, self.on_goals, 10)
        self.create_subscription(String, self.get_parameter('cancel_topic').value, self.on_cancel, 10)
        self.create_subscription(CustomTeach, self.get_parameter('teach_topic').value, self.on_teach, 10)
        self.create_subscription(String, self.get_parameter('tasks_topic').value, self.on_tasks, 10)
        self.get_logger().info('Task executor ready; waiting for goals')

    def report(self, text):
        self.get_logger().info(text)
        self.status.publish(String(data=text))

    # --- goals -------------------------------------------------------------------------
    def on_goals(self, array):
        goals = [(g.goalid, g.goal) for g in array.goals]
        self._replace(goals)

    def on_tasks(self, message):
        try:
            tasks = parse_command(message.data)
            if not isinstance(tasks, list):
                raise ValueError('robot/tasks requires a task list')
        except (ValueError, RecursionError) as exc:
            self.report(f'Rejected task sequence: {exc}')
            return
        self._replace([(task.goal_id if isinstance(task, Goal) else
                        task.place_id if isinstance(task, Teach) else 'wait', task) for task in tasks])

    def _replace(self, goals):
        interrupt = self.queue.replace(goals)
        self.report(f'Received {len(goals)} goal(s): {[g[0] for g in goals]}')
        if interrupt:
            self._replacing = True
            self._cancel_active()  # the result callback then starts the new queue
        else:
            self._send_next()

    def _send_next(self):
        if self._goal_handle is not None or self._wait_timer is not None:
            return
        # Teach tasks are synchronous file updates. Avoid recursion for long sequences.
        while True:
            goal = self.queue.next()
            if goal is None:
                return
            goal_id, task = goal
            if not isinstance(task, Teach):
                break
            message = CustomTeach(action=CustomTeach.TEACH if task.add else CustomTeach.REMOVE,
                                  place_id=task.place_id, description=task.description)
            if not self.on_teach(message):
                self.queue.pending.clear()
                self.queue.finish()
                return
            self.queue.finish()
        if isinstance(task, Wait):
            self.report(f'Waiting {task.duration_seconds:g} seconds')
            self._wait_timer = self.create_timer(task.duration_seconds, self._wait_done)
            return
        if isinstance(task, Goal):
            pose = PoseStamped()
            pose.header.frame_id = self.get_parameter('map_frame').value
            pose.pose.position.x, pose.pose.position.y = task.x, task.y
            pose.pose.orientation.w = 1.0
        else:
            pose = copy.deepcopy(task)
        if not self.nav.wait_for_server(timeout_sec=2.0):
            self.report(f'Nav2 navigate_to_pose is not available; dropping goal {goal_id}')
            self.queue.finish()
            self.queue.pending.clear()
            return
        pose.header.stamp = Time().to_msg()  # latest transform instead of the publish time
        try:
            units = 'pixels' if self.geometry else 'metres'
            map_file = self.get_parameter('map_file').value
            if map_file:
                units = places.waypoint_units(map_file, goal_id, pose.pose.position.x,
                                              pose.pose.position.y, units)
            if units == 'pixels' and self.geometry is None:
                raise ValueError('pixel waypoints require map_yaml')
            if units == 'pixels':
                pose.pose.position.x, pose.pose.position.y = self.geometry.pixel_to_world(
                    pose.pose.position.x, pose.pose.position.y)
        except (OSError, ValueError) as exc:
            self.report(f'Rejected waypoint {goal_id}: {exc}')
            self.queue.pending.clear()
            self.queue.finish()
            return
        request = NavigateToPose.Goal()
        request.pose = pose
        self.report(f'Navigating to {goal_id}')
        self.nav.send_goal_async(request).add_done_callback(self._on_accepted)

    def _wait_done(self):
        self.destroy_timer(self._wait_timer)
        self._wait_timer = None
        self.report('Wait finished')
        self._finished()

    def _on_accepted(self, future):
        try:
            handle = future.result()
        except Exception as exc:
            self.report(f'Nav2 goal request failed: {exc}')
            if not self._replacing:
                self.queue.pending.clear()
            self._finished()
            return
        if not handle.accepted:
            self.report(f'Nav2 rejected goal {self.queue.active[0]}')
            if not self._replacing:
                self.queue.pending.clear()
            self._finished()
            return
        self._goal_handle = handle
        handle.get_result_async().add_done_callback(self._on_result)
        if self._cancelling:
            self._cancel_active()

    def _on_result(self, future):
        try:
            status = future.result().status
        except Exception as exc:
            self.report(f'Nav2 result failed: {exc}')
            status = 6
        goal_id = self.queue.active[0] if self.queue.active else '?'
        # 4 = succeeded, 5 = canceled, 6 = aborted (action_msgs/GoalStatus)
        self.report({4: f'Reached {goal_id}', 5: f'Cancelled {goal_id}'}.get(
            status, f'Navigation to {goal_id} failed (status {status})'))
        if status != 4 and not self._replacing and not (status == 5 and self._cancelling):
            self.queue.pending.clear()  # do not continue a route past a failed leg
        self._finished()

    def _finished(self):
        self._goal_handle = None
        self._cancelling = False
        self._cancel_sent = False
        self._replacing = False
        self.queue.finish()
        self._send_next()

    def _cancel_active(self):
        self._cancelling = True
        if self._wait_timer is not None:
            self.destroy_timer(self._wait_timer)
            self._wait_timer = None
            self.report('Wait cancelled')
            self._finished()
            return
        if self._goal_handle is None:
            self._cancelling = True  # goal still being accepted; cancel as soon as it is
            return
        if not self._cancel_sent:
            self._cancel_sent = True
            self._goal_handle.cancel_goal_async().add_done_callback(self._on_cancel_response)

    def _on_cancel_response(self, future):
        try:
            if not future.result().goals_canceling:
                self.report('Nav2 did not accept cancellation; waiting for the active result')
        except Exception as exc:
            self.report(f'Nav2 cancellation failed: {exc}; waiting for the active result')

    # --- cancel ------------------------------------------------------------------------
    def on_cancel(self, message):
        # Model Cancel interrupts the entire route, rather than allowing later stops to restart it.
        removed, cancel_active = self.queue.cancel('')
        self.report(f'Cancel {message.data or "all"}: removed {removed} queued goal(s)'
                    f'{", cancelling the active goal" if cancel_active else ""}')
        if cancel_active:
            self._cancel_active()

    # --- teach -------------------------------------------------------------------------
    def on_teach(self, message):
        map_file = self.get_parameter('map_file').value
        if not map_file:
            self.report('Teach ignored: the map_file parameter is not set')
            return False
        try:
            if message.action == CustomTeach.TEACH:
                x, y = self._robot_position()
                if self.geometry:
                    x, y = self.geometry.world_to_pixel(x, y)
                places.add_place(map_file, message.place_id, message.description, x, y,
                                 units='pixels' if self.geometry else 'metres')
                self.report(f'Taught place {message.place_id} at ({x}, {y})')
            elif message.action == CustomTeach.REMOVE:
                count = places.remove_place(map_file, message.place_id)
                self.report(f'Removed {count} place(s) named {message.place_id}')
            else:
                raise ValueError('unknown teach action')
            return True
        except (TransformException, OSError, ValueError) as exc:
            self.report(f'Teach failed: {exc}')
            return False

    def _robot_position(self):
        transform = self.tf_buffer.lookup_transform(
            self.get_parameter('map_frame').value, self.get_parameter('base_frame').value, Time())
        age = (self.get_clock().now() - Time.from_msg(transform.header.stamp)).nanoseconds * 1e-9
        if age < 0 or age > self.get_parameter('teach_max_pose_age').value:
            raise ValueError('robot map pose is stale; wait for localization before teaching')
        return transform.transform.translation.x, transform.transform.translation.y


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = TaskExecutor()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
