"""Frontier exploration on the live occupancy map: drive to free space bordering unknown space that is cheap to reach and large.

Goals go out as one-goal /robot/goals messages (x30_task_executor / reach_module execute them). A goal is replaced as soon as the lidar
has mapped its surroundings. It is blacklisted when the robot gets within reach_m of it, stops moving for stuck_s, or after timeout_s.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


def travel_distance(passable, start):
    """Path length in cells from start to every passable cell (8-connected); inf where there is no way through."""
    height, width = passable.shape
    index = np.full(passable.shape, -1, np.int32)
    count = int(passable.sum())
    index[passable] = np.arange(count, dtype=np.int32)
    rows, cols, steps = [], [], []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = index[:height - di, max(0, -dj):width - max(0, dj)]
        b = index[di:, max(0, dj):width + min(0, dj)]
        joined = (a >= 0) & (b >= 0)
        rows.append(a[joined])
        cols.append(b[joined])
        steps.append(np.full(len(rows[-1]), math.hypot(di, dj)))
    graph = coo_matrix((np.concatenate(steps), (np.concatenate(rows), np.concatenate(cols))), shape=(count, count)).tocsr()
    distance = np.full(passable.shape, np.inf)
    distance[passable] = dijkstra(graph, directed=False, indices=index[start])
    return distance


def pick_frontier(grid, resolution, origin, robot, blacklist, min_cells=8, clearance_m=0.3, blacklist_m=1.0, min_dist=1.5,
                  passage_m=0.0, heading=None):
    """grid: 2D int array (0 free, 100 occupied, -1 unknown), row = y. Returns (x, y) in the map frame, or None when nothing is left."""
    free = grid == 0
    unknown = grid < 0
    near_unknown = ndimage.binary_dilation(unknown, structure=ndimage.generate_binary_structure(2, 1)) & free
    clearance = ndimage.distance_transform_edt(grid < 50) * resolution       # distance to the nearest occupied cell
    frontier = near_unknown & (clearance >= clearance_m)
    ri, rj = int((robot[1] - origin[1]) / resolution), int((robot[0] - origin[0]) / resolution)
    passable = free & (clearance >= passage_m)                              # gaps narrower than the body are not a way through
    cells = np.argwhere(passable)
    if not (0 <= ri < grid.shape[0] and 0 <= rj < grid.shape[1]) or not len(cells):
        return None
    away = np.hypot(cells[:, 0] - ri, cells[:, 1] - rj)
    if away.min() * resolution > 0.6:                                       # beside a wall the robot's own cell is not passable
        return None
    travel = travel_distance(passable, tuple(cells[np.argmin(away)])) * resolution
    frontier &= np.isfinite(travel)
    labels, count = ndimage.label(frontier, structure=np.ones((3, 3)))
    best, best_cost = None, math.inf
    for k in range(1, count + 1):
        cells = np.argwhere(labels == k)
        if len(cells) < min_cells:
            continue
        i, j = cells[np.argmin(np.hypot(cells[:, 0] - cells.mean(0)[0], cells[:, 1] - cells.mean(0)[1]))]
        x, y = origin[0] + (j + .5) * resolution, origin[1] + (i + .5) * resolution
        if math.hypot(x - robot[0], y - robot[1]) < min_dist:  # blind spots right beside the robot are not worth a trip
            continue
        if any(math.hypot(x - bx, y - by) < blacklist_m for bx, by in blacklist):
            continue
        cost = travel[i, j] - 0.5 * min(len(cells) * resolution, 6.0)       # short way and large opening first
        if heading is not None:                                             # about 1 m penalty per radian of turning
            turn = math.atan2(y - robot[1], x - robot[0]) - heading
            cost += abs(math.atan2(math.sin(turn), math.cos(turn)))
        if cost < best_cost:
            best, best_cost = (x, y), cost
    return best


def still_unknown(grid, resolution, origin, spot, radius_m=0.6, min_cells=8):
    """True while enough unknown cells remain around a goal to be worth the trip."""
    i, j = int((spot[1] - origin[1]) / resolution), int((spot[0] - origin[0]) / resolution)
    r = int(radius_m / resolution)
    return int((grid[max(0, i - r):max(0, i + r + 1), max(0, j - r):max(0, j + r + 1)] < 0).sum()) >= min_cells


def main():
    import rclpy
    from nav_msgs.msg import OccupancyGrid, Odometry
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rob7_msgs.msg import CustomGoal, GoalArray

    class Explorer(Node):
        def __init__(self):
            super().__init__('frontier_explorer')
            # both clearances must exceed the footprint's half-width (0.22) or Nav2 cannot plan there
            for name, value in (('reach_m', 1.0), ('timeout_s', 60.0), ('stuck_s', 8.0), ('min_cells', 12), ('clearance_m', 0.4),
                                ('passage_m', 0.3)):
                self.declare_parameter(name, value)
            self.pub = self.create_publisher(GoalArray, '/robot/goals', 10)
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(OccupancyGrid, '/map', lambda m: setattr(self, 'map', m), latched)
            self.create_subscription(Odometry, '/odom', self.on_odom, 10)
            self.map = self.robot = self.goal = self.heading = self.moved = None
            self.blacklist, self.idle = [], False
            self.create_timer(1.0, self.tick)

        def on_odom(self, m):
            q = m.pose.pose.orientation
            self.robot = (m.pose.pose.position.x, m.pose.pose.position.y)
            self.heading = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))

        def now(self):
            return self.get_clock().now().nanoseconds * 1e-9

        def tick(self):
            if self.map is None or self.robot is None:
                return
            p = self.get_parameter
            m = self.map
            grid = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
            origin = (m.info.origin.position.x, m.info.origin.position.y)
            if self.goal:
                gx, gy, t = self.goal
                if math.dist(self.robot, self.moved[:2]) > 0.3:
                    self.moved = (*self.robot, self.now())
                give_up = (math.dist(self.robot, (gx, gy)) <= p('reach_m').value or self.now() - t >= p('timeout_s').value
                           or self.now() - self.moved[2] >= p('stuck_s').value)
                if not give_up and still_unknown(grid, m.info.resolution, origin, (gx, gy)):
                    return
                if give_up:
                    self.blacklist.append((gx, gy))
                self.goal = None
            spot = pick_frontier(grid, m.info.resolution, origin, self.robot, self.blacklist, p('min_cells').value,
                                 p('clearance_m').value, passage_m=p('passage_m').value, heading=self.heading)
            if spot is None:  # keep looking: the map still grows while the last goal finishes
                if not self.idle:
                    self.idle = True
                    self.get_logger().info(f'no reachable frontier left ({len(self.blacklist)} visited or given up)')
                return
            self.idle = False
            yaw = math.atan2(spot[1] - self.robot[1], spot[0] - self.robot[0])
            goal = CustomGoal(goalid='explore', wait_time=0)
            goal.goal.header.frame_id = m.header.frame_id
            goal.goal.pose.position.x, goal.goal.pose.position.y = spot
            goal.goal.pose.orientation.z, goal.goal.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            self.pub.publish(GoalArray(header=goal.goal.header, goals=[goal]))
            self.goal = (*spot, self.now())
            self.moved = (*self.robot, self.now())
            self.get_logger().info(f'frontier goal ({spot[0]:.1f}, {spot[1]:.1f}), {len(self.blacklist)} visited')

    rclpy.init()
    rclpy.spin(Explorer())


if __name__ == '__main__':
    main()
