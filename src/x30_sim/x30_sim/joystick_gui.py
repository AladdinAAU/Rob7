#!/usr/bin/env python3
# Migrated from VLA_X30/src/src/x30_teleop_bridge (MIT-licensed package).
"""
On-screen joystick that publishes geometry_msgs/Twist on /cmd_vel - the same
topic Nav2 and the real X30 velocity input use.

  left pad    drag: up/down = forward/back (vx), left/right = strafe (vy)
  right bar   drag: left/right = turn (wz)
  keyboard    W/S forward/back, A/D strafe, Q/E turn, SPACE = stop

Publishes only while an input is active, then one zero Twist on release, so it
doesn't fight Nav2 for /cmd_vel while idle.
"""
import tkinter as tk

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_srvs.srv import Trigger

# Full-stick speeds. Kinematic mode follows them (its limits in robot_sim.yaml are raised to match); legged mode clamps them to the
# controller's 0.4 / 0.3 / 0.5. Parameters vx_max, vy_max, wz_max override these.
VX_MAX = 1.0
VY_MAX = 0.5
WZ_MAX = 1.5

PAD = 200          # joystick pad size, px
BAR_W, BAR_H = 200, 50
KEY_SCALE = 0.75   # fraction of max speed for keyboard control


class JoystickNode(Node):
    def __init__(self):
        super().__init__('x30_joystick')
        self.declare_parameter('topic', '/cmd_vel')
        self.declare_parameter('publish_rate', 20.0)
        self.pub = self.create_publisher(Twist, self.get_parameter('topic').value, 10)
        self.rate = float(self.get_parameter('publish_rate').value)
        for name, default in (('vx_max', VX_MAX), ('vy_max', VY_MAX), ('wz_max', WZ_MAX)):
            self.declare_parameter(name, default)
        self.vx_max, self.vy_max, self.wz_max = (float(self.get_parameter(n).value) for n in ('vx_max', 'vy_max', 'wz_max'))
        self.recovery = self.create_client(Trigger, '/sim/recover_upright')

    def send(self, vx, vy, wz):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        self.pub.publish(msg)


class JoystickGui:
    def __init__(self, node: JoystickNode):
        self.node = node
        self.pad = (0.0, 0.0)   # normalized (-1..1): x right, y up
        self.bar = 0.0          # normalized, +1 = turn left (ccw)
        self.keys = set()
        self.was_active = False
        self.recovery_future = None
        self.recovery_message = ''

        self.root = tk.Tk()
        self.root.title('X30 joystick')
        self.root.resizable(False, False)

        frame = tk.Frame(self.root)
        frame.pack(padx=10, pady=10)
        self.pad_canvas = tk.Canvas(frame, width=PAD, height=PAD, bg='#222')
        self.pad_canvas.grid(row=0, column=0, padx=10)
        self.bar_canvas = tk.Canvas(frame, width=BAR_W, height=BAR_H, bg='#222')
        self.bar_canvas.grid(row=0, column=1, padx=10, sticky='s')
        self.label = tk.Label(self.root, text='', font=('monospace', 10))
        self.label.pack(pady=(0, 6))
        tk.Button(self.root, text='Recover upright (R)', command=self.recover).pack(pady=(0, 5))
        tk.Label(self.root, text='pad: move | bar: turn | WASD/QE | SPACE stop | R recover',
                 font=('monospace', 8)).pack(pady=(0, 8))

        for c, handler in ((self.pad_canvas, self._pad_event), (self.bar_canvas, self._bar_event)):
            c.bind('<Button-1>', handler)
            c.bind('<B1-Motion>', handler)
        self.pad_canvas.bind('<ButtonRelease-1>', lambda e: self._set_pad(0.0, 0.0))
        self.bar_canvas.bind('<ButtonRelease-1>', lambda e: self._set_bar(0.0))
        self.root.bind('<KeyPress>', self._key_down)
        self.root.bind('<KeyRelease>', self._key_up)
        self.root.bind('<FocusOut>', self._focus_out)
        self.root.protocol('WM_DELETE_WINDOW', self.close)

        self._draw()
        self.root.after(int(1000 / node.rate), self._tick)

    # --- input ---------------------------------------------------------------
    @staticmethod
    def _clamp(v):
        return max(-1.0, min(1.0, v))

    def _set_pad(self, x, y):
        self.pad = (self._clamp(x), self._clamp(y))
        self._draw()

    def _set_bar(self, v):
        self.bar = self._clamp(v)
        self._draw()

    def _pad_event(self, e):
        half = PAD / 2
        self._set_pad((e.x - half) / half, (half - e.y) / half)

    def _bar_event(self, e):
        half = BAR_W / 2
        self._set_bar((half - e.x) / half)  # drag left = turn left (+wz)

    def _key_down(self, e):
        k = e.keysym.lower()
        if k == 'r':
            self.recover()
        elif self.recovery_future is not None:
            return
        elif k == 'space':
            self.keys.clear()
            self._set_pad(0.0, 0.0)
            self._set_bar(0.0)
        else:
            self.keys.add(k)

    def _key_up(self, e):
        self.keys.discard(e.keysym.lower())

    def _focus_out(self, event):
        self.root.after_idle(self._stop_if_unfocused)

    def _stop_if_unfocused(self):
        if self.root.focus_displayof() is None:
            self.keys.clear()
            self._set_pad(0.0, 0.0)
            self._set_bar(0.0)
            self.node.send(0.0, 0.0, 0.0)
            self.was_active = False

    def _command(self):
        x, y = self.pad
        bar = self.bar
        k = self.keys
        x += KEY_SCALE * ((('d' in k) - ('a' in k)))
        y += KEY_SCALE * ((('w' in k) - ('s' in k)))
        bar += KEY_SCALE * ((('q' in k) - ('e' in k)))
        # pad x (right) = strafe right = negative vy in ROS (+y is left)
        return (self._clamp(y) * self.node.vx_max, -self._clamp(x) * self.node.vy_max, self._clamp(bar) * self.node.wz_max)

    # --- loop / drawing --------------------------------------------------------
    def recover(self):
        if self.recovery_future is not None:
            return
        self.keys.clear()
        self._set_pad(0., 0.)
        self._set_bar(0.)
        self.node.send(0., 0., 0.)
        if not self.node.recovery.service_is_ready():
            self.recovery_message = 'Recovery unavailable (kinematic simulation only)'
            return
        self.recovery_future = self.node.recovery.call_async(Trigger.Request())
        self.recovery_message = 'Recovering; movement stopped...'

    def _tick(self):
        if self.recovery_future is not None:
            self.node.send(0., 0., 0.)
            if self.recovery_future.done():
                try:
                    reply = self.recovery_future.result()
                    self.recovery_message = reply.message
                except Exception as error:
                    self.recovery_message = f'Recovery failed: {error}'
                self.recovery_future = None
        if self.recovery_future is not None:
            rclpy.spin_once(self.node, timeout_sec=0)
            self.label.config(text=self.recovery_message)
            self.root.after(int(1000 / self.node.rate), self._tick)
            return
        vx, vy, wz = self._command()
        active = any(abs(v) > 1e-3 for v in (vx, vy, wz))
        if active or self.was_active:
            self.node.send(vx, vy, wz)
        self.was_active = active
        self.label.config(text=self.recovery_message if self.recovery_message and not active
                          else f'vx {vx:+.2f}  vy {vy:+.2f}  wz {wz:+.2f}')
        rclpy.spin_once(self.node, timeout_sec=0)
        self.root.after(int(1000 / self.node.rate), self._tick)

    def _draw(self):
        c = self.pad_canvas
        c.delete('all')
        h = PAD / 2
        c.create_oval(4, 4, PAD - 4, PAD - 4, outline='#666')
        c.create_line(h, 4, h, PAD - 4, fill='#444')
        c.create_line(4, h, PAD - 4, h, fill='#444')
        sx, sy = h + self.pad[0] * (h - 14), h - self.pad[1] * (h - 14)
        c.create_oval(sx - 14, sy - 14, sx + 14, sy + 14, fill='#4ac', outline='')
        b = self.bar_canvas
        b.delete('all')
        bh = BAR_W / 2
        b.create_line(10, BAR_H / 2, BAR_W - 10, BAR_H / 2, fill='#666')
        bx = bh - self.bar * (bh - 14)
        b.create_oval(bx - 12, BAR_H / 2 - 12, bx + 12, BAR_H / 2 + 12, fill='#ca4', outline='')

    def close(self):
        self.node.send(0.0, 0.0, 0.0)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    rclpy.init()
    node = JoystickNode()
    try:
        JoystickGui(node).run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
