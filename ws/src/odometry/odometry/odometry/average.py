"""Average of two odometry twists, integrated into one pose (numpy only, no ROS).

The twists (velocity of the lidar origin vx, vy and yaw rate wz, in the lidar frame) of a
primary source (radar + IMU, 20 Hz) and a secondary source (FAST-LIO, 10 Hz) are averaged at the
primary's times: the secondary is interpolated linearly between its two samples around each
time. A primary time is output once the secondary has a sample at or after it; primary times
before the secondary's first sample are skipped. There are no checks: if a source stops, the
output stops.
"""

from collections import deque

import numpy as np


class TwistAverage:
    def __init__(self, history=2.0):
        self._history = history                 # [s] samples kept
        self._primary = deque()                 # (t, v[3], var[3]) not output yet
        self._secondary = deque()               # (t, v[3], var[3])
        self.skipped = 0                        # primary times without a secondary around them

    def reset(self):
        self._primary.clear()
        self._secondary.clear()

    def add_primary(self, t, v, var):
        self._primary.append((t, np.asarray(v, float), np.asarray(var, float)))
        while self._primary and self._primary[0][0] < t - self._history:
            self._primary.popleft()             # the secondary stopped: the output stops

    def add_secondary(self, t, v, var):
        self._secondary.append((t, np.asarray(v, float), np.asarray(var, float)))
        while len(self._secondary) > 2 and self._secondary[1][0] < t - self._history:
            self._secondary.popleft()

    def ready(self):
        """[(t, mean twist[3], variance[3])] for the primary times that can be averaged now."""
        out = []
        while self._primary and self._secondary:
            t, v, var = self._primary[0]
            if t > self._secondary[-1][0]:
                break                           # wait for the secondary to pass t
            self._primary.popleft()
            if t < self._secondary[0][0]:
                self.skipped += 1
                continue
            v2, var2 = self._secondary_at(t)
            # mean of two: variance (var1 + var2) / 4
            out.append((t, (v + v2) / 2, (var + var2) / 4))
        return out

    def _secondary_at(self, t):
        s = self._secondary
        for (t0, v0, var0), (t1, v1, var1) in zip(s, list(s)[1:]):
            if t0 <= t <= t1:
                a = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                return v0 + a * (v1 - v0), np.maximum(var0, var1)
        return s[-1][1], s[-1][2]               # t is the last sample's time


class PoseIntegrator:
    """2D pose (x, y, yaw) from twists in the body frame, starting at 0."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.t = None
        self.x = self.y = self.yaw = 0.0
        self.distance = 0.0

    def step(self, t, vx, vy, wz):
        """Move with the twist (vx, vy, wz) from the last time to t (yaw at the midpoint)."""
        if self.t is not None and t > self.t:
            dt = t - self.t
            yaw_mid = self.yaw + 0.5 * wz * dt
            c, s = np.cos(yaw_mid), np.sin(yaw_mid)
            self.x += (c * vx - s * vy) * dt
            self.y += (s * vx + c * vy) * dt
            self.yaw = float(np.arctan2(np.sin(self.yaw + wz * dt), np.cos(self.yaw + wz * dt)))
            self.distance += float(np.hypot(vx, vy)) * dt
        self.t = t
        return self.x, self.y, self.yaw
