"""Ego motion of the lidar frame in a fixed world frame (numpy only, no ROS).

Used by radar_imu_node (the radar + IMU odometry) and by the tracking node (ego.source
radar_imu, twist or odometry).

The pose ``(x, y, yaw)`` of the lidar origin in the world frame ('odom', which starts where
the lidar is at the first frame) is integrated from

* a velocity: the radar's own velocity from radar_preprocessing (/radar/ego_velocity), moved
  to the lidar origin, or the vehicle's odometry (/sd_current_twist), and
* a yaw rate: the IMU gyroscope's z axis, or the odometry.

The gyroscope reads a small constant offset (-0.011 to -0.016 rad/s on the studentProject bags,
up to 9 degrees of drift in 10 s). It is the mean gyro reading over all the time the vehicle
stood still, and is subtracted.
"""

from collections import deque

import numpy as np


def lidar_origin_velocity(v_sensor, rotation, position, yaw_rate):
    """Velocity of the lidar origin from the velocity of a sensor mounted on the vehicle.

    :param v_sensor: (vx, vy) of the sensor, in the sensor frame
    :param rotation: 2x2 rotation sensor -> lidar frame
    :param position: (x, y) of the sensor in the lidar frame
    :param yaw_rate: [rad/s] of the vehicle
    A sensor ahead of the lidar also moves sideways when the vehicle turns
    (v_sensor = v_lidar + yaw_rate x position); that part is removed.
    """
    v = np.asarray(rotation) @ np.asarray(v_sensor, float)
    return v - yaw_rate * np.array([-position[1], position[0]])


class EgoMotion:
    def __init__(self, delay=0.0, stationary_speed=0.05, bias_time_constant=60.0,
                 gyro_bias=0.0, estimate_bias=True, step=0.01, history=20.0):
        """
        :param delay: [s] velocity messages are stamped this much after the moment they show
        :param stationary_speed: [m/s] below this the vehicle counts as standing still
        :param bias_time_constant: [s] the gyro offset is the mean over all standstill time up
            to this long, then a running average over this time (for slow drift)
        :param gyro_bias: [rad/s] starting value of the gyro offset
        :param estimate_bias: False for yaw rates without offset (odometry)
        :param step: [s] integration step
        :param history: [s] of samples kept
        """
        self.delay, self.stationary_speed = delay, stationary_speed
        self.bias_tau, self.bias = bias_time_constant, gyro_bias
        self.estimate_bias = estimate_bias
        self.step, self.history = step, history
        self.rotation, self.position = np.eye(2), np.zeros(2)   # velocity sensor mounting
        self._velocities = deque()      # (t, vx, vy) of the sensor, in the sensor frame
        self._yaw_rates = deque()       # (t, yaw rate with the offset removed)
        self._last_gyro_t = None
        self._still_time = 0.0          # [s] of standstill used for the gyro offset
        self.pose = np.zeros(3)         # x, y, yaw of the lidar origin in the world frame
        self.t = None
        self.distance = 0.0             # [m] travelled

    @property
    def has_velocity(self):
        return bool(self._velocities)

    @property
    def last_yaw_rate_time(self):
        """[s] time of the newest yaw rate sample, None before the first."""
        return self._yaw_rates[-1][0] if self._yaw_rates else None

    def velocity_at(self, t):
        """Velocity (vx, vy) of the lidar origin in the lidar frame, and the yaw rate, at time t
        (samples interpolated, the nearest held outside them)."""
        w = float(self._interp(self._yaw_rates, [t], 1)[0, 0])
        v_sensor = self._interp(self._velocities, [t], 2)[0]
        return lidar_origin_velocity(v_sensor, self.rotation, self.position, w), w

    def set_mount(self, rotation, position):
        """Where the velocity sensor sits: 2x2 rotation sensor -> lidar, (x, y) in lidar."""
        self.rotation, self.position = np.asarray(rotation, float), np.asarray(position, float)

    def add_velocity(self, stamp, vx, vy):
        self._velocities.append((stamp - self.delay, vx, vy))
        self._trim(self._velocities)

    def add_yaw_rate(self, t, yaw_rate):
        corrected = yaw_rate
        if self.estimate_bias:
            if self._stationary(t):
                # A standing car cannot turn: what the gyro reads is its offset.
                if self._last_gyro_t is not None:
                    dt = t - self._last_gyro_t
                    self._still_time += dt
                    a = min(1.0, dt / min(self._still_time, self.bias_tau))
                    self.bias += a * (yaw_rate - self.bias)
                corrected = 0.0
            else:
                corrected = yaw_rate - self.bias
        self._last_gyro_t = t
        self._yaw_rates.append((t, corrected))
        self._trim(self._yaw_rates)

    def _stationary(self, t):
        if not self._velocities:
            return False
        t_v, vx, vy = self._velocities[-1]
        return abs(t - t_v) < 0.5 and np.hypot(vx, vy) < self.stationary_speed

    def _trim(self, samples):
        while samples and samples[-1][0] - samples[0][0] > self.history:
            samples.popleft()

    def pose_at(self, t):
        """Integrate up to time t and return the pose (x, y, yaw). Time never goes back."""
        if self.t is None:
            self.t = t
        if t > self.t:
            self._integrate(self.t, t)
            self.t = t
        return self.pose.copy()

    def _integrate(self, t0, t1):
        n = max(1, int(np.ceil((t1 - t0) / self.step)))
        dt = (t1 - t0) / n
        mids = t0 + dt * (np.arange(n) + 0.5)
        w = self._interp(self._yaw_rates, mids, 1)[:, 0]
        v_sensor = self._interp(self._velocities, mids, 2)
        x, y, yaw = self.pose
        for k in range(n):
            v = lidar_origin_velocity(v_sensor[k], self.rotation, self.position, w[k])
            heading = yaw + 0.5 * w[k] * dt            # midpoint rule
            c, s = np.cos(heading), np.sin(heading)
            x += (c * v[0] - s * v[1]) * dt
            y += (s * v[0] + c * v[1]) * dt
            yaw += w[k] * dt
            self.distance += np.hypot(*v) * dt
        self.pose = np.array([x, y, (yaw + np.pi) % (2 * np.pi) - np.pi])

    @staticmethod
    def _interp(samples, times, width):
        """Sample values at the given times (held constant outside); zeros if none."""
        if not samples:
            return np.zeros((len(times), width))
        data = np.array(samples)
        return np.stack([np.interp(times, data[:, 0], data[:, 1 + i]) for i in range(width)],
                        axis=1)


def to_world(pose, xy):
    """Points (N, 2) from the lidar frame into the world frame."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return np.asarray(xy) @ np.array([[c, s], [-s, c]]) + pose[:2]


def to_lidar(pose, xy):
    """Points (N, 2) from the world frame into the lidar frame."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return (np.asarray(xy) - pose[:2]) @ np.array([[c, -s], [s, c]])


def rotate(angle, vectors):
    """Rotate vectors (N, 2) by an angle (directions, velocities: no translation)."""
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray(vectors) @ np.array([[c, s], [-s, c]])
