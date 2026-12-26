# lidar_odometry

ROS 2 Humble node for lidar-only odometry with [KISS-ICP](https://github.com/PRBonn/kiss-icp)
(Vizzo et al., RA-L 2023). It is a second, independent estimate of the vehicle's own motion,
to be fused with the radar + IMU ego motion of `tracking` (`ego.py`): those two fail in
different situations (see [Fusion](#fusion)).

```
/velodyne/points_raw ──► lidar_odometry ──► /lidar_odometry/odom       (nav_msgs/Odometry)
                                            /lidar_odometry/path       (nav_msgs/Path, RViz)
                                            /lidar_odometry/keypoints  (optional, RViz)
                                            TF lidar_odom -> velodyne  (optional)
```

KISS-ICP registers each scan against a local voxel map of the earlier scans (point-to-point ICP
with a robust kernel and an adaptive correspondence threshold). It uses no IMU, no wheel
odometry and no tuning per environment.

## Run

Needs the bag playing `/velodyne/points_raw`. `scripts/tmux.sh` starts it (pane 5). It
subscribes once the cloud has a publisher (reliable QoS if that publisher is, see
`qos_reliability`), so the first 1 - 2 s of a bag can pass before it starts.

```bash
ros2 launch lidar_odometry lidar_odometry.launch.py
ros2 launch lidar_odometry lidar_odometry.launch.py stamp_offset:=0.0   # studentProject3, 4
```

Stop it with Ctrl+C: it prints a summary (scans, scans not used and why, map restarts,
distance driven, end pose).

In RViz: add `Path` on `/lidar_odometry/path` and `Odometry` on `/lidar_odometry/odom` with
fixed frame `lidar_odom`. To see it next to tracking's radar/IMU trajectory (frame `odom`), which
also starts at the lidar's first pose:
`ros2 run tf2_ros static_transform_publisher --frame-id odom --child-frame-id lidar_odom`.

`kiss-icp` comes from pip (`docker/Dockerfile_amd64`; rebuild the image once).

## How it works

Every scan (10 Hz, 128 x 512, ~64,000 points):

1. **Clean**: non-returns (0, 0, 0 and NaN) removed; points closer than 2 m (the vehicle) and
   farther than 100 m dropped.
2. **Downsample**: voxel grid of 0.25 m into the map, 0.75 m for registration (~11,000 points).
3. **Register** against the local map, starting from the last pose moved on by the last
   velocity for the real time since the last scan (a dropped scan does not throw it off).
4. **Check** the result (below). A scan that passes enters the map; its velocity is the motion
   since the last good scan (SE(3) log / time).

The steps of KISS-ICP's `register_frame` are run in `odometry.py` instead of calling it, because
it uses one motion both for deskewing and for the initial guess, which only works if no scan was
dropped.

### Checks against sudden changes

The radar/IMU ego motion goes wrong when its input jumps. This node checks every registration
and does not pass on one that cannot be right:

| Check | Default | Catches |
|---|---|---|
| registration points | >= 500 | sensor blocked, scan mostly missing |
| overlap with the last good scan after alignment | >= 70 % | ICP stuck in a wrong minimum |
| speed | <= 20 m/s | jumps |
| yaw rate | <= 1.5 rad/s | jumps |
| change of velocity since the last good scan | <= 15 m/s^2 x time + 0.5 m/s | jumps |

- Below 90 % overlap, or after a failed check, the scan is **registered again** with a wide
  correspondence threshold (6 m instead of a few dm). That finds the pose after a sudden change
  of motion that the adapted threshold cannot reach, and it shows a jump that the first
  registration hid by sticking near the guess.
- If it still fails, it is registered **scan to scan**, against the last scan alone. After an
  abrupt change of yaw rate the constant-velocity guess is wrong by a few degrees per scan, and
  the map guess gets worse with every scan not used; the last scan is always only 0.1 s away.
  Without this step, an abrupt yaw reversal with a few dropped scans got the odometry lost
  (ended 41 deg off); with it, the same run ends on the true pose.
- A scan that fails all of them is **not used**: the pose is predicted with the last good velocity, the scan
  stays out of the map (so it cannot spoil the next ones), and it is published with variance
  1e6. The next scan is checked against the last good pose, so the odometry locks on again at
  once when a registration is plausible.
- After 1 s without a usable scan the **map is restarted** at the predicted pose, so it cannot
  stay lost.

Overlap is the share of registration points within 1 m of a point of the last good scan. On
this sensor's frames it is 98 - 99 % when driving and >= 90 % in hard turns.

### Deskewing: off by default

A scan takes 0.1 s, so when driving its points are seen from slightly different places.
Deskewing removes that, using the column of the organized cloud as the time of each point
(`scan_time: column`; column 0 is behind the vehicle, the sensor turns clockwise, checked on the
recorded frames). KISS-ICP deskews scan k with the velocity of scan k - 1, so an error feeds
back: on simulated drives it rang for ~3 s after every quick change of yaw rate, and was worse
than no deskewing in every manoeuvring test (speed error rms 0.3 - 1.4 m/s against 0.13 - 0.33).
It only helps at constant motion, where not deskewing leaves a small bias (+0.02 m/s and
+0.0006 rad/s at 5 m/s and 0.2 rad/s: 0.25 m and 0.4 deg over 60 m). At the speeds of the
studentProject bags (<= 3 m/s) the bias is smaller still. `scan_time: column` turns it on.

## Output

`/lidar_odometry/odom` (`nav_msgs/Odometry`), one per scan:

- `header.frame_id`: `lidar_odom`, the lidar's pose at the first scan; `child_frame_id`: the
  cloud's frame (`velodyne`)
- `header.stamp`: lidar header stamp + `stamp_offset` (the same as lidar_preprocessing's, so on
  the clock of `/processed/lidar` and the fused detections) + 0.05 s (the middle of the sweep;
  the last point's time when deskewing)
- `pose`: 6-DoF pose of the lidar in `lidar_odom`
- `twist`: velocity of the lidar origin (`linear`) and angular velocity (`angular`), **in the
  lidar frame**, the mean over the time since the last good scan (normally 0.1 s): it belongs
  half a scan before the stamp. This is what `tracking`'s `EgoMotion` takes from the radar
  (speed) and the IMU (yaw rate).
- `twist.covariance`: diagonal, from `covariance.linear_std` (0.2 m/s) and `angular_std`
  (0.01 rad/s); x (missing overlap / 10 %)^2 below 90 % overlap; 1e6 for scans not used.
  `pose.covariance` is the random walk of the twist noise (lidar odometry drifts, it does not
  know its absolute error).

## Parameters

All in `config/lidar_odometry.yaml`.

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `/velodyne/points_raw` | raw cloud (all beams, organized; not `/processed/lidar`) |
| `odom_topic`, `path_topic`, `keypoints_topic` | `/lidar_odometry/...` | outputs |
| `odom_frame`, `child_frame` | `lidar_odom`, `''` | `''` = the cloud's frame |
| `publish_tf` | `false` | `lidar_odom -> velodyne`; off because tracking publishes `odom -> velodyne` and a frame has one parent |
| `publish_keypoints` | `false` | registered points in `lidar_odom`, to check the alignment in RViz |
| `qos_reliability` | `auto` | `auto` (reliable if the cloud's publisher is), `reliable` or `best_effort`; best effort lost 2 of 10 scans per second with `ros2 bag play` |
| `stamp_offset` | `1775644925.355` | [s] as lidar_preprocessing; `0.0` for studentProject3, 4 |
| `scan_time` | `none` | deskewing: `none`, `column` or `field` (per-point time `time_field` x `time_scale`) |
| `scan_period` | `0.1` | [s] |
| `kiss.max_range`, `kiss.min_range` | `100`, `2` | [m] |
| `kiss.voxel_size` | `0.5` | [m]; `1.0` halves the time and doubles the noise |
| `kiss.initial_threshold`, `kiss.min_motion_th` | `2.0`, `0.1` | [m] KISS-ICP adaptive threshold |
| `kiss.max_num_iterations`, `kiss.convergence_criterion`, `kiss.max_num_threads` | `100`, `1e-4`, `0` (all cores) | ICP (KISS-ICP's default is 500) |
| `checks.min_points` | `500` | |
| `checks.max_speed`, `checks.max_yaw_rate` | `20`, `1.5` | [m/s], [rad/s] |
| `checks.max_accel`, `checks.accel_margin` | `15`, `0.5` | [m/s^2], [m/s] |
| `checks.retry_overlap`, `checks.min_overlap` | `0.9`, `0.7` | register again below / not used below |
| `checks.retry_iterations` | `50` | ICP iterations of the second registration |
| `checks.overlap_distance` | `0` | [m]; `0` = 2 x voxel size |
| `checks.max_lost_time` | `1.0` | [s] then the map is restarted |
| `covariance.linear_std`, `angular_std`, `reject_variance` | `0.2`, `0.01`, `1e6` | |

## Results

There is no ground truth in the bags, and the only lidar recording outside them (the 236 frames
of `centerpoint_nuscenes_dataset`) is from a vehicle standing still. So the numbers below come
from those real frames with known motion added: every frame's points are the world, and the
sensor drives through it on a given trajectory, each column seen from the pose at its own firing
time (so the scans are distorted as when driving). Each scene is re-observed at the same sample
positions, so registration is easier than on a real drive: treat these as upper bounds on
accuracy, and as checks of the logic.

| Case (default settings) | Speed error | Yaw rate error | End pose error |
|---|---|---|---|
| Standing still, 12 s (real frames) | std 0.009 m/s | std 0.0001 rad/s | 0.2 cm |
| 5 m/s, 0.2 rad/s, 12 s (60 m, 136 deg) | +0.021 +- 0.014 m/s | +0.0006 +- 0.0002 rad/s | 0.25 m, 0.4 deg |
| 15 s stress drives*, yaw rate changes in 0.3 s | rms 0.15 - 0.20 m/s | rms 0.005 - 0.016 rad/s | < 0.01 m, < 0.01 deg |
| same, yaw rate changes at once | rms 0.08 - 0.09 m/s | rms 0.015 - 0.026 rad/s | <= 0.55 m, 1.0 deg |
| ROS end to end: node + `ros2 bag play` of a stress drive, 3 runs | rms 0.20 - 0.21 m/s | rms 0.016 - 0.017 rad/s | <= 0.01 m, < 0.01 deg |

\* Two drives of 36 and 47 m: standing, 0 -> 4 or 6 m/s (up to 8 m/s^2), turns at 0.4 - 0.6
rad/s (one a reversal 0.6 -> -0.6 rad/s), an emergency stop at 8 m/s^2, with 3 dropped scans,
a blocked sensor (45 or 0 points), a scan seen 3 m to the side and one turned 15 deg. Only the
injected faults were not used (no good scan was rejected), the odometry locked on again at the
next scan, distance driven 36.1 - 36.3 / 47.2 m against 36.0 / 47.2 m. The large single errors
(rms above) are the scans right at an abrupt change.

Time per scan (8 cores, WSL, no other load): median 40 - 45 ms at voxel 0.5 m (~20 ms less at
1.0 m), mostly ICP (~5 ms per iteration, 10 - 20 iterations); at most 0.4 s for a scan that
does not converge (`max_num_iterations` 100; KISS-ICP's default of 500 took up to 1.5 s), up
to 0.6 s for one registered three times. The input queue (depth 20) holds the scans that arrive
meanwhile, so they are late, not lost.

## Fusion

What each source is good and bad at, which is what a fusion filter (e.g. an EKF on
`x, y, yaw, v, yaw rate, gyro bias`) can use:

| | radar + IMU (`tracking/ego.py`) | lidar odometry (this) |
|---|---|---|
| Speed | Doppler: direct, no drift; wrong with few or moving radar targets | from registration; drifts slowly with distance |
| Yaw rate | gyro: fast, smooth; constant offset (learned only while standing) | no offset; noisier per scan |
| Fails | jumps in the radar's ego velocity | featureless or corridor-like places (long smooth walls leave the motion along them unseen), many moving objects, sensor blocked |
| Says when it fails | no | yes: covariance (overlap, checks) |

The lidar's yaw rate has no offset, so a filter can estimate the gyro offset while driving too,
not only while standing; and the gyro bridges scans the lidar does not use.

For `tracking`, `ego.source: lidar` uses this odometry alone (speed and yaw rate from the
twist), to compare it with `radar_imu` on the same bag.

## Tests

No ROS needed, kiss-icp for the registration tests:

```bash
python3 -m pytest ws/src/lidar_odometry/test
```

`test_odometry.py`: SE(3) exp/log, column times, straight drive, turning, dropped scans keep the
velocity, a blocked sensor is not used and the odometry recovers, a jump (1 m and 5 m sideways)
is not used and leaves no trace, a lasting change of view (the mount turned 90 deg) is followed
after one scan, 1.5 s of noise restarts the map and it locks on again, deskewing removes the
bias at constant motion, time must go forward. The scene is a synthetic street
(ground, separate buildings, posts, parked boxes).

## Limits and next steps

- **Check on real bags.** The defaults (overlap thresholds, covariances) come from simulated
  motion on real frames. First step: run on studentProject4 and compare with `radar_imu`
  (speed and heading; the 2D ICP check in tracking's README said the vehicle turns +8 and
  -6 deg and ends pointing the way it started).
- A single scan registered 2 - 3 m off, with ICP stuck near the guess, can have 78 - 80 %
  overlap in the synthetic street: above `min_overlap`, so it is used (with ~5x the variance).
  A higher `min_overlap` catches it, but stops the odometry for a moment after abrupt yaw
  reversals (overlap ~85 %).
- Corridors (two long smooth walls) leave the motion along them unconstrained; the overlap stays
  high, so the checks do not see it. The radar's Doppler speed is the right source there.
  A degeneracy measure (eigenvalues of a point-to-plane Hessian) would show it.
- FAST-LIO (lidar + IMU, iterated EKF) would be more accurate in fast manoeuvres, but it uses the
  same IMU as `radar_imu`, so its errors are not independent of it; it is a C++ package to add
  to the image.
