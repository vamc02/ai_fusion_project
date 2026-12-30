# odometry

Estimates the vehicle's motion (pose and velocity of the lidar) from radar + IMU and from
FAST-LIO, and publishes their average on `/ego/odom` for `tracking`.

```mermaid
flowchart LR
  egov(["/radar/ego_velocity"]) --> ri["radar_imu"]
  imu(["/velodyne/imu"]) --> ri
  raw(["/velodyne/points_raw"]) --> fl["fast_lio (C++)"]
  imu --> fl
  fl --> flo(["/fast_lio/odometry"]) --> fa["fast_lio_adapter"]
  ri --> ori(["/odometry/radar_imu<br/>+ /path"])
  fa --> ofl(["/odometry/fast_lio<br/>+ /path"])
  ori --> eo["ego_odometry<br/>average"]
  ofl --> eo
  eo --> ego(["/ego/odom<br/>+ /ego/path"])
  raw -.-> ki["kiss_icp<br/>off"]
  ki -.-> oki(["/odometry/kiss_icp<br/>+ /path, /keypoints"])
```

All odometry topics are `nav_msgs/Odometry` in the same form. KISS-ICP (dashed) is off by
default and kept for comparison.

| Source | Sensors | Method | Code |
|---|---|---|---|
| `radar_imu` | radar Doppler speed, gyro yaw rate | integration (`ego.py`, shared with `tracking`) | `odometry/radar_imu_node.py` |
| `kiss_icp` | lidar only | scan-to-map ICP, [KISS-ICP](https://github.com/PRBonn/kiss-icp) (Vizzo et al., RA-L 2023), with checks against jumps | `odometry/kiss_icp_odometry.py`, `kiss_icp_node.py` |
| `fast_lio` | lidar + IMU (accelerometer, gyro) | iterated EKF, [FAST-LIO2](https://github.com/hku-mars/FAST_LIO) (Xu et al., T-RO 2022) | `../fast_lio` (vendored, GPL-2.0, see its `VENDORED.md`), `odometry/fast_lio_adapter.py` |

`../livox_ros_driver2` holds only Livox's two message definitions: FAST-LIO does not build
without them, whatever the lidar. Do not install the real Livox driver next to it.

## Run

```bash
ros2 launch odometry odometry.launch.py                     # radar + IMU, FAST-LIO, /ego/odom
ros2 launch odometry odometry.launch.py stamp_offset:=0.0   # studentProject3, 4 (lidar on Unix time)
ros2 launch odometry odometry.launch.py kiss_icp:=true      # also KISS-ICP (true/false per source)
ros2 launch odometry fast_lio.launch.py                     # or one at a time (also radar_imu,
                                                            # kiss_icp .launch.py)
```

`scripts/tmux.sh` starts radar + IMU, FAST-LIO and the ego odometry (pane 5). KISS-ICP is not used in the
pipeline: it is kept for comparison and is off unless `kiss_icp:=true`. Needs the bag playing `/velodyne/points_raw`,
`/velodyne/imu` and `/tf_static`, and radar_preprocessing running for `/radar/ego_velocity`.
Stop with Ctrl+C: each node prints a summary (distance driven, end pose, scans not used).
The bag can be played again without restarting anything: when the stamps jump back by more
than 1 s, the nodes start over (and print the summary of the run before). FAST-LIO stops
itself (it would keep its map and state) and the launch file starts it again; that takes about
2 s, during which `/ego/odom` waits for it.

`stamp_offset` moves the lidar and IMU stamps onto the radar's clock (Unix time), as
lidar_preprocessing's: `1775644925.355` for studentProject and studentProject1 (the default),
`0.0` for studentProject3 and 4.

In RViz: `Path` on `/odometry/<source>/path`, fixed frame one of `radar_imu_odom`,
`kiss_icp_odom`, `fast_lio_odom`. Each starts where the lidar is at its first message, so to
see them together publish identity transforms between them, e.g.
`ros2 run tf2_ros static_transform_publisher --frame-id odom --child-frame-id fast_lio_odom`.
FAST-LIO itself also broadcasts the TF `camera_init -> body` (its own tree, not connected).

CPU (studentProject4, Ryzen 7 5800H): FAST-LIO ~1 core; KISS-ICP ~9 cores with
`kiss.max_num_threads: 0` (all), ~4.7 with 4, ~1.8 with 1; radar + IMU negligible.

## Output

The same for all three: `header.frame_id` the source's odometry frame, `child_frame_id`
`velodyne`, stamps on the radar's clock.

- `pose`: pose of the lidar in the odometry frame (radar + IMU: 2D, x, y, yaw).
- `twist`: velocity of the lidar origin (`linear`) and the angular velocity (`angular`), **in
  the lidar frame**. kiss_icp and fast_lio: the mean since the last scan, so it belongs half a
  scan (0.05 s) before the stamp; radar_imu: at the stamp (radar stamp minus its 0.12 s delay).
- `twist.covariance`: diagonal. A twist the source does not trust has variance `1e6`
  (`reject_variance`): kiss_icp a scan that failed its checks, fast_lio a speed above 20 m/s or
  a yaw rate above 1.5 rad/s, radar_imu the yaw rate when no IMU sample came for 0.5 s.
  `tracking` skips those.

## Ego odometry (`/ego/odom`)

`ego_odometry` (`odometry/average.py`, `average_node.py`, `config/ego_odometry.yaml`) gives
`tracking` one ego motion (its default, `ego.source: odometry`):

1. at the time of every radar + IMU message (20 Hz), FAST-LIO's twist (10 Hz) is interpolated
   between its two samples around that time (its twist is the mean over a scan: it belongs
   0.05 s before its stamp);
2. the two twists (vx, vy, yaw rate) are averaged, the variance is (var1 + var2) / 4;
3. the mean is integrated into a 2D pose in `ego_odom` (starts at the lidar's first pose).

The output is about 0.1 s behind the radar, as it waits for the FAST-LIO scan after each time;
its stamp is the moment the twist belongs to (`ego.odometry_delay: 0.0`). Twists are
averaged, not poses: the two sources' frames drift apart (0.9 m after 56 m).

No checks: a source that is wrong pulls the mean halfway, and if one stops the output stops
(the tracker then holds the last velocity). A twist that a source marks as not trusted
(variance 1e6) gives the mean a variance above 1e5, which `tracking` skips.

`tracking` can also use one source alone: `ego.odometry_topic: /odometry/fast_lio` (with
`ego.odometry_delay: 0.05`) or `/odometry/radar_imu`.

## Comparison on studentProject4

The only bag that drives (39 s, ~56 m, two gentle turns). No ground truth; the vehicle's own
odometry `/sd_current_twist` has a good speed but a drifting yaw rate (+0.019 rad/s offset).
Common window of 38.4 s:

| Source | Distance | Speed rms vs `/sd_current_twist` | Heading vs radar + IMU (rms / max) | End pose (x, y), yaw |
|---|---|---|---|---|
| radar + IMU | 56.6 m | 0.043 m/s | - | (56.3, -4.1) m, -1.6 deg |
| KISS-ICP | 56.0 m | 0.097 m/s | 0.22 / 0.52 deg | (55.6, -3.5) m, -1.6 deg |
| FAST-LIO | 56.6 m | 0.043 m/s | 0.15 / 0.31 deg | (56.4, -3.2) m, -1.3 deg |
| `/sd_current_twist` | 55.9 m | - | 24.6 / 42.1 deg | (50.9, 21.8) m, +40.5 deg |

KISS-ICP lags at the start (0.6 m behind the others at 5 s): while the car creeps off, the
first tiny motions are underestimated, go into the map, and the next scans match that slightly
wrong map. Updating the map only every 0.1 m of motion (keyframes) removes most of it (tested
offline, not in the code yet). On studentProject3 (standing for 26 s) radar + IMU and KISS-ICP
both stay within 2 cm and 0.1 deg.

## KISS-ICP

### How it works

Every scan (10 Hz, 128 x 512, ~64,000 points):

1. **Clean**: non-returns (0, 0, 0 and NaN) removed; points closer than 2 m (the vehicle) and
   farther than 100 m dropped.
2. **Downsample**: voxel grid of 0.25 m into the map, 0.75 m for registration (~11,000 points).
3. **Register** against the local map, starting from the last pose moved on by the last
   velocity for the real time since the last scan (a dropped scan does not throw it off).
4. **Check** the result (below). A scan that passes enters the map; its velocity is the motion
   since the last good scan (SE(3) log / time).

The steps of KISS-ICP's `register_frame` are run in `kiss_icp_odometry.py` instead of calling it, because
it uses one motion both for deskewing and for the initial guess, which only works if no scan was
dropped.

#### Checks against sudden changes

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

#### Deskewing: off by default

A scan takes 0.1 s, so when driving its points are seen from slightly different places.
Deskewing removes that, using the column of the organized cloud as the time of each point
(`scan_time: column`; column 0 is behind the vehicle, the sensor turns clockwise, checked on the
recorded frames). KISS-ICP deskews scan k with the velocity of scan k - 1, so an error feeds
back: on simulated drives it rang for ~3 s after every quick change of yaw rate, and was worse
than no deskewing in every manoeuvring test (speed error rms 0.3 - 1.4 m/s against 0.13 - 0.33).
It only helps at constant motion, where not deskewing leaves a small bias (+0.02 m/s and
+0.0006 rad/s at 5 m/s and 0.2 rad/s: 0.25 m and 0.4 deg over 60 m). At the speeds of the
studentProject bags (<= 3 m/s) the bias is smaller still. `scan_time: column` turns it on.

### Output

`/odometry/kiss_icp`, one per scan:

- `header.frame_id`: `kiss_icp_odom`, the lidar's pose at the first scan; `child_frame_id`: the
  cloud's frame (`velodyne`)
- `header.stamp`: lidar header stamp + `stamp_offset` (the same as lidar_preprocessing's, so on
  the clock of `/processed/lidar` and the fused detections) + 0.05 s (the middle of the sweep;
  the last point's time when deskewing)
- `pose`: 6-DoF pose of the lidar in `kiss_icp_odom`
- `twist`: velocity of the lidar origin (`linear`) and angular velocity (`angular`), **in the
  lidar frame**, the mean over the time since the last good scan (normally 0.1 s): it belongs
  half a scan before the stamp. This is what `EgoMotion` (`ego.py`) takes from the radar (speed)
  and the IMU (yaw rate).
- `twist.covariance`: diagonal, from `covariance.linear_std` (0.2 m/s) and `angular_std`
  (0.01 rad/s); x (missing overlap / 10 %)^2 below 90 % overlap; 1e6 for scans not used.
  `pose.covariance` is the random walk of the twist noise (lidar odometry drifts, it does not
  know its absolute error).

### Parameters

All in `config/kiss_icp.yaml`.

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `/velodyne/points_raw` | raw cloud (all beams, organized; not `/processed/lidar`) |
| `odom_topic`, `path_topic`, `keypoints_topic` | `/odometry/kiss_icp`, `.../path`, `.../keypoints` | outputs |
| `odom_frame`, `child_frame` | `kiss_icp_odom`, `''` | `''` = the cloud's frame |
| `publish_tf` | `false` | `kiss_icp_odom -> velodyne`; off because tracking publishes `odom -> velodyne` and a frame has one parent |
| `publish_keypoints` | `false` | registered points in `kiss_icp_odom`, to check the alignment in RViz |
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

### Results on simulated motion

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

| | radar + IMU | KISS-ICP (lidar) | FAST-LIO (lidar + IMU) |
|---|---|---|
| Speed | Doppler: direct, no drift; wrong with few or moving radar targets | from registration; drifts slowly with distance | from registration and accelerometer |
| Yaw rate | gyro: fast, smooth; constant offset (learned only while standing) | no offset; noisier per scan | gyro with its offset estimated by the filter |
| Fails | jumps in the radar's ego velocity | featureless or corridor-like places (long smooth walls leave the motion along them unseen), many moving objects, sensor blocked | like KISS-ICP, but the IMU bridges short gaps; can diverge for good |
| Says when it fails | IMU gap only | yes: covariance (overlap, checks) | only implausible motion (adapter) |

The lidar's yaw rate has no offset, so a filter can estimate the gyro offset while driving too,
not only while standing; and the gyro bridges scans the lidar does not use.

FAST-LIO uses the same IMU as radar + IMU, so their yaw errors are not independent;
KISS-ICP shares no sensor with radar + IMU. A fusion node would take the twists (not the
poses, which drift apart), check each source against the others, and publish one odometry for
`tracking`.

## Tests

No running ROS needed (kiss-icp for the registration tests):

```bash
python3 -m pytest ws/src/odometry/odometry/test
```

`test_ego.py` (radar + IMU integration): straight line, circle, gyro offset learned only while
standing, stamp delay, radar lever arm and mounting rotation, frame conversions, velocity at
the lidar origin. `test_fast_lio_adapter.py`: velocity from two poses (in the body frame),
implausible motion. `test_kiss_icp.py`: SE(3) exp/log, column times, straight drive, turning, dropped scans keep the
velocity, a blocked sensor is not used and the odometry recovers, a jump (1 m and 5 m sideways)
is not used and leaves no trace, a lasting change of view (the mount turned 90 deg) is followed
after one scan, 1.5 s of noise restarts the map and it locks on again, deskewing removes the
bias at constant motion, time must go forward. The scene is a synthetic street
(ground, separate buildings, posts, parked boxes).

## Limits and next steps

- **KISS-ICP start-up lag** on studentProject4 (above): keyframe map updates
  (`map_update_distance` ~0.1 m) would fix most of it.
- KISS-ICP's defaults (overlap thresholds, covariances) come from simulated motion on real
  frames; studentProject4 is the only real drive so far.
- A single scan registered 2 - 3 m off, with ICP stuck near the guess, can have 78 - 80 %
  overlap in the synthetic street: above `min_overlap`, so it is used (with ~5x the variance).
  A higher `min_overlap` catches it, but stops the odometry for a moment after abrupt yaw
  reversals (overlap ~85 %).
- Corridors (two long smooth walls) leave the motion along them unconstrained; the overlap stays
  high, so the checks do not see it. The radar's Doppler speed is the right source there.
  A degeneracy measure (eigenvalues of a point-to-plane Hessian) would show it.
- FAST-LIO: no check of its own health beyond implausible motion, and it does not recover once
  it diverges (restart it). Its covariance comes from the adapter, not from its filter.
- One fused odometry from the three (failover, weighted twists): next step.
