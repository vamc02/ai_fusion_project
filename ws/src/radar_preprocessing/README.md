# radar_preprocessing

Prepares the radar detections for fusion and odometry: crop, quality filter, Doppler
ego-compensation and transform into the lidar frame.

```mermaid
flowchart LR
  in(["/PointCloudDetection<br/>PointCloud2, 20 Hz"]) --> node["radar_preprocessing<br/>1. crop: range, azimuth, z<br/>2. quality: RCS, flags, speed<br/>3. Doppler ego-compensation, is_static<br/>4. transform to velodyne"]
  tf(["/tf_static"]) --> node
  node --> out(["/processed/radar<br/>PointCloud2, lidar frame"])
  node --> ego(["/radar/ego_velocity<br/>TwistStamped"])
  node --> diag(["/radar/diagnostics<br/>DiagnosticArray"])
```

`late_fusion` uses the radar points inside each box to give the object a velocity, and
`odometry` uses the radar's own velocity.

Static points are **labelled** (`is_static`), never removed. No clustering or temporal
filtering is done; box gating downstream handles association.

## Input data (studentProject bags)

| Item | Value |
|---|---|
| Topic / type | `/PointCloudDetection`, `sensor_msgs/PointCloud2`, frame `radar` |
| Rate / size | 19.9 Hz, 220–291 points per frame |
| Layout | packed 29 B/point: `x y z v r` (float32), `RCS` (int8), `azimuth elevation` (float32, rad) |
| Not present | SNR, intensity, existence probability, ambiguity/invalid flags |
| Coverage | range 1.7–300 m, azimuth ±60°, elevation ±25° |
| TF | `velodyne → radar` t = (1.563, 0, −0.867) m, yaw −3.55°, pitch 0.86° (no `base_link`) |
| Ego motion | vehicle **stationary** in both bags; no odometry topic |

Notes from the data that shaped the defaults:

* **RCS** is the only quality signal. Its lower bound already rises with range (the
  sensor applies its own range-dependent detection threshold), and moving targets are
  weaker than clutter (a flat `RCS >= -10` cut removes 20 % of all points but 47 % of
  moving ones). The default threshold `-40 + 5 ln r` therefore only trims the noise floor.
* **Elevation is noisy at range** (z in the velodyne frame spans −34…+23 m beyond 150 m),
  so the z crop is off by default; downstream box gating should be BEV or use an inflated
  box height.
* A handful of points have |v| up to 52 m/s at 180–290 m (likely velocity ambiguity);
  the 40 m/s gate removes them.

## Build

ROS is not installed on the host; everything runs in the `ai_fusion:amd64` container
(see `docker/Dockerfile_amd64` in the repository root).

```bash
cd ~/code/ai_fusion_project/ws
docker run --rm -it -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD:/ws -v ~/rosbags:/bags:ro -w /ws ai_fusion:amd64 bash

# inside the container
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

## Run

```bash
# play a bag and run the node (stages and rates are logged at 1 Hz)
ros2 launch radar_preprocessing radar_preprocessing.launch.py bag:=/bags/studentProject

# with RViz2 (needs X: add -e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix and `xhost +local:`)
ros2 launch radar_preprocessing radar_preprocessing.launch.py bag:=/bags/studentProject rviz:=true

# node only, against live data / an externally played bag
ros2 run radar_preprocessing radar_preprocessor --ros-args \
  --params-file install/radar_preprocessing/share/radar_preprocessing/config/radar_preprocessing.yaml
```

Launch arguments: `bag` (rosbag2 dir, `''` = don't play), `rate`, `loop`, `topics`
(played topics; default radar + `/tf_static` + lidar, images skipped), `play_delay`
(wait before starting the player), `bag_delay` (`ros2 bag play --delay`, default 1 s, so the
node's subscriptions match the player's publishers before the first message),
`params_file`, `use_sim_time` (default `true`, bag is played with `--clock`), `rviz`.

`rviz:=true` opens the project's RViz2 layout (`ws/config/ai_fusion.rviz`).
The filtered radar is coloured by `v_r_comp`; tick "Radar raw" to see the raw cloud coloured
by `v` (both on a fixed −5…+5 m/s rainbow scale).

## Output

`/processed/radar` (`sensor_msgs/PointCloud2`, packed, 37 B/point), frame
`transform.target_frame`, header stamp copied from the input:

| Field | Type | Description |
|---|---|---|
| `x, y, z` | float32 | position in the output frame [m] |
| `range, azimuth, elevation` | float32 | measurement geometry in the **sensor** frame [m, rad] |
| `v_r_raw` | float32 | measured radial velocity [m/s] |
| `v_r_comp` | float32 | ego-motion compensated radial velocity [m/s]; NaN if no ego estimate or Doppler stage disabled |
| `snr_or_rcs` | float32 | the configured quality field (here RCS [dBsm]); NaN if none |
| `is_static` | uint8 | 1 = static world point (RANSAC inlier, or \|v_r_comp\| < `static_threshold`) |

`/radar/ego_velocity` (`geometry_msgs/TwistStamped`, one per radar frame with a fresh ego
estimate, i.e. `ego_status: ok`; not for held or invalid ones): the velocity of the radar
itself in the **radar sensor frame** (`twist.linear`, m/s; `z` is 0 for RANSAC), with the
input cloud's stamp and frame. With `ransac` it is the Doppler estimate, with `odom` the
odometry twist moved to the sensor. It includes yaw rate x lever arm (the sensor is not on the
rear axle), so its sideways part is not slip. For downstream ego motion (e.g. tracking).

`/radar/diagnostics` (`diagnostic_msgs/DiagnosticArray`, every `diagnostics_period`):
frames received / published / dropped (no TF or undecodable), output rate, processing
time, ego status/velocity, RANSAC inlier ratio, mean points per
frame after each stage (`mean_points.<stage>`) and cumulative totals
(`total_points.<stage>`). The same summary is logged at 1 Hz, and cumulative totals are
logged on shutdown. Stage keys: `input`, `crop_range_azimuth`, `crop_z`,
`quality_threshold`, `quality_existence`, `quality_state`, `velocity_gate`, `output`
(disabled stages are omitted).

## Doppler compensation

With `u` the unit line-of-sight vector (`cos el cos az, cos el sin az, sin el`) and `v_s`
the velocity of the sensor origin expressed in the sensor frame:

```
v_r_comp = v_r + sign * (u · v_s)          # = v_r + (v_x cos az + v_y sin az) in 2D
```

* `ransac`: fits `v_r = -sign (u_x v_x + u_y v_y)` per frame (all hypotheses scored in
  one vectorized pass, least-squares refit on the consensus set). This estimates the
  sensor's own velocity, so yaw-rate × lever-arm is already included. The inliers become
  `is_static`.
* `odom`: `v_s = R_sensor←body (v_body + ω_body × p_sensor)` using the Odometry twist and
  the TF `body → radar` (mounting offset and rotation), so yaw rate is accounted for.
  RANSAC still runs as a cross-check and warns if it points the opposite way
  (= wrong `doppler.sign`).
* If no estimate is available the last good one is reused for `hold_time`; after that
  `v_r_comp` is NaN, `is_static` is 0 and diagnostics report `ego_status: invalid`.

**Checked on a driving bag (studentProject4):** the RANSAC estimate (`/radar/ego_velocity`)
points forward and matches the vehicle odometry (`/sd_current_twist`) to 0.04 m/s rms
(+0.016 m/s mean, 0.004 m/s at standstill, no time offset), so `sign: 1.0` is right. `odom`
mode is still only tested with synthetic data (unit tests).

## Parameters

All parameters live in `config/radar_preprocessing.yaml`.

| Parameter | Default | Description |
|---|---|---|
| `input_topic` | `/PointCloudDetection` | radar PointCloud2 input |
| `input_qos.reliable` | `false` | subscribe reliable instead of best effort (best effort also connects to reliable publishers) |
| `input_qos.depth` | `50` | subscription queue depth; absorbs bursts such as bag-playback stalls (depth 10 lost 14 of 471 frames on studentProject). The node runs ~25x faster than the input, so the queue does not build latency |
| `output_topic` | `/processed/radar` | filtered output cloud |
| `diagnostics_topic` | `/radar/diagnostics` | DiagnosticArray output |
| `diagnostics_period` | `1.0` | [s] diagnostics publish / log period |
| `ego_velocity_topic` | `/radar/ego_velocity` | sensor velocity per frame (TwistStamped); `''` = not published |
| `fields.x`, `.y`, `.z` | `x`, `y`, `z` | Cartesian position fields (sensor frame) |
| `fields.velocity` | `v` | radial velocity field |
| `fields.range` | `r` | range field; `''` = compute from x, y, z |
| `fields.azimuth` | `azimuth` | azimuth field [rad]; `''` = `atan2(y, x)` |
| `fields.elevation` | `elevation` | elevation field [rad]; `''` = `asin(z / r)` |
| `fields.quality` | `RCS` | SNR/RCS field used by the threshold and copied to `snr_or_rcs`; `''` = none |
| `crop.enabled` | `true` | enable stage 1 |
| `crop.min_range` / `crop.max_range` | `1.0` / `100.0` | [m] range window |
| `crop.min_azimuth_deg` / `crop.max_azimuth_deg` | `-60` / `60` | [deg] azimuth window (sensor FOV is ±60°) |
| `crop.z.enabled` | `false` | enable z crop |
| `crop.z.min` / `crop.z.max` | `-3.0` / `6.0` | [m] z window, evaluated in `transform.target_frame` (sensor frame if the transform is disabled) |
| `quality.enabled` | `true` | enable stage 2 |
| `quality.threshold.enabled` | `true` | enable the range-dependent threshold |
| `quality.threshold.a` / `.b` | `-40.0` / `5.0` | keep `quality >= a + b ln(r)` (natural log, r in m) |
| `quality.existence_field` | `''` | field with existence probability; `''` = not used |
| `quality.min_existence` | `0.0` | minimum existence probability |
| `quality.state_field` | `''` | integer sensor state field (invalid/ambiguity); `''` = not used |
| `quality.valid_states` | `[0]` | state values to keep |
| `quality.velocity_gate.enabled` | `true` | drop implausible radial velocities |
| `quality.velocity_gate.max_abs_velocity` | `40.0` | [m/s] maximum \|v\| |
| `quality.velocity_gate.apply_to` | `compensated` | `compensated` (gate \|v_r_comp\|, right after stage 3; does not cut oncoming traffic when driving) or `raw` (gate \|v_r_raw\| before stage 3). Falls back to `raw` when Doppler is disabled |
| `doppler.enabled` | `true` | enable stage 3 |
| `doppler.ego_source` | `ransac` | `ransac` or `odom` |
| `doppler.use_elevation` | `true` | include elevation in the line of sight (`false` = classic 2D formula) |
| `doppler.sign` | `1.0` | `+1`: a static target reads `v_r = -(u · v_s)`; `-1` for the opposite convention |
| `doppler.static_threshold` | `0.25` | [m/s] \|v_r_comp\| below this ⇒ `is_static` (when not using RANSAC inliers) |
| `doppler.hold_time` | `0.5` | [s] reuse the last good ego estimate this long |
| `doppler.ransac.iterations` | `60` | number of 2-point hypotheses |
| `doppler.ransac.inlier_threshold` | `0.1` | [m/s] residual for a static inlier |
| `doppler.ransac.min_inlier_ratio` | `0.3` | minimum inlier fraction for a valid fit |
| `doppler.ransac.min_points` | `10` | minimum points to attempt a fit |
| `doppler.ransac.seed` | `0` | RNG seed (deterministic results) |
| `doppler.odom.topic` | `/odom` | `nav_msgs/Odometry` topic (only subscribed for `odom`) |
| `doppler.odom.max_age` | `0.2` | [s] max \|radar stamp − odom stamp\| |
| `doppler.odom.twist_frame` | `''` | frame of the twist; `''` = `Odometry.child_frame_id` |
| `doppler.odom.ransac_crosscheck` | `true` | run RANSAC alongside odometry and warn on a sign mismatch |
| `transform.enabled` | `true` | enable stage 4 |
| `transform.target_frame` | `velodyne` | output frame (frames without a TF to the radar drop the cloud with a warning) |
| `transform.timeout` | `0.05` | [s] TF lookup timeout |

## Tests

```bash
colcon test --packages-select radar_preprocessing --event-handlers console_direct+
```

`test/test_pipeline.py` covers the crop masks, the `a + b ln r` threshold, Doppler
compensation (2D formula, sign convention, moving targets, lever arm / yaw rate), RANSAC
(with 24 % moving outliers, stationary, degenerate cases) and the transform;
`test/test_cloud_io.py` covers decoding of the packed 29-byte radar layout and the output
encoding.

## Results on the studentProject bags

Produced with `scripts/run_bag_check.sh /bags/<bag>` (inside the container, after
building). It plays the bag through the launch file, measures `ros2 topic hz`, grabs a
diagnostics message and prints the node's shutdown summary.

| Stage (cumulative points) | studentProject (471 frames) | studentProject1 (327 frames) |
|---|---|---|
| input | 120 771 (100 %) | 85 585 (100 %) |
| crop_range_azimuth | 63 971 (53.0 %) | 46 638 (54.5 %) |
| quality_threshold | 63 700 (52.7 %) | 46 466 (54.3 %) |
| velocity_gate | 63 693 (52.7 %) | 46 465 (54.3 %) |
| **output** | **63 693 (52.7 %)**, ≈136 pts/frame | **46 465 (54.3 %)**, ≈142 pts/frame |
| frames received / published | 471 / 469 (2 dropped: TF not yet received at start) | 327 / 327 |
| `/processed/radar` rate | 20.0 Hz (input 20.0 Hz) | 20.0 Hz (input 20.0 Hz) |
| ego velocity (RANSAC) | ≈ (0.00, 0.00) ± 0.01 m/s, inlier ratio 0.96–1.00 | same |
| `is_static` fraction | 99.2 % | 98.3 % |

The range crop at 100 m does almost all the reduction; the RCS threshold and the 40 m/s
gate remove < 0.5 %.

## Sensor checks on the studentProject bags

Reproduce inside the container, after `source install/setup.bash`:

```bash
python3 src/radar_preprocessing/scripts/check_radar_lidar_alignment.py <out_dir> /bags/studentProject /bags/studentProject1
python3 src/radar_preprocessing/scripts/check_doppler_sign.py <out_dir> /bags/studentProject /bags/studentProject1
```

Saved results are in `docs/validation/`.

* **Radar-lidar alignment:** the recorded TF is close, but both bags fit slightly better
  with about +0.5 deg of yaw (95 % CI +0.4 to +1.0). That is about 0.9 m of lateral error
  at 100 m. Both bags show the same scene, so this is one calibration measurement, not
  two, and the TF has not been changed. Beyond 60 m the lidar is too sparse to confirm the
  fit.
* **Doppler sign:** positive `v` means moving away, so `doppler.sign: 1.0` is correct for
  target motion. 11 of 11 tracks agree, with a median dr/dt to Doppler ratio of about 1.0,
  but only for slow targets (0.7-1.0 m/s), and only one track moves away. Ego motion and
  fast targets are still unverified on real data.

## Performance

All per-point work is vectorized numpy (RANSAC scores all hypotheses as one
iterations × N matrix); the PointCloud2 buffer is viewed, not copied point by point.
For a 260-point frame the callback takes 0.65 ms in isolation (RANSAC 0.29 ms, TF lookup
0.10 ms, encode 0.08 ms) and 1.5–1.8 ms while running alongside bag playback, about 4 %
of the 50 ms frame period.
