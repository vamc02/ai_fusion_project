# tracking

Tracks the fused objects over time, so every object gets a stable ID, a smoothed box, a
velocity and a class that does not flicker from frame to frame.

```mermaid
flowchart LR
  det(["/fusion/detections<br/>Detection3DArray"]) --> node["tracking"]
  ego(["/ego/odom<br/>Odometry"]) --> node
  alt(["/radar/ego_velocity + /velodyne/imu,<br/>or /sd_current_twist"]) -.->|ego.source| node
  node --> tracks(["/tracking/tracks<br/>Detection3DArray, id = track ID"])
  node --> mk(["/tracking/markers<br/>MarkerArray"])
  node --> tf(["/tf<br/>odom -> velodyne"])
```

The dashed input is used instead of `/ego/odom` when `ego.source` is `radar_imu` or `twist`.

It is online tracking by detection, in 3D, in the same family as AB3DMOT: a Kalman filter per
object, Hungarian matching, and rules for starting and ending tracks.

## Run

Needs `late_fusion` and the preprocessing (radar ego velocity) running, and the bag playing
`/velodyne/imu` (and `/sd_current_twist` for `ego.source: twist`). `scripts/tmux.sh` does all of
this (pane 5).

```bash
ros2 launch tracking tracking.launch.py
```

Stop it with Ctrl+C: it prints a summary (tracks started, shown, merged, class changes, distance
driven, gyro offset).

## How it works

Every fused frame (10 Hz):

1. **Ego motion** (`EgoMotion` in the odometry package's `ego.py`). The tracks live in a fixed
   world frame `odom`, which starts where the lidar is at the first frame; a parked car then
   stands still while the vehicle drives past it. The lidar's pose in `odom` is integrated from
   the speed and yaw rate of `/ego/odom` (`ego.source: odometry`, the default): the average of
   two odometry sources of the odometry package, radar + IMU and FAST-LIO (lidar + IMU), see its
   README. With `ego.source: radar_imu` the tracker computes radar + IMU itself, from
   - the **speed** from the radar (`/radar/ego_velocity`, the radar's own velocity from
     radar_preprocessing, moved to the lidar origin: mounting rotation from TF, and the sideways
     motion of a sensor ahead of the lidar while turning removed), and
   - the **yaw rate** from the IMU gyroscope (`/velodyne/imu`, z axis).

   The gyroscope reads a small constant offset (-0.011 to -0.016 rad/s on the bags, up to 9
   degrees of drift in 10 s). While the radar says the vehicle stands still, the yaw rate is 0
   and the gyro reading goes into the offset: the mean over all standstill time so far.
   `ego.source: twist` uses the vehicle odometry `/sd_current_twist` instead (only in some bags,
   and its yaw rate drifts, see Results); `none` assumes standing still. With `odometry`,
   `ego.odometry_topic` can also be one source alone (`/odometry/radar_imu`,
   `/odometry/fast_lio`, `/odometry/kiss_icp`) to compare them on the same bag; twists the
   odometry does not trust are skipped.
2. **Predict** every track to the frame's time: Kalman filter, constant velocity, state
   `[x, y, vx, vy]`. The process noise depends on the class (a person can stop and turn faster
   than a car).
3. **Match** tracks and boxes with the Hungarian algorithm on the Mahalanobis distance (distance
   measured in the track's and the box's uncertainty), within a 99 % gate. Only compatible
   classes are matched: car with car, and person with person or cyclist (a rider is often
   reported as a person).
4. **Update** each matched track with
   - the box centre, with a noise that depends on the fusion source (lidar boxes are precise,
     camera-only boxes are placed from the lidar points in the 2D box and are rougher), and
   - the radar, if late_fusion gave the box a velocity: its part along the radar's line of
     sight, `u . v`. That is the part late_fusion always measures (its full, heading and radial
     estimates all agree on it), and it is a linear measurement, so a plain Kalman filter is
     enough. Without radar, the velocity comes from the motion of the position only.

   Height, size and heading are smoothed outside the filter. A moving track (>= 1 m/s) takes its
   heading from its velocity; a standing one keeps the box heading closest to its own, which
   ignores PointPillars' 180 degree flips.
5. **Class vote**: each frame adds its score to the class it reported, older votes halve every
   second, and the shown class only changes when another class has 1.5 times its votes. A few
   `person` frames cannot turn a cyclist track into a person.
6. **Start, keep, end**: an unmatched box starts a new track, which is shown after 2 hits and
   dropped if missed before. A box within 1 m of an existing track starts none (late_fusion
   sometimes reports one object twice). A shown track is kept for 0.5 s without a match
   (predicted on, drawn fainter) and then ended. Two shown tracks closer than 0.5 m are merged.

## Output

`/tracking/tracks` (`vision_msgs/Detection3DArray`), the shown tracks, with the fusion stamp, in
the lidar frame (`output_frame: lidar`) or in `odom` (`output_frame: world`):

- `id`: track ID (a number, as a string), the same for the whole life of the object
- `bbox`: smoothed box
- `results[0]`: voted class (`car`, `person`, `cyclist`) and the track's score (smoothed
  detection score, lower while the track is not seen)
- `results[1]`: class_id `velocity`; vision_msgs has no velocity field, so it is carried as the
  position `(vx, vy, 0)` in m/s, ground velocity in the same frame as the box

`/tracking/markers`: per track a box (car blue, person orange, cyclist cyan; faint while not
seen), a label `#ID class score speed`, a velocity arrow (where the object is in 1 s) and a trail
of its last 3 s.

TF `odom -> velodyne`: with RViz's fixed frame set to `odom`, the world stands still and the
vehicle drives through it.

## Parameters

All in `config/tracking.yaml`.

| Parameter | Default | Meaning |
|---|---|---|
| `detections_topic` | `/fusion/detections` | input |
| `tracks_topic`, `markers_topic` | `/tracking/tracks`, `/tracking/markers` | outputs |
| `world_frame` | `odom` | fixed frame the tracks live in |
| `output_frame` | `lidar` | `lidar` or `world`: frame of the published tracks and markers |
| `publish_tf` | `true` | broadcast `world_frame -> lidar frame` |
| `radar_frame` | `radar` | TF frame of the radar (mounting, line of sight) |
| `ego.source` | `odometry` | `odometry`, `radar_imu`, `twist` or `none` |
| `ego.radar_topic`, `ego.imu_topic`, `ego.twist_topic`, `ego.odometry_topic` | `/radar/ego_velocity`, `/velodyne/imu`, `/sd_current_twist`, `/ego/odom` | ego-motion inputs |
| `ego.odometry_delay` | `0.0` | [s] the odometry's twist belongs this much before its stamp (`0.05` for `/odometry/fast_lio` and `/odometry/kiss_icp`) |
| `ego.delay` | `0.12` | [s] velocity messages are stamped this much after the moment they show |
| `ego.stationary_speed` | `0.05` | [m/s] below this the gyro offset is learned |
| `ego.bias_time_constant` | `60.0` | [s] the gyro offset is the mean over all standstill up to this long, then a running average over it |
| `ego.gyro_bias` | `0.0` | [rad/s] starting value of the gyro offset |
| `tracker.position_std.{both,lidar,camera}` | `0.25`, `0.3`, `0.6` | [m] box centre noise per fusion source |
| `tracker.radial_std` | `0.3` | [m/s] noise of the radar speed along the line of sight |
| `tracker.accel_std.{car,cyclist,person}` | `2.0`, `1.5`, `1.0` | [m/s^2] process noise per class |
| `tracker.init_speed_std.{car,cyclist,person}` | `5.0`, `4.0`, `2.0` | [m/s] speed uncertainty of a new track |
| `tracker.gate` | `9.21` | Mahalanobis^2 gate (chi^2, 2 dof, 99 %) |
| `tracker.gate_max_std` | `1.0` | [m] cap of a track's position uncertainty for matching (`0` = none) |
| `tracker.min_hits` | `3` | matches before a track is shown and gets its ID |
| `tracker.tentative_max_misses` | `1` | misses before a not yet shown track is dropped |
| `tracker.max_coast` | `0.5` | [s] a shown track is still shown this long without a match |
| `tracker.keep_time` | `3.0` | [s] then kept hidden this long, to get its old ID back when seen again |
| `tracker.new_track_min_distance` | `1.0` | [m] a box this close to a track starts no new one |
| `tracker.merge_distance` | `0.5` | [m] two shown tracks this close are merged |
| `tracker.vote_half_life` | `1.0` | [s] class votes halve in this time |
| `tracker.switch_ratio` | `1.5` | votes another class needs, relative to the shown one |
| `tracker.smoothing` | `0.3` | weight of a new box for height, size and heading |
| `tracker.heading_min_speed` | `1.0` | [m/s] faster tracks take their heading from velocity |
| `tracker.trail_length` | `30` | positions drawn behind each track |

## Results on studentProject4

39 s, driving at up to 3 m/s behind a cyclist, past parked cars; full pipeline (PointPillars,
YOLO at full resolution FP16, late_fusion), `ego.source: radar_imu`. There are no labels, so
these are checks that need none.

| Check | Raw fusion | Tracking |
|---|---|---|
| Cyclist ahead: frames with a box | 315 / 332 | 331 / 332 |
| Cyclist labelled `cyclist` | 287 / 315 | 331 / 331 |
| Cyclist `person` <-> `cyclist` switches | 38 | 0 |
| IDs for the cyclist | - | 1 (the whole bag) |
| Parked cars (8 car tracks >= 2 s): median speed per track | - | 0.07 - 0.22 m/s |

- 206 tracks were started, 136 of them never got a second hit (one-frame false positives,
  mostly PointPillars) and were never shown; 69 were shown.
- Weak spot: 39 of the 69 shown tracks live less than 1 s. They are false positives that
  PointPillars reports in 2 or more frames in a row. `min_hits: 3` or a minimum score would
  hide more of them, at the cost of showing real objects later.

**Fewer IDs** (later run, `/ego/odom`, replayed offline on the same recorded fused
detections). Standing people and far cars are detected in only 40 - 60 % of the frames, so
with `max_coast: 0.5` each gap ended the track and the next detection got a new ID: one spot
got 7 IDs in 24 s. Now a track is hidden after `max_coast` but kept for `keep_time` and gets
its ID back; the cap `gate_max_std` stops a long-unseen track from taking another object's
detection (without it, tracks were found again up to 26 m from where they were expected);
`min_hits: 3` hides two-frame flicker; IDs are only given to shown tracks:

| | before | now |
|---|---|---|
| IDs shown in 39 s | 66 (numbers up to 189) | 27 (1 - 27) |
| new ID for an object just lost (same place, within 3 s) | 24 | 1 |
| shown for less than 1 s | 41 | 7 |
| tracks shown per frame | 5.4 | 5.0 |
| found again more than 2 m from the prediction | - | 0 (max 1.7 m) |

Left: two cyclist tracks on one standing object (13.5, 4.8) for 4 s; a larger
`merge_distance` did not help.

Ego motion, compared with the vehicle's heading from lidar scan matching (2D ICP of scans 1 s
apart, which says the vehicle turns +8 and -6 degrees and ends up pointing the way it started):

| Yaw rate from | Heading error, rms | max |
|---|---|---|
| IMU gyro, offset = mean over standstill (`radar_imu`) | 1.1 deg | 2.4 deg |
| `/sd_current_twist` (`twist`) | 24.6 deg | 42 deg at the end |

The odometry's speed is good (the radar's own speed agrees with it to 0.04 m/s rms, see
radar_preprocessing), but its yaw rate drifts by +40 degrees in 39 s; so `twist` should not be
used for tracking. The distance driven: 56.7 m from the radar, 56.0 m from the odometry.

## Tests

No ROS or GPU needed (`ego.py` is tested in the odometry package, `test_ego.py`):

```bash
python3 -m pytest ws/src/tracking/test
```

`test_tracker.py`: velocity of a
moving object, a one-frame false positive is never shown, a 0.3 s gap keeps the ID, tracks are
hidden after `max_coast`, a track lost for 1.5 s gets its ID back and one lost longer than
`keep_time` does not, a long-lost track does not take a detection 4 m away, candidates never
shown use no ID, two objects keep their IDs, a flickering cyclist stays a cyclist, a clear
class change is followed, car and person are never matched, a duplicate box starts no track,
the radar gives the velocity at once, heading flips are ignored, a moving track's heading
follows its velocity.

## Limits and next steps

- Playing the bag again needs no restart: when an input's stamps jump back by more than 1 s,
  the tracker drops its tracks and starts the ego motion at the origin again (and prints the
  summary of the run before). Each input is checked against its own last stamp.
- No ground truth: the results below are counts that can be checked without labels. Labelling
  one bag (e.g. every 5th frame of studentProject4) would allow MOTA, IDF1 and HOTA.
- Constant velocity only; a turning model (CTRV) or IMM if turning objects are tracked badly.
- Objects only the camera sees beyond lidar range are tracked like the rest, but their position
  is rough.
- Planned comparison: KalmanNet (a learned Kalman gain) in place of the update step.
