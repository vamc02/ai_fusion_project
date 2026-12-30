# late_fusion

Combines PointPillars' 3D boxes and YOLO's 2D boxes into one list of cars, people and
cyclists, each with a velocity from the radar.

```mermaid
flowchart LR
  pp(["/pointpillars/detections<br/>Detection3DArray"]) --> node["late_fusion"]
  yolo(["/yolo/detections<br/>Detection2DArray"]) --> node
  lidar(["/processed/lidar<br/>PointCloud2"]) --> node
  radar(["/processed/radar<br/>PointCloud2"]) --> node
  tf(["/tf_static"]) --> node
  node --> det(["/fusion/detections<br/>Detection3DArray"])
  node --> mk(["/fusion/markers<br/>MarkerArray"])
```

For every lidar frame:

1. Find the camera frame showing the same moment.
2. Project the 3D boxes into the image and pair them with 2D boxes of the same class, so that the
   total overlap (IoU) is largest (Hungarian algorithm). Then pair the leftover people and cyclists
   with each other (see Cyclists).
3. Publish one box per object:

| Found by | Marker | Position and size | Score |
|---|---|---|---|
| both | green | PointPillars | `1 - (1 - lidar)(1 - camera)` |
| lidar only | grey | PointPillars | lidar score x 0.5 if the camera should see it, unchanged if it is outside the image |
| camera only | magenta | nearest group of lidar points in the 2D box, typical size | camera score |

4. Give each object a velocity from the radar points inside its box (see below).

Tracking over frames is done by `tracking`. Trucks and buses from YOLO count as `car`.

## Cyclists

PointPillars has a `cyclist` class (rider and bicycle in one box). YOLO's COCO classes don't, so
`yolo_ros`' cyclist rule turns a person riding a bicycle into one `cyclist` box. The two pair like
any other class. A bicycle without a rider is ignored.

The sensors don't always agree on the class: if YOLO misses the half-hidden bicycle, the rider stays
a `person`, and PointPillars sometimes calls a cyclist a pedestrian. So after the same-class pairs,
the remaining person and cyclist boxes are paired with each other, and the result is a `cyclist`
(whichever sensor saw the bicycle is believed). Without this, one cyclist would show up as two
objects, a grey lidar box and a magenta camera box. A car is never paired with a person or cyclist.

A cyclist only the camera saw gets PointPillars' cyclist size (1.76 x 0.6 x 1.73 m). It is turned
across the line of sight if its 2D box is wider than 0.7 x its height (seen from the side). The
centre offsets for cyclists (0.4 m, 0.3 m from the side) are guesses, not yet checked on a bag.

## Radar velocity

`radar_preprocessing` has removed the ego motion from the radar's Doppler (`v_r_comp`,
positive = moving away) and marked static points. For every fused box, the radar points inside
its footprint (seen from above, plus `radar.margin`) give its velocity in one of four ways:

| Method | When | Result |
|---|---|---|
| `full` | moving points seen at clearly different angles (about 30 deg) | both components, by least squares on `v_r = u . v` |
| `heading` | cars and cyclists from the lidar, seen within 73 deg of their heading | radial speed scaled up along the box heading |
| `radial` | otherwise, e.g. people (their box yaw is unreliable) | only the part along the line of sight: a lower bound |
| `static` | only static points in the box | 0 m/s |

Objects without radar points get no velocity. The radar measures only along the line of sight,
so a person walking across it shows almost 0 m/s until tracking is added.
In RViz, moving objects get a yellow arrow (where they will be in 1 s) and the speed in their
label, with `>=` for `radial`.

Checked against the movement of the PointPillars boxes over 1 s, on all 4 bags: the radial
speeds agree within a median of 0.07-0.13 m/s for people and cyclists, including on
studentProject4 while driving at about 1.6 m/s. Parked cars read 0 m/s there, so the ego
compensation works. 80-99 % of the objects within the radar's view (+-60 deg) get a velocity.
`radar.delay` (0.12 s) follows from the stamps: radar stamps are the receive time, lidar
stamps are 0.12-0.15 s earlier than theirs. Counting radar points inside the boxes for delays
from -0.1 to 0.35 s gave no clear optimum, so the result is not sensitive to it.

## Run

Needs the preprocessing, PointPillars and YOLO launch files running:

```bash
ros2 launch late_fusion late_fusion.launch.py
rviz2 -d config/ai_fusion.rviz --ros-args -p use_sim_time:=true    # from /ws
```

Each lidar frame waits up to `max_wait` (0.5 s) for its camera frame, so the output is a little
behind the bag: about YOLO's delay, which `yolo_ros` prints when it shuts down.

## Output

`/fusion/detections` (`vision_msgs/Detection3DArray`) in the lidar frame, with the lidar stamp
(after `lidar_preprocessing` corrected it). In each detection, `results[0]` is the class (`car`,
`person` or `cyclist`) and the fused score. Then come the scores of the sensors that found it, with `class_id`
`lidar` and `camera`. If the radar measured a velocity, a last result has `class_id` `radar`.
Its `pose.pose.position` is the velocity (vx, vy, 0) in m/s in the lidar frame
(vision_msgs has no velocity field), and its score is the radar support:
moving points / 5, at most 1.

## Parameters

Set in `config/late_fusion.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `camera_delay` | `0.12` | Seconds between a lidar stamp and the stamp of the image showing the same moment |
| `max_time_diff` | `0.06` | Camera frames further away than this are not used |
| `max_wait` | `0.5` | Seconds to wait for the camera before publishing the lidar boxes unchanged |
| `min_iou` | `0.3` | Overlap needed to pair a 3D box with a 2D box |
| `lidar_only_factor` | `0.5` | Score factor for lidar boxes the camera should see but doesn't |
| `ground_z` | `-1.6` | Ground height in the lidar frame |
| `radar_topic` | `/processed/radar` | Radar points, already in the lidar frame |
| `radar.frame` | `radar` | TF frame of the radar, for the line of sight |
| `radar.delay` | `0.12` | Seconds between a lidar stamp and the stamp of the radar frame showing the same moment |
| `radar.max_time_diff` | `0.05` | Radar frames further away than this are not used |
| `radar.frames` | `2` | Closest radar frames combined (radar 20 Hz, lidar 10 Hz) |
| `radar.margin`, `radar.margin_per_m` | `0.5`, `0.01` | Metres added around the box footprint, plus this much per metre of range |
| `radar.min_moving_points` | `1` | Moving points needed to call an object moving |
| `radar.full_fit_min_spread` | `0.25` | Spread of the lines of sight needed for `full` (tan of half the angle) |
| `radar.heading_min_cos` | `0.3` | Minimum cos between line of sight and heading for `heading` |
| `radar.heading_classes` | `[car, cyclist]` | Classes whose box heading is trusted |
| `radar.boost` | `0.0` | If > 0, objects with >= 2 moving radar points get `1 - (1 - score)(1 - boost)`. Off: it is not checked yet |

Launch arguments: `params_file`, `calibration_file` (default: the one in `yolo_ros`)
and `use_sim_time`.

## Limits

- **Outside the image, the camera can't help.** It covers about 47 degrees to each side. The
  persistent "cars" PointPillars reports at about (3, 24) m, and most of its stray person boxes,
  are outside, so they stay.
- A car hidden behind a person counts as "not seen by the camera", so its score is halved for
  those frames. Tracking should bridge this.
- Camera-only boxes have a measured position but an assumed size, and a car's heading is a guess.
- The position correction for camera-only boxes was fitted to one parked car and one person.
- Radar velocity is per frame, without tracking: noisy, and only radial for people. Two objects
  close together share their radar points, so a parked car next to a walking person can get the
  person's velocity.
- The radar's own ego estimate (RANSAC) is used; `/sd_current_twist` on studentProject4 agrees
  with it but is not used.
