# late_fusion

ROS 2 Humble node that combines PointPillars' 3D boxes with YOLO's 2D boxes into one list of
cars and people.

```
/pointpillars/detections --+
/yolo/detections ----------+--> late_fusion --> /fusion/detections, /fusion/markers
/processed/lidar ----------+
```

For every lidar frame:

1. Find the camera frame showing the same moment.
2. Project the 3D boxes into the image and pair them with 2D boxes of the same class, so that the
   total overlap (IoU) is largest (Hungarian algorithm).
3. Publish one box per object:

| Found by | Marker | Position and size | Score |
|---|---|---|---|
| both | green | PointPillars | `1 - (1 - lidar)(1 - camera)` |
| lidar only | grey | PointPillars | lidar score x 0.5 if the camera should see it, unchanged if it is outside the image |
| camera only | magenta | nearest group of lidar points in the 2D box, typical size | camera score |

There is no tracking and no radar yet. Trucks and buses from YOLO count as `car`.

## Run

Needs the preprocessing, PointPillars and YOLO launch files running:

```bash
ros2 launch late_fusion late_fusion.launch.py
rviz2 -d $(ros2 pkg prefix late_fusion)/share/late_fusion/rviz/late_fusion.rviz \
  --ros-args -p use_sim_time:=true
```

The output is about 0.5 s behind the bag, because YOLO's `centered` filter needs 4 later frames.

## Output

`/fusion/detections` (`vision_msgs/Detection3DArray`) in the lidar frame, with the lidar stamp
(after `lidar_preprocessing` corrected it). In each detection, `results[0]` is the class (`car` or
`person`) and the fused score. Then come the scores of the sensors that found it, with `class_id`
`lidar` and `camera`.

## Parameters

Set in `config/late_fusion.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `camera_delay` | `0.12` | Seconds between a lidar stamp and the stamp of the image showing the same moment |
| `max_time_diff` | `0.06` | Camera frames further away than this are not used |
| `max_wait` | `1.5` | Seconds to wait for the camera before publishing the lidar boxes unchanged |
| `min_iou` | `0.3` | Overlap needed to pair a 3D box with a 2D box |
| `lidar_only_factor` | `0.5` | Score factor for lidar boxes the camera should see but doesn't |
| `ground_z` | `-1.6` | Ground height in the lidar frame |

Launch arguments: `params_file`, `calibration_file` (default: the one in `camera_preprocessing`)
and `use_sim_time`.

## Limits

- **Outside the image, the camera can't help.** It covers about 47 degrees to each side. The
  persistent "cars" PointPillars reports at about (3, 24) m, and most of its stray person boxes,
  are outside, so they stay.
- A car hidden behind a person counts as "not seen by the camera", so its score is halved for
  those frames. Tracking should bridge this.
- Camera-only boxes have a measured position but an assumed size, and a car's heading is a guess.
- The position correction for camera-only boxes was fitted to one parked car and one person.
