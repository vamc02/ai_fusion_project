# camera_perception

Front-camera YOLO11m object detection for the late-fusion pipeline, run on the
**full-resolution 1920x1200 frames**: no resizing to 640, no cropping, no preprocessing node.

```mermaid
flowchart LR
  in(["/blackfly_s/cam0/image_rectified<br/>1920 x 1200"]) --> node["yolo_detector<br/>YOLO11m, imgsz 1920,<br/>80 COCO classes, conf 0.6,<br/>rule-based cyclist"]
  node --> det(["/yolo/detections"])
  node --> img(["/yolo/image"])
```

## Nodes

| node | subscribes | publishes |
|---|---|---|
| `yolo_detector` | camera `sensor_msgs/Image` or `CompressedImage` (`input_topic`) | `/yolo/detections`: `vision_msgs/Detection2DArray`; `/yolo/image`: 1920x1200 image with the boxes drawn |
| `camera_player` (optional) | – | `/blackfly_s/cam0/image_rectified` + `/camera/camera_info` from extracted PNG frames, when no bag is used |

**yolo_detector.** YOLO11m, pretrained on COCO, no training. The image is given to YOLO
as it is (no crop, no undistortion because the images are already rectified) with
`imgsz: 1920`. All 80 classes, confidence >= 0.6. Boxes are in **original 1920x1200 pixels**:
`bbox.center` = box centre, `bbox.size_x/y` = width/height,
`results[0].hypothesis.class_id` = class name (`car`, `person`, ...),
`results[0].hypothesis.score` = confidence. Every message carries the original camera
header, and there is one message per frame, also when it has no detections.
Every frame is processed on its own (no filtering across frames).

**Cyclist class (rule-based, no training).** COCO has `person` and `bicycle` but no
`cyclist`. In `cyclist_rule.py`, a person and a bicycle become ONE `cyclist` box when
(1) at least 30% of the bicycle box lies inside the person box, (2) the person's
horizontal centre is over the bike, and (3) the person's top is above the bike's top.
Each person and bicycle is used once (most overlapping pair first). The cyclist box is
the union of the two (rider + bike, as in KITTI) and its score is the lower of the two
confidences. The bicycle may be as low as `bike_conf` (0.4), because the rider hides part
of it; all other boxes need `conf` (0.6). Unpaired persons and bicycles stay as they are.
For late fusion, `class_id` `"cyclist"` maps to PointPillars' `Cyclist`
(`car`/`truck`/`bus` -> `Car`, `person` -> `Pedestrian`).

Tested on 91 frames with cyclists (2048x1024, imgsz 2048): 167 cyclists in 77 frames,
visually mostly correct; people walking beside a bike and parked bikes are not merged.
Known limits: the rule only sees 2D boxes, so an e-scooter that YOLO calls `bicycle` gives a
false cyclist, a pedestrian right behind a parked bike can look like a rider, and a rider
whose bike YOLO misses stays `person`.

**Why full resolution.** Measured on the studentProject data (conf 0.6, CPU):

| | 640 px | 1920x1200 |
|---|---|---|
| main car found | 228 / 235 frames | 234 / 235 |
| parked / distant cars | 6 boxes | 425 boxes |
| persons | 150 | 155 (5 = a real person far behind the car) |
| false `skateboard` | 8 | 2 |
| time per frame on CPU | ~0.17 s | ~1.5 s |

At 10 Hz the camera needs < 100 ms per frame, so full resolution needs an NVIDIA GPU
(roughly 50-80 ms on a mid-range card; estimate, not measured). On CPU, use
`imgsz: 640` in the config (the boxes are still returned in original pixels).

## Calibration (for fusion)

`config/camera_front_center_autoware_camera_calibration.yaml` holds the front camera's
intrinsics (OpenCV format, 1920x1200). It moved here from the former `camera_preprocessing`
package. `yolo_detector` doesn't use it; it is installed with this package for the fusion
stage, and `camera_player` reads it for `/camera/camera_info`.

- `/blackfly_s/cam0/image_rectified` is already undistorted: project lidar points with
  `CameraMat` only and don't apply `DistCoeff`. Lidar points projected this way line up with
  the car, the pedestrian and the buildings in both studentProject bags.
- The YOLO boxes are in the same 1920x1200 pixels, so projected lidar points and boxes can be
  compared directly.
- `CameraExtrinsicMat` is a placeholder (identity). Use the `velodyne -> cam0` transform from
  `/tf_static`.
- Lidar and lidar IMU headers count from sensor start-up, not Unix time like the camera and
  radar. `lidar_preprocessing` corrects this (`stamp_offset`).

## Setup

The base images have no ultralytics, so build one more image on top of `humble_pointpillars`
(from the repository root):

```bash
docker build -f docker/Dockerfile.yolo -t humble_yolo docker
IMAGE=humble_yolo scripts/run_container.sh bash -c \
  'source /opt/ros/humble/setup.bash && colcon build --symlink-install'
```

The YOLO11m weights are downloaded to `/ws/models/yolo11m.pt` on the first run.

## Run

Start the container with `IMAGE=humble_yolo scripts/run_container.sh`
(and `IMAGE=humble_yolo scripts/attach.sh` for more shells). Then:

```bash
ros2 bag info /bags/studentProject      # find the camera topic and its type
ros2 launch camera_perception camera_perception.launch.py
ros2 bag play /bags/studentProject --clock
ros2 run rqt_image_view rqt_image_view /yolo/image
```

If the camera topic is not `/blackfly_s/cam0/image_rectified`, or is a `sensor_msgs/CompressedImage`, set
`input_topic` / `input_compressed` in `config/camera_perception.yaml`, or pass your own
file with `params_file:=...`.

Without a bag, from extracted PNG frames (`camera/NNNNNN.png` + `camera_timestamps.csv`):

```bash
ros2 launch camera_perception camera_perception.launch.py \
  use_player:=true data_dir:=/path/to/data use_sim_time:=false
```

## Parameters

See `config/camera_perception.yaml`. The most important ones:

| parameter | default | meaning |
|---|---|---|
| `yolo_detector.input_topic` | `/blackfly_s/cam0/image_rectified` | camera topic in the bag |
| `yolo_detector.input_compressed` | `false` | `true` for `sensor_msgs/CompressedImage` |
| `yolo_detector.imgsz` | `1920` | YOLO input size; 640 = old shrunk setting |
| `yolo_detector.publish_annotated` | `true` | publish `/yolo/image` (set `false` to save time) |
| `yolo_detector.cyclist_rule` | `true` | merge riding person + bicycle into `cyclist` |
| `yolo_detector.bike_conf` | `0.4` | minimum bicycle confidence for pairing with a rider |
| `yolo_detector.min_bike_covered` | `0.3` | fraction of the bicycle box inside the person box |
| `yolo_detector.device` | `''` | auto: first GPU if available, else CPU. Or `cpu`, `0` |
| `yolo_detector.conf` | `0.6` | confidence threshold |

## Tests

The tests run without ROS and without a GPU:

```bash
python3 -m pytest ros2_2version/camera_perception/test
```
