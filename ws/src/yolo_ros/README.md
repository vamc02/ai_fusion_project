# yolo_ros

ROS 2 Humble node that runs COCO-pretrained YOLO11m on the **full-resolution** front-camera
image, adds a rule-based `cyclist` class, and publishes 2D boxes for the late-fusion pipeline.

```
/blackfly_s/cam0/image_rectified --> 1. YOLO11m (imgsz 1920, 80 COCO classes)
   (1920x1200, from the bag)          2. cyclist rule (person riding a bicycle -> cyclist)
                                       3. confidence >= 0.6        --> /yolo/detections
                                                                    --> /yolo/image
```

There is no camera preprocessing node any more: the bag's camera topic is used directly. The
image is not cropped, not undistorted (it is already rectified) and not shrunk to 640.

## Run

Runs in the `ai_fusion:amd64` image. The YOLO11m weights are downloaded to
`/ws/models/yolo11m.pt` on the first run.

```bash
ros2 launch yolo_ros yolo.launch.py                          # wait for the model to load
ros2 bag play /bags/studentProject --clock --topics /blackfly_s/cam0/image_rectified
ros2 run rqt_image_view rqt_image_view /yolo/image
```

Full resolution needs an NVIDIA GPU for the camera's 10 Hz: YOLO11m at 1920 px takes about
1.5 s per frame on a laptop CPU (measured), roughly 50-80 ms on a mid-range GPU (estimate). On a
CPU, set `imgsz: 640` (boxes are still returned in original pixels, but distant objects are lost).

## Output

- `/yolo/detections` (`vision_msgs/Detection2DArray`), one message per frame, also when it has
  no detections, with the original camera header (stamp and frame_id):
  - `bbox.center`, `bbox.size_x/y`: box centre and size in **original 1920x1200 pixels**
  - `results[0].hypothesis.class_id`: class name (`car`, `person`, ..., `cyclist`)
  - `results[0].hypothesis.score`: confidence
- `/yolo/image` (`sensor_msgs/Image`): the full-resolution image with the boxes drawn
  (cyclists in thick magenta)

Every frame is processed on its own (no filtering across frames) and published as soon as
YOLO has run on it.

## Why full resolution

Measured on the studentProject data (conf 0.6):

| | 640 px | 1920x1200 |
|---|---|---|
| main car found | 228 / 235 frames | 234 / 235 |
| parked / distant cars | 6 boxes | 425 boxes |
| persons | 150 | 155 (5 = a real person far behind the car) |
| false `skateboard` | 8 | 2 |
| time per frame on CPU | ~0.17 s | ~1.5 s |

## Cyclist class (rule-based, no training)

COCO has `person` and `bicycle` but no `cyclist`. In `cyclist_rule.py`, a person and a bicycle
become ONE `cyclist` box when

1. at least 30% of the bicycle box lies inside the person box,
2. the person's horizontal centre is over the bike (not beside it), and
3. the person's top is above the bike's top (riding, not crouching in front of it).

Each person and bicycle is used once (most overlapping pair first). The cyclist box is the
union of the two (rider + bike, as in KITTI) and its score is the lower of the two
confidences. The bicycle may be as low as `bike_conf` (0.4), because the rider hides part of
it; every other box needs `conf` (0.6). Unpaired persons and bicycles stay as they are.

Tested on 91 frames with cyclists (2048x1024): 167 cyclists in 77 frames, visually mostly
correct; people walking beside a bike and parked bikes are not merged. Known limits: the rule
only sees 2D boxes, so an e-scooter that YOLO calls `bicycle` gives a false cyclist, a
pedestrian right behind a parked bike can look like a rider, and a rider whose bike YOLO misses
stays `person`.

For late fusion, map the camera classes to the PointPillars (KITTI) classes by name:

| `class_id` | PointPillars |
|---|---|
| `car`, `truck`, `bus` | `Car` |
| `person` | `Pedestrian` |
| `cyclist` | `Cyclist` |

## Calibration (for fusion)

`config/camera_front_center_autoware_camera_calibration.yaml` holds the front camera's
intrinsics (OpenCV format, 1920x1200). It moved here from the former `camera_preprocessing`
package. This node doesn't use it; it is installed with the package for the fusion stage.

- `/blackfly_s/cam0/image_rectified` is already undistorted: project lidar points with
  `CameraMat` only and don't apply `DistCoeff`. Lidar points projected this way line up with
  the car, the pedestrian and the buildings in both studentProject bags.
- The YOLO boxes are in the same 1920x1200 pixels, so projected lidar points and boxes can be
  compared directly.
- `CameraExtrinsicMat` is a placeholder (identity). Use the `velodyne -> cam0` transform from
  `/tf_static`.
- Lidar and lidar IMU headers count from sensor start-up, not Unix time like the camera and
  radar. `lidar_preprocessing` corrects this (`stamp_offset`).

## Parameters

Set in `config/yolo.yaml`. The most important ones:

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic` | `/blackfly_s/cam0/image_rectified` | camera topic in the bag |
| `input_compressed` | `false` | `true` for `sensor_msgs/CompressedImage` |
| `input_reliable` | `false` | `false` = best effort (connects to any publisher, can drop frames); `true` = reliable (only with a reliable publisher; check with `ros2 topic info -v`) |
| `device` | `''` | auto: first GPU if available, else CPU. Or `cpu`, `0` |
| `conf` | `0.6` | confidence threshold |
| `imgsz` | `1920` | YOLO input size; 640 = old shrunk setting |
| `publish_annotated` | `true` | publish `/yolo/image` (set `false` to save time) |
| `cyclist_rule` | `true` | merge riding person + bicycle into `cyclist` |
| `bike_conf` | `0.4` | minimum bicycle confidence for pairing with a rider |
| `min_bike_covered` | `0.3` | fraction of the bicycle box inside the person box |

## Tests

The tests run without ROS and without a GPU:

```bash
python3 -m pytest yolo_ros/test     # from the folder that contains yolo_ros
```
