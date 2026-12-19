# yolo_ros

ROS 2 Humble node that runs COCO-pretrained YOLO11m on the front-camera image, adds a
rule-based `cyclist` class, and publishes 2D boxes for the late-fusion pipeline.

```
/blackfly_s/cam0/image_rectified --> 1. YOLO11m (416x640 input, 80 COCO classes)
   (1920x1200, from the bag)          2. cyclist rule (person riding a bicycle -> cyclist)
                                       3. confidence >= 0.6        --> /yolo/detections
                                       4. boxes in 1920x1200 pixels --> /yolo/image
```

There is no camera preprocessing node: the whole bag image (not cropped, not undistorted
because it is already rectified) goes to YOLO, which shrinks it internally to 1/3 (640x400) and
pads it to 640x416 (`imgsz: [416, 640]`, height x width; YOLO needs multiples of 32). That is 35 %
fewer pixels than a 640x640 square with the same detail, because only 16 rows are padding instead
of 240. YOLO returns the boxes in the original 1920x1200 pixels, the pixels `late_fusion`
projects the lidar boxes into.

## Run

Runs in the `ai_fusion:amd64` image. The YOLO11m weights are downloaded to
`/ws/models/yolo11m.pt` on the first run.

```bash
ros2 launch yolo_ros yolo.launch.py                          # wait for the model to load
ros2 bag play /bags/studentProject --clock --topics /blackfly_s/cam0/image_rectified
ros2 run rqt_image_view rqt_image_view /yolo/image
```

Stop the node with Ctrl+C: it then prints a summary (see Shutdown log).

## Output

- `/yolo/detections` (`vision_msgs/Detection2DArray`), one message per frame, also when it has
  no detections, with the original camera header (stamp and frame_id):
  - `bbox.center`, `bbox.size_x/y`: box centre and size in **original 1920x1200 pixels**
  - `results[0].hypothesis.class_id`: class name (`car`, `person`, ..., `cyclist`)
  - `results[0].hypothesis.score`: confidence
- `/yolo/image` (`sensor_msgs/Image`): the full-size image with the boxes drawn
  (cyclists in thick magenta)

Every frame is processed on its own (no filtering across frames) and published as soon as
YOLO has run on it.

## Why 640 and not full resolution

`late_fusion` pairs every lidar frame with the camera frame taken at the same moment, and
accepts it only within +-0.06 s. With the camera at 10 Hz there is always one; if YOLO
processes only every second frame, about half of the lidar frames get no camera information.
So YOLO has to keep up with the camera's 10 Hz.

Measured on studentProject4 (393 camera frames, 10 Hz) on a GPU:

| | imgsz 640 | imgsz 1920 |
|---|---|---|
| frames processed | 360 / 393 | 192 / 393 |
| mean rate | 9.1 Hz | 4.9 Hz |
| longest gap between results | 0.5 s | 2.3 s |

Full resolution mainly helps with small, distant objects. Measured on the studentProject data
(conf 0.6, CPU):

| | 640 px | 1920x1200 |
|---|---|---|
| main car found | 228 / 235 frames | 234 / 235 |
| parked / distant cars | 6 boxes | 425 boxes |
| persons | 150 | 155 (5 = a real person far behind the car) |
| false `skateboard` | 8 | 2 (ignored by `late_fusion` anyway) |
| time per frame on CPU | ~0.17 s | ~1.5 s |

The test scenes show a few nearby objects (a car, two pedestrians, a bicycle), and distant
objects are not needed, so 640 is used. `imgsz: 1920` still works if they are ever needed,
but then needs a fast GPU (see Speed options).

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

Tested on 91 frames with cyclists (2048x1024, at imgsz 2048, not yet at 640): 167 cyclists in
77 frames, visually mostly correct; people walking beside a bike and parked bikes are not merged. Known limits: the rule
only sees 2D boxes, so an e-scooter that YOLO calls `bicycle` gives a false cyclist, a
pedestrian right behind a parked bike can look like a rider, and a rider whose bike YOLO misses
stays `person`. At imgsz 640 a half-hidden bicycle is harder to see; if riders often stay
`person`, lower `bike_conf` (e.g. to 0.3). `late_fusion` also turns a lidar cyclist paired with a
camera `person` into a cyclist.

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
| `imgsz` | `[416, 640]` | YOLO input size, [height, width] or one number (long side). Boxes are always in original pixels. Must match a TensorRT `.engine`. `1920` = full resolution |
| `half` | `false` | `true` = FP16 on an NVIDIA GPU: faster, confidences shift by about 0.01. Ignored on CPU |
| `queue_depth` | `10` | images kept while YOLO is busy (see Speed options) |
| `publish_annotated` | `true` | publish `/yolo/image` (shown in RViz; set `false` to save time) |
| `camera_rate` | `10.0` | camera rate in Hz, only used to count skipped frames in the shutdown log |
| `cyclist_rule` | `true` | merge riding person + bicycle into `cyclist` |
| `bike_conf` | `0.4` | minimum bicycle confidence for pairing with a rider |
| `min_bike_covered` | `0.3` | fraction of the bicycle box inside the person box |

## Shutdown log

When the node stops (Ctrl+C), it prints:

```
[INFO] 380 frames | person: 520, car: 375 | mean 45 ms per frame (max 120)
[INFO] time per frame, mean / max ms: decode 2.0 / 5.1, yolo 25.3 / 80.2, boxes 0.2 / 0.6, draw+publish 17.5 / 40.0
[INFO] delay (clock at publish - image stamp): mean 60 ms, max 180 ms
[INFO] processed 380, skipped about 13 (gaps in image stamps at 10 Hz), output 9.7 Hz
```

(the numbers are only an example)

- **time per frame**: where the time goes. `decode` = ROS image to numpy, `yolo` = the network
  incl. its own resizing, `boxes` = clipping and the cyclist rule, `draw+publish` = publishing
  the detections, drawing the boxes and publishing `/yolo/image`.
- **delay**: how late the detections are, measured on the node's clock (the bag's `/clock` with
  `use_sim_time`, which `ros2 bag play` publishes at 40 Hz, so it is accurate to about 25 ms).
  `late_fusion` waits at most `max_wait` (0.5 s) for a camera frame, so the maximum must stay
  well below that.
- **skipped**: camera frames that never reached YOLO (dropped while it was busy, or by the
  best-effort transport), counted from gaps in the image stamps. Gaps in the bag itself are
  counted too.

## Speed options

Try them in this order, and compare the shutdown logs:

1. `publish_annotated: false`, if `draw+publish` is large. `/yolo/detections` is all that
   `late_fusion` needs; `/yolo/image` is only for looking at.
2. `half: true` on an NVIDIA GPU, if `yolo` is large. Check afterwards that the same objects are
   still found (confidences change by about 0.01, so a box right at 0.6 can flip).
3. A TensorRT model (planned for the Jetson): build it once ON the machine that runs the node
   (an engine built on another GPU or TensorRT version does not run), with the same size as
   `imgsz`:

   ```bash
   yolo export model=/ws/models/yolo11m.pt format=engine half=True imgsz=416,640
   ```

   Then set `model_path` to the `.engine` file and keep `imgsz: [416, 640]`. A TensorRT model has
   a fixed input size, so a different `imgsz` makes it fail. No code change is needed. Until the
   `.engine` exists, keep `model_path` on the `.pt` file: only `.pt` weights can be downloaded.

`queue_depth` does not make YOLO faster. It decides what happens when YOLO is slower than the
camera: with `10` a short slow moment is buffered and caught up, and `late_fusion` still gets
those frames. If YOLO is slower than the camera all the time (e.g. at `imgsz: 1920` on a weak GPU),
the buffer stays full and every result is about 10 frames late; then `1` keeps each result fresh
and skips old frames instead.

## Tests

The tests run without ROS and without a GPU:

```bash
python3 -m pytest yolo_ros/test     # from the folder that contains yolo_ros
```
