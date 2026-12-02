# camera_perception

Front-camera preprocessing and YOLO11m object detection for the late-fusion pipeline.

```
<camera topic> --> preprocess --> /processed/camera --> yolo_detector --> /yolo/detections
                   (letterbox 640x640,                  (YOLO11m, 80 COCO classes,   --> /yolo/image
                    no crop)                             conf 0.6, temporal filter)
```

## Nodes

| node | subscribes | publishes |
|---|---|---|
| `preprocess` | camera `sensor_msgs/Image` or `CompressedImage` (`input_topic`) | `/processed/camera`: `sensor_msgs/Image`, 640x640 |
| `yolo_detector` | `/processed/camera` | `/yolo/detections`: `vision_msgs/Detection2DArray`; `/yolo/image`: 640x640 image with the boxes drawn |

**preprocess.** The full frame is kept: no crop, and no undistortion, because the
images are already rectified. The 1920x1200 frame is resized to 640x400 (scale 1/3)
and padded with grey (114) to 640x640 (120 px above and below), as Ultralytics does
internally. The header (stamp and frame_id) is copied unchanged.

**yolo_detector.** YOLO11m, pretrained on COCO, no training. All 80 classes, confidence
>= 0.6. Boxes are mapped back to **original 1920x1200 pixels**:
`bbox.center` = box centre, `bbox.size_x/y` = width/height,
`results[0].hypothesis.class_id` = class name (`car`, `person`, ...),
`results[0].hypothesis.score` = confidence. Every message carries the original camera
header, and there is one message per frame, also when it has no detections.

**Temporal filter.** YOLO looks at each frame on its own, so it produces some one-frame
"flicker" false positives. On the studentProject data, a pedestrian's shoes and shadow
are detected as a `skateboard` in 9 frames, and the ego car's hood as a `car` once. A box
is kept only if the same class (IoU >= 0.3) is found in at least 5 of 9 frames:

| `temporal_filter` | window | delay | studentProject result (car / person / skateboard kept) |
|---|---|---|---|
| `centered` (default) | 4 frames before + 4 after | 4 frames (0.4 s), published with the original stamp | 229/230, 150/150, 0/9 |
| `causal` | current + 8 previous, objects followed frame to frame | none, but a new object appears after 5 frames | 225/230, 146/150, 0/9 |
| `off` | – | none | raw YOLO |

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

If the camera topic is not `/camera/image_raw`, or is a `sensor_msgs/CompressedImage`, set
`input_topic` / `input_compressed` in `config/camera_perception.yaml`, or pass your own
file with `params_file:=...`.

## Parameters

See `config/camera_perception.yaml`. The most important ones:

| parameter | default | meaning |
|---|---|---|
| `preprocess.input_topic` | `/camera/image_raw` | camera topic in the bag |
| `preprocess.input_compressed` | `false` | `true` for `sensor_msgs/CompressedImage` |
| `yolo_detector.device` | `''` | auto: first GPU if available, else CPU. Or `cpu`, `0` |
| `yolo_detector.conf` | `0.6` | confidence threshold |
| `yolo_detector.temporal_filter` | `centered` | `centered`, `causal` or `off` |

YOLO11m takes about 190 ms per frame on a laptop CPU, so the camera's 10 Hz needs a GPU.
