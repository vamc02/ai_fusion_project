# yolo_ros

ROS 2 Humble node that runs COCO-pretrained YOLO11m on the preprocessed camera image, for the
late-fusion pipeline.

```
/processed/camera --> 1. YOLO11m (80 classes, conf 0.6) --> 2. temporal filter --> /yolo/detections
                                                                              --> /yolo/image
```

The input comes from `camera_preprocessing`, which letterboxes the frame to 640x640.

## Run

Runs in the `humble_pointpillars` image. The YOLO11m weights are downloaded to
`/ws/models/yolo11m.pt` on the first run.

```bash
ros2 launch yolo_ros yolo.launch.py                          # wait for the model to load
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 bag play /bags/studentProject --clock --topics /blackfly_s/cam0/image_rectified
ros2 run rqt_image_view rqt_image_view /yolo/image
```

## Output

- `/yolo/detections` (`vision_msgs/Detection2DArray`)
- `/yolo/image` (`sensor_msgs/Image`): the 640x640 image with the boxes drawn

YOLO11m, pretrained on COCO, no training. All 80 classes, confidence
>= 0.6. Boxes are mapped back to **original 1920x1200 pixels**:
`bbox.center` = box centre, `bbox.size_x/y` = width/height,
`results[0].hypothesis.class_id` = class name (`car`, `person`, ...),
`results[0].hypothesis.score` = confidence. Every message carries the original camera
header, and there is one message per frame, also when it has no detections.

## Temporal filter

YOLO looks at each frame on its own, so it produces some one-frame
"flicker" false positives. On the studentProject data, a pedestrian's shoes and shadow
are detected as a `skateboard` in 9 frames, and the ego car's hood as a `car` once. A box
is kept only if the same class (IoU >= 0.3) is found in at least 5 of 9 frames:

| `temporal_filter` | window | delay | studentProject result (car / person / skateboard kept) |
|---|---|---|---|
| `centered` (default) | 4 frames before + 4 after | 4 frames (0.4 s), published with the original stamp | 229/230, 150/150, 0/9 |
| `causal` | current + 8 previous, objects followed frame to frame | none, but a new object appears after 5 frames | 225/230, 146/150, 0/9 |
| `off` | – | none | raw YOLO |

## Parameters

Set in `config/yolo.yaml`. The most important ones:

| Parameter | Default | Meaning |
|---|---|---|
| `device` | `''` | auto: first GPU if available, else CPU. Or `cpu`, `0` |
| `conf` | `0.6` | Confidence threshold |
| `temporal_filter` | `centered` | `centered`, `causal` or `off` |
| `orig_width`, `orig_height` | `1920`, `1200` | Original camera image size, to map boxes back to its pixels |

YOLO11m takes about 190 ms per frame on a laptop CPU, so the camera's 10 Hz needs a GPU.
