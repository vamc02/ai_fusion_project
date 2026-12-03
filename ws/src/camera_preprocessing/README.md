# camera_preprocessing

ROS 2 Humble node that prepares the front-camera image for YOLO.

```
/blackfly_s/cam0/image_rectified --> letterbox to 640x640 (no crop) --> /processed/camera
```

The full frame is kept: no crop, and no undistortion, because the images are already
rectified. The 1920x1200 frame is resized to 640x400 (scale 1/3) and padded with grey (114) to
640x640 (120 px above and below), as Ultralytics does internally.

## Run

Started together with lidar and radar preprocessing by one launch file:

```bash
ros2 launch preprocessing_bringup preprocessing.launch.py
```

## Output

`/processed/camera` (`sensor_msgs/Image`, bgr8, 640x640), with the input header (stamp and
frame_id) unchanged.

## Parameters

Set in `config/camera_preprocessing.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic`, `output_topic` | `/blackfly_s/cam0/image_rectified`, `/processed/camera` | |
| `input_compressed` | `false` | `true` for `sensor_msgs/CompressedImage` |
| `imgsz` | `640` | Output width and height; must match `imgsz` in `yolo_ros` |

## Calibration

`config/camera_front_center_autoware_camera_calibration.yaml` holds the front camera's
intrinsics (OpenCV format, 1920x1200). This node doesn't use it; it is there for fusion.

- `/blackfly_s/cam0/image_rectified` is already undistorted: project with `CameraMat` only and
  don't apply `DistCoeff`. Lidar points projected this way line up with the car, the pedestrian
  and the buildings in both studentProject bags.
- `CameraExtrinsicMat` is a placeholder (identity). Use the `velodyne -> cam0` transform from
  `/tf_static`.
- Lidar and lidar IMU headers count from sensor start-up, not Unix time like the camera and
  radar. In both bags, Unix time is about lidar stamp + 1775644925.36 s.
