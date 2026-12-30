# pointpillars_ros

Detects cars, people and cyclists in the lidar cloud with OpenPCDet's KITTI-pretrained
PointPillars.

```mermaid
flowchart LR
  in(["/processed/lidar<br/>PointCloud2"]) --> node["pointpillars<br/>z shift, intensity scale,<br/>PointPillars on the GPU"]
  node --> det(["/pointpillars/detections<br/>Detection3DArray"])
  node --> mk(["/pointpillars/markers<br/>MarkerArray"])
```

It reads the output of `lidar_preprocessing`, which removes non-returns and downsamples.
This node only applies the changes specific to this model.

## Setup

Run these once, from `~/code/ai_fusion_project`. The image includes OpenPCDet.

```bash
docker build -f docker/Dockerfile_amd64 -t ai_fusion:amd64 docker

# PointPillars checkpoint linked from OpenPCDet's model zoo
mkdir -p ws/models
docker run --rm -u $(id -u):$(id -g) -e HOME=/tmp -v $PWD/ws:/ws ai_fusion:amd64 \
  gdown 1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm -O /ws/models/pointpillar_7728.pth
```

## Build and run

```bash
cd ~/code/ai_fusion_project/ws
docker run --rm -it --gpus all -u $(id -u):$(id -g) -e HOME=/tmp \
  -v $PWD:/ws -v ~/rosbags:/bags:ro -w /ws ai_fusion:amd64 bash

# inside the container
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch pointpillars_ros pointpillars.launch.py

# then, each in another shell in the same container (docker exec), after the model loads
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 bag play /bags/studentProject --clock --topics /PointCloudDetection /tf_static /velodyne/points_raw
```

RViz2 needs X: add `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix` and run `xhost +local:`.

Launch arguments: `params_file`, `use_sim_time` (default `true`, for the bag's clock), and
`rviz` (default `false`; `rviz:=true` opens the project's layout,
`ws/config/ai_fusion.rviz`).

## Output

Both topics use the input cloud's frame and header stamp.

| Topic | Type | Contents |
|---|---|---|
| `/pointpillars/detections` | `vision_msgs/Detection3DArray` | Boxes with `class_id` of `car`, `person` or `cyclist`, and a score |
| `/pointpillars/markers` | `visualization_msgs/MarkerArray` | Boxes and labels for RViz |

## Parameters

Set in `config/pointpillars.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `input_reliable` | `true` | Reliable subscription, depth 1: no clouds lost in transport (best effort lost 16 % of the scans on studentProject4). Only connects to a reliable publisher such as `ros2 bag play`; set `false` for a best-effort publisher (a live driver) |
| `z_offset` | `-0.15` | Added to z before inference and removed from the boxes, to match KITTI's ground height |
| `intensity_scale` | `1300.0` | Raw intensity is divided by this and clipped to 0-1 |
| `score_threshold.car`, `.person`, `.cyclist` | `0.3`, `0.2`, `0.3` | Minimum score to publish; chosen by eye, as the bags have no labels |
| `input_topic` | `/processed/lidar` | Preprocessed cloud with `x, y, z, intensity` |

## Limitations

- The model only covers x = 0 to 69 m and y = +/-39.68 m, so nothing behind the sensor is detected.
- It was trained on a different lidar (KITTI's 64 beams), so accuracy on this sensor is unknown.
- Each frame is processed independently, so boxes can flicker.
- The KITTI dataset is licensed for non-commercial use, so check this before commercial use.
