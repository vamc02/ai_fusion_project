# centerpoint_ros

Detects 10 classes of objects, with their velocity, in the lidar cloud with OpenPCDet's
nuScenes-pretrained CenterPoint (CenterPoint-PointPillar, 0.2 m pillars). An alternative to
`pointpillars_ros`; `late_fusion` uses PointPillars.

```mermaid
flowchart LR
  in(["/processed/lidar<br/>PointCloud2"]) --> node["centerpoint<br/>turn 90°, z shift, intensity 0-255,<br/>stack 4 earlier clouds,<br/>CenterPoint on the GPU"]
  node --> det(["/centerpoint/detections<br/>Detection3DArray"])
  node --> mk(["/centerpoint/markers<br/>MarkerArray"])
```

It reads the output of `lidar_preprocessing`, which removes non-returns and downsamples.
This node only applies the changes specific to this model.

## How it differs from pointpillars_ros

Both read `/processed/lidar`, run an OpenPCDet model and publish the same message types.

| | pointpillars_ros | centerpoint_ros |
|---|---|---|
| Training data | KITTI (x forward) | nuScenes (y forward, x right): points are turned 90° and boxes turned back |
| Height shift | −0.15 m (ground to KITTI's −1.73 m) | −0.24 m (ground to nuScenes' −1.84 m) |
| Intensity | 0–1 | 0–255 whole numbers |
| Clouds per detection | 1 | 5: the cloud plus the 4 before it, with a time-lag column (nuScenes: 10 at 20 Hz) |
| Coverage | x 0 to 69 m, y ±39.68 m (front only) | ±51.2 m all around |
| Classes | car, person | car, truck, construction_vehicle, bus, trailer, barrier, motorcycle, bicycle, person, traffic_cone |
| Velocity | no | yes (velocity arrows in the markers) |

`pedestrian` is published as `person`, the class_id pointpillars_ros and yolo_ros use.

## Setup

Run this once, from `~/code/ai_fusion_project`, after building the image
(`docker/Dockerfile_amd64`, see the top-level README). It includes torch-scatter, which
CenterPoint needs.

```bash
# CenterPoint-PointPillar checkpoint linked from OpenPCDet's model zoo (nuScenes, non-commercial licence)
mkdir -p ws/models
scripts/run_container.sh \
  gdown 1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v -O /ws/models/cbgs_dyn_pp_centerpoint.pth
```

## Build and run

```bash
scripts/run_container.sh

# inside the container
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 launch centerpoint_ros centerpoint.launch.py

# then, each in another shell in the same container (scripts/attach.sh), after the model loads
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 bag play /bags/studentProject --clock --topics /PointCloudDetection /tf_static /velodyne/points_raw
```

Launch arguments: `params_file`, `use_sim_time` (default `true`, for the bag's clock), and
`rviz` (default `false`; `rviz:=true` opens the project's layout, `ws/config/ai_fusion.rviz`).

The model was tested offline on clouds downsampled with `method: ring`, `ring_step: 4`
(128 → 32 beams, the beam count of the nuScenes sensor). `lidar_preprocessing` defaults to
`voxel`; set `downsample.method: ring` in `lidar_preprocessing/config/lidar_preprocessing.yaml`
to match.

## Output

Both topics use the input cloud's frame (`velodyne`, x forward) and header stamp.

| Topic | Type | Contents |
|---|---|---|
| `/centerpoint/detections` | `vision_msgs/Detection3DArray` | Boxes (z at the box centre) with a `class_id` and a score |
| `/centerpoint/markers` | `visualization_msgs/MarkerArray` | Boxes, labels and velocity arrows (1 s of motion) for RViz |

## Parameters

Set in `config/centerpoint.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `input_reliable` | `true` | Reliable subscription, depth 1: no clouds lost in transport (best effort lost 16 % of the scans on studentProject4). Only connects to a reliable publisher such as `ros2 bag play`; set `false` for a best-effort publisher (a live driver) |
| `rotate_z_deg` | `90.0` | Turn about z before inference, undone on the boxes: sensor x-forward → nuScenes y-forward |
| `z_offset` | `-0.24` | Added to z before inference and removed from the boxes, to match nuScenes' ground height |
| `intensity_scale` | `6000.0` | Raw intensity that becomes 255; larger values are clipped |
| `min_range` | `1.0` | Points closer than this (m) are dropped |
| `sweeps.count` | `4` | Earlier clouds stacked under each cloud: 0.4 s at 10 Hz, close to nuScenes' 9 at 20 Hz |
| `sweeps.max_age` | `1.5` | Clouds older than this (s) are not stacked |
| `score_threshold.<class>` | `0.3` | Minimum score to publish, per nuScenes class; not tuned, as the bags have no labels |
| `input_topic` | `/processed/lidar` | Preprocessed cloud with `x, y, z, intensity` |

## Notes from the studentProject bags

Tested offline before this node, with MMDetection3D's CenterPoint-Pillar on the 236 frames
of `studentProject` (ring 4, 9 sweeps, score ≥ 0.3), comparing no turn with the 90° turn:

| | 0° | 90° |
|---|---|---|
| Boxes that reappear in the next frame (same class, < 1 m) | 78% | 78% |
| Frames with the walking person (within 20 m in front) | 160 | 162 |
| Median score of the walking person | 0.49 | 0.62 |
| Pedestrian boxes on a fixed object at about x −12, y 24 m | 18 | 466 |

There are no labels, so this counts boxes by location, without checking each one. That run
used MMDetection3D's checkpoint, not OpenPCDet's, so numbers from this node will differ.
For the same frame, this node builds exactly the same 10-cloud input as that offline
dataset (checked on frame 100: 160,352 points, identical).

## Limitations

- The sensor must not move: earlier clouds are stacked without motion compensation. Both
  bags are stationary; a moving recording needs odometry or TF to align the sweeps.
- It was trained on a different lidar (nuScenes' 32 beams), so accuracy on this sensor is unknown.
- The first 4 clouds after start (or after the bag loops) have fewer sweeps, so detections are weaker.
- Each frame is processed independently, so boxes can flicker.
- The nuScenes dataset is licensed for non-commercial use, so check this before commercial use.
