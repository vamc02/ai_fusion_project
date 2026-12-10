# ai_fusion_project

ROS 2 Humble lidar and radar perception for a lidar/camera/radar late-fusion pipeline.
Each sensor is preprocessed by its own node, and detectors read the processed topics:

```
/velodyne/points_raw --> lidar_preprocessing --> /processed/lidar --> pointpillars_ros --> /pointpillars/detections
                                                                  --> centerpoint_ros  --> /centerpoint/detections
/PointCloudDetection --> radar_preprocessing --> /processed/radar --> (fusion, later)
/blackfly_s/cam0/image_rectified --> camera_preprocessing --> /processed/camera --> yolo_ros --> /yolo/detections

/pointpillars/detections + /yolo/detections --> late_fusion --> /fusion/detections
```

## Layout

```
docker/
  Dockerfile               ROS 2 Humble + CUDA 12.4 + PyTorch (image: humble_image)
  Dockerfile.pointpillars  humble_image + OpenPCDet + YOLO (image: humble_pointpillars)
  Dockerfile.centerpoint   humble_pointpillars + torch-scatter (image: humble_centerpoint)
scripts/
  run_container.sh         start a container with the workspace, bags, GPU and X11
  attach.sh                open another shell in that container
  tmux.sh                  the whole pipeline in one tmux window
ws/config/
  ai_fusion.rviz           the RViz2 layout for every node (see preprocessing_bringup's README)
ws/src/
  lidar_preprocessing/     non-return removal, ring or voxel downsampling
  radar_preprocessing/     crop, quality filter, Doppler ego-compensation, TF
  camera_preprocessing/    letterbox to 640x640 for YOLO
  preprocessing_bringup/   one launch file for all preprocessing nodes, RViz2 layout
  pointpillars_ros/        KITTI-pretrained PointPillars: car and person 3D boxes
  centerpoint_ros/         nuScenes-pretrained CenterPoint: 10 classes of 3D boxes with velocity
  yolo_ros/                COCO-pretrained YOLO11m: 2D boxes on the camera, temporal filter
  late_fusion/             pairs the 3D and 2D boxes into one list of cars and people
```

Not in git: `ws/build`, `ws/install`, `ws/log` (made by colcon), `ws/models` (downloaded),
and the bags, which live in `~/rosbags`.

## Setup (once)

ROS only runs inside Docker. From the repository root:

```bash
docker build -t humble_image docker
docker build -f docker/Dockerfile.pointpillars -t humble_pointpillars docker

# PointPillars checkpoint from OpenPCDet's model zoo (KITTI, non-commercial licence)
mkdir -p ws/models
scripts/run_container.sh gdown 1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm -O /ws/models/pointpillar_7728.pth
# yolo_ros downloads its own weights to ws/models/yolo11m.pt on the first run

# Optional, for centerpoint_ros (see its README): image and nuScenes checkpoint
docker build -f docker/Dockerfile.centerpoint -t humble_centerpoint docker
IMAGE=humble_centerpoint scripts/run_container.sh \
  gdown 1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v -O /ws/models/cbgs_dyn_pp_centerpoint.pth

scripts/run_container.sh bash -c 'source /opt/ros/humble/setup.bash && colcon build --symlink-install'
```

## Run

### With tmux

```bash
scripts/tmux.sh            # or: scripts/tmux.sh studentProject1
scripts/tmux.sh stop       # close everything
```

This opens six panes with the commands already typed in. Click a pane and press Enter, in order
from 1 to 6. Wait until PointPillars and YOLO have loaded (about 15 s) before starting the bag.

### By hand

Start a container, then open one more shell in it for each further step:

```bash
scripts/run_container.sh   # first terminal
scripts/attach.sh          # each further terminal
```

For centerpoint_ros, put `IMAGE=humble_centerpoint` before both commands; that image also
runs every other node.

In every shell:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

Then, one per shell:

```bash
ros2 launch pointpillars_ros pointpillars.launch.py      # wait ~10 s for the model to load
ros2 launch yolo_ros yolo.launch.py                      # wait for the model to load
ros2 launch centerpoint_ros centerpoint.launch.py         # optional; needs IMAGE=humble_centerpoint
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 launch late_fusion late_fusion.launch.py
ros2 bag play /bags/studentProject --clock --topics /PointCloudDetection /tf_static \
  /velodyne/points_raw /blackfly_s/cam0/image_rectified
rviz2 -d $(ros2 pkg prefix late_fusion)/share/late_fusion/rviz/late_fusion.rviz \
  --ros-args -p use_sim_time:=true
rviz2 -d config/ai_fusion.rviz --ros-args -p use_sim_time:=true
```

Each package's README has its parameters and outputs.

## Notes

- Build as your own user (the scripts do), or `ws/install` ends up owned by root.
- A container that has been running across laptop sleeps can lose the GPU
  (`nvidia-smi` says "Failed to initialize NVML"). Start a new container.
- The unit tests run without the GPU: `python3 -m pytest ws/src/<package>/test` inside a container.
