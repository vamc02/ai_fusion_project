# ai_fusion_project

ROS 2 Humble lidar and radar perception for a lidar/camera/radar late-fusion pipeline.
Each sensor is preprocessed by its own node, and detectors read the processed topics:

```
/velodyne/points_raw --> lidar_preprocessing --> /processed/lidar --> pointpillars_ros --> /pointpillars/detections
                                                                  --> centerpoint_ros  --> /centerpoint/detections
/PointCloudDetection --> radar_preprocessing --> /processed/radar --> late_fusion (velocity)
/blackfly_s/cam0/image_rectified --> yolo_ros --> /yolo/detections

/pointpillars/detections + /yolo/detections + /processed/radar --> late_fusion --> /fusion/detections
/fusion/detections + /ego/odom --> tracking --> /tracking/tracks
/radar/ego_velocity + /velodyne/imu --> odometry (radar_imu) --> /odometry/radar_imu
/velodyne/points_raw                --> odometry (kiss_icp)  --> /odometry/kiss_icp (off; comparison only)
/velodyne/points_raw + /velodyne/imu --> odometry (fast_lio) --> /odometry/fast_lio
/odometry/radar_imu + /odometry/fast_lio --> odometry (ego_odometry, average) --> /ego/odom
```

## Layout

```
docker/
  Dockerfile_amd64         ROS 2 Humble + CUDA 12.4 + PyTorch + OpenPCDet + YOLO, for x86_64
                           PCs with an NVIDIA GPU (image: ai_fusion:amd64, runs every node)
scripts/
  run_container.sh         start a container with the workspace, bags, GPU and X11
  attach.sh                open another shell in that container
  tmux.sh                  the whole pipeline in one tmux window
ws/config/
  ai_fusion.rviz           the RViz2 layout for every node (see preprocessing_bringup's README)
ws/src/
  lidar_preprocessing/     non-return removal, ring or voxel downsampling
  radar_preprocessing/     crop, quality filter, Doppler ego-compensation, TF
  preprocessing_bringup/   one launch file for all preprocessing nodes
  pointpillars_ros/        KITTI-pretrained PointPillars: car, person and cyclist 3D boxes
  centerpoint_ros/         nuScenes-pretrained CenterPoint: 10 classes of 3D boxes with velocity
  yolo_ros/                COCO-pretrained YOLO11m: 2D boxes on the camera, rule-based cyclist
  late_fusion/             pairs the 3D and 2D boxes into one list of objects, with radar velocity
  tracking/                multi-object tracking of the fused objects: IDs, velocity, voted class
  odometry/                ego-motion odometry from three sources, as nav_msgs/Odometry:
    odometry/              radar + IMU, KISS-ICP (lidar), the FAST-LIO adapter, /ego/odom; ego.py
    fast_lio/              FAST-LIO2 (lidar + IMU), vendored from hku-mars (GPL-2.0)
    livox_ros_driver2/     only Livox's message definitions, which FAST-LIO needs to build
```

Not in git: `ws/build`, `ws/install`, `ws/log` (made by colcon), `ws/models` (downloaded),
and the bags, which live in `~/rosbags`.

## Setup (once)

ROS only runs inside Docker. From the repository root:

```bash
docker build -f docker/Dockerfile_amd64 -t ai_fusion:amd64 docker

# PointPillars checkpoint from OpenPCDet's model zoo (KITTI, non-commercial licence)
mkdir -p ws/models
scripts/run_container.sh gdown 1wMxWTpU1qUoY3DsCH31WJmvJxcjFXKlm -O /ws/models/pointpillar_7728.pth
# yolo_ros downloads its own weights to ws/models/yolo11m.pt on the first run

# CenterPoint checkpoint from OpenPCDet's model zoo (nuScenes, non-commercial licence)
scripts/run_container.sh \
  gdown 1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v -O /ws/models/cbgs_dyn_pp_centerpoint.pth

scripts/run_container.sh bash -c 'source /opt/ros/humble/setup.bash && colcon build --symlink-install'
```

## Run

### With tmux

```bash
scripts/tmux.sh            # or: scripts/tmux.sh studentProject1
scripts/tmux.sh stop       # close everything
```

This opens eight panes with the commands already typed in. Click a pane and press Enter, in order
from 1 to 8. Wait until PointPillars and YOLO have loaded (about 15 s) before starting the bag.

### By hand

Start a container, then open one more shell in it for each further step:

```bash
scripts/run_container.sh   # first terminal
scripts/attach.sh          # each further terminal
```

In every shell:

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash
```

Then, one per shell:

```bash
ros2 launch pointpillars_ros pointpillars.launch.py      # wait ~10 s for the model to load
ros2 launch yolo_ros yolo.launch.py                      # wait for the model to load
ros2 launch centerpoint_ros centerpoint.launch.py         # optional, instead of or with PointPillars
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 launch late_fusion late_fusion.launch.py
ros2 launch odometry odometry.launch.py                 # ego odometry (/ego/odom) for tracking
ros2 launch tracking tracking.launch.py
ros2 bag play /bags/studentProject --clock --topics /PointCloudDetection /tf_static \
  /velodyne/points_raw /blackfly_s/cam0/image_rectified /velodyne/imu /sd_current_twist
rviz2 -d config/ai_fusion.rviz --ros-args -p use_sim_time:=true
```

Each package's README has its parameters and outputs.

## Notes

- Build as your own user (the scripts do), or `ws/install` ends up owned by root.
- A container that has been running across laptop sleeps can lose the GPU
  (`nvidia-smi` says "Failed to initialize NVML"). Start a new container.
- The unit tests run without the GPU: `python3 -m pytest ws/src/<package>/test` inside a container.
