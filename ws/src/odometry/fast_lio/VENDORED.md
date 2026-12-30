# FAST-LIO (vendored copy)

Copied from the ROS 2 branch of FAST-LIO, HKU MARS Lab (two changes, see below):

- Repository: https://github.com/hku-mars/FAST_LIO (branch `ROS2`)
- Commit: `cc3c9e8` ("Merge pull request #454 from pranavvkumar21/fix/ouster-nan-points")
- `include/ikd-Tree/`: https://github.com/hku-mars/ikd-Tree, commit `e2e3f4e` (a git submodule
  upstream, copied here as plain files)
- Licence: GPL-2.0 (see `LICENSE`; upstream's `package.xml` says BSD, the LICENSE file is GPL-2.0)

Changed: `src/laserMapping.cpp`, the subscription of the lidar cloud (PointCloud2) takes QoS
overrides from parameters (`qos_overrides./velodyne/points_raw.subscription.reliability`,
`depth`; marked `ai_fusion_project`). The default stays best effort (`SensorDataQoS`), as a
lidar driver publishes; `odometry/config/fast_lio.yaml` sets reliable for `ros2 bag play`,
because best effort lost 60 % of the 3 MB clouds when other nodes kept the CPU busy.

Changed: `src/laserMapping.cpp`, a lidar or IMU stamp more than 1 s older than the last one
(the bag was restarted) stops the node (`restart_on_loop_back`, marked `ai_fusion_project`);
upstream only clears its input buffer and keeps the map and state of the run before.
`odometry/launch/fast_lio.launch.py` starts it again (`respawn`).

Left out: `doc/` (128 MB of images and the paper), `rviz_cfg/`, the sample file in `PCD/`.
FAST-LIO writes `Log/*.txt` and `PCD/*.pcd` into this folder at run time; `.gitignore` keeps
them out of git.

It needs the message definitions of `livox_ros_driver2` to build, also for other lidars: the
stand-in package `../livox_ros_driver2` provides them. Our config, launch file and the adapter
to `/odometry/fast_lio` are in the `odometry` package (`../odometry`).

Paper: W. Xu, Y. Cai, D. He, J. Lin, F. Zhang, "FAST-LIO2: Fast Direct LiDAR-Inertial
Odometry", IEEE Transactions on Robotics, 2022.
