# preprocessing_bringup

One launch file that starts the lidar and the radar preprocessing. Each sensor has its own
package and node, so they can be developed separately.

```mermaid
flowchart LR
  raw(["/velodyne/points_raw"]) --> lp["lidar_preprocessing"]
  lp --> pl(["/processed/lidar"])
  rad(["/PointCloudDetection"]) --> rp["radar_preprocessing"]
  rp --> pr(["/processed/radar"])
  rp --> ev(["/radar/ego_velocity"])
  pl --> next1["pointpillars_ros, late_fusion"]
  pr --> next2["late_fusion"]
  ev --> next3["odometry"]
```

The camera has no preprocessing node: `yolo_ros` reads the already rectified 1920x1200 bag image
directly (no crop, no undistortion) and returns the boxes in the same pixels.

The launch file only starts the two nodes. Play the bag and open RViz2 yourself.

## Run

```bash
ros2 launch preprocessing_bringup preprocessing.launch.py
```

Launch arguments:

| Argument | Default | Meaning |
|---|---|---|
| `lidar`, `radar` | `true` | Turn either node off |
| `lidar_params_file`, `radar_params_file` | each package's `config/*.yaml` | Parameter files |
| `use_sim_time` | `true` | Use `/clock`, so play bags with `ros2 bag play --clock`; set `false` for live sensors |

## Example session

Each command in its own shell in the same container:

```bash
ros2 launch pointpillars_ros pointpillars.launch.py      # wait ~10 s for the model to load
ros2 launch yolo_ros yolo.launch.py                      # wait for the model to load
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 bag play /bags/studentProject --clock \
  --topics /PointCloudDetection /tf_static /velodyne/points_raw \
  /blackfly_s/cam0/image_rectified
rviz2 -d config/ai_fusion.rviz --ros-args -p use_sim_time:=true    # from /ws
```

`ws/config/ai_fusion.rviz` is the project's one RViz2 layout; `rviz:=true` in the PointPillars,
CenterPoint and radar launch files opens it too. It shows the processed lidar, the processed radar coloured by
compensated velocity, the PointPillars, CenterPoint and fused boxes, and the camera image with
the YOLO boxes. The raw lidar, raw radar (coloured by `v`) and the sensor frames (TF) are off by
default. Displays whose node is not running stay empty; tick or untick them in the Displays
panel. The tools bar has Interact, Move Camera, Select, Focus Camera and Measure.
