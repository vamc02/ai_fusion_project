# preprocessing_bringup

One launch file for all sensor preprocessing. Each sensor has its own package and node, so
they can be developed separately:

```
/velodyne/points_raw  --> lidar_preprocessing --> /processed/lidar --> pointpillars_ros
/PointCloudDetection  --> radar_preprocessing --> /processed/radar --> (fusion, later)
```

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
ros2 launch preprocessing_bringup preprocessing.launch.py
ros2 bag play /bags/studentProject --clock \
  --topics /PointCloudDetection /tf_static /velodyne/points_raw
rviz2 -d $(ros2 pkg prefix preprocessing_bringup)/share/preprocessing_bringup/rviz/preprocessing.rviz \
  --ros-args -p use_sim_time:=true
```

`rviz/preprocessing.rviz` shows the raw lidar (off by default), the processed lidar, the
processed radar coloured by compensated velocity, and the PointPillars boxes.
