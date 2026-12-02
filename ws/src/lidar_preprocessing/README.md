# lidar_preprocessing

ROS 2 Humble node that cleans and optionally downsamples a lidar cloud, so detectors and
other consumers read `/processed/lidar` instead of the raw sensor topic.

```
/velodyne/points_raw --> 1. remove non-returns --> 2. downsample (none | ring | voxel) --> /processed/lidar
```

Model-specific changes, such as PointPillars' height shift and intensity scaling, stay in
the detector node, so this output is the same for any model.

## Run

Started together with radar preprocessing by one launch file:

```bash
ros2 launch preprocessing_bringup preprocessing.launch.py
```

## Output

`/processed/lidar` (`sensor_msgs/PointCloud2`), same frame and header stamp as the input,
fields `x, y, z, intensity` (float32). Intensity keeps the sensor's raw values. `ring` is
dropped, because voxel averaging mixes beams.

## Parameters

Set in `config/lidar_preprocessing.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic`, `output_topic` | `/velodyne/points_raw`, `/processed/lidar` | |
| `fields.*` | `x y z intensity ring` | Input field names |
| `downsample.method` | `voxel` | `none`, `voxel` (mean of the points in each cube) or `ring` (keep every Nth beam) |
| `downsample.voxel_size` | `0.2` | Cube size in metres for `voxel` |
| `downsample.ring_step` | `4` | Keep every Nth beam for `ring`; 4 turns 128 beams into 32 |
| `log_period` | `1.0` | Seconds between log lines with rate, point counts and time |

## Notes from the studentProject bags

Frames have 65,536 slots, of which about 64,100 are real returns.

| Method | Points out | Frames with a person box on the walking path* |
|---|---|---|
| `none` | 64k | 192/400 |
| `voxel` 0.2 | 28k | 344/400 |
| `ring` 4 | 16k | 319/400 |

\*PointPillars detection counts on both bags. There are no labels, so this counts person
boxes where the person was seen to walk, without checking each one.
