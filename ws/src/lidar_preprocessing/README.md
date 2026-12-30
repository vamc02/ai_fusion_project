# lidar_preprocessing

Cleans the raw lidar cloud and downsamples it, so every detector reads the same `/processed/lidar`.

```mermaid
flowchart LR
  raw(["/velodyne/points_raw<br/>PointCloud2, 128 x 512"]) --> node["lidar_preprocessing<br/>1. remove non-returns<br/>2. downsample: voxel 0.2 m<br/>3. correct the stamp"]
  node --> out(["/processed/lidar<br/>PointCloud2: x y z intensity"])
```

Model-specific changes, such as PointPillars' height shift and intensity scaling, stay in
the detector node, so this output is the same for any model.

## Run

Started together with radar preprocessing by one launch file:

```bash
ros2 launch preprocessing_bringup preprocessing.launch.py
```

## Output

`/processed/lidar` (`sensor_msgs/PointCloud2`), same frame as the input, header stamp
shifted by `stamp_offset`, fields `x, y, z, intensity` (float32). Intensity keeps the sensor's raw values. `ring` is
dropped, because voxel averaging mixes beams.

## Parameters

Set in `config/lidar_preprocessing.yaml`:

| Parameter | Default | Meaning |
|---|---|---|
| `input_topic`, `output_topic` | `/velodyne/points_raw`, `/processed/lidar` | |
| `input_reliable` | `true` | Reliable subscription, depth 1: no clouds lost in transport (best effort lost 16 % of the scans on studentProject4). Only connects to a reliable publisher such as `ros2 bag play`; set `false` for a best-effort publisher (a live driver) |
| `fields.*` | `x y z intensity ring` | Input field names |
| `downsample.method` | `voxel` | `none`, `voxel` (mean of the points in each cube) or `ring` (keep every Nth beam) |
| `downsample.voxel_size` | `0.2` | Cube size in metres for `voxel` |
| `downsample.ring_step` | `4` | Keep every Nth beam for `ring`; 4 turns 128 beams into 32 |
| `stamp_offset` | `1775644925.355` | Seconds added to the header stamp, see below |
| `log_period` | `1.0` | Seconds between log lines with rate, point counts and time |

## Time stamps

The lidar's headers count seconds since the sensor started (about 4838 s in `studentProject`),
while the camera and radar use Unix time, so nothing could be matched by time. `stamp_offset`
converts lidar time to Unix time. The value comes from the lidar's IMU, which uses the same clock
and is recorded with almost no delay: recording time minus header stamp, minus about 1 ms. It is
the same in both studentProject bags, but changes whenever the sensor restarts. On a live
vehicle, synchronise the lidar's clock (PTP) and set it to `0.0`.

## Notes from the studentProject bags

Frames have 65,536 slots, of which about 64,100 are real returns.

| Method | Points out | Frames with a person box on the walking path* |
|---|---|---|
| `none` | 64k | 192/400 |
| `voxel` 0.2 | 28k | 344/400 |
| `ring` 4 | 16k | 319/400 |

\*PointPillars detection counts on both bags. There are no labels, so this counts person
boxes where the person was seen to walk, without checking each one.
