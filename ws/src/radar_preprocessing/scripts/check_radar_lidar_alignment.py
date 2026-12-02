#!/usr/bin/env python3
"""Check the radar -> lidar extrinsic against the data in stationary rosbags.

Radar returns that persist over the bag are compared in bird's-eye view with
above-ground lidar returns. A yaw (and yaw + x/y) sweep around the recorded TF
shows whether a different extrinsic would explain the data better. Elevation is
ignored because it is noisy at range.

The method checks itself: a known yaw error is injected and must be recovered,
and the residual is compared with reflectors at randomized azimuths.

Usage: check_radar_lidar_alignment.py <out_dir> <bag_dir> [<bag_dir> ...]
"""

import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rosbag2_py  # noqa: E402
from rclpy.serialization import deserialize_message  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402

from radar_preprocessing import pipeline as pl  # noqa: E402
from radar_preprocessing.cloud_io import pointcloud2_to_array  # noqa: E402

RADAR_TOPIC = '/PointCloudDetection'
LIDAR_TOPIC = '/velodyne/points_raw'
LIDAR_EVERY = 5            # use every Nth scan; the scene is static
MAX_RANGE = 100.0          # [m] same as the node's crop
STATIC_V = 0.1             # [m/s] radar points slower than this are static
CELL = 0.5                 # [m] radar-frame BEV cell for persistence
MIN_PERSISTENCE = 0.3      # fraction of frames a reflector must appear in
TAU = 2.0                  # [m] nearest-neighbour distances are truncated here
YAWS = np.radians(np.arange(-6.0, 6.01, 0.1))
OFFSETS = np.arange(-1.0, 1.01, 0.2)
RANGE_BINS = [(0, 30), (30, 60), (60, 100)]
INK, MUTED, SURFACE, LIDAR_GRAY, SERIES = ('#0b0b0b', '#52514e', '#fcfcfb', '#b4b2ab',
                                           ('#2a78d6', '#eb6834'))


def read_bag(path):
    """Return (R, t) radar->velodyne, radar frames, and above-ground lidar points."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(
        topics=[RADAR_TOPIC, LIDAR_TOPIC, '/tf_static']))
    tf, radar, lidar = None, [], []
    scan = 0
    while reader.has_next():
        topic, data, _ = reader.read_next()
        if topic == '/tf_static':
            for t in deserialize_message(data, TFMessage).transforms:
                if t.header.frame_id == 'velodyne' and t.child_frame_id == 'radar':
                    q, p = t.transform.rotation, t.transform.translation
                    tf = pl.quat_to_rot(q.x, q.y, q.z, q.w), np.array([p.x, p.y, p.z])
        elif topic == RADAR_TOPIC:
            a = pointcloud2_to_array(deserialize_message(data, PointCloud2))
            keep = (np.abs(a['v']) < STATIC_V) & (a['r'] <= MAX_RANGE)
            radar.append(np.c_[a['x'][keep], a['y'][keep], a['z'][keep]].astype(float))
        else:
            if scan % LIDAR_EVERY == 0:
                a = pointcloud2_to_array(deserialize_message(data, PointCloud2))
                xyz = np.c_[a['x'].ravel(), a['y'].ravel(), a['z'].ravel()].astype(float)
                lidar.append(xyz[np.isfinite(xyz).all(axis=1)
                                 & (np.abs(xyz).sum(axis=1) > 0.01)])
            scan += 1
    if tf is None:
        raise RuntimeError(f'no velodyne -> radar TF in {path}')
    return tf, radar, np.concatenate(lidar)


def lidar_map(points):
    """Deduplicated BEV map of above-ground lidar returns, and the ground height."""
    near = points[np.linalg.norm(points[:, :2], axis=1) < 40.0]
    hist, edges = np.histogram(near[:, 2], bins=np.arange(-6.0, 1.0, 0.1))
    ground = edges[np.argmax(hist)]
    above = points[points[:, 2] > ground + 0.4]
    return np.unique(np.round(above[:, :2] / 0.1).astype(np.int64), axis=0) * 0.1, ground


def persistent_reflectors(frames):
    """Median radar-frame position of BEV cells occupied in enough frames."""
    pts = np.concatenate(frames)
    fid = np.repeat(np.arange(len(frames)), [len(f) for f in frames])
    cells = np.floor(pts[:, :2] / CELL).astype(np.int64)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    inv = inv.ravel()
    seen = np.unique(np.c_[inv, fid], axis=0)[:, 0]
    counts = np.bincount(seen, minlength=inv.max() + 1)
    return np.array([np.median(pts[inv == c], axis=0)
                     for c in np.flatnonzero(counts >= MIN_PERSISTENCE * len(frames))])


def to_bev(refl, rot, trans, yaw=0.0, dx=0.0, dy=0.0):
    """Radar-frame points -> velodyne BEV, with a yaw/x/y correction to the TF."""
    c, s = np.cos(yaw), np.sin(yaw)
    pts = refl @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    return (pl.transform_points(pts, rot, trans))[:, :2] + [dx, dy]


def yaw_matrix(refl, tree, rot, trans):
    """Truncated nearest-neighbour distance, shape (n_yaws, n_reflectors)."""
    return np.stack([np.minimum(tree.query(to_bev(refl, rot, trans, y))[0], TAU) for y in YAWS])


def analyse(path, rng):
    (rot, trans), frames, lidar = read_bag(path)
    occupied, ground = lidar_map(lidar)
    tree = cKDTree(occupied)
    refl = persistent_reflectors(frames)
    rngs = np.linalg.norm(refl, axis=1)

    costs = yaw_matrix(refl, tree, rot, trans)
    curve = costs.mean(axis=1)
    zero = np.argmin(np.abs(YAWS))
    boot = [np.degrees(YAWS[np.argmin(costs[:, rng.integers(0, len(refl), len(refl))].mean(axis=1))])
            for _ in range(500)]

    # Self-checks. Injection: rotating the reflectors by +e must be recovered as -e.
    inject = {}
    for err in (-3.0, -1.0, 1.0, 3.0):
        c, s = np.cos(np.radians(err)), np.sin(np.radians(err))
        shifted = refl @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
        inject[err] = float(np.degrees(YAWS[np.argmin(yaw_matrix(shifted, tree, rot, trans).mean(axis=1))]))
    # Null: same ranges and heights, random azimuths inside the radar FOV.
    null = []
    for _ in range(200):
        az = rng.uniform(-np.radians(60), np.radians(60), len(refl))
        horiz = np.linalg.norm(refl[:, :2], axis=1)
        fake = np.c_[horiz * np.cos(az), horiz * np.sin(az), refl[:, 2]]
        null.append(np.minimum(tree.query(to_bev(fake, rot, trans))[0], TAU))
    null = np.array(null)

    # Joint yaw + x/y search (x/y are only weakly observable in a static scene).
    joint = min(((np.minimum(tree.query(to_bev(refl, rot, trans, y, dx, dy))[0], TAU).mean(),
                  y, dx, dy) for y in YAWS[::2] for dx in OFFSETS for dy in OFFSETS),
                key=lambda v: v[0])

    by_range = {}
    for lo, hi in RANGE_BINS:
        m = (rngs >= lo) & (rngs < hi)
        if m.sum() >= 5:
            r_curve = costs[:, m].mean(axis=1)
            by_range[f'{lo}-{hi} m'] = {
                'reflectors': int(m.sum()),
                'median_nn_recorded_m': float(np.median(costs[zero, m])),
                'median_nn_random_m': float(np.median(null[:, m])),
                'best_yaw_deg': float(np.degrees(YAWS[np.argmin(r_curve)])),
            }
    summary = {
        'bag': os.path.basename(path.rstrip('/')),
        'radar_frames': len(frames), 'reflectors': len(refl),
        'lidar_ground_z_m': float(ground),
        'mean_nn_recorded_tf_m': float(curve[zero]),
        'median_nn_recorded_tf_m': float(np.median(costs[zero])),
        'mean_nn_best_yaw_m': float(curve.min()),
        'best_yaw_correction_deg': float(np.degrees(YAWS[np.argmin(curve)])),
        'best_yaw_ci95_deg': [float(v) for v in np.percentile(boot, [2.5, 97.5])],
        'mean_nn_random_azimuth_m': float(null.mean()),
        'random_azimuth_p1_of_mean_m': float(np.percentile(null.mean(axis=1), 1)),
        'injection_recovered_deg': {str(k): v for k, v in inject.items()},
        'joint_best': {'mean_nn_m': float(joint[0]), 'yaw_deg': float(np.degrees(joint[1])),
                       'dx_m': float(joint[2]), 'dy_m': float(joint[3])},
        'by_range': by_range,
    }
    plot = {'occupied': occupied, 'bev': to_bev(refl, rot, trans), 'curve': curve,
            'null': float(null.mean())}
    return summary, plot


def figure(results, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), facecolor=SURFACE,
                             gridspec_kw={'width_ratios': [1.25, 1]})
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(LIDAR_GRAY)
        ax.tick_params(colors=MUTED)
        ax.grid(True, color='#e8e7e2', linewidth=0.8)
        ax.set_axisbelow(True)

    summary, plot = results[0]
    ax = axes[0]
    occ = plot['occupied']
    occ = occ[(occ[:, 0] > -5) & (occ[:, 0] < 110) & (np.abs(occ[:, 1]) < 90)]
    ax.scatter(occ[:, 0], occ[:, 1], s=1, color=LIDAR_GRAY, linewidths=0, label='Lidar above ground')
    ax.scatter(plot['bev'][:, 0], plot['bev'][:, 1], s=64, color=SERIES[0], edgecolors=SURFACE,
               linewidths=1.5, label='Persistent radar return')
    ax.set_aspect('equal')
    ax.set_xlabel('x in velodyne frame (m)', color=MUTED)
    ax.set_ylabel('y in velodyne frame (m)', color=MUTED)
    ax.set_title(f'Radar over lidar with the recorded TF ({summary["bag"]})', color=INK, loc='left')
    ax.legend(frameon=False, loc='upper right', labelcolor=INK)

    ax = axes[1]
    for (summary, plot), color in zip(results, SERIES):
        ax.plot(np.degrees(YAWS), plot['curve'], color=color, linewidth=2, label=summary['bag'])
    ax.axvline(0.0, color=MUTED, linewidth=1, linestyle='--')
    ax.text(0.1, ax.get_ylim()[1], 'recorded TF', color=MUTED, va='top')
    ax.set_xlabel('yaw correction added to the TF (degrees)', color=MUTED)
    ax.set_ylabel(f'mean distance to nearest lidar return (m, capped at {TAU:.0f})', color=MUTED)
    ax.set_title('A dip at 0 means the recorded yaw fits best', color=INK, loc='left')
    ax.legend(frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor=SURFACE)


def main():
    out_dir, bags = sys.argv[1], sys.argv[2:]
    rng = np.random.default_rng(0)
    results = [analyse(b, rng) for b in bags]
    figure(results, os.path.join(out_dir, 'radar_lidar_alignment.png'))
    summaries = [s for s, _ in results]
    with open(os.path.join(out_dir, 'radar_lidar_alignment.json'), 'w') as f:
        json.dump(summaries, f, indent=2)
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
