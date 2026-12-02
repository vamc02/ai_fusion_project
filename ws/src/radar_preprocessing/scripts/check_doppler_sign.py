#!/usr/bin/env python3
"""Check the radar's Doppler sign from moving targets in a stationary bag.

With a stationary sensor, a target's measured range rate must equal its Doppler
velocity if positive v means "moving away" (the convention of doppler.sign: 1.0).

Two independent tests, neither of which assumes a direction:

1. Tracks: moving detections are linked over time with a symmetric range gate,
   then the fitted dr/dt of each track is compared with its mean Doppler.
2. Look-ahead: from each moving detection, count matching detections later in
   the bag at r + v*dt and at r - v*dt.

Usage: check_doppler_sign.py <out_dir> <bag_dir> [<bag_dir> ...]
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
from sensor_msgs.msg import PointCloud2  # noqa: E402

from radar_preprocessing.cloud_io import pointcloud2_to_array  # noqa: E402

RADAR_TOPIC = '/PointCloudDetection'
MIN_SPEED = 0.5            # [m/s] detections slower than this are not "moving"
MAX_SPEED = 40.0           # [m/s] same as the node's velocity gate
MAX_GAP = 0.5              # [s] longest gap inside a track
AZ_GATE = np.radians(3.0)
MIN_POINTS = 6             # track quality gates
MIN_DURATION = 0.5         # [s]
MIN_TRAVEL = 1.0           # [m] |v| * duration must exceed range noise
LOOKAHEAD = (0.5, 1.0)     # [s]
LOOK_SPEED = 1.5           # [m/s] keeps the r+vdt and r-vdt windows apart
LOOK_RANGE_GATE = 0.5      # [m]
INK, MUTED, SURFACE, GRID, SERIES = ('#0b0b0b', '#52514e', '#fcfcfb', '#e8e7e2',
                                     ('#2a78d6', '#eb6834'))


def read_moving(path):
    """Return moving detections as an (N, 4) array of t, r, azimuth, v."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[RADAR_TOPIC]))
    rows = []
    while reader.has_next():
        _, data, _ = reader.read_next()
        msg = deserialize_message(data, PointCloud2)
        a = pointcloud2_to_array(msg)
        keep = (np.abs(a['v']) >= MIN_SPEED) & (np.abs(a['v']) <= MAX_SPEED)
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        rows.append(np.c_[np.full(keep.sum(), t), a['r'][keep], a['azimuth'][keep], a['v'][keep]])
    return np.concatenate(rows).astype(float)


def link_tracks(det):
    """Greedy nearest-neighbour linking; the range gate is symmetric in direction."""
    active, done = [], []
    for row in det[np.argsort(det[:, 0], kind='stable')]:
        t, r, az, v = row
        best, best_cost = None, np.inf
        for track in active:
            lt, lr, laz, lv = track[-1]
            dt = t - lt
            if dt <= 0 or dt > MAX_GAP or lv * v <= 0:
                continue
            if abs(az - laz) > AZ_GATE or abs(v - lv) > max(0.5, 0.25 * abs(lv)):
                continue
            if abs(r - lr) > abs(lv) * dt + 1.0:
                continue
            cost = abs(r - lr) + abs(v - lv)
            if cost < best_cost:
                best, best_cost = track, cost
        if best is None:
            active.append([row])
        else:
            best.append(row)
        keep = []
        for track in active:
            (keep if t - track[-1][0] <= MAX_GAP else done).append(track)
        active = keep
    return done + active


def fit_tracks(tracks):
    """Fit dr/dt per track; keep tracks long enough to measure a range change."""
    fits = []
    for track in tracks:
        a = np.array(track)
        duration = a[-1, 0] - a[0, 0]
        v_mean = a[:, 3].mean()
        if len(a) < MIN_POINTS or duration < MIN_DURATION or abs(v_mean) * duration < MIN_TRAVEL:
            continue
        slope, intercept = np.polyfit(a[:, 0] - a[0, 0], a[:, 1], 1)
        rms = np.sqrt(np.mean((a[:, 1] - (slope * (a[:, 0] - a[0, 0]) + intercept)) ** 2))
        fits.append({'n': len(a), 'duration_s': float(duration), 'range_m': float(a[:, 1].mean()),
                     'doppler_mps': float(v_mean), 'dr_dt_mps': float(slope), 'rms_m': float(rms)})
    return fits


def lookahead(det):
    """Count later detections consistent with moving by +v*dt and by -v*dt."""
    plus = minus = sources = 0
    fast = det[np.abs(det[:, 3]) >= LOOK_SPEED]
    for t, r, az, v in fast:
        sources += 1
        for dt in LOOKAHEAD:
            cand = det[(np.abs(det[:, 0] - (t + dt)) <= 0.06)
                       & (np.abs(det[:, 2] - az) <= AZ_GATE)
                       & (np.abs(det[:, 3] - v) <= max(0.5, 0.25 * abs(v)))]
            plus += int(np.any(np.abs(cand[:, 1] - (r + v * dt)) <= LOOK_RANGE_GATE))
            minus += int(np.any(np.abs(cand[:, 1] - (r - v * dt)) <= LOOK_RANGE_GATE))
    return {'sources': sources, 'matches_positive_is_receding': plus,
            'matches_positive_is_approaching': minus}


def analyse(path):
    det = read_moving(path)
    fits = fit_tracks(link_tracks(det))
    doppler = np.array([f['doppler_mps'] for f in fits])
    rate = np.array([f['dr_dt_mps'] for f in fits])
    agree = int(np.sum(np.sign(doppler) == np.sign(rate)))
    near = np.array([f['range_m'] <= 100.0 for f in fits], dtype=bool)
    return {
        'bag': os.path.basename(path.rstrip('/')),
        'moving_detections': len(det),
        'qualified_tracks': len(fits),
        'sign_agreement': agree,
        'tracks_within_100m': int(near.sum()),
        'sign_agreement_within_100m': int(np.sum(np.sign(doppler[near]) == np.sign(rate[near]))),
        'median_ratio_dr_dt_over_doppler': float(np.median(rate / doppler)) if fits else None,
        'lookahead': lookahead(det),
        'tracks': fits,
    }


def figure(results, out_path):
    fig, ax = plt.subplots(figsize=(7.5, 7), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    points = [t for r in results for t in r['tracks']]
    lim = max([abs(t[k]) for t in points for k in ('doppler_mps', 'dr_dt_mps')] + [1.0]) * 1.1
    ax.plot([-lim, lim], [-lim, lim], color=MUTED, linewidth=1, label='Positive v means moving away')
    ax.plot([-lim, lim], [lim, -lim], color=MUTED, linewidth=1, linestyle=':',
            label='Positive v means approaching')
    for r, color, marker in zip(results, SERIES, ('o', 's')):
        ax.scatter([t['doppler_mps'] for t in r['tracks']], [t['dr_dt_mps'] for t in r['tracks']],
                   s=64, color=color, marker=marker, edgecolors=SURFACE, linewidths=1.5,
                   label=f'{r["bag"]} (tracks: {r["qualified_tracks"]})')
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('mean Doppler velocity of track (m/s)', color=MUTED)
    ax.set_ylabel('measured range rate dr/dt of track (m/s)', color=MUTED)
    ax.set_title('Do targets move the way their Doppler says?', color=INK, loc='left')
    ax.legend(frameon=False, labelcolor=INK, loc='upper left')
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, facecolor=SURFACE)


def main():
    out_dir, bags = sys.argv[1], sys.argv[2:]
    results = [analyse(b) for b in bags]
    figure(results, os.path.join(out_dir, 'doppler_sign.png'))
    with open(os.path.join(out_dir, 'doppler_sign.json'), 'w') as f:
        json.dump(results, f, indent=2)
    print(json.dumps([{k: v for k, v in r.items() if k != 'tracks'} for r in results], indent=2))
    for r in results:
        print(f'\n{r["bag"]} tracks (doppler, dr/dt, range, n, duration, rms):')
        for t in sorted(r['tracks'], key=lambda t: -abs(t['doppler_mps'])):
            print(f'  {t["doppler_mps"]:+7.2f} {t["dr_dt_mps"]:+7.2f}  r={t["range_m"]:6.1f} '
                  f'n={t["n"]:3d} T={t["duration_s"]:5.2f}s rms={t["rms_m"]:.2f}')


if __name__ == '__main__':
    main()
