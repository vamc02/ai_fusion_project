"""Multi-object tracker for the fused detections (numpy only, no ROS).

Tracking by detection: every frame, the existing tracks are predicted to the frame's time,
matched to the new detections (Hungarian, on Mahalanobis distance) and updated with them.
Unmatched detections start new tracks; tracks that are not seen for a while are deleted.

A track is shown after ``min_hits`` matches and only then gets its ID (1, 2, 3, ...), so
candidates that never show use none. A shown track that is not seen is still shown for
``max_coast``, then hidden but kept for ``keep_time``: an object that the detector misses for
a few frames (often at range, or standing objects detected in half the frames) gets its old ID
back when it is seen again, instead of a new one.

Everything is in a fixed world frame (the node removes the vehicle's own motion first), so a
parked car stands still. Per track:

* Kalman filter with a constant-velocity model, state ``[x, y, vx, vy]``. Measurements: the
  box centre (noise depends on which sensors saw it) and, if the radar saw the object, its
  speed along the radar's line of sight (a linear measurement, ``u . v``).
* Height, size and heading are smoothed outside the filter. A moving object's heading comes
  from its velocity, which also fixes PointPillars' 180 degree heading flips.
* The class is a vote: every frame adds its score to the class it reported, and old votes
  fade. The shown class only changes when another class clearly leads, so a few 'person'
  frames cannot turn a cyclist into a person.
"""

from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# Classes that may be matched with each other. A rider is often reported as 'person'.
GROUPS = {'car': 'vehicle', 'person': 'vru', 'cyclist': 'vru'}
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
NO_MATCH = 1e6


@dataclass
class Detection:
    """One fused object, already in the world frame."""

    box: np.ndarray                 # x, y, z, length, width, height, yaw
    class_id: str
    score: float
    source: str = 'lidar'           # both | lidar | camera
    radial: float | None = None     # [m/s] radar speed along the line of sight
    los: np.ndarray | None = None   # unit line of sight radar -> object (x, y)


@dataclass
class Params:
    # [m] centre noise per source: lidar boxes are precise, camera-only ones are placed
    # from the lidar points inside the 2D box and are rougher.
    position_std: dict = field(default_factory=lambda: {'both': 0.25, 'lidar': 0.3,
                                                        'camera': 0.6})
    radial_std: float = 0.3         # [m/s] radar speed along the line of sight
    # [m/s^2] how hard the class can accelerate (process noise of the constant-velocity model)
    accel_std: dict = field(default_factory=lambda: {'car': 2.0, 'cyclist': 1.5,
                                                     'person': 1.0})
    init_speed_std: dict = field(default_factory=lambda: {'car': 5.0, 'cyclist': 4.0,
                                                          'person': 2.0})
    gate: float = 9.21              # Mahalanobis^2 gate (chi^2, 2 dof, 99 %)
    # [m] for matching, a track's position uncertainty is capped at this: it grows while the
    # track is not seen, and without a cap a track unseen for seconds would take detections of
    # other objects metres away. 0 = no cap.
    gate_max_std: float = 1.0
    min_hits: int = 3               # hits before a track is shown (and gets its ID)
    tentative_max_misses: int = 1   # a new track is dropped after this many misses in a row
    max_coast: float = 0.5          # [s] a shown track is still shown this long without a match
    keep_time: float = 3.0          # [s] then kept (hidden) this long, to be matched again
    new_track_min_distance: float = 1.0   # [m] no new track this close to an existing one
    merge_distance: float = 0.5     # [m] two shown tracks closer than this are one object
    vote_half_life: float = 1.0     # [s] class votes halve in this time
    switch_ratio: float = 1.5       # another class needs this many times the votes to win
    smoothing: float = 0.3          # weight of a new measurement for z, size and heading
    heading_min_speed: float = 1.0  # [m/s] faster objects take their heading from velocity
    trail_length: int = 30          # positions kept per track (for drawing)


def wrap(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def process_noise(dt, accel_std):
    """Discrete white-noise acceleration for [x, y, vx, vy]."""
    q = accel_std ** 2
    a, b, c = dt ** 4 / 4.0, dt ** 3 / 2.0, dt ** 2
    return q * np.array([[a, 0, b, 0], [0, a, 0, b], [b, 0, c, 0], [0, b, 0, c]])


class Track:
    def __init__(self, det, t, p):
        self.id = None                  # given by the Tracker when the track is first shown
        std = p.position_std.get(det.source, 0.5)
        speed_std = p.init_speed_std.get(det.class_id, 3.0)
        self.x = np.array([det.box[0], det.box[1], 0.0, 0.0])
        self.P = np.diag([std ** 2, std ** 2, speed_std ** 2, speed_std ** 2])
        self.z, self.yaw = float(det.box[2]), float(det.box[6])
        self.size = np.array(det.box[3:6], float)
        self.class_id = det.class_id
        self.votes = Counter({det.class_id: det.score})
        self.score, self.source = det.score, det.source
        self.t = self.t_update = self.t_start = t
        self.hits, self.misses, self.class_changes = 1, 0, 0
        self.confirmed = p.min_hits <= 1
        self.hidden = False             # confirmed, but not seen for more than max_coast
        self.trail = deque([(self.x[0], self.x[1])], maxlen=p.trail_length)
        if det.radial is not None:
            self._update_radial(det, p)

    # ------------------------------------------------------------------ filter
    def predict(self, t, p):
        dt = t - self.t
        if dt <= 0.0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + process_noise(dt, p.accel_std.get(self.class_id, 1.5))
        fade = 0.5 ** (dt / p.vote_half_life)
        for c in self.votes:
            self.votes[c] *= fade
        self.t = t

    def distance(self, det, p):
        """Squared Mahalanobis distance of a detection's centre to the predicted track."""
        y = det.box[:2] - self.x[:2]
        P = self.P[:2, :2]
        largest = float(np.linalg.eigvalsh(P)[-1])
        if p.gate_max_std > 0.0 and largest > p.gate_max_std ** 2:
            P = P * (p.gate_max_std ** 2 / largest)
        S = P + np.eye(2) * p.position_std.get(det.source, 0.5) ** 2
        return float(y @ np.linalg.solve(S, y))

    def _kalman(self, H, y, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

    def _update_radial(self, det, p):
        H = np.array([[0.0, 0.0, det.los[0], det.los[1]]])
        self._kalman(H, np.array([det.radial - H[0] @ self.x]),
                     np.array([[p.radial_std ** 2]]))

    def update(self, det, t, p):
        std = p.position_std.get(det.source, 0.5)
        self._kalman(H_POS, det.box[:2] - self.x[:2], np.eye(2) * std ** 2)
        if det.radial is not None:
            self._update_radial(det, p)

        a = p.smoothing
        self.z += a * (det.box[2] - self.z)
        self.size += a * (np.asarray(det.box[3:6], float) - self.size)
        self._update_heading(det.box[6], p)
        self._vote(det, p)
        self.score += a * (det.score - self.score)
        self.source = det.source
        self.t_update = t
        self.hits += 1
        self.misses = 0
        if self.hits >= p.min_hits:
            self.confirmed = True
        self.trail.append((self.x[0], self.x[1]))

    def miss(self):
        self.misses += 1
        self.trail.append((self.x[0], self.x[1]))

    def _update_heading(self, det_yaw, p):
        a = p.smoothing
        if self.speed >= p.heading_min_speed and self.speed_std < self.speed / 2.0:
            target = np.arctan2(self.x[3], self.x[2])
        else:
            # A box heading is ambiguous by 180 degrees: take the one closer to the track's.
            d = wrap(det_yaw - self.yaw)
            target = self.yaw + (d - np.pi * np.sign(d) if abs(d) > np.pi / 2 else d)
        self.yaw = float(wrap(self.yaw + a * wrap(target - self.yaw)))

    def _vote(self, det, p):
        self.votes[det.class_id] += det.score
        best = max(self.votes, key=self.votes.get)
        if best != self.class_id and \
                self.votes[best] > p.switch_ratio * self.votes.get(self.class_id, 0.0):
            self.class_id = best
            self.class_changes += 1

    # ------------------------------------------------------------------ output
    @property
    def velocity(self):
        return self.x[2:4].copy()

    @property
    def speed(self):
        return float(np.hypot(self.x[2], self.x[3]))

    @property
    def speed_std(self):
        return float(np.sqrt(max(self.P[2, 2], self.P[3, 3])))

    @property
    def box(self):
        return np.array([self.x[0], self.x[1], self.z, *self.size, self.yaw])

    @property
    def output_score(self):
        """The smoothed detection score, lowered while the track is not seen."""
        return self.score * 0.8 ** self.misses


class Tracker:
    def __init__(self, params=None):
        self.p = params or Params()
        self.tracks = []
        self._next_id = 1
        self.stats = Counter()

    def step(self, t, detections):
        """Advance to time t with this frame's detections; return the shown tracks: the
        confirmed ones seen within the last ``max_coast``."""
        p = self.p
        for track in self.tracks:
            track.predict(t, p)

        pairs, lone_tracks, lone_dets = self._associate(detections)
        for i, j in pairs:
            self.tracks[i].update(detections[j], t, p)
        for i in lone_tracks:
            self.tracks[i].miss()
        for j in lone_dets:
            self._start(detections[j], t)

        self._remove(t)
        shown = []
        for track in self.tracks:
            if not track.confirmed:
                continue
            if track.id is None:
                track.id = self._next_id
                self._next_id += 1
                self.stats['confirmed'] += 1
            if t - track.t_update > p.max_coast:
                track.hidden = True
                continue
            if track.hidden:
                track.hidden = False
                self.stats['found again'] += 1
            shown.append(track)
        return shown

    def _associate(self, detections):
        n, m = len(self.tracks), len(detections)
        if not n or not m:
            return [], list(range(n)), list(range(m))
        cost = np.full((n, m), NO_MATCH)
        for i, track in enumerate(self.tracks):
            group = GROUPS.get(track.class_id, track.class_id)
            for j, det in enumerate(detections):
                if GROUPS.get(det.class_id, det.class_id) == group:
                    d = track.distance(det, self.p)
                    if d <= self.p.gate:
                        cost[i, j] = d
        rows, cols = linear_sum_assignment(cost)
        pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < NO_MATCH]
        used_t, used_d = {i for i, _ in pairs}, {j for _, j in pairs}
        return (pairs, [i for i in range(n) if i not in used_t],
                [j for j in range(m) if j not in used_d])

    def _start(self, det, t):
        # A second box on an object that is already tracked (e.g. fusion reported it twice)
        # must not become a second track.
        group = GROUPS.get(det.class_id, det.class_id)
        for track in self.tracks:
            if GROUPS.get(track.class_id, track.class_id) == group and \
                    np.hypot(*(det.box[:2] - track.x[:2])) < self.p.new_track_min_distance:
                self.stats['suppressed'] += 1
                return
        self.tracks.append(Track(det, t, self.p))
        self.stats['started'] += 1

    def _remove(self, t):
        p = self.p
        keep = []
        for track in self.tracks:
            if not track.confirmed and track.misses > p.tentative_max_misses:
                self.stats['dropped tentative'] += 1
            elif track.confirmed and t - track.t_update > max(p.keep_time, p.max_coast):
                self.stats['ended'] += 1
                self.stats['class changes'] += track.class_changes
            else:
                keep.append(track)
        # Two confirmed tracks on the same spot: keep the one seen more often.
        keep.sort(key=lambda track: -track.hits)
        self.tracks = []
        for track in keep:
            group = GROUPS.get(track.class_id, track.class_id)
            if track.confirmed and any(
                    other.confirmed and GROUPS.get(other.class_id, other.class_id) == group and
                    np.hypot(*(track.x[:2] - other.x[:2])) < p.merge_distance
                    for other in self.tracks):
                self.stats['merged'] += 1
                self.stats['class changes'] += track.class_changes
                continue
            self.tracks.append(track)
