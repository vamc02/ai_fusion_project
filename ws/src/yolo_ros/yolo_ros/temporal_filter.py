"""M-of-N temporal consistency filter from detect_yolo.py, rewritten to work online,
one frame at a time. ROS-independent.
"""
from collections import deque


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class TemporalFilter:
    """M-of-N temporal consistency filter, fed one frame at a time.

    A detection is kept only if a detection of the SAME class with IoU >= iou_thr
    exists in at least m of the n frames of its window (the frame itself counts).
    When fewer than n frames are available (start/end of a sequence), m is reduced
    by the number of missing frames, exactly like detect_yolo.py.

    mode
      'centered'  window = n//2 frames before + n//2 after. Same result as the
                  offline detect_yolo.py, but each frame is output n//2 frames
                  later (0.4 s at 10 Hz with n=9). Call flush() at the end of a
                  sequence to output the last n//2 frames.
      'causal'    window = current frame + n-1 previous frames, with each object
                  followed frame to frame (see _causal). No delay, but a new
                  object only appears once it has been seen in m frames.
      'off'       every detection is passed through.

    Each detection is a dict with at least 'cls' (int) and 'box' (x1, y1, x2, y2).
    push()/flush() return a list of (payload, kept_detections) in frame order.
    """

    def __init__(self, n=9, m=5, iou_thr=0.3, mode="centered"):
        if mode not in ("centered", "causal", "off"):
            raise ValueError(f"unknown temporal filter mode '{mode}'")
        self.n, self.m, self.iou_thr, self.mode = n, m, iou_thr, mode
        self.half = n // 2
        self.buf = deque(maxlen=n)   # entries: (payload, detections)
        self.pending = 0             # 'centered': newest frames not yet output
        self.t = 0                   # 'causal': frame counter

    def _hits(self, det, window):
        return sum(any(o["cls"] == det["cls"] and iou(det["box"], o["box"]) >= self.iou_thr
                       for o in dets) for _, dets in window)

    def _decide(self, idx, window):
        payload, dets = self.buf[idx]
        need = max(1, self.m - (self.n - len(window)))
        return payload, [d for d in dets if self._hits(d, window) >= need]

    def _causal(self, payload, dets):
        """Follow each object back frame by frame (like a simple tracker): a detection is
        linked to the best same-class match (IoU >= iou_thr) in the most recent earlier
        frame that has one, and inherits that object's list of frames. Comparing frame to
        frame (not with a box from 8 frames ago) keeps fast-moving objects, e.g. a walking
        pedestrian, linked."""
        self.t += 1
        prev = list(self.buf)[::-1]                    # most recent frame first
        for d in dets:
            d["_seen"] = [self.t]
            for _, pdets in prev:
                best = max(((iou(d["box"], o["box"]), o) for o in pdets if o["cls"] == d["cls"]),
                           key=lambda x: x[0], default=(0.0, None))
                if best[0] >= self.iou_thr:
                    d["_seen"] = [f for f in best[1]["_seen"] if f > self.t - self.n] + [self.t]
                    break
        self.buf.append((payload, dets))
        need = max(1, self.m - (self.n - len(self.buf)))
        return [(payload, [d for d in dets if len(d["_seen"]) >= need])]

    def push(self, payload, detections):
        if self.mode == "off":
            return [(payload, list(detections))]
        if self.mode == "causal":
            return self._causal(payload, [dict(d) for d in detections])
        self.buf.append((payload, list(detections)))
        self.pending += 1
        if self.pending <= self.half:          # not enough future frames yet
            return []
        self.pending -= 1
        idx = len(self.buf) - 1 - self.half
        return [self._decide(idx, list(self.buf)[max(0, idx - self.half):idx + self.half + 1])]

    def flush(self):
        """Output the frames still waiting for future frames (end of sequence)."""
        out = []
        while self.mode == "centered" and self.pending > 0:
            idx = len(self.buf) - self.pending
            out.append(self._decide(idx, list(self.buf)[max(0, idx - self.half):idx + self.half + 1]))
            self.pending -= 1
        return out

    def reset(self):
        self.buf.clear()
        self.pending = 0
        self.t = 0
