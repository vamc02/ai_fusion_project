"""Rule-based 'cyclist' class: a person riding a bicycle, built from YOLO's COCO output.

COCO (and so pretrained YOLO11) has 'person' and 'bicycle' but no 'cyclist'. Here a
person box and a bicycle box are merged into ONE 'cyclist' box when the person is
riding the bicycle, judged only from the two boxes:

  1. overlap     : at least MIN_BIKE_COVERED of the bicycle box lies inside the person box
  2. centred     : the person's horizontal centre lies within the bicycle's x-range
                   (a rider sits above the bike; someone walking beside it does not)
  3. rider above : the person's top is above the bicycle's top, and the person's bottom
                   is not far below the bicycle's bottom

Each person and each bicycle is used at most once: candidate pairs are taken greedily,
the most overlapping first. The cyclist box is the union of the two boxes (rider + bike,
the KITTI convention) and its confidence is the lower of the two confidences.
Persons and bicycles that are not paired stay as they are.

Known limits (2D boxes only, no depth):
  - a pedestrian standing right behind a parked bicycle can look like a rider;
  - a person pushing a bike while walking very close to it can pass the rule;
  - if YOLO misses the (often partly hidden) bicycle, the rider stays 'person'.
With lidar in the fusion stage, the first case can be checked by comparing the depth of
the person and the bicycle.

No ROS, no YOLO import (same file as cyclist_rule/cyclist_rule.py in the offline project and camera_perception).
"""

MIN_BIKE_COVERED = 0.3    # fraction of the bicycle box that must lie inside the person box
MAX_BELOW = 0.2           # person bottom may be at most this x bicycle height below bike bottom
CYCLIST = "cyclist"


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _intersection(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def rider_score(person, bike, min_covered=MIN_BIKE_COVERED, max_below=MAX_BELOW):
    """How strongly a person box looks like it rides a bicycle box.

    Boxes are (x1, y1, x2, y2) in pixels, y pointing down.
    Returns the fraction of the bicycle covered by the person (0..1), or 0.0 if
    any rule fails.
    """
    bike_area = _area(bike)
    if bike_area <= 0:
        return 0.0
    covered = _intersection(person, bike) / bike_area
    if covered < min_covered:
        return 0.0
    px = (person[0] + person[2]) / 2.0
    if not bike[0] <= px <= bike[2]:
        return 0.0
    if person[1] >= bike[1]:
        return 0.0
    if person[3] > bike[3] + max_below * (bike[3] - bike[1]):
        return 0.0
    return covered


def merge_cyclists(dets, person_conf=0.6, bike_conf=0.4,
                   min_covered=MIN_BIKE_COVERED, max_below=MAX_BELOW):
    """Replace each riding person + bicycle pair with one 'cyclist' detection.

    dets: list of dicts with 'name' (class name), 'conf' (float) and 'box' (x1, y1, x2, y2).
    person_conf / bike_conf: minimum confidence for a person / bicycle to be paired.
      The bicycle threshold is lower by default because the rider hides part of the bike,
      which lowers YOLO's confidence for it.
    Returns a new list: unpaired detections unchanged, plus one dict per cyclist with
    'name' = 'cyclist', 'conf' = min of the pair, 'box' = union of the pair, and
    'parts' = (person_dict, bicycle_dict).
    """
    persons = [i for i, d in enumerate(dets) if d["name"] == "person" and d["conf"] >= person_conf]
    bikes = [i for i, d in enumerate(dets) if d["name"] == "bicycle" and d["conf"] >= bike_conf]
    pairs = []
    for i in persons:
        for j in bikes:
            s = rider_score(dets[i]["box"], dets[j]["box"], min_covered, max_below)
            if s > 0:
                pairs.append((s, i, j))
    pairs.sort(reverse=True)

    used, out = set(), []
    for _, i, j in pairs:
        if i in used or j in used:
            continue
        used.update((i, j))
        p, b = dets[i], dets[j]
        box = (min(p["box"][0], b["box"][0]), min(p["box"][1], b["box"][1]),
               max(p["box"][2], b["box"][2]), max(p["box"][3], b["box"][3]))
        out.append({"name": CYCLIST, "conf": min(p["conf"], b["conf"]), "box": box, "parts": (p, b)})
    return [d for k, d in enumerate(dets) if k not in used] + out
