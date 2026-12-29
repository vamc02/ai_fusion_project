"""Tests for the cyclist rule (no ROS, no YOLO needed). Run with pytest. Boxes are (x1, y1, x2, y2), y pointing down."""
from camera_perception.cyclist_rule import merge_cyclists, rider_score


def det(name, box, conf=0.9):
    return {"name": name, "conf": conf, "box": box}


# side view: rider sits on the bike, head well above it
RIDER = (420, 100, 520, 330)
BIKE = (380, 220, 560, 340)


def test_side_view_rider_becomes_cyclist():
    out = merge_cyclists([det("person", RIDER, 0.85), det("bicycle", BIKE, 0.7)])
    assert [d["name"] for d in out] == ["cyclist"]
    assert out[0]["box"] == (380, 100, 560, 340)      # union of rider + bike
    assert out[0]["conf"] == 0.7                       # lower of the two


def test_rear_view_rider_becomes_cyclist():
    # cyclist riding away: narrow tall bike almost fully inside the person box
    out = merge_cyclists([det("person", (300, 100, 360, 300)), det("bicycle", (315, 200, 345, 310))])
    assert [d["name"] for d in out] == ["cyclist"]


def test_person_walking_beside_bike_is_not_cyclist():
    # person's centre is outside the bike's x-range
    person = (540, 120, 620, 345)
    assert rider_score(person, BIKE) == 0.0
    out = merge_cyclists([det("person", person), det("bicycle", BIKE)])
    assert sorted(d["name"] for d in out) == ["bicycle", "person"]


def test_far_apart_boxes_are_not_paired():
    out = merge_cyclists([det("person", (0, 0, 50, 150)), det("bicycle", BIKE)])
    assert sorted(d["name"] for d in out) == ["bicycle", "person"]


def test_person_below_bike_is_not_rider():
    # person's top is below the bike's top (e.g. someone crouching in front of it)
    assert rider_score((420, 260, 520, 345), BIKE) == 0.0


def test_two_cyclists_are_paired_one_to_one():
    dets = [det("person", RIDER), det("bicycle", BIKE),
            det("person", (1020, 100, 1120, 330)), det("bicycle", (980, 220, 1160, 340))]
    out = merge_cyclists(dets)
    assert [d["name"] for d in out] == ["cyclist", "cyclist"]


def test_one_bike_two_people_only_one_rider():
    # the person whose box covers more of the bike gets it
    dets = [det("person", RIDER), det("person", (440, 150, 500, 300)), det("bicycle", BIKE)]
    out = merge_cyclists(dets)
    assert sorted(d["name"] for d in out) == ["cyclist", "person"]
    cyc = next(d for d in out if d["name"] == "cyclist")
    assert cyc["parts"][0]["box"] == RIDER


def test_confidence_thresholds():
    # bicycle below bike_conf, or person below person_conf -> no pairing
    assert all(d["name"] != "cyclist" for d in
               merge_cyclists([det("person", RIDER), det("bicycle", BIKE, 0.3)], bike_conf=0.4))
    assert all(d["name"] != "cyclist" for d in
               merge_cyclists([det("person", RIDER, 0.5), det("bicycle", BIKE)], person_conf=0.6))


def test_other_classes_untouched():
    car = det("car", (0, 0, 300, 200))
    out = merge_cyclists([car, det("person", RIDER), det("bicycle", BIKE)])
    assert car in out and len(out) == 2


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
