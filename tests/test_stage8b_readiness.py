import math

from examples import stage8b_readiness


def test_iou_detects_exact_duplicate_boxes():
    assert math.isclose(
        stage8b_readiness._bbox_iou([0, 0, 20, 20], [0, 0, 20, 20]),
        1.0,
    )


def test_intersection_over_smaller_detects_nested_manual_boxes():
    broad = [0, 0, 100, 100]
    nested = [20, 20, 40, 40]

    assert stage8b_readiness._bbox_iou(broad, nested) < 0.9
    assert stage8b_readiness._intersection_over_smaller(broad, nested) == 1.0


def test_intersection_over_smaller_is_zero_for_disjoint_boxes():
    assert stage8b_readiness._intersection_over_smaller(
        [0, 0, 10, 10],
        [20, 20, 30, 30],
    ) == 0.0
