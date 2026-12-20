import math

from examples import stage8_d40


def test_clip_bbox_to_image_bounds():
    clipped, was_clipped = stage8_d40._clip_bbox((-2.0, 10.0, 100.0, 50.0), 640, 360)

    assert clipped == (0.0, 10.0, 98.0, 60.0)
    assert was_clipped


def test_clip_bbox_rejects_zero_visible_area():
    clipped, was_clipped = stage8_d40._clip_bbox((700.0, 10.0, 20.0, 20.0), 640, 360)

    assert clipped is None
    assert was_clipped


def test_iou_xyxy_is_zero_when_disjoint():
    assert math.isclose(
        stage8_d40._iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]),
        0.0,
    )


def test_iou_xyxy_for_full_overlap():
    assert math.isclose(
        stage8_d40._iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]),
        1.0,
    )
