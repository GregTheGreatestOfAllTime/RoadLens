import importlib.util
from pathlib import Path

import pytest


_RUNNER_PATH = (
    Path(__file__).resolve().parents[1]
    / "results/benchmarks/stage9-locked-evaluation/run_stage9_locked_evaluation.py"
)
_SPEC = importlib.util.spec_from_file_location("stage9_locked_evaluation", _RUNNER_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_RUNNER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_RUNNER)


def _parse_label(tmp_path: Path, contents: str):
    label = tmp_path / "labels.txt"
    label.write_text(contents, encoding="utf-8")
    return _RUNNER.parse_yolo_label_file(label)


def test_ignored_crack_with_zero_height_is_counted_but_not_validated(tmp_path):
    boxes, clipped, zero_area, annotation_count = _parse_label(
        tmp_path, "1 0.639062 0.786111 0.003125 0.000000\n"
    )

    assert boxes == []
    assert clipped == 0
    assert zero_area == 0
    assert annotation_count == 1


def test_ignored_manhole_with_invalid_geometry_is_counted_but_not_validated(tmp_path):
    boxes, clipped, zero_area, annotation_count = _parse_label(
        tmp_path, "2 nan -0.5 0 -inf\n"
    )

    assert boxes == []
    assert clipped == 0
    assert zero_area == 0
    assert annotation_count == 1


def test_pothole_with_zero_height_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Invalid normalized source box"):
        _parse_label(tmp_path, "0 0.5 0.5 0.2 0\n")


def test_out_of_frame_pothole_is_clipped_and_counted(tmp_path):
    boxes, clipped, zero_area, annotation_count = _parse_label(
        tmp_path, "0 0.02 0.5 0.2 0.3\n"
    )

    assert boxes[0] == pytest.approx([0.06, 0.5, 0.12, 0.3])
    assert clipped == 1
    assert zero_area == 0
    assert annotation_count == 1


@pytest.mark.parametrize(
    "contents",
    [
        "3 0.5 0.5 0.2 0.2\n",
        "1 0.5 0.5 0.2\n",
        "2 0.5 0.5 0.2 0.2 extra\n",
    ],
)
def test_invalid_class_ids_and_malformed_rows_are_rejected(tmp_path, contents):
    with pytest.raises(ValueError):
        _parse_label(tmp_path, contents)
