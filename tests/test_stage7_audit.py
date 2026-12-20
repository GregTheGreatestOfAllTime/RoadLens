import importlib.util
from pathlib import Path


_AUDIT_PATH = Path(__file__).resolve().parents[1] / "examples/audit_stage7_datasets.py"
_SPEC = importlib.util.spec_from_file_location("stage7_dataset_audit", _AUDIT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_AUDIT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_AUDIT)


def test_zenodo_groups_combine_date_variants_and_undated_frames():
    assert _AUDIT.infer_zenodo_group("20250219_164649.jpg") == "date-2025-02-19"
    assert _AUDIT.infer_zenodo_group("vlcsnap-2025-02-19-14h41m29s105.jpg") == "date-2025-02-19"
    assert _AUDIT.infer_zenodo_group("vlcsnap-00058.jpg") == "undated-vlcsnap-sequence"
    assert _AUDIT.ZENODO_PARTITIONS["undated-vlcsnap-sequence"] == "locked_evaluation"


def test_only_potholes_have_a_roadlens_damage_mapping():
    assert _AUDIT.roadlens_mapping("external", "pothole") == ("D40", "mapped_pothole")
    assert _AUDIT.roadlens_mapping("external", "crack") == ("", "unmapped_generic_crack")
    assert _AUDIT.roadlens_mapping("external", "manhole") == ("", "excluded_manholes_are_not_damage")
    assert _AUDIT.roadlens_mapping("external", "o")[0] == ""


def test_yolo_audit_reports_invalid_rows_without_losing_valid_boxes(tmp_path):
    labels = tmp_path / "labels.txt"
    labels.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "0 5.5 1.4 2.2 1.1\n",
        encoding="utf-8",
    )

    boxes, issues = _AUDIT._inspect_yolo(labels, (640, 360))

    assert len(boxes) == 1
    assert len(issues) == 1
    assert issues[0]["line"] == 2
    assert "normalized YOLO ranges" in issues[0]["issue"]
