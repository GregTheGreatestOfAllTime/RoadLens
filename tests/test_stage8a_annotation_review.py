import csv
import json

import pytest
from PIL import Image

from examples import stage8a_annotation_review as review


def _write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_candidate_loader_rejects_locked_split(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.csv"
    candidates = tmp_path / "candidates.csv"
    images = tmp_path / "images"
    images.mkdir()
    _write_csv(
        manifest,
        ["dataset_id", "image_id", "source_group", "partition"],
        [
            {"dataset_id": "zenodo_road_damage", "image_id": "locked.jpg",
             "source_group": "locked-group", "partition": "locked_evaluation"},
        ],
    )
    _write_csv(
        candidates,
        ["image_id", "partition", "source_group", "confidence", "prediction_xyxy",
         "source_d40_count", "source_crack_count", "source_manhole_count"],
        [{"image_id": "locked.jpg", "partition": "locked_evaluation",
          "source_group": "locked-group", "confidence": "0.9",
          "prediction_xyxy": "[1,2,10,12]", "source_d40_count": "0",
          "source_crack_count": "0", "source_manhole_count": "0"}],
    )
    (images / "locked.jpg").write_bytes(b"fixture")
    monkeypatch.setattr(review, "STAGE7_MANIFEST", manifest)
    monkeypatch.setattr(review, "CANDIDATE_CSV", candidates)
    monkeypatch.setattr(review, "IMAGE_ROOT", images)

    with pytest.raises(ValueError, match="Locked evaluation"):
        review.load_candidates()


def test_candidate_loader_checks_manifest_partition(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.csv"
    candidates = tmp_path / "candidates.csv"
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (20, 20)).save(images / "train.jpg")
    _write_csv(
        manifest,
        ["dataset_id", "image_id", "source_group", "partition"],
        [
            {"dataset_id": "zenodo_road_damage", "image_id": "train.jpg",
             "source_group": "train-group", "partition": "training"},
            {"dataset_id": "zenodo_road_damage", "image_id": "locked.jpg",
             "source_group": "locked-group", "partition": "locked_evaluation"},
        ],
    )
    _write_csv(
        candidates,
        ["image_id", "partition", "source_group", "confidence", "prediction_xyxy",
         "source_d40_count", "source_crack_count", "source_manhole_count"],
        [{"image_id": "train.jpg", "partition": "validation",
          "source_group": "train-group", "confidence": "0.9",
          "prediction_xyxy": "[1,2,10,12]", "source_d40_count": "0",
          "source_crack_count": "0", "source_manhole_count": "0"}],
    )
    monkeypatch.setattr(review, "STAGE7_MANIFEST", manifest)
    monkeypatch.setattr(review, "CANDIDATE_CSV", candidates)
    monkeypatch.setattr(review, "IMAGE_ROOT", images)
    monkeypatch.setattr(review, "EXPECTED_CANDIDATES", 1)

    with pytest.raises(ValueError, match="differs from Stage 7 manifest"):
        review.load_candidates()


def test_manual_box_validation_rejects_out_of_image_box():
    with pytest.raises(ValueError, match="within the original image bounds"):
        review._validate_manual_boxes([[-1, 0, 10, 10]], 100, 100)


def test_manual_box_validation_requires_non_degenerate_geometry():
    with pytest.raises(ValueError, match="at least 2 pixels"):
        review._validate_manual_boxes([[5, 5, 6, 20]], 100, 100)


def test_manual_box_validation_accepts_valid_pixel_box():
    assert review._validate_manual_boxes([[1, 2, 15, 20]], 100, 100) == [
        [1.0, 2.0, 15.0, 20.0]
    ]


def test_finalize_emits_manual_correction_without_locked_records(monkeypatch, tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    Image.new("RGB", (80, 60)).save(images / "train.jpg")
    (labels / "train.txt").write_text("1 0.5 0.5 0.25 0.5\n", encoding="utf-8")
    manifest = tmp_path / "manifest.csv"
    _write_csv(
        manifest,
        ["dataset_id", "image_id", "source_group", "partition"],
        [
            {"dataset_id": "zenodo_road_damage", "image_id": "train.jpg",
             "source_group": "train-group", "partition": "training"},
            {"dataset_id": "zenodo_road_damage", "image_id": "locked.jpg",
             "source_group": "locked-group", "partition": "locked_evaluation"},
        ],
    )
    candidate_csv = tmp_path / "candidates.csv"
    _write_csv(
        candidate_csv,
        ["image_id", "partition", "source_group", "confidence", "prediction_xyxy",
         "source_d40_count", "source_crack_count", "source_manhole_count"],
        [{"image_id": "train.jpg", "partition": "training",
          "source_group": "train-group", "confidence": "0.9",
          "prediction_xyxy": "[10,10,30,30]", "source_d40_count": "0",
          "source_crack_count": "1", "source_manhole_count": "0"}],
    )
    review_root = tmp_path / "review"
    decisions_file = review_root / "review_decisions.csv"
    monkeypatch.setattr(review, "STAGE7_MANIFEST", manifest)
    monkeypatch.setattr(review, "CANDIDATE_CSV", candidate_csv)
    monkeypatch.setattr(review, "IMAGE_ROOT", images)
    monkeypatch.setattr(review, "YOLO_LABEL_ROOT", labels)
    monkeypatch.setattr(review, "REVIEW_ROOT", review_root)
    monkeypatch.setattr(review, "DECISIONS_CSV", decisions_file)
    monkeypatch.setattr(review, "EXPECTED_CANDIDATES", 1)
    monkeypatch.setattr(review, "ROOT", tmp_path)

    candidate = review.load_candidates()[0][0]
    decision = {
        "candidate_id": candidate["candidate_id"],
        "image_id": "train.jpg",
        "partition": "training",
        "source_group": "train-group",
        "confidence": "0.9",
        "prediction_xyxy": "[10,10,30,30]",
        "source_image_sha256": review._sha256(images / "train.jpg"),
        "source_annotation_sha256": review._sha256(labels / "train.txt"),
        "source_ground_truth_box_count": "1",
        "decision": "missing_ground_truth_annotation",
        "manual_boxes_xyxy": "[[10, 10, 30, 30]]",
        "reviewer": "qa",
        "reviewed_at_utc": "2026-12-19T00:00:00+00:00",
    }
    review_root.mkdir(parents=True)
    _write_csv(decisions_file, review.DECISION_FIELDS, [decision])

    summary = review.finalize_review()
    corrected = json.loads(
        (review_root / "corrected_train_annotations" / "annotations_coco.json")
        .read_text(encoding="utf-8")
    )
    corrected_validation = json.loads(
        (review_root / "corrected_validation_annotations" / "annotations_coco.json")
        .read_text(encoding="utf-8")
    )
    distribution = list(csv.DictReader(
        (review_root / "updated_class_distribution.csv").open(encoding="utf-8")
    ))

    assert summary["manual_boxes_added"] == 1
    assert summary["locked_evaluation_images_opened"] == 0
    assert [image["file_name"] for image in corrected["images"]] == ["train.jpg"]
    assert corrected_validation["images"] == []
    assert len(corrected["annotations"]) == 2
    assert any(annotation.get("stage8a_review_added") for annotation in corrected["annotations"])
    pothole_count = next(
        row for row in distribution
        if row["partition"] == "training" and row["class_name"] == "pothole"
    )
    assert pothole_count["source_instances"] == "0"
    assert pothole_count["review_added_instances"] == "1"
