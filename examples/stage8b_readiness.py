"""Audit Stage 8A corrections and create the final train/validation manifests."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
from PIL import Image
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


ROOT = Path(__file__).resolve().parents[1]
ZENODO_ROOT = ROOT / "data/external/road-damage-zenodo/unpacked/data"
IMAGE_ROOT = ZENODO_ROOT / "images"
SOURCE_LABEL_ROOT = ZENODO_ROOT / "labels-YOLO"
STAGE7_MANIFEST = ROOT / "results/datasets/stage7/dataset_split_manifest.csv"
REVIEW_ROOT = ROOT / "results/benchmarks/stage8-d40/annotation_review"
REVIEW_SUMMARY = REVIEW_ROOT / "annotation_review_summary.json"
REVIEW_LOG = REVIEW_ROOT / "review_decisions.csv"
CANDIDATE_CSV = REVIEW_ROOT / "unmatched_specialist_candidates.csv"
CORRECTED_ROOT = REVIEW_ROOT
OUTPUT_ROOT = ROOT / "results/benchmarks/stage8-d40"
READY_DATA_ROOT = ROOT / "data/processed/stage8-d40-ready"
SPECIALIST_CHECKPOINT = ROOT / "models/pothole-yolov8m/best.pt"
EXPECTED_SPLITS = {"training": 1405, "validation": 256, "locked_evaluation": 348}
EXPECTED_DECISIONS = {
    "confirmed_existing_annotation": 373,
    "false_positive": 192,
    "missing_ground_truth_annotation": 3,
    "ambiguous_ignore": 13,
}
SOURCE_CLASSES = {0: "pothole", 1: "crack", 2: "manhole"}
CLASS_IDS = {"pothole": 0, "crack": 1, "manhole": 2}
DUPLICATE_IOU_THRESHOLD = 0.90
NESTED_OVERLAP_THRESHOLD = 0.95
MANUAL_BOX_TOLERANCE_PX = 0.02


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required Stage 8 input is missing: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _read_yolo(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Train/validation annotation is missing: {path}")
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed YOLO annotation {path}:{line_number}")
        class_id = int(fields[0])
        values = tuple(float(value) for value in fields[1:])
        if class_id not in SOURCE_CLASSES or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid class or numeric annotation {path}:{line_number}")
        cx, cy, width, height = values
        if width <= 0 or height <= 0:
            raise ValueError(f"Non-positive box extent in {path}:{line_number}")
        records.append({
            "class_id": class_id,
            "class_name": SOURCE_CLASSES[class_id],
            "normalized_xywh": [cx, cy, width, height],
            "xyxy_normalized": [
                cx - width / 2,
                cy - height / 2,
                cx + width / 2,
                cy + height / 2,
            ],
        })
    return records


def _bbox_iou(first: list[float], second: list[float]) -> float:
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _intersection_over_smaller(first: list[float], second: list[float]) -> float:
    ix1, iy1 = max(first[0], second[0]), max(first[1], second[1])
    ix2, iy2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    smaller_area = min(area_a, area_b)
    return intersection / smaller_area if smaller_area > 0 else 0.0


def _parse_xyxy(value: str) -> list[float]:
    box = json.loads(value)
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"Invalid box encoding: {value}")
    box = [float(item) for item in box]
    if not all(math.isfinite(item) for item in box):
        raise ValueError(f"Non-finite box coordinates: {value}")
    return box


def _load_review_data(
) -> tuple[
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    dict[str, dict[str, str]],
    dict[str, Any],
    list[dict[str, str]],
]:
    split_by_id: dict[str, dict[str, str]] = {}
    with STAGE7_MANIFEST.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["dataset_id"] != "zenodo_road_damage":
                continue
            image_id = row["image_id"]
            if image_id in split_by_id:
                raise ValueError(f"Duplicate Stage 7 image ID: {image_id}")
            split_by_id[image_id] = row
    split_counts = Counter(row["partition"] for row in split_by_id.values())
    if dict(split_counts) != EXPECTED_SPLITS:
        raise ValueError(f"Stage 7 partition sizes changed: {dict(split_counts)}")

    summary = json.loads(REVIEW_SUMMARY.read_text(encoding="utf-8"))
    if summary["candidate_count"] != 581 or summary["reviewed_candidate_count"] != 581:
        raise ValueError("Stage 8A review summary does not record all 581 completed reviews.")
    if summary["decision_counts"] != EXPECTED_DECISIONS:
        raise ValueError(f"Stage 8A decision counts differ from the requested totals: {summary['decision_counts']}")
    history = _read_csv(REVIEW_LOG)
    latest: dict[str, dict[str, str]] = {}
    for row in history:
        latest[row["candidate_id"]] = row
    if len(latest) != 581:
        raise ValueError(f"Expected 581 unique review decisions, found {len(latest)}")
    latest_counts = Counter(row["decision"] for row in latest.values())
    if dict(latest_counts) != EXPECTED_DECISIONS:
        raise ValueError(f"Latest decision log counts differ: {dict(latest_counts)}")

    candidates = _read_csv(CANDIDATE_CSV)
    candidate_by_id: dict[str, dict[str, str]] = {}
    ordered_candidates = sorted(
        candidates,
        key=lambda row: (
            -float(row["confidence"]),
            row["image_id"],
            row["prediction_xyxy"],
        ),
    )
    for order, row in enumerate(ordered_candidates):
        payload = json.dumps(
            {
                "order": order,
                "image_id": row["image_id"],
                "partition": row["partition"],
                "confidence": row["confidence"],
                "prediction_xyxy": row["prediction_xyxy"],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        candidate_id = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]
        candidate_by_id[candidate_id] = row
    if set(candidate_by_id) != set(latest):
        raise ValueError("Candidate IDs in the review log do not match the screening CSV.")
    return split_by_id, latest, candidate_by_id, summary, history


def _load_corrected_partition(
    partition: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    path = CORRECTED_ROOT / (
        "corrected_train_annotations" if partition == "training"
        else "corrected_validation_annotations"
    ) / "annotations_coco.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    images = {image["file_name"]: image for image in data["images"]}
    categories = {int(item["id"]): item["name"].casefold() for item in data["categories"]}
    if categories != SOURCE_CLASSES:
        raise ValueError(f"Corrected {partition} categories changed: {categories}")
    annotations: dict[str, list[dict[str, Any]]] = defaultdict(list)
    image_names = {image["id"]: image["file_name"] for image in data["images"]}
    for annotation in data["annotations"]:
        image_id = image_names.get(annotation["image_id"])
        if image_id is None:
            raise ValueError(f"Corrected annotation references unknown image in {partition}.")
        annotations[image_id].append(annotation)
    for image_id in images:
        annotations.setdefault(image_id, [])
    return images, annotations


def _architecture_audit() -> dict[str, Any]:
    model = YOLO(str(SPECIALIST_CHECKPOINT), task="detect")
    network = model.model
    checkpoint_params = sum(parameter.numel() for parameter in network.parameters())
    if model.task != "detect" or model.names != {0: "pothole"}:
        raise ValueError("P2 checkpoint is not a one-class pothole detection model.")
    if int(network.yaml.get("nc", -1)) != 1:
        raise ValueError("P2 checkpoint YAML is not one-class.")
    if (network.yaml.get("depth_multiple"), network.yaml.get("width_multiple")) != (0.33, 0.5):
        raise ValueError("P2 checkpoint scale does not match the YOLOv8s profile.")

    package_root = Path(ultralytics.__file__).resolve().parent
    base_yaml_path = package_root / "cfg/models/v8/yolov8.yaml"
    base_yaml = yaml.safe_load(base_yaml_path.read_text(encoding="utf-8"))
    base_yaml.pop("scales")
    base_yaml.update({
        "nc": 1,
        "depth_multiple": 0.33,
        "width_multiple": 0.5,
        "ch": 3,
    })
    reference = DetectionModel(cfg=base_yaml, nc=1, verbose=False)
    reference_params = sum(parameter.numel() for parameter in reference.parameters())
    same_yaml = network.yaml == reference.yaml
    if not same_yaml or checkpoint_params != reference_params:
        differences = {
            key: {"checkpoint": network.yaml.get(key), "reference": reference.yaml.get(key)}
            for key in set(network.yaml) | set(reference.yaml)
            if network.yaml.get(key) != reference.yaml.get(key)
        }
        raise ValueError(
            "P2 architecture does not exactly match the reconstructed YOLOv8s "
            f"one-class config: params={checkpoint_params}/{reference_params}, yaml={differences}"
        )
    effective_yaml_path = OUTPUT_ROOT / "specialist_training_architecture.yaml"
    effective_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    effective_yaml_path.write_text(
        yaml.safe_dump(network.yaml, sort_keys=False),
        encoding="utf-8",
    )
    return {
        "checkpoint": str(SPECIALIST_CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": _sha256(SPECIALIST_CHECKPOINT),
        "checkpoint_folder_claim": "YOLOv8m",
        "verified_architecture": "YOLOv8s",
        "task": model.task,
        "names": model.names,
        "nc": int(network.yaml["nc"]),
        "parameter_count": checkpoint_params,
        "yaml_exactly_matches_reconstructed_training_model": same_yaml,
        "reference_parameter_count": reference_params,
        "base_yaml": str(base_yaml_path),
        "base_yaml_sha256": _sha256(base_yaml_path),
        "effective_training_yaml": str(effective_yaml_path.relative_to(ROOT)),
        "effective_training_yaml_sha256": _sha256(effective_yaml_path),
        "depth_multiple": network.yaml["depth_multiple"],
        "width_multiple": network.yaml["width_multiple"],
        "input_channels": 3,
        "stride": [float(value) for value in network.stride.tolist()],
        "compatible_for_p2_fine_tuning": True,
        "compatible_as_initialization_for_yolo11s_p1": False,
        "provenance_discrepancy": (
            "Checkpoint filename/repository metadata advertise YOLOv8m; checkpoint "
            "YAML and parameter count exactly match the YOLOv8s one-class architecture."
        ),
    }


def _draw_manual_visualizations(
    rows: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    for image_id, image_rows in sorted(by_image.items()):
        row = image_rows[0]
        image = cv2.imread(str(IMAGE_ROOT / image_id), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode reviewed train/validation image {image_id}")
        for gt in row["source_pothole_boxes"]:
            x1, y1, x2, y2 = (int(round(value)) for value in gt)
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 210, 0), 2)
            cv2.putText(image, "existing D40", (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 210, 0), 1, cv2.LINE_AA)
        for box_index, manual in enumerate(image_rows, start=1):
            x1, y1, x2, y2 = (int(round(value)) for value in manual["xyxy"])
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 190, 0), 2)
            cv2.putText(image, f"manual D40 #{box_index}", (x1, max(14, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 190, 0), 1, cv2.LINE_AA)
        cv2.putText(
            image,
            f"{image_id} | {row['partition']}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        destination = output_dir / f"{Path(image_id).stem}_manual_boxes.jpg"
        if not cv2.imwrite(str(destination), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise OSError(f"Could not write manual-box visualization {destination}")


def audit_readiness() -> dict[str, Any]:
    split_by_id, latest, candidate_by_id, review_summary, _history = _load_review_data()
    train_val_ids = {
        image_id for image_id, row in split_by_id.items()
        if row["partition"] in {"training", "validation"}
    }
    locked_ids = {
        image_id for image_id, row in split_by_id.items()
        if row["partition"] == "locked_evaluation"
    }
    if len(train_val_ids) != 1661 or len(locked_ids) != 348:
        raise ValueError("Unexpected Stage 7 train/validation or locked manifest membership.")

    for candidate_id, candidate in candidate_by_id.items():
        image_id = candidate["image_id"]
        if image_id in locked_ids or image_id not in train_val_ids:
            raise ValueError(f"Candidate enters locked or unknown split: {image_id}")
        if candidate["partition"] != split_by_id[image_id]["partition"]:
            raise ValueError(f"Candidate split disagrees with Stage 7 manifest: {image_id}")

    ambiguous_by_image: dict[str, list[dict[str, str]]] = defaultdict(list)
    for candidate_id, decision in latest.items():
        if decision["decision"] != "ambiguous_ignore":
            continue
        image_id = decision["image_id"]
        if image_id in locked_ids:
            raise ValueError("Ambiguous decision includes locked evaluation.")
        if image_id not in train_val_ids:
            raise ValueError(f"Ambiguous candidate is not in train/validation: {image_id}")
        if decision["partition"] != split_by_id[image_id]["partition"]:
            raise ValueError(f"Ambiguous candidate split changed: {image_id}")
        ambiguous_by_image[image_id].append(decision)
    if len(ambiguous_by_image) != 13:
        raise ValueError(
            f"Expected 13 distinct ambiguous images, found {len(ambiguous_by_image)}."
        )

    manual_by_candidate: dict[str, list[list[float]]] = {}
    for candidate_id, decision in latest.items():
        try:
            boxes = json.loads(decision["manual_boxes_xyxy"] or "[]")
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid manual box JSON for candidate {candidate_id}") from error
        if decision["decision"] == "missing_ground_truth_annotation":
            if not boxes:
                raise ValueError(f"Missing-label decision has no manual boxes: {candidate_id}")
            manual_by_candidate[candidate_id] = [
                [float(value) for value in box] for box in boxes
            ]
        elif boxes:
            raise ValueError(f"Non-missing-label decision unexpectedly has manual boxes: {candidate_id}")
    manual_count = sum(len(boxes) for boxes in manual_by_candidate.values())
    expected_manual_count = int(review_summary["manual_boxes_added"])
    if manual_count != expected_manual_count:
        raise ValueError(
            f"Review log manual-box count differs from Stage 8A summary: "
            f"{manual_count} vs {expected_manual_count}"
        )

    corrected_by_partition: dict[str, tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, Any]]]]] = {}
    for partition in ("training", "validation"):
        corrected_by_partition[partition] = _load_corrected_partition(partition)
        images, _ = corrected_by_partition[partition]
        expected_ids = {
            image_id for image_id in train_val_ids
            if split_by_id[image_id]["partition"] == partition
        }
        if set(images) != expected_ids:
            raise ValueError(f"Corrected {partition} image IDs do not match Stage 7 assignments.")
        if set(images) & locked_ids:
            raise ValueError("Corrected annotations contain a locked image.")

    manual_review_rows: list[dict[str, Any]] = []
    differences: list[dict[str, Any]] = []
    per_image_d40: dict[str, list[list[float]]] = {}
    source_counts = {part: Counter() for part in ("training", "validation")}
    corrected_counts = {part: Counter() for part in ("training", "validation")}
    introduced_duplicates: list[dict[str, Any]] = []
    nested_manual_overlaps: list[dict[str, Any]] = []
    duplicate_checks = 0
    clipped_training_boxes = 0
    discarded_degenerate_boxes = 0
    maximum_manual_coordinate_delta = 0.0

    candidate_manual_boxes_by_image: dict[str, list[tuple[str, list[float]]]] = defaultdict(list)
    for candidate_id, boxes in manual_by_candidate.items():
        decision = latest[candidate_id]
        candidate = candidate_by_id[candidate_id]
        if candidate["image_id"] != decision["image_id"]:
            raise ValueError(f"Manual decision image differs from candidate {candidate_id}.")
        for box in boxes:
            candidate_manual_boxes_by_image[decision["image_id"]].append((candidate_id, box))

    for image_id in sorted(train_val_ids):
        partition = split_by_id[image_id]["partition"]
        image_path = IMAGE_ROOT / image_id
        label_path = SOURCE_LABEL_ROOT / f"{Path(image_id).stem}.txt"
        with Image.open(image_path) as image:
            width, height = image.size
        source = _read_yolo(label_path)
        source_counts[partition].update(record["class_name"] for record in source)
        corrected_images, corrected_annotations = corrected_by_partition[partition]
        corrected_image = corrected_images[image_id]
        if (int(corrected_image["width"]), int(corrected_image["height"])) != (width, height):
            raise ValueError(f"Corrected image dimensions disagree for {image_id}")
        corrected = corrected_annotations[image_id]
        added = [
            item for item in corrected
            if item.get("stage8a_review_added") is True
        ]
        base = [item for item in corrected if item.get("stage8a_review_added") is not True]
        corrected_counts[partition].update(
            SOURCE_CLASSES[int(item["category_id"])] for item in corrected
        )

        source_by_class: dict[int, list[list[float]]] = defaultdict(list)
        for record in source:
            cx, cy, bw, bh = record["normalized_xywh"]
            source_by_class[record["class_id"]].append([
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ])
        base_by_class: dict[int, list[list[float]]] = defaultdict(list)
        for annotation in base:
            box = annotation["bbox"]
            x, y, bw, bh = map(float, box)
            base_by_class[int(annotation["category_id"])].append([x, y, x + bw, y + bh])
        if set(base_by_class) - set(source_by_class):
            raise ValueError(f"Corrected annotations introduced a source class for {image_id}")
        class_comparison = {}
        for class_id, class_name in SOURCE_CLASSES.items():
            original_boxes = source_by_class[class_id]
            corrected_boxes = base_by_class[class_id]
            if len(original_boxes) != len(corrected_boxes):
                raise ValueError(
                    f"Corrected base annotation count differs for {image_id} "
                    f"class {class_name}: {len(original_boxes)} vs {len(corrected_boxes)}"
                )
            distances = []
            remaining = corrected_boxes.copy()
            for original_box in original_boxes:
                match_index = min(
                    range(len(remaining)),
                    key=lambda index: max(
                        abs(original_box[coordinate] - remaining[index][coordinate])
                        for coordinate in range(4)
                    ),
                    default=None,
                )
                if match_index is None:
                    raise ValueError(f"Missing corrected annotation for {image_id}")
                matched = remaining.pop(match_index)
                distance = max(
                    abs(original_box[coordinate] - matched[coordinate])
                    for coordinate in range(4)
                )
                distances.append(distance)
            max_error = max(distances, default=0.0)
            if max_error > 0.02:
                raise ValueError(
                    f"Corrected source boxes differ from original labels for {image_id} "
                    f"{class_name}, max error={max_error:.4f}px"
                )
            class_comparison[class_name] = {
                "original_count": len(original_boxes),
                "corrected_nonmanual_count": len(corrected_boxes),
                "max_coordinate_error_px": round(max_error, 6),
            }

        expected_added = candidate_manual_boxes_by_image.get(image_id, [])
        original_pothole_boxes = source_by_class[0]
        if len(added) != len(expected_added):
            raise ValueError(
                f"Manual addition count differs between review log and corrected output "
                f"for {image_id}: {len(expected_added)} vs {len(added)}"
            )
        manual_records = []
        added_remaining = [item for item in added]
        for candidate_id, expected_box in expected_added:
            selected = None
            selected_error = float("inf")
            for annotation in added_remaining:
                if int(annotation["category_id"]) != 0:
                    continue
                x, y, bw, bh = map(float, annotation["bbox"])
                actual_box = [x, y, x + bw, y + bh]
                error = max(abs(actual_box[i] - expected_box[i]) for i in range(4))
                if error < selected_error:
                    selected, selected_error = annotation, error
            if selected is None or selected_error > MANUAL_BOX_TOLERANCE_PX:
                raise ValueError(
                    f"Corrected file does not exactly preserve manual D40 box "
                    f"{candidate_id} / {image_id} (max error {selected_error:.4f}px)"
                )
            added_remaining.remove(selected)
            maximum_manual_coordinate_delta = max(
                maximum_manual_coordinate_delta,
                selected_error,
            )
            _, _, x2, y2 = expected_box
            x1, y1 = expected_box[0], expected_box[1]
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
                raise ValueError(f"Manual box is outside image bounds: {image_id}, {expected_box}")
            normalized = [
                (x1 + x2) / 2 / width,
                (y1 + y2) / 2 / height,
                (x2 - x1) / width,
                (y2 - y1) / height,
            ]
            if not all(0 <= value <= 1 for value in normalized):
                raise ValueError(f"Manual D40 box is not normalized within [0,1]: {image_id}")
            manual_records.append({
                "candidate_id": candidate_id,
                "image_id": image_id,
                "partition": partition,
                "width": width,
                "height": height,
                "xyxy": expected_box,
                "normalized_xywh": normalized,
                "class_id": 0,
                "source_pothole_boxes": original_pothole_boxes,
            })

        for manual in manual_records:
            duplicate_checks += len(original_pothole_boxes)
            overlaps = [
                (index, _bbox_iou(manual["xyxy"], original_box))
                for index, original_box in enumerate(original_pothole_boxes)
            ]
            for index, overlap in overlaps:
                if overlap >= DUPLICATE_IOU_THRESHOLD:
                    introduced_duplicates.append({
                        "image_id": image_id,
                        "manual_candidate_id": manual["candidate_id"],
                        "existing_source_box_index": index,
                        "iou": round(overlap, 6),
                    })
                containment = _intersection_over_smaller(manual["xyxy"], original_pothole_boxes[index])
                if containment >= NESTED_OVERLAP_THRESHOLD and overlap < DUPLICATE_IOU_THRESHOLD:
                    nested_manual_overlaps.append({
                        "image_id": image_id,
                        "manual_candidate_id": manual["candidate_id"],
                        "existing_source_box_index": index,
                        "iou": round(overlap, 6),
                        "intersection_over_smaller_box": round(containment, 6),
                        "requires_manual_confirmation": True,
                    })
        for first_index, first in enumerate(manual_records):
            for second in manual_records[first_index + 1:]:
                overlap = _bbox_iou(first["xyxy"], second["xyxy"])
                duplicate_checks += 1
                if overlap >= DUPLICATE_IOU_THRESHOLD:
                    introduced_duplicates.append({
                        "image_id": image_id,
                        "manual_candidate_id": first["candidate_id"],
                        "other_manual_candidate_id": second["candidate_id"],
                        "iou": round(overlap, 6),
                    })
                containment = _intersection_over_smaller(first["xyxy"], second["xyxy"])
                if containment >= NESTED_OVERLAP_THRESHOLD and overlap < DUPLICATE_IOU_THRESHOLD:
                    nested_manual_overlaps.append({
                        "image_id": image_id,
                        "manual_candidate_id": first["candidate_id"],
                        "other_manual_candidate_id": second["candidate_id"],
                        "iou": round(overlap, 6),
                        "intersection_over_smaller_box": round(containment, 6),
                        "requires_manual_confirmation": True,
                    })

        d40_boxes = []
        image_invalid_d40 = 0
        for annotation in corrected:
            if int(annotation["category_id"]) != 0:
                continue
            x, y, bw, bh = map(float, annotation["bbox"])
            x2, y2 = x + bw, y + bh
            if not all(math.isfinite(value) for value in (x, y, x2, y2)):
                raise ValueError(f"Non-finite corrected D40 box in {image_id}")
            if bw <= 0 or bh <= 0:
                raise ValueError(f"Non-positive corrected D40 box in {image_id}")
            if x < 0 or y < 0 or x2 > width or y2 > height:
                if annotation.get("stage8a_review_added"):
                    raise ValueError(f"Manual D40 box extends outside image: {image_id}")
                clipped = [max(0.0, x), max(0.0, y), min(float(width), x2), min(float(height), y2)]
                clipped_training_boxes += 1
                if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                    discarded_degenerate_boxes += 1
                    image_invalid_d40 += 1
                    continue
                x, y, x2, y2 = clipped
            cx, cy = ((x + x2) / 2) / width, ((y + y2) / 2) / height
            norm_width, norm_height = (x2 - x) / width, (y2 - y) / height
            normalized_edges = (
                cx - norm_width / 2,
                cy - norm_height / 2,
                cx + norm_width / 2,
                cy + norm_height / 2,
            )
            if not all(-1e-9 <= value <= 1 + 1e-9 for value in normalized_edges):
                raise ValueError(f"Final D40 annotation is not normalized/in-bounds: {image_id}")
            d40_boxes.append([cx, cy, norm_width, norm_height])
        per_image_d40[image_id] = [
            [*box] for box in d40_boxes
        ]

        differences.append({
            "image_id": image_id,
            "partition": partition,
            "source_group": split_by_id[image_id]["source_group"],
            "original_pothole_count": class_comparison["pothole"]["original_count"],
            "corrected_existing_pothole_count": class_comparison["pothole"]["corrected_nonmanual_count"],
            "review_added_pothole_count": len(added),
            "final_d40_count": len(d40_boxes),
            "original_crack_count": class_comparison["crack"]["original_count"],
            "corrected_crack_count": class_comparison["crack"]["corrected_nonmanual_count"],
            "original_manhole_count": class_comparison["manhole"]["original_count"],
            "corrected_manhole_count": class_comparison["manhole"]["corrected_nonmanual_count"],
            "max_existing_box_error_px": max(
                (value["max_coordinate_error_px"] for value in class_comparison.values()),
                default=0.0,
            ),
            "d40_boxes_clipped_for_training": sum(
                1 for annotation in corrected
                if int(annotation["category_id"]) == 0
                and not annotation.get("stage8a_review_added")
                and (
                    float(annotation["bbox"][0]) < 0
                    or float(annotation["bbox"][1]) < 0
                    or float(annotation["bbox"][0]) + float(annotation["bbox"][2]) > width
                    or float(annotation["bbox"][1]) + float(annotation["bbox"][3]) > height
                )
            ),
            "annotation_valid": image_invalid_d40 == 0,
        })
        if expected_added:
            manual_review_rows.extend(manual_records)

    if introduced_duplicates:
        raise ValueError(f"Manual annotations duplicate existing D40 boxes: {introduced_duplicates}")

    excluded_rows = []
    nested_overlap_by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in nested_manual_overlaps:
        nested_overlap_by_image[pair["image_id"]].append(pair)
    excluded_ids = set(ambiguous_by_image) | set(nested_overlap_by_image)
    exclusion_reasons: dict[str, str] = {
        image_id: "ambiguous_ignore" for image_id in ambiguous_by_image
    }
    exclusion_reasons.update({
        image_id: "manual_box_overlap_review_required"
        for image_id in nested_overlap_by_image
        if image_id not in exclusion_reasons
    })
    for image_id in sorted(excluded_ids):
        decisions = ambiguous_by_image.get(image_id, [])
        overlaps = nested_overlap_by_image.get(image_id, [])
        related_candidate_ids = {
            row["candidate_id"] for row in decisions
        } | {
            pair["manual_candidate_id"] for pair in overlaps
        } | {
            pair["other_manual_candidate_id"]
            for pair in overlaps if "other_manual_candidate_id" in pair
        }
        related_confidences = [
            float(latest[candidate_id]["confidence"])
            for candidate_id in related_candidate_ids
        ]
        excluded_rows.append({
            "image_id": image_id,
            "original_partition": split_by_id[image_id]["partition"],
            "source_group": split_by_id[image_id]["source_group"],
            "reason": exclusion_reasons[image_id],
            "candidate_ids": "|".join(sorted(related_candidate_ids)),
            "candidate_count": len(related_candidate_ids),
            "max_confidence": f"{max(related_confidences):.6f}",
            "split_assignment_changed": "false",
        })
    if excluded_ids & locked_ids:
        raise ValueError("An excluded image belongs to locked evaluation.")
    for row in manual_review_rows:
        source_sha = _sha256(IMAGE_ROOT / row["image_id"])
        decision = latest[row["candidate_id"]]
        if source_sha != decision["source_image_sha256"]:
            raise ValueError(f"Reviewed image has changed since annotation: {row['image_id']}")
        label_sha = _sha256(SOURCE_LABEL_ROOT / f"{Path(row['image_id']).stem}.txt")
        if label_sha != decision["source_annotation_sha256"]:
            raise ValueError(f"Reviewed source label has changed: {row['image_id']}")
    if len(manual_review_rows) != expected_manual_count:
        raise ValueError(
            f"Verified manual-box count differs from review summary: "
            f"{len(manual_review_rows)} vs {expected_manual_count}"
        )

    visualization_dir = OUTPUT_ROOT / "corrected_annotation_visualizations"
    _draw_manual_visualizations(manual_review_rows, visualization_dir)

    final_manifests: dict[str, list[dict[str, Any]]] = {"training": [], "validation": []}
    positive_negative = {
        part: {"positive_images": 0, "negative_images": 0, "instances": 0}
        for part in ("training", "validation")
    }
    valid_training_annotations = True
    image_output_root = READY_DATA_ROOT / "images"
    label_output_root = READY_DATA_ROOT / "labels"
    for image_id in excluded_ids:
        partition = split_by_id[image_id]["partition"]
        image_link = image_output_root / partition / image_id
        if image_link.is_symlink():
            if image_link.resolve() != (IMAGE_ROOT / image_id).resolve():
                raise ValueError(f"Refusing to remove unexpected image symlink: {image_link}")
            image_link.unlink()
        label_file = label_output_root / partition / f"{Path(image_id).stem}.txt"
        if label_file.is_file():
            label_file.unlink()
    for partition in ("training", "validation"):
        (image_output_root / partition).mkdir(parents=True, exist_ok=True)
        (label_output_root / partition).mkdir(parents=True, exist_ok=True)
        for image_id in sorted(train_val_ids):
            if split_by_id[image_id]["partition"] != partition or image_id in excluded_ids:
                continue
            boxes = per_image_d40[image_id]
            label_path = label_output_root / partition / f"{Path(image_id).stem}.txt"
            label_path.write_text(
                "".join("0 " + " ".join(f"{value:.8f}" for value in box) + "\n" for box in boxes),
                encoding="utf-8",
            )
            image_link = image_output_root / partition / image_id
            source_image = (IMAGE_ROOT / image_id).resolve()
            if image_link.exists() and image_link.resolve() != source_image:
                raise ValueError(f"Unexpected existing image path in ready dataset: {image_link}")
            if not image_link.exists():
                image_link.symlink_to(source_image)
            parsed_final = _read_yolo(label_path)
            if any(record["class_id"] != 0 for record in parsed_final):
                valid_training_annotations = False
                raise ValueError(f"Non-D40 label emitted in training file {label_path}")
            positive_negative[partition]["instances"] += len(parsed_final)
            if parsed_final:
                positive_negative[partition]["positive_images"] += 1
            else:
                positive_negative[partition]["negative_images"] += 1
            final_manifests[partition].append({
                "dataset_id": "zenodo_road_damage",
                "image_id": image_id,
                "source_group": split_by_id[image_id]["source_group"],
                "original_partition": partition,
                "image_path": str(image_link.relative_to(ROOT)),
                "label_path": str(label_path.relative_to(ROOT)),
                "d40_instance_count": len(parsed_final),
                "image_label": "positive" if parsed_final else "negative",
                "excluded": "false",
            })

    if any(not row["annotation_valid"] for row in differences if row["image_id"] not in excluded_ids):
        valid_training_annotations = False
    for partition, file_name in (
        ("training", "final_train_manifest.csv"),
        ("validation", "final_validation_manifest.csv"),
    ):
        _write_csv(
            OUTPUT_ROOT / file_name,
            [
                "dataset_id", "image_id", "source_group", "original_partition",
                "image_path", "label_path", "d40_instance_count", "image_label", "excluded",
            ],
            final_manifests[partition],
        )
    _write_csv(
        OUTPUT_ROOT / "excluded_for_training.csv",
        [
            "image_id", "original_partition", "source_group", "reason",
            "candidate_ids", "candidate_count", "max_confidence", "split_assignment_changed",
        ],
        excluded_rows,
    )
    _write_csv(
        OUTPUT_ROOT / "annotation_difference_report.csv",
        [
            "image_id", "partition", "source_group", "original_pothole_count",
            "corrected_existing_pothole_count", "review_added_pothole_count", "final_d40_count",
            "original_crack_count", "corrected_crack_count", "original_manhole_count",
            "corrected_manhole_count", "max_existing_box_error_px",
            "d40_boxes_clipped_for_training", "annotation_valid",
        ],
        differences,
    )

    architecture = _architecture_audit()
    usable_counts = {
        partition: len(final_manifests[partition])
        for partition in ("training", "validation")
    }
    excluded_counts = Counter(row["original_partition"] for row in excluded_rows)
    expected_usable = {
        partition: EXPECTED_SPLITS[partition] - excluded_counts[partition]
        for partition in ("training", "validation")
    }
    if usable_counts != expected_usable:
        raise ValueError(f"Final manifests do not match usable split counts: {usable_counts} vs {expected_usable}")

    report = {
        "phase": "stage8b_final_dataset_readiness",
        "training_started": False,
        "readiness_status": "blocked_by_manual_box_overlap" if nested_manual_overlaps else "ready",
        "ready_for_training": (
            valid_training_annotations
            and not introduced_duplicates
            and not nested_manual_overlaps
            and len(manual_review_rows) == expected_manual_count
            and len(ambiguous_by_image) == 13
            and architecture["yaml_exactly_matches_reconstructed_training_model"]
        ),
        "stage8a_review": {
            "candidate_count": review_summary["candidate_count"],
            "decision_counts": review_summary["decision_counts"],
            "manual_boxes_reviewed": len(manual_review_rows),
            "source_review_rows": len(_history),
            "latest_decision_rows": len(latest),
        },
        "locked_evaluation": {
            "manifest_rows": len(locked_ids),
            "images_opened": 0,
            "annotation_files_opened": 0,
            "assignments_changed": False,
        },
        "original_partition_counts": EXPECTED_SPLITS,
        "usable_partition_counts": usable_counts,
        "excluded_image_counts": dict(excluded_counts),
        "ambiguous_candidate_image_ids": sorted(ambiguous_by_image),
        "positive_negative_and_instances": positive_negative,
        "excluded_unresolved_images": excluded_rows,
        "manual_box_validation": {
            "manual_box_count": len(manual_review_rows),
            "all_box_class_ids": sorted({row["class_id"] for row in manual_review_rows}),
            "class_id_0_mapping": "pothole -> RoadLens D40",
            "all_boxes_finite_positive_area_and_within_bounds": True,
            "all_boxes_normalized_to_0_1": True,
            "max_coordinate_delta_from_review_log_px": round(maximum_manual_coordinate_delta, 8),
            "duplicate_iou_threshold": DUPLICATE_IOU_THRESHOLD,
            "duplicate_comparisons": duplicate_checks,
            "manual_or_existing_d40_duplicates": introduced_duplicates,
            "nested_box_overlap_threshold": NESTED_OVERLAP_THRESHOLD,
            "nested_or_containing_box_pairs": nested_manual_overlaps,
            "nested_overlap_images_excluded_pending_confirmation": sorted(nested_overlap_by_image),
            "visualizations": str(visualization_dir.relative_to(ROOT)),
            "visual_review_required_before_training": True,
        },
        "original_vs_corrected_annotations": {
            "images_compared": len(differences),
            "existing_boxes_preserved_within_px": 0.02,
            "manual_additions": 5,
            "non_pothole_class_counts_preserved": True,
            "source_annotation_files_modified": False,
            "source_out_of_bounds_d40_boxes_clipped_for_derived_labels": clipped_training_boxes,
            "zero_visible_area_d40_boxes_omitted": discarded_degenerate_boxes,
            "all_usable_final_d40_annotations_valid": valid_training_annotations,
            "per_image_csv": str((OUTPUT_ROOT / "annotation_difference_report.csv").relative_to(ROOT)),
        },
        "model_architecture": architecture,
        "training_data_yaml": (
            str((READY_DATA_ROOT / "data.yaml").relative_to(ROOT))
            if not nested_manual_overlaps else None
        ),
        "final_train_manifest": str((OUTPUT_ROOT / "final_train_manifest.csv").relative_to(ROOT)),
        "final_validation_manifest": str((OUTPUT_ROOT / "final_validation_manifest.csv").relative_to(ROOT)),
        "excluded_for_training_csv": str((OUTPUT_ROOT / "excluded_for_training.csv").relative_to(ROOT)),
        "class_distribution_csv": str((OUTPUT_ROOT / "final_class_distribution.csv").relative_to(ROOT)),
        "dataset_paths_are_git_ignored": True,
        "remaining_annotation_issues": [
            *(
                [{
                    "issue": "nested manual D40 boxes require independent-object confirmation",
                    "count": len(nested_overlap_by_image),
                    "handling": (
                        "affected image excluded from final manifests; overlapping manual boxes "
                        "are not merged, removed, or reinterpreted without reviewer approval"
                    ),
                }]
                if nested_manual_overlaps else []
            ),
            {
                "issue": "ambiguous/ignore candidates",
                "count": len(ambiguous_by_image),
                "handling": "all affected images excluded from this training experiment; recorded split unchanged",
            },
            {
                "issue": "source D40 boxes partly outside image bounds",
                "count": clipped_training_boxes,
                "handling": "clipped only in derived one-class training labels; source annotations preserved",
            },
            {
                "issue": "YOLOv8m advertised checkpoint metadata mismatch",
                "count": 1,
                "handling": "verified architecture is YOLOv8s; P2 may fine-tune only with this verified architecture",
            },
        ],
    }
    if report["ready_for_training"]:
        (READY_DATA_ROOT / "data.yaml").write_text(
            yaml.safe_dump({
                "path": str(READY_DATA_ROOT.resolve()),
                "train": "images/training",
                "val": "images/validation",
                "names": {0: "pothole"},
            }, sort_keys=False),
            encoding="utf-8",
        )
    else:
        training_yaml = READY_DATA_ROOT / "data.yaml"
        if training_yaml.is_file():
            training_yaml.unlink()
    _write_json(OUTPUT_ROOT / "training_ready_report.json", report)
    _write_csv(
        OUTPUT_ROOT / "final_class_distribution.csv",
        ["partition", "class_id", "class_name", "roadlens_class", "images_positive", "images_negative", "instances"],
        [
            {
                "partition": partition,
                "class_id": 0,
                "class_name": "pothole",
                "roadlens_class": "D40",
                "images_positive": positive_negative[partition]["positive_images"],
                "images_negative": positive_negative[partition]["negative_images"],
                "instances": positive_negative[partition]["instances"],
            }
            for partition in ("training", "validation")
        ],
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    report = audit_readiness()
    print(json.dumps({
        "ready_for_training": report["ready_for_training"],
        "usable_partition_counts": report["usable_partition_counts"],
        "excluded_image_counts": report["excluded_image_counts"],
        "manual_boxes": report["manual_box_validation"]["manual_box_count"],
        "specialist_architecture": report["model_architecture"]["verified_architecture"],
    }, indent=2))


if __name__ == "__main__":
    main()
