"""Train, validate, freeze, and evaluate a standalone Stage 8 D40 specialist."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
ZENODO_ROOT = ROOT / "data/external/road-damage-zenodo/unpacked/data"
MENDELEY_ROOT = ROOT / "data/external/water-dry-potholes/unpacked"
STAGE7_ROOT = ROOT / "results/datasets/stage7"
STAGE7_SPLITS = STAGE7_ROOT / "dataset_split_manifest.csv"
STAGE7_AUDIT = STAGE7_ROOT / "dataset_audit.json"
OUTPUT_ROOT = ROOT / "results/benchmarks/stage8-d40"
PREPARED_ROOT = ROOT / "data/processed/stage8-d40"
TRAINING_ROOT = ROOT / "runs/stage8-d40"
EXISTING_SPECIALIST = ROOT / "models/pothole-yolov8m/best.pt"
YOLO11S_ASSET = ROOT / "data/external/stage8-d40-weights/yolo11s.pt"

EXPECTED_PARTITIONS = {
    "training": 1405,
    "validation": 256,
    "locked_evaluation": 348,
}
SOURCE_CLASSES = {0: "pothole", 1: "crack", 2: "manhole"}
ROADLENS_D40_ID = 4
CONFIDENCE_SWEEP = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
AP_IOUS = np.arange(0.50, 0.96, 0.05)
P2_REPOSITORY = "Harisanth/Pothole-Finetuned-YOLOv8"
P2_REVISION = "30a4d21de50998dbfa7cc79abb0d7a0d4aa71a4d"
ASSET_RELEASE = "v8.4.0"
TRAINING_ARGS: dict[str, Any] = {
    "epochs": 30,
    "patience": 8,
    "imgsz": 640,
    "batch": 8,
    "workers": 0,
    "device": "cpu",
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 2,
    "close_mosaic": 5,
    "seed": 42,
    "deterministic": True,
    "amp": False,
    "cache": False,
    "plots": False,
    "save": True,
    "val": True,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _load_stage7_rows() -> tuple[list[dict[str, str]], dict[str, Any]]:
    if not STAGE7_SPLITS.is_file() or not STAGE7_AUDIT.is_file():
        raise FileNotFoundError("Stage 7 audited split manifest or audit report is missing.")
    with STAGE7_SPLITS.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    zenodo_rows = [row for row in rows if row["dataset_id"] == "zenodo_road_damage"]
    counts = Counter(row["partition"] for row in zenodo_rows)
    if dict(counts) != EXPECTED_PARTITIONS:
        raise ValueError(f"Stage 7 partitions changed: expected {EXPECTED_PARTITIONS}, got {dict(counts)}")
    group_partitions: dict[str, set[str]] = defaultdict(set)
    for row in zenodo_rows:
        group_partitions[row["source_group"]].add(row["partition"])
    split_groups = {
        group: sorted(partitions)
        for group, partitions in group_partitions.items()
        if len(partitions) != 1
    }
    if split_groups:
        raise ValueError(f"Stage 7 source groups cross partitions: {split_groups}")

    audit = json.loads(STAGE7_AUDIT.read_text(encoding="utf-8"))
    zenodo_audit = audit["datasets"]["zenodo_road_damage"]
    if zenodo_audit["download"]["sha256"] != (
        "c7b7247c611efa0a12eb8b998583da496f90c9b4859e9e1de2c1b06adbb80cef"
    ):
        raise ValueError("Stage 7 Zenodo archive hash differs from the audited source.")
    duplicate_audit = zenodo_audit["inventory"]["source_groups"][
        "perceptual_pairs_hamming_le_4"
    ]
    if duplicate_audit["cross_partition_pair_count"] != 0:
        raise ValueError("Stage 7 pHash review found cross-partition near-duplicates.")
    return zenodo_rows, audit


def _read_yolo_rows(path: Path) -> list[tuple[int, tuple[float, float, float, float]]]:
    detections = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed YOLO annotation {path}:{line_number}")
        class_id = int(fields[0])
        cx, cy, width, height = map(float, fields[1:])
        if class_id not in SOURCE_CLASSES or not all(
            math.isfinite(value) for value in (cx, cy, width, height)
        ):
            raise ValueError(f"Invalid YOLO class or numeric value in {path}:{line_number}")
        detections.append((class_id, (cx, cy, width, height)))
    return detections


def _read_polygon_rows(path: Path) -> list[int]:
    classes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 9:
            raise ValueError(f"Malformed polygon annotation {path}:{line_number}")
        class_id = int(fields[0])
        coordinates = [float(value) for value in fields[1:]]
        if class_id not in SOURCE_CLASSES or not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"Invalid polygon annotation {path}:{line_number}")
        classes.append(class_id)
    return classes


def _clip_bbox(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[tuple[float, float, float, float] | None, bool]:
    x, y, box_width, box_height = bbox
    if not all(math.isfinite(value) for value in bbox) or box_width < 0 or box_height < 0:
        raise ValueError(f"Invalid COCO box: {bbox}")
    x2, y2 = x + box_width, y + box_height
    clipped = x < 0 or y < 0 or x2 > width or y2 > height
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x2), min(float(height), y2)
    if x2 <= x1 or y2 <= y1:
        return None, clipped
    return (x1, y1, x2, y2), clipped


def _quantiles(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "min": round(float(array.min()), 6),
        "p25": round(float(np.quantile(array, 0.25)), 6),
        "median": round(float(np.median(array)), 6),
        "p75": round(float(np.quantile(array, 0.75)), 6),
        "max": round(float(array.max()), 6),
    }


def _luminance_record(image_path: Path) -> dict[str, float | int]:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean_luminance = float(gray.mean())
    return {
        "mean_luminance_0_255": round(mean_luminance, 3),
        "dark_pixels_below_64_pct": round(float(np.mean(gray < 64) * 100), 3),
        "bright_pixels_above_192_pct": round(float(np.mean(gray >= 192) * 100), 3),
    }


def _draw_tile(
    image_path: Path,
    image_id: str,
    source_boxes: list[dict[str, Any]],
    prediction_boxes: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode image for review: {image_path}")
    height, width = image.shape[:2]
    scale = min(320 / width, 180 / height)
    image = cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    for record in source_boxes:
        x1, y1, x2, y2 = record["xyxy"]
        color = (0, 220, 0) if record["source_class"] == "pothole" else (0, 165, 255)
        x1, x2 = max(0, min(width, int(x1))), max(0, min(width, int(x2)))
        y1, y2 = max(0, min(height, int(y1))), max(0, min(height, int(y2)))
        if x1 >= x2 or y1 >= y2:
            continue
        cv2.rectangle(
            image,
            (round(x1 * scale), round(y1 * scale)),
            (round(x2 * scale), round(y2 * scale)),
            color,
            1,
        )
    for record in prediction_boxes or []:
        x1, y1, x2, y2 = record["xyxy"]
        cv2.rectangle(
            image,
            (round(x1 * scale), round(y1 * scale)),
            (round(x2 * scale), round(y2 * scale)),
            (255, 0, 255),
            2,
        )
        cv2.putText(
            image,
            f"screen {record['confidence']:.2f}",
            (max(0, round(x1 * scale)), max(12, round(y1 * scale) - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.32,
            (255, 0, 255),
            1,
            cv2.LINE_AA,
        )
    tile = np.zeros((208, 320, 3), dtype=np.uint8)
    tile[28:28 + image.shape[0], :image.shape[1]] = image
    cv2.putText(
        tile,
        image_id[:45],
        (4, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return tile


def _write_contact_sheet(tiles: list[np.ndarray], path: Path, columns: int = 3) -> None:
    if not tiles:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = math.ceil(len(tiles) / columns)
    sheet = np.zeros((rows * 208, columns * 320, 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        sheet[row * 208:(row + 1) * 208, column * 320:(column + 1) * 320] = tile
    if not cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not write annotation review sheet: {path}")


def prepare_dataset() -> dict[str, Any]:
    """Validate Stage 7 train/validation inputs and prepare one-class data only."""
    split_rows, stage7_audit = _load_stage7_rows()
    train_val_rows = [
        row for row in split_rows
        if row["dataset_id"] == "zenodo_road_damage"
        and row["partition"] in ("training", "validation")
    ]
    if len(train_val_rows) != EXPECTED_PARTITIONS["training"] + EXPECTED_PARTITIONS["validation"]:
        raise ValueError("Train/validation manifest image count changed.")
    coco = json.loads(
        (ZENODO_ROOT / "annotations_coco.json").read_text(encoding="utf-8")
    )
    categories = {item["id"]: item["name"].casefold() for item in coco["categories"]}
    if categories != SOURCE_CLASSES:
        raise ValueError(f"Zenodo source classes changed: {categories}")
    images_by_name = {item["file_name"]: item for item in coco["images"]}
    train_val_image_ids = {
        images_by_name[row["image_id"]]["id"]
        for row in train_val_rows
        if row["image_id"] in images_by_name
    }
    annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["image_id"] in train_val_image_ids:
            annotations_by_image[annotation["image_id"]].append(annotation)

    image_root = PREPARED_ROOT / "images"
    label_root = PREPARED_ROOT / "labels"
    for partition in ("training", "validation"):
        (image_root / partition).mkdir(parents=True, exist_ok=True)
        (label_root / partition).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    annotation_rows = []
    luminance_values: dict[str, list[float]] = defaultdict(list)
    class_totals: dict[str, Counter[str]] = {
        "training": Counter(),
        "validation": Counter(),
    }
    box_widths: dict[str, list[float]] = defaultdict(list)
    box_heights: dict[str, list[float]] = defaultdict(list)
    box_areas: dict[str, list[float]] = defaultdict(list)
    box_area_ratios: dict[str, list[float]] = defaultdict(list)
    positive_images: Counter[str] = Counter()
    negative_images: Counter[str] = Counter()
    out_of_bounds: list[dict[str, Any]] = []
    zero_area: list[dict[str, Any]] = []
    clipped_d40_boxes = 0
    converted_zero_area_boxes = 0
    sample_tiles: dict[str, list[np.ndarray]] = {"positive": [], "negative": []}
    coco_counts: Counter[int] = Counter()
    source_yolo_counts: Counter[int] = Counter()
    source_polygon_counts: Counter[int] = Counter()

    for row in train_val_rows:
        image_id = row["image_id"]
        partition = row["partition"]
        image_path = ZENODO_ROOT / "images" / image_id
        yolo_path = ZENODO_ROOT / "labels-YOLO" / f"{Path(image_id).stem}.txt"
        polygon_path = ZENODO_ROOT / "labels" / f"{Path(image_id).stem}.txt"
        for required in (image_path, yolo_path, polygon_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing Stage 7 source file: {required}")
        image_info = images_by_name.get(image_id)
        if image_info is None:
            raise ValueError(f"Image is absent from COCO manifest: {image_id}")
        with Image.open(image_path) as image:
            image.load()
            width, height = image.size
        if (width, height) != (image_info["width"], image_info["height"]):
            raise ValueError(f"Image dimensions disagree with COCO for {image_id}")

        yolo_rows = _read_yolo_rows(yolo_path)
        polygon_classes = _read_polygon_rows(polygon_path)
        annotations = annotations_by_image[image_info["id"]]
        coco_per_class = Counter(int(item["category_id"]) for item in annotations)
        yolo_per_class = Counter(class_id for class_id, _ in yolo_rows)
        polygon_per_class = Counter(polygon_classes)
        if coco_per_class != yolo_per_class or coco_per_class != polygon_per_class:
            raise ValueError(
                f"Per-image annotation formats disagree for {image_id}: "
                f"COCO={dict(coco_per_class)}, YOLO={dict(yolo_per_class)}, "
                f"polygons={dict(polygon_per_class)}"
            )
        for class_id, count in coco_per_class.items():
            coco_counts[class_id] += count
        for class_id, count in yolo_per_class.items():
            source_yolo_counts[class_id] += count
        for class_id, count in polygon_per_class.items():
            source_polygon_counts[class_id] += count

        luminance = _luminance_record(image_path)
        luminance_values[partition].append(float(luminance["mean_luminance_0_255"]))
        source_boxes = []
        pothole_boxes: list[tuple[float, float, float, float]] = []
        image_class_counts = Counter()
        for annotation in annotations:
            class_id = int(annotation["category_id"])
            source_class = categories[class_id]
            image_class_counts[source_class] += 1
            class_totals[partition][source_class] += 1
            x, y, box_width, box_height = map(float, annotation["bbox"])
            original_box = (x, y, box_width, box_height)
            clipped_box, was_clipped = _clip_bbox(original_box, width, height)
            if was_clipped:
                out_of_bounds.append({
                    "partition": partition,
                    "image_id": image_id,
                    "source_class": source_class,
                    "bbox_xywh": [round(value, 4) for value in original_box],
                })
            if clipped_box is None:
                zero_area.append({
                    "partition": partition,
                    "image_id": image_id,
                    "source_class": source_class,
                    "bbox_xywh": [round(value, 4) for value in original_box],
                })
                continue
            source_boxes.append({
                "source_class": source_class,
                "xyxy": [round(value, 4) for value in clipped_box],
            })
            if class_id == 0:
                pothole_boxes.append(clipped_box)
                x1, y1, x2, y2 = clipped_box
                clipped_width, clipped_height = x2 - x1, y2 - y1
                box_widths[partition].append(clipped_width)
                box_heights[partition].append(clipped_height)
                box_areas[partition].append(clipped_width * clipped_height)
                box_area_ratios[partition].append(
                    clipped_width * clipped_height / (width * height)
                )
                if was_clipped:
                    clipped_d40_boxes += 1

        if pothole_boxes:
            positive_images[partition] += 1
        else:
            negative_images[partition] += 1

        prepared_image = image_root / partition / image_id
        if not prepared_image.exists():
            prepared_image.symlink_to(image_path.resolve())
        label_lines = []
        for x1, y1, x2, y2 in pothole_boxes:
            cx = ((x1 + x2) / 2) / width
            cy = ((y1 + y2) / 2) / height
            box_width = (x2 - x1) / width
            box_height = (y2 - y1) / height
            label_lines.append(
                f"0 {cx:.8f} {cy:.8f} {box_width:.8f} {box_height:.8f}"
            )
        if len(label_lines) != len(pothole_boxes):
            converted_zero_area_boxes += len(pothole_boxes) - len(label_lines)
        prepared_label = label_root / partition / f"{Path(image_id).stem}.txt"
        prepared_label.write_text(
            "\n".join(label_lines) + ("\n" if label_lines else ""),
            encoding="utf-8",
        )
        manifest_rows.append({
            "dataset_id": "zenodo_road_damage",
            "image_id": image_id,
            "source_group": row["source_group"],
            "partition": partition,
            "source_image_sha256": sha256_file(image_path),
            "source_yolo_sha256": sha256_file(yolo_path),
            "source_polygon_sha256": sha256_file(polygon_path),
            "source_coco_annotation_count": len(annotations),
            "source_pothole_count": image_class_counts["pothole"],
            "source_generic_crack_count": image_class_counts["crack"],
            "source_manhole_count": image_class_counts["manhole"],
            "training_d40_count": len(pothole_boxes),
            "mean_luminance_0_255": luminance["mean_luminance_0_255"],
            "dark_pixels_below_64_pct": luminance["dark_pixels_below_64_pct"],
            "bright_pixels_above_192_pct": luminance["bright_pixels_above_192_pct"],
        })
        annotation_rows.append({
            "image_id": image_id,
            "partition": partition,
            "boxes": source_boxes,
        })
        target_group = "positive" if pothole_boxes else "negative"
        if len(sample_tiles[target_group]) < 12:
            sample_tiles[target_group].append(
                _draw_tile(image_path, image_id, source_boxes)
            )

    if converted_zero_area_boxes:
        raise ValueError(f"Converted D40 labels contain {converted_zero_area_boxes} zero-area boxes.")
    _write_csv(
        OUTPUT_ROOT / "train_validation_manifest.csv",
        list(manifest_rows[0]),
        manifest_rows,
    )
    _write_csv(
        OUTPUT_ROOT / "source_class_distribution.csv",
        ["partition", "source_class", "source_class_id", "instances", "one_class_training_action"],
        [
            {
                "partition": partition,
                "source_class": SOURCE_CLASSES[class_id],
                "source_class_id": class_id,
                "instances": class_totals[partition][SOURCE_CLASSES[class_id]],
                "one_class_training_action": (
                    "map to D40" if class_id == 0 else "retained in source manifest; omitted from one-class labels"
                ),
            }
            for partition in ("training", "validation")
            for class_id in sorted(SOURCE_CLASSES)
        ],
    )
    _write_csv(
        OUTPUT_ROOT / "bounding_box_distribution.csv",
        ["partition", "metric", "count", "min", "p25", "median", "p75", "max"],
        [
            {
                "partition": partition,
                "metric": metric,
                **_quantiles(values),
            }
            for partition in ("training", "validation")
            for metric, values in (
                ("width_pixels", box_widths[partition]),
                ("height_pixels", box_heights[partition]),
                ("area_pixels", box_areas[partition]),
                ("area_fraction", box_area_ratios[partition]),
            )
        ],
    )
    _write_csv(
        OUTPUT_ROOT / "lighting_distribution.csv",
        ["partition", "measure", "count", "min", "p25", "median", "p75", "max", "interpretation"],
        [
            {
                "partition": partition,
                "measure": "mean_pixel_luminance_0_255",
                **_quantiles(luminance_values[partition]),
                "interpretation": "image pixel brightness proxy only; not a nighttime/twilight label",
            }
            for partition in ("training", "validation")
        ],
    )
    for group, tiles in sample_tiles.items():
        _write_contact_sheet(
            tiles,
            OUTPUT_ROOT / "annotation_review" / f"source_{group}_samples.jpg",
        )

    data_yaml = PREPARED_ROOT / "data.yaml"
    data_yaml.parent.mkdir(parents=True, exist_ok=True)
    data_yaml.write_text(
        yaml.safe_dump({
            "path": str(PREPARED_ROOT.resolve()),
            "train": "images/training",
            "val": "images/validation",
            "names": {0: "pothole"},
        }, sort_keys=False),
        encoding="utf-8",
    )
    p_hash_audit = stage7_audit["datasets"]["zenodo_road_damage"]["inventory"][
        "source_groups"
    ]["perceptual_pairs_hamming_le_4"]
    validation = {
        "phase": "dataset_validation",
        "training_performed": False,
        "partition_counts": {
            partition: sum(row["partition"] == partition for row in train_val_rows)
            for partition in ("training", "validation")
        },
        "locked_partition": {
            "manifest_rows": EXPECTED_PARTITIONS["locked_evaluation"],
            "images_opened": 0,
            "annotations_used": 0,
            "note": "Locked images and annotations were not selected, validated, summarized, or used; only their split-manifest rows were counted.",
        },
        "split_manifest_sha256": sha256_file(STAGE7_SPLITS),
        "dataset_audit_sha256": sha256_file(STAGE7_AUDIT),
        "source_annotation_consistency": {
            "verified_images": len(train_val_rows),
            "coco_annotation_counts": dict(sorted(coco_counts.items())),
            "yolo_annotation_counts": dict(sorted(source_yolo_counts.items())),
            "polygon_annotation_counts": dict(sorted(source_polygon_counts.items())),
            "all_three_formats_match_per_image_and_class": True,
            "positive_images_with_d40": dict(positive_images),
            "negative_images_without_d40": dict(negative_images),
            "notes": (
                "Source categories remain in the manifest. Only class 0 pothole maps to "
                "one-class D40 labels; source crack and manhole annotations are retained "
                "as metadata and omitted as detector targets."
            ),
        },
        "box_quality": {
            "source_boxes_outside_image_bounds": len(out_of_bounds),
            "out_of_bounds_examples": out_of_bounds[:40],
            "source_boxes_with_zero_area_after_clipping": len(zero_area),
            "clipped_d40_boxes_for_training_and_validation": clipped_d40_boxes,
            "zero_area_d40_boxes_discarded": sum(
                item["source_class"] == "pothole" for item in zero_area
            ),
            "training_geometry": (
                "Source COCO bboxes are preserved in raw data. D40 boxes are clipped to "
                "the image for derived YOLO labels; boxes with zero visible area are not trained."
            ),
        },
        "bounding_box_distribution": {
            partition: {
                "width_pixels": _quantiles(box_widths[partition]),
                "height_pixels": _quantiles(box_heights[partition]),
                "area_pixels": _quantiles(box_areas[partition]),
                "area_fraction": _quantiles(box_area_ratios[partition]),
            }
            for partition in ("training", "validation")
        },
        "lighting": {
            "explicit_source_statement": (
                "Zenodo README says nighttime conditions are excluded; it describes sunny, "
                "cloudy, and mild precipitation at dataset level but has no per-image labels."
            ),
            "verified_nighttime_images": 0,
            "verified_twilight_images": None,
            "twilight_status": "unknown; not labeled, not inferred from pixel brightness",
            "pixel_luminance_summary": {
                partition: _quantiles(luminance_values[partition])
                for partition in ("training", "validation")
            },
            "pixel_luminance_limitation": (
                "Mean grayscale intensity and dark/bright pixel fractions are descriptive "
                "image statistics only and do not establish nighttime or twilight."
            ),
        },
        "source_group_integrity": {
            "groups_per_partition": {
                partition: sorted({
                    row["source_group"] for row in train_val_rows
                    if row["partition"] == partition
                })
                for partition in ("training", "validation")
            },
            "pHash_pairs_hamming_le_4": p_hash_audit["pair_count"],
            "pHash_cross_partition_pairs": p_hash_audit["cross_partition_pair_count"],
            "exact_duplicate_pairs_cross_partition": 0,
        },
        "annotation_completeness": {
            "status": "format_consistency_verified; visual screening pending",
            "limitation": (
                "Matching COCO, polygon, and YOLO annotations verifies consistency, not "
                "exhaustiveness. Negative examples are not approved for training until "
                "existing-specialist high-confidence unmatched detections are visually reviewed."
            ),
        },
        "derived_data_yaml": str(data_yaml.relative_to(ROOT)),
        "candidate_training_split": "Stage 7 training only",
        "validation_split": "Stage 7 validation only",
    }
    _write_json(OUTPUT_ROOT / "dataset_validation.json", validation)
    _write_csv(
        OUTPUT_ROOT / "dataset_manifest.csv",
        [
            "dataset_id", "image_id", "source_group", "partition",
            "stage7_source_annotation_count", "stage8_validation_status",
        ],
        [
            {
                "dataset_id": row["dataset_id"],
                "image_id": row["image_id"],
                "source_group": row["source_group"],
                "partition": row["partition"],
                "stage7_source_annotation_count": row["annotation_count"],
                "stage8_validation_status": (
                    "validated_train_or_val" if row["partition"] in ("training", "validation")
                    else "locked_not_opened"
                ),
            }
            for row in split_rows if row["dataset_id"] == "zenodo_road_damage"
        ],
    )
    return validation


def screen_annotation_completeness() -> dict[str, Any]:
    """Screen only train/validation images for possible unlabeled potholes."""
    validation_path = OUTPUT_ROOT / "dataset_validation.json"
    if not validation_path.is_file():
        raise FileNotFoundError("Run prepare before annotation-completeness screening.")
    validation = json.loads(validation_path.read_text(encoding="utf-8"))
    if validation["locked_partition"]["images_opened"] != 0:
        raise ValueError("Preparation unexpectedly opened locked-evaluation images.")
    with (OUTPUT_ROOT / "train_validation_manifest.csv").open(
        encoding="utf-8", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    source_boxes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    coco = json.loads(
        (ZENODO_ROOT / "annotations_coco.json").read_text(encoding="utf-8")
    )
    categories = {item["id"]: item["name"].casefold() for item in coco["categories"]}
    image_ids = {row["image_id"] for row in rows}
    images = {
        item["file_name"]: item["id"]
        for item in coco["images"]
        if item["file_name"] in image_ids
    }
    selected_image_ids = set(images.values())
    annotations = defaultdict(list)
    for annotation in coco["annotations"]:
        if annotation["image_id"] in selected_image_ids:
            annotations[annotation["image_id"]].append(annotation)
    for row in rows:
        image_id = row["image_id"]
        image_path = ZENODO_ROOT / "images" / image_id
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        for annotation in annotations[images[image_id]]:
            x, y, width, height = map(float, annotation["bbox"])
            clipped, _ = _clip_bbox(
                (x, y, width, height),
                image_width,
                image_height,
            )
            if clipped is not None:
                source_boxes[image_id].append({
                    "source_class": categories[annotation["category_id"]],
                    "xyxy": list(clipped),
                })

    model = YOLO(str(EXISTING_SPECIALIST), task="detect")
    if model.task != "detect" or model.names != {0: "pothole"}:
        raise ValueError("Existing specialist is not the verified one-class pothole detector.")
    predictions: dict[str, list[dict[str, Any]]] = {}
    image_paths = [
        ZENODO_ROOT / "images" / row["image_id"]
        for row in rows
    ]
    started = time.perf_counter()
    for image_path in image_paths:
        result = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.10,
            iou=0.60,
            device="cpu",
            max_det=300,
            verbose=False,
        )[0]
        image_id = Path(result.path).name
        prediction_boxes = []
        if result.boxes is not None:
            for box in result.boxes:
                coords = [float(value) for value in box.xyxy[0].tolist()]
                prediction_boxes.append({
                    "xyxy": coords,
                    "confidence": float(box.conf.item()),
                })
        predictions[image_id] = prediction_boxes
    inference_seconds = time.perf_counter() - started

    candidates = []
    for row in rows:
        image_id = row["image_id"]
        gt_boxes = [
            record["xyxy"] for record in source_boxes[image_id]
            if record["source_class"] == "pothole"
        ]
        for prediction in predictions[image_id]:
            if prediction["confidence"] < 0.35:
                continue
            overlaps = [
                _iou_xyxy(prediction["xyxy"], target)
                for target in gt_boxes
            ]
            if max(overlaps, default=0.0) < 0.20:
                candidates.append({
                    "image_id": image_id,
                    "partition": row["partition"],
                    "source_group": row["source_group"],
                    "confidence": round(prediction["confidence"], 6),
                    "prediction_xyxy": [round(value, 2) for value in prediction["xyxy"]],
                    "source_d40_count": len(gt_boxes),
                    "source_crack_count": int(row["source_generic_crack_count"]),
                    "source_manhole_count": int(row["source_manhole_count"]),
                    "review_status": "pending_visual_review",
                })
    candidates.sort(key=lambda item: (-item["confidence"], item["image_id"]))
    screening_dir = OUTPUT_ROOT / "annotation_review"
    screening_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(
        screening_dir / "unmatched_specialist_candidates.csv",
        [
            "image_id", "partition", "source_group", "confidence",
            "prediction_xyxy", "source_d40_count", "source_crack_count",
            "source_manhole_count", "review_status",
        ],
        candidates,
    )
    candidate_tiles = []
    seen_images = set()
    for candidate in candidates:
        image_id = candidate["image_id"]
        if image_id in seen_images:
            continue
        seen_images.add(image_id)
        candidate_tiles.append(_draw_tile(
            ZENODO_ROOT / "images" / image_id,
            f"{image_id} {candidate['partition']}",
            source_boxes[image_id],
            predictions[image_id],
        ))
    for page_index in range(math.ceil(len(candidate_tiles) / 60)):
        page_tiles = candidate_tiles[page_index * 60:(page_index + 1) * 60]
        _write_contact_sheet(
            page_tiles,
            screening_dir / f"unmatched_specialist_candidates_{page_index + 1:02d}.jpg",
            columns=5,
        )
    screening = {
        "screening_model": {
            "checkpoint": str(EXISTING_SPECIALIST.relative_to(ROOT)),
            "sha256": sha256_file(EXISTING_SPECIALIST),
            "names": model.names,
            "task": model.task,
            "confidence_floor": 0.10,
            "candidate_threshold": 0.35,
            "match_iou_threshold": 0.20,
            "purpose": "label-completeness triage only; not training or model evaluation",
        },
        "images_screened": len(image_paths),
        "training_images_screened": sum(row["partition"] == "training" for row in rows),
        "validation_images_screened": sum(row["partition"] == "validation" for row in rows),
        "locked_evaluation_images_screened": 0,
        "candidate_detections": len(candidates),
        "candidate_images": len(seen_images),
        "inference_seconds": round(inference_seconds, 3),
        "review_status": "pending_visual_review",
        "limitations": (
            "An existing model's prediction is not ground truth. Review every candidate "
            "image in the generated contact sheets; if a pothole is visibly unlabeled, "
            "do not train that image as a negative."
        ),
    }
    _write_json(screening_dir / "annotation_screening.json", screening)
    return screening


def _iou_xyxy(
    first: list[float] | tuple[float, ...],
    second: list[float] | tuple[float, ...],
) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "screen"))
    args = parser.parse_args()
    if args.phase == "prepare":
        report = prepare_dataset()
        print(
            "Validated Stage 7 train/validation inputs:",
            report["partition_counts"],
            "| locked images opened:",
            report["locked_partition"]["images_opened"],
        )
    elif args.phase == "screen":
        report = screen_annotation_completeness()
        print(
            "Screened",
            report["images_screened"],
            "train/validation images;",
            report["candidate_images"],
            "images require visual annotation review.",
        )


if __name__ == "__main__":
    main()
