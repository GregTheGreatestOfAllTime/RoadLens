#!/usr/bin/env python3
"""Prepare or run the one-time Stage 9 locked evaluation.

The default operation is preflight only. Inference requires the explicit
``run --confirm-one-time-locked-evaluation`` command.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_ROOT = Path(__file__).resolve().parent
SPLIT_MANIFEST = ROOT / "results/datasets/stage7/dataset_split_manifest.csv"
SOURCE_DATA_ROOT = ROOT / "data/external/road-damage-zenodo/unpacked/data"
SOURCE_IMAGE_ROOT = SOURCE_DATA_ROOT / "images"
SOURCE_LABEL_ROOT = SOURCE_DATA_ROOT / "labels-YOLO"
CHECKPOINT = (
    ROOT
    / "results/benchmarks/stage8-d40/training_outputs/checkpoint_binaries/"
    "P2_verified_yolov8s_specialist/weights/best.pt"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "24433e5d2233411862c775e99ea095ac13525eeb15bc9f7442c7cad5f929f442"
)
EXPECTED_LOCKED_IMAGES = 348
EXPECTED_PARAMETER_COUNT = 11_135_987
SOURCE_CLASSES = {0: "pothole", 1: "crack", 2: "manhole"}
ROADLENS_D40_CLASS_ID = 0

# These are fixed before opening any locked-evaluation annotation content.
INFERENCE_SETTINGS: dict[str, Any] = {
    "task": "detect",
    "split": "test",
    "imgsz": 640,
    "batch": 8,
    "workers": 2,
    "confidence_floor_for_ap": 0.001,
    "nms_iou": 0.7,
    "max_det": 300,
    "quantize": 32,
    "precision": "FP32",
    "rect": True,
    "augment": False,
    "plots": True,
    "save_txt": True,
    "save_conf": True,
    "operating_confidence_threshold": 0.25,
    "operating_match_iou": 0.50,
    "qualitative_visualization_count": 12,
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def read_locked_manifest() -> tuple[list[dict[str, str]], str]:
    if not SPLIT_MANIFEST.is_file():
        raise FileNotFoundError(f"Stage 7 split manifest missing: {SPLIT_MANIFEST}")
    with SPLIT_MANIFEST.open(encoding="utf-8", newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    required = {"dataset_id", "image_id", "source_group", "partition", "annotation_count"}
    if not all_rows or not required.issubset(all_rows[0]):
        raise ValueError(f"Stage 7 manifest is missing columns: {sorted(required)}")
    rows = [
        row
        for row in all_rows
        if row["dataset_id"] == "zenodo_road_damage"
        and row["partition"] == "locked_evaluation"
    ]
    if len(rows) != EXPECTED_LOCKED_IMAGES:
        raise ValueError(
            f"Expected {EXPECTED_LOCKED_IMAGES} Zenodo locked rows, found {len(rows)}."
        )
    image_ids = [row["image_id"] for row in rows]
    stems = [Path(image_id).stem for image_id in image_ids]
    if len(set(image_ids)) != EXPECTED_LOCKED_IMAGES or len(set(stems)) != EXPECTED_LOCKED_IMAGES:
        raise ValueError("Locked manifest has duplicate image IDs or YOLO label stems.")
    if any(Path(image_id).name != image_id or Path(image_id).suffix.lower() not in {".jpg", ".jpeg", ".png"} for image_id in image_ids):
        raise ValueError("Locked manifest contains an unsafe or unsupported image filename.")
    return rows, sha256_file(SPLIT_MANIFEST)


def source_paths(row: dict[str, str]) -> tuple[Path, Path]:
    image_path = SOURCE_IMAGE_ROOT / row["image_id"]
    label_path = SOURCE_LABEL_ROOT / f"{Path(row['image_id']).stem}.txt"
    return image_path, label_path


def inspect_model_architecture() -> dict[str, Any]:
    from ultralytics import YOLO

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Selected P2 checkpoint missing: {CHECKPOINT}")
    actual_hash = sha256_file(CHECKPOINT)
    if actual_hash != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            f"Selected checkpoint SHA-256 mismatch: expected "
            f"{EXPECTED_CHECKPOINT_SHA256}, got {actual_hash}"
        )
    model = YOLO(str(CHECKPOINT), task="detect")
    net = model.model
    cfg = getattr(net, "yaml", {}) or {}
    names = {int(key): str(value) for key, value in model.names.items()}
    params = sum(parameter.numel() for parameter in net.parameters())
    module_types = sorted({type(module).__name__ for module in net.modules()})
    result = {
        "load_success": True,
        "task": model.task,
        "names": names,
        "nc": int(cfg.get("nc", -1)),
        "yaml_file": cfg.get("yaml_file"),
        "depth_multiple": cfg.get("depth_multiple"),
        "width_multiple": cfg.get("width_multiple"),
        "parameter_count": params,
        "contains_c2f_blocks": "C2f" in module_types,
        "contains_c3k2_blocks": "C3k2" in module_types,
        "sha256": actual_hash,
    }
    if (
        model.task != "detect"
        or names != {0: "pothole"}
        or result["nc"] != 1
        or params != EXPECTED_PARAMETER_COUNT
        or cfg.get("depth_multiple") != 0.33
        or cfg.get("width_multiple") != 0.5
        or "C2f" not in module_types
        or "C3k2" in module_types
    ):
        raise ValueError(f"Selected checkpoint is not the verified P2 YOLOv8s: {result}")
    return result


def runtime_info() -> dict[str, Any]:
    import cv2
    import torch
    import ultralytics
    import yaml
    from PIL import __version__ as pillow_version

    gpu = None
    gpu_compatible = False
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        properties = torch.cuda.get_device_properties(0)
        capability = f"sm_{properties.major}{properties.minor}"
        gpu = {
            "name": properties.name,
            "capability": capability,
            "compiled_architectures": torch.cuda.get_arch_list(),
        }
        gpu_compatible = capability in gpu["compiled_architectures"]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "ultralytics": ultralytics.__version__,
        "torch": torch.__version__,
        "torchvision": importlib.metadata.version("torchvision"),
        "opencv": cv2.__version__,
        "pillow": pillow_version,
        "pyyaml": yaml.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": cuda_available,
        "gpu": gpu,
        "gpu_compatible_with_torch_build": gpu_compatible,
        "cpu_available": True,
    }


def write_locked_manifest(rows: list[dict[str, str]]) -> Path:
    path = OUTPUT_ROOT / "locked_evaluation_manifest.csv"
    columns = [
        "dataset_id",
        "image_id",
        "source_group",
        "partition",
        "annotation_count",
        "image_path",
        "original_yolo_annotation_path",
        "mapped_d40_class_id",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            image_path, label_path = source_paths(row)
            writer.writerow(
                {
                    **{key: row[key] for key in columns[:5]},
                    "image_path": str(image_path),
                    "original_yolo_annotation_path": str(label_path),
                    "mapped_d40_class_id": ROADLENS_D40_CLASS_ID,
                }
            )
    return path


def preflight() -> dict[str, Any]:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows, manifest_hash = read_locked_manifest()
    missing_images: list[str] = []
    missing_annotations: list[str] = []
    for row in rows:
        image_path, label_path = source_paths(row)
        if not image_path.is_file():
            missing_images.append(row["image_id"])
        if not label_path.is_file():
            missing_annotations.append(row["image_id"])
    if missing_images or missing_annotations:
        raise FileNotFoundError(
            f"Locked input path check failed; missing_images={missing_images[:10]}, "
            f"missing_annotations={missing_annotations[:10]}"
        )

    model = inspect_model_architecture()
    runtime = runtime_info()
    if runtime["gpu_compatible_with_torch_build"]:
        recommended_device = "0"
        device_note = "CUDA device 0 is supported by this PyTorch build."
    else:
        recommended_device = "cpu"
        device_note = (
            "No compatible CUDA device was detected for this PyTorch build; "
            "use CPU or a supported Colab T4 runtime."
        )
    manifest_csv = write_locked_manifest(rows)
    subset_payload = [
        {key: row[key] for key in ("dataset_id", "image_id", "source_group", "partition", "annotation_count")}
        for row in sorted(rows, key=lambda item: item["image_id"])
    ]
    subset_hash = hashlib.sha256(
        json.dumps(subset_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    preflight_report = {
        "phase": "preflight_only",
        "preflight_completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "preflight_passed": True,
        "ready_for_one_time_run": True,
        "inference_executed": False,
        "locked_images_opened": 0,
        "locked_annotations_opened": 0,
        "locked_image_or_annotation_contents_read": False,
        "locked_manifest_rows": len(rows),
        "locked_manifest_sha256": manifest_hash,
        "locked_subset_sha256": subset_hash,
        "manifest_path": str(SPLIT_MANIFEST),
        "manifest_subset_path": str(manifest_csv),
        "image_and_annotation_path_checks": {
            "images_present": len(rows) - len(missing_images),
            "annotations_present": len(rows) - len(missing_annotations),
            "missing_images": missing_images,
            "missing_annotations": missing_annotations,
        },
        "checkpoint": {
            "path": str(CHECKPOINT),
            "sha256": model["sha256"],
            "architecture": model,
        },
        "runtime": runtime,
        "recommended_device": recommended_device,
        "device_note": device_note,
        "evaluation_settings": INFERENCE_SETTINGS,
        "class_mapping": {
            "source_dataset": "zenodo_road_damage",
            "source_class_ids": SOURCE_CLASSES,
            "mapping": "source class 0 pothole -> one-class model class 0; source crack and manhole are ignored",
        },
        "one_time_run_gate": (
            "Inference is not performed by preflight. Run the runner's `run` "
            "subcommand with --confirm-one-time-locked-evaluation only after "
            "reviewing this report and protocol."
        ),
    }
    write_json(OUTPUT_ROOT / "preflight_report.json", preflight_report)
    write_json(
        OUTPUT_ROOT / "evaluation_config.json",
        {
            "status": "prepared_not_run",
            "checkpoint_sha256": model["sha256"],
            "dataset_manifest_sha256": manifest_hash,
            "locked_subset_sha256": subset_hash,
            "source_image_root": str(SOURCE_IMAGE_ROOT),
            "source_annotation_root": str(SOURCE_LABEL_ROOT),
            "split_manifest_path": str(SPLIT_MANIFEST),
            "locked_image_count": len(rows),
            "software_versions": runtime,
            "settings": INFERENCE_SETTINGS,
            "class_mapping": preflight_report["class_mapping"],
            "inference_executed": False,
        },
    )
    return preflight_report


def parse_yolo_label_file(path: Path) -> tuple[list[list[float]], int, int, int]:
    """Return clipped normalized D40 xywh labels plus clipping/drop counts."""
    d40_boxes: list[list[float]] = []
    clipped_count = 0
    zero_area_count = 0
    annotation_count = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        annotation_count += 1
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Malformed source YOLO annotation {path}:{line_number}")
        class_id = int(fields[0])
        if class_id not in SOURCE_CLASSES:
            raise ValueError(f"Invalid source class at {path}:{line_number}")
        if class_id != ROADLENS_D40_CLASS_ID:
            continue
        values = [float(value) for value in fields[1:]]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid source coordinates at {path}:{line_number}")
        cx, cy, width, height = values
        if width <= 0 or height <= 0 or not (0 <= cx <= 1 and 0 <= cy <= 1):
            raise ValueError(f"Invalid normalized source box at {path}:{line_number}")
        x1, y1 = cx - width / 2, cy - height / 2
        x2, y2 = cx + width / 2, cy + height / 2
        clipped = (max(0.0, x1), max(0.0, y1), min(1.0, x2), min(1.0, y2))
        if clipped != (x1, y1, x2, y2):
            clipped_count += 1
        x1, y1, x2, y2 = clipped
        if x2 <= x1 or y2 <= y1:
            zero_area_count += 1
            continue
        d40_boxes.append(
            [
                (x1 + x2) / 2,
                (y1 + y2) / 2,
                x2 - x1,
                y2 - y1,
            ]
        )
    return d40_boxes, clipped_count, zero_area_count, annotation_count


def yolo_xywh_to_xyxy(box: list[float]) -> tuple[float, float, float, float]:
    cx, cy, width, height = box[:4]
    return cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2


def box_iou(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_b = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def parse_prediction_file(path: Path) -> list[dict[str, Any]]:
    predictions: list[dict[str, Any]] = []
    if not path.is_file():
        return predictions
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(
                f"Expected class, normalized xywh and confidence in {path}:{line_number}"
            )
        class_id = int(fields[0])
        values = [float(value) for value in fields[1:]]
        if class_id != 0 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"Invalid saved prediction at {path}:{line_number}")
        cx, cy, width, height, confidence = values
        if width <= 0 or height <= 0 or not (0 <= confidence <= 1):
            raise ValueError(f"Invalid saved prediction geometry at {path}:{line_number}")
        predictions.append(
            {
                "class_id": class_id,
                "xywh_normalized": [cx, cy, width, height],
                "confidence": confidence,
            }
        )
    return predictions


def operating_counts(
    rows: list[dict[str, str]],
    truth: dict[str, list[list[float]]],
    predictions: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    tp = fp = fn = 0
    threshold = INFERENCE_SETTINGS["operating_confidence_threshold"]
    match_iou = INFERENCE_SETTINGS["operating_match_iou"]
    per_image: dict[str, dict[str, int]] = {}
    for row in rows:
        image_id = row["image_id"]
        targets = [yolo_xywh_to_xyxy(box) for box in truth[image_id]]
        candidates = sorted(
            (
                pred
                for pred in predictions[image_id]
                if pred["confidence"] >= threshold
            ),
            key=lambda item: item["confidence"],
            reverse=True,
        )
        matched: set[int] = set()
        image_tp = image_fp = 0
        for pred in candidates:
            pred_box = yolo_xywh_to_xyxy(pred["xywh_normalized"])
            available = [index for index in range(len(targets)) if index not in matched]
            best = max(
                available,
                key=lambda index: box_iou(pred_box, targets[index]),
                default=None,
            )
            if best is not None and box_iou(pred_box, targets[best]) >= match_iou:
                matched.add(best)
                image_tp += 1
            else:
                image_fp += 1
        image_fn = len(targets) - len(matched)
        tp += image_tp
        fp += image_fp
        fn += image_fn
        per_image[image_id] = {
            "true_positives": image_tp,
            "false_positives": image_fp,
            "false_negatives": image_fn,
        }
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "confidence_threshold": threshold,
        "iou_match_threshold": match_iou,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_image": per_image,
    }


def write_confusion_matrix(counts: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    tp = counts["true_positives"]
    fp = counts["false_positives"]
    fn = counts["false_negatives"]
    matrix = np.asarray([[tp, fn], [fp, 0]], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ground_truth\\prediction", "pothole", "background"])
        writer.writerow(["pothole", tp, fn])
        writer.writerow(["background", fp, 0])
    fig, axis = plt.subplots(figsize=(5, 4))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], labels=["pothole", "background"])
    axis.set_yticks([0, 1], labels=["pothole", "background"])
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground truth")
    axis.set_title(f"Confusion matrix at conf={counts['confidence_threshold']:.2f}, IoU={counts['iou_match_threshold']:.2f}")
    for (row, column), value in np.ndenumerate(matrix):
        axis.text(column, row, str(int(value)), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def draw_qualitative_visualizations(
    rows: list[dict[str, str]],
    truth: dict[str, list[list[float]]],
    predictions: dict[str, list[dict[str, Any]]],
    image_root: Path,
) -> list[str]:
    import cv2

    ordered = sorted(row["image_id"] for row in rows)
    count = min(INFERENCE_SETTINGS["qualitative_visualization_count"], len(ordered))
    indices = sorted({round(index * (len(ordered) - 1) / max(count - 1, 1)) for index in range(count)})
    selected = [ordered[index] for index in indices]
    output = OUTPUT_ROOT / "qualitative_visualizations"
    output.mkdir(parents=True, exist_ok=True)
    threshold = INFERENCE_SETTINGS["operating_confidence_threshold"]
    for image_id in selected:
        image = cv2.imread(str(image_root / image_id), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Cannot decode locked image for visualization: {image_id}")
        height, width = image.shape[:2]
        for box in truth[image_id]:
            x1, y1, x2, y2 = yolo_xywh_to_xyxy(box)
            cv2.rectangle(
                image,
                (round(x1 * width), round(y1 * height)),
                (round(x2 * width), round(y2 * height)),
                (0, 220, 0),
                2,
            )
        for pred in predictions[image_id]:
            if pred["confidence"] < threshold:
                continue
            x1, y1, x2, y2 = yolo_xywh_to_xyxy(pred["xywh_normalized"])
            start = (round(x1 * width), round(y1 * height))
            end = (round(x2 * width), round(y2 * height))
            cv2.rectangle(image, start, end, (0, 0, 255), 2)
            cv2.putText(
                image,
                f"pred {pred['confidence']:.2f}",
                (start[0], max(18, start[1] - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1,
                cv2.LINE_AA,
            )
        destination = output / f"{Path(image_id).stem}_stage9.jpg"
        if not cv2.imwrite(str(destination), image):
            raise OSError(f"Cannot write qualitative visualization: {destination}")
    return selected


def run_evaluation(device: str) -> dict[str, Any]:
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    sentinel = OUTPUT_ROOT / "INFERENCE_STARTED.json"
    inference_root = OUTPUT_ROOT / "ultralytics"
    dataset_root = OUTPUT_ROOT / "derived_dataset"
    if sentinel.exists() or inference_root.exists() or dataset_root.exists():
        raise FileExistsError(
            "One-time evaluation output already exists or was started; refusing to rerun."
        )
    preflight_report = preflight()
    rows, manifest_hash = read_locked_manifest()
    model_info = inspect_model_architecture()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 changed immediately before evaluation.")

    image_root = dataset_root / "images/locked_evaluation"
    label_root = dataset_root / "labels/locked_evaluation"
    image_root.mkdir(parents=True)
    label_root.mkdir(parents=True)
    truth: dict[str, list[list[float]]] = {}
    clipped_boxes = zero_area_boxes = source_annotations = 0
    source_manifest_rows: list[dict[str, Any]] = []
    for row in rows:
        image_id = row["image_id"]
        image_source, label_source = source_paths(row)
        image_target = image_root / image_id
        image_target.symlink_to(image_source.resolve(strict=True))
        d40_boxes, clipped, zero_area, annotation_count = parse_yolo_label_file(label_source)
        if annotation_count != int(row["annotation_count"]):
            raise ValueError(
                f"Stage 7 annotation count differs from original labels for {image_id}: "
                f"manifest={row['annotation_count']}, labels={annotation_count}"
            )
        clipped_boxes += clipped
        zero_area_boxes += zero_area
        source_annotations += int(row["annotation_count"])
        truth[image_id] = d40_boxes
        derived_label = label_root / f"{Path(image_id).stem}.txt"
        derived_label.write_text(
            "".join(
                f"0 {cx:.10f} {cy:.10f} {width:.10f} {height:.10f}\n"
                for cx, cy, width, height in d40_boxes
            ),
            encoding="utf-8",
        )
        source_manifest_rows.append(
            {
                "dataset_id": row["dataset_id"],
                "image_id": image_id,
                "source_group": row["source_group"],
                "partition": row["partition"],
                "source_image_path": str(image_source),
                "source_image_sha256": sha256_file(image_source),
                "source_annotation_path": str(label_source),
                "source_annotation_sha256": sha256_file(label_source),
                "source_annotation_count": int(row["annotation_count"]),
                "mapped_d40_instance_count": len(d40_boxes),
                "derived_label_path": str(derived_label),
                "derived_label_sha256": sha256_file(derived_label),
            }
        )
    if len(truth) != EXPECTED_LOCKED_IMAGES:
        raise ValueError(f"Prepared {len(truth)} labels; expected {EXPECTED_LOCKED_IMAGES}.")

    data_yaml_path = dataset_root / "data.yaml"
    import yaml

    data_yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root.resolve()),
                "train": "images/locked_evaluation",
                "val": "images/locked_evaluation",
                "test": "images/locked_evaluation",
                "names": {ROADLENS_D40_CLASS_ID: "pothole"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    staged_manifest = OUTPUT_ROOT / "evaluation_inputs_sha256.csv"
    with staged_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(source_manifest_rows[0]))
        writer.writeheader()
        writer.writerows(source_manifest_rows)

    import torch
    import ultralytics
    from ultralytics import YOLO

    if device != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable; use --device cpu.")
        properties = torch.cuda.get_device_properties(int(device))
        capability = f"sm_{properties.major}{properties.minor}"
        if capability not in torch.cuda.get_arch_list():
            raise RuntimeError(
                f"GPU {properties.name} ({capability}) is unsupported by this PyTorch build; "
                "use --device cpu or a compatible GPU."
            )
    else:
        properties = None

    run_config = {
        "phase": "locked_evaluation",
        "inference_started_utc": started,
        "checkpoint_path": str(CHECKPOINT),
        "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "dataset_manifest_path": str(SPLIT_MANIFEST),
        "dataset_manifest_sha256": manifest_hash,
        "locked_subset_sha256": preflight_report["locked_subset_sha256"],
        "locked_image_count": len(rows),
        "source_annotations": "original Zenodo labels-YOLO; source class 0 pothole mapped to model class 0; classes 1 and 2 excluded",
        "source_annotation_count": source_annotations,
        "mapped_d40_instance_count": sum(map(len, truth.values())),
        "clipped_d40_box_count": clipped_boxes,
        "zero_visible_area_d40_boxes_omitted": zero_area_boxes,
        "derived_data_yaml": str(data_yaml_path),
        "derived_data_yaml_sha256": sha256_file(data_yaml_path),
        "evaluation_inputs_manifest": str(staged_manifest),
        "evaluation_inputs_manifest_sha256": sha256_file(staged_manifest),
        "settings": {**INFERENCE_SETTINGS, "device": device},
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "torchvision": importlib.metadata.version("torchvision"),
            "cuda_runtime": torch.version.cuda,
            "gpu": properties.name if properties else None,
        },
        "locked_evaluation_accessed": True,
        "threshold_tuning_performed": False,
        "training_or_model_changes": False,
    }
    write_json(OUTPUT_ROOT / "evaluation_config.json", run_config)
    model = YOLO(str(CHECKPOINT), task="detect")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 changed immediately before evaluation.")
    with sentinel.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "inference_started_utc": started,
                "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                "dataset_manifest_sha256": manifest_hash,
                "one_time_run": True,
            },
            stream,
            indent=2,
        )
        stream.write("\n")

    metrics = model.val(
        data=str(data_yaml_path),
        split="test",
        imgsz=INFERENCE_SETTINGS["imgsz"],
        batch=INFERENCE_SETTINGS["batch"],
        workers=INFERENCE_SETTINGS["workers"],
        device=device,
        conf=INFERENCE_SETTINGS["confidence_floor_for_ap"],
        iou=INFERENCE_SETTINGS["nms_iou"],
        max_det=INFERENCE_SETTINGS["max_det"],
        quantize=INFERENCE_SETTINGS["quantize"],
        rect=INFERENCE_SETTINGS["rect"],
        augment=INFERENCE_SETTINGS["augment"],
        plots=INFERENCE_SETTINGS["plots"],
        save_txt=INFERENCE_SETTINGS["save_txt"],
        save_conf=INFERENCE_SETTINGS["save_conf"],
        project=str(inference_root),
        name="locked_eval",
        exist_ok=False,
    )
    val_dir = inference_root / "locked_eval"
    if not (val_dir / "PR_curve.png").is_file():
        raise FileNotFoundError("Ultralytics did not produce the required PR curve.")
    prediction_dir = val_dir / "labels"
    predictions = {
        row["image_id"]: parse_prediction_file(
            next(
                iter(prediction_dir.rglob(f"{Path(row['image_id']).stem}.txt")),
                prediction_dir / f"{Path(row['image_id']).stem}.txt",
            )
        )
        for row in rows
    }
    counts = operating_counts(rows, truth, predictions)
    counts_without_images = {key: value for key, value in counts.items() if key != "per_image"}
    write_json(OUTPUT_ROOT / "operating_point_metrics.json", counts_without_images)
    write_json(
        OUTPUT_ROOT / "per_image_predictions.json",
        {
            "confidence_floor": INFERENCE_SETTINGS["confidence_floor_for_ap"],
            "image_count": len(predictions),
            "predictions": predictions,
        },
    )
    write_json(
        OUTPUT_ROOT / "per_image_operating_counts.json",
        {"confidence_threshold": counts["confidence_threshold"], "images": counts["per_image"]},
    )

    confusion_path = OUTPUT_ROOT / "confusion_matrix_conf0.25.png"
    write_confusion_matrix(counts, confusion_path)
    selected_visuals = draw_qualitative_visualizations(
        rows, truth, predictions, image_root
    )

    box = metrics.box
    final_metrics = {
        **run_config,
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "standard_ultralytics_metrics": {
            "map50": float(box.map50),
            "map50_95": float(box.map),
            "note": (
                "Average-precision metrics use the standard Ultralytics PR "
                "evaluation. Operating-point precision/recall/F1 and TP/FP/FN "
                "are reported separately at the preregistered confidence 0.25."
            ),
        },
        "fixed_operating_point_metrics": counts_without_images,
        "qualitative_visualization_ids": selected_visuals,
        "plots": {
            "pr_curve": str(val_dir / "PR_curve.png"),
            "ultralytics_confusion_matrix": str(val_dir / "confusion_matrix.png"),
            "fixed_threshold_confusion_matrix": str(confusion_path),
        },
    }
    write_json(OUTPUT_ROOT / "evaluation_metrics.json", final_metrics)
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError("Checkpoint SHA-256 changed during evaluation.")
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("preflight", help="Check manifests, input paths and model; do not infer")
    run_parser = subparsers.add_parser("run", help="Run the one-time locked evaluation")
    run_parser.add_argument(
        "--confirm-one-time-locked-evaluation",
        action="store_true",
        help="Required explicit authorization to open labels and run inference",
    )
    run_parser.add_argument(
        "--device",
        default="auto",
        help="auto selects a supported CUDA device or CPU; use 0 for CUDA or cpu explicitly",
    )
    args = parser.parse_args()
    if args.command == "preflight":
        result = preflight()
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    if not args.confirm_one_time_locked_evaluation:
        parser.error("run requires --confirm-one-time-locked-evaluation")
    if args.device == "auto":
        runtime = runtime_info()
        device = "0" if runtime["gpu_compatible_with_torch_build"] else "cpu"
    else:
        device = args.device
    if device != "cpu" and not device.isdigit():
        parser.error("--device must be auto, cpu, or a numeric CUDA device index")
    result = run_evaluation(device)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
