"""Tune and evaluate the RoadLens detector ensemble on frozen dataset splits."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
from PIL import Image
from ultralytics.utils.metrics import ap_per_class

from src.detectors import Detection, DetectionFusion, create_default_registry
from src.detectors.config import DEFAULT_CONFIG_PATH, PipelineConfig, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"
EVALUATION_MANIFEST_PATH = SPLIT_DIR / "evaluation_manifest.json"
OBJECT_MODELS = ("primary", "rdd", "pothole")
MODEL_PRIORITY = OBJECT_MODELS
MIN_CONFIDENCE = 0.001
AP_IOUS = np.arange(0.50, 0.96, 0.05)
FUSION_IOUS = (0.30, 0.40, 0.50, 0.55, 0.60, 0.70)
THRESHOLD_CANDIDATES = {
    "primary": (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40),
    "rdd": (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
    "pothole": (0.05, 0.10, 0.20, 0.28),
}
COMMON_RDD_CLASSES = ("D00", "D10", "D20", "D40")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_checkpoint_hashes(
    config: PipelineConfig,
    model_names: tuple[str, ...],
) -> dict[str, str]:
    hashes = {}
    for name in model_names:
        checkpoint = config.models[name].checkpoint
        if checkpoint is None:
            raise ValueError(f"Detector {name!r} has no configured checkpoint")
        path = Path(checkpoint)
        if not path.is_absolute():
            path = config.project_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint for {name!r} is missing: {path}")
        hashes[name] = sha256_file(path)
    return hashes


def _validate_test_freeze(
    archive_path: Path,
    config_path: Path,
    output_dir: Path,
    freeze_path: Path,
) -> dict[str, Any]:
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Validation freeze file is missing: {freeze_path}")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if sha256_file(archive_path) != freeze["archive_sha256"]:
        raise ValueError("Dataset archive differs from the validation-frozen archive")
    if sha256_file(config_path) != freeze["config_sha256"]:
        raise ValueError("Detector configuration changed after validation freeze")
    if sha256_file(SPLIT_DIR / "test.txt") != freeze["split_manifest_sha256"]["test"]:
        raise ValueError("Held-out test manifest changed after validation freeze")
    marker = output_dir / "test_evaluation_started.json"
    if marker.exists():
        raise RuntimeError(
            "Held-out test evaluation has already started; refusing a second run"
        )
    return freeze


def _start_test_evaluation(output_dir: Path, payload: dict[str, Any]) -> Path:
    marker = output_dir / "test_evaluation_started.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    try:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
    except FileExistsError as error:
        raise RuntimeError(
            "Held-out test evaluation has already started; refusing a second run"
        ) from error
    return marker


def read_split_ids(split: str) -> list[str]:
    path = SPLIT_DIR / f"{split}.txt"
    ids = path.read_text(encoding="utf-8").splitlines()
    if not ids:
        raise ValueError(f"Saved {split} split is empty")
    invalid = [image_id for image_id in ids if not re.fullmatch(r"India_\d{6}", image_id)]
    duplicates = sorted(image_id for image_id, count in Counter(ids).items() if count > 1)
    if invalid or duplicates:
        raise ValueError(
            f"Saved {split} manifest is invalid; invalid IDs={invalid[:10]}, "
            f"duplicate IDs={duplicates[:10]}"
        )
    return ids


def _parse_annotation(
    xml_bytes: bytes,
    image_id: str,
    canonical_classes: dict[str, int],
) -> tuple[list[Detection], tuple[int, int]]:
    try:
        root = ET.fromstring(xml_bytes)
        width = int(root.findtext("size/width", ""))
        height = int(root.findtext("size/height", ""))
    except (ET.ParseError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid Pascal VOC annotation for {image_id}: {error}") from error
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions in annotation for {image_id}")

    ground_truth = []
    for obj in root.findall("object"):
        class_name = obj.findtext("name")
        if class_name not in canonical_classes:
            raise ValueError(
                f"Unknown class {class_name!r} in saved split annotation {image_id}"
            )
        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Annotation {image_id} has an object without bndbox")
        try:
            coordinates = tuple(
                float(box.findtext(key, ""))
                for key in ("xmin", "ymin", "xmax", "ymax")
            )
        except ValueError as error:
            raise ValueError(f"Invalid bounding box in annotation {image_id}") from error
        x1, y1, x2, y2 = coordinates
        if (not all(math.isfinite(value) for value in coordinates)
                or x1 < 0 or y1 < 0 or x2 > width or y2 > height
                or x2 <= x1 or y2 <= y1):
            raise ValueError(
                f"Annotation {image_id} has an invalid or out-of-image box: {coordinates}"
            )
        ground_truth.append(Detection(
            class_id=canonical_classes[class_name],
            class_name=class_name,
            confidence=1.0,
            bbox_xyxy=coordinates,
        ))
    return ground_truth, (width, height)


def prepare_split(
    archive_path: Path,
    split: str,
    image_ids: list[str],
    canonical_classes: dict[str, int],
    cache_dir: Path,
) -> tuple[dict[str, list[Detection]], dict[str, Path]]:
    """Extract and validate one saved split only; never resplit or skip bad files."""
    cache_images = cache_dir / split / "images"
    cache_images.mkdir(parents=True, exist_ok=True)
    required = {
        image_id: (
            f"India/train/images/{image_id}.jpg",
            f"India/train/annotations/xmls/{image_id}.xml",
        )
        for image_id in image_ids
    }
    ground_truth: dict[str, list[Detection]] = {}
    image_paths: dict[str, Path] = {}
    with ZipFile(archive_path) as archive:
        available = set(archive.namelist())
        missing_images = [
            image_id for image_id, (image_path, _) in required.items()
            if image_path not in available
        ]
        missing_annotations = [
            image_id for image_id, (_, annotation_path) in required.items()
            if annotation_path not in available
        ]
        if missing_images or missing_annotations:
            raise FileNotFoundError(
                f"Missing files for saved {split} IDs; images={missing_images}, "
                f"annotations={missing_annotations}"
            )

        for image_id, (image_member, annotation_member) in required.items():
            image_bytes = archive.read(image_member)
            annotation_bytes = archive.read(annotation_member)
            labels, annotated_size = _parse_annotation(
                annotation_bytes, image_id, canonical_classes
            )
            target = cache_images / f"{image_id}.jpg"
            target.write_bytes(image_bytes)
            try:
                with Image.open(target) as frame:
                    frame.verify()
                with Image.open(target) as frame:
                    image_size = frame.size
            except OSError as error:
                raise ValueError(f"Invalid image data for {image_id}: {error}") from error
            if image_size != annotated_size:
                raise ValueError(
                    f"Image/XML dimensions differ for {image_id}: "
                    f"{image_size} vs {annotated_size}"
                )
            ground_truth[image_id] = labels
            image_paths[image_id] = target
    return ground_truth, image_paths


def _iou(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _source_and_confidence(detection: Detection) -> tuple[str, float]:
    source = next(
        (name for name in MODEL_PRIORITY if name in detection.model_sources),
        None,
    )
    if source is None:
        return "primary", detection.confidence
    return source, detection.model_confidences.get(source, detection.confidence)


def _rank_key(detection: Detection, fused: bool) -> tuple[float, ...]:
    source, confidence = _source_and_confidence(detection)
    if not fused:
        return (-confidence,)
    return (float(MODEL_PRIORITY.index(source)), -confidence)


def _ap_rank_score(detection: Detection, fused: bool) -> float:
    source, confidence = _source_and_confidence(detection)
    if not fused:
        return confidence
    # Distinct score bands encode source priority; raw confidence is only ranked within a model.
    return float(len(MODEL_PRIORITY) - MODEL_PRIORITY.index(source)) + confidence


def _support(
    ground_truth: dict[str, list[Detection]],
    class_names: tuple[str, ...],
) -> dict[str, int]:
    counts = {name: 0 for name in class_names}
    for labels in ground_truth.values():
        for detection in labels:
            if detection.class_name in counts:
                counts[detection.class_name] += 1
    return counts


def _ap_by_class(
    ground_truth: dict[str, list[Detection]],
    predictions: dict[str, list[Detection]],
    image_ids: list[str],
    class_names: tuple[str, ...],
    canonical_classes: dict[str, int],
    fused: bool,
) -> dict[str, tuple[float, float]]:
    targets = [
        canonical_classes[detection.class_name]
        for image_id in image_ids
        for detection in ground_truth[image_id]
        if detection.class_name in class_names
    ]
    records: list[tuple[int, float, np.ndarray]] = []
    for class_name in class_names:
        class_id = canonical_classes[class_name]
        for image_id in image_ids:
            image_targets = [
                detection for detection in ground_truth[image_id]
                if detection.class_name == class_name
            ]
            image_predictions = [
                detection for detection in predictions[image_id]
                if detection.class_name == class_name
            ]
            image_predictions.sort(key=lambda item: _rank_key(item, fused))
            if not image_predictions:
                continue
            true_positive = np.zeros((len(image_predictions), len(AP_IOUS)), dtype=bool)
            overlaps = np.asarray([
                [_iou(prediction.bbox_xyxy, target.bbox_xyxy) for target in image_targets]
                for prediction in image_predictions
            ], dtype=np.float64)
            for threshold_index, threshold in enumerate(AP_IOUS):
                matched_targets: set[int] = set()
                for prediction_index in range(len(image_predictions)):
                    if not image_targets:
                        continue
                    available = [
                        target_index for target_index in range(len(image_targets))
                        if target_index not in matched_targets
                    ]
                    if not available:
                        continue
                    best = max(available, key=lambda index: overlaps[prediction_index, index])
                    if overlaps[prediction_index, best] >= threshold:
                        true_positive[prediction_index, threshold_index] = True
                        matched_targets.add(best)
            records.extend(
                (class_id, _ap_rank_score(detection, fused), true_positive[index])
                for index, detection in enumerate(image_predictions)
            )

    if records:
        pred_classes = np.asarray([record[0] for record in records], dtype=np.int64)
        scores = np.asarray([record[1] for record in records], dtype=np.float64)
        true_positive = np.stack([record[2] for record in records])
    else:
        pred_classes = np.empty(0, dtype=np.int64)
        scores = np.empty(0, dtype=np.float64)
        true_positive = np.zeros((0, len(AP_IOUS)), dtype=bool)
    metrics = ap_per_class(
        true_positive,
        scores,
        pred_classes,
        np.asarray(targets, dtype=np.int64),
        plot=False,
    )
    ap_values = metrics[5]
    unique_classes = metrics[6]
    ap = {
        int(class_id): ap_values[index]
        for index, class_id in enumerate(unique_classes)
    }
    return {
        name: (
            float(ap[canonical_classes[name]][0]) if canonical_classes[name] in ap else 0.0,
            float(ap[canonical_classes[name]].mean())
            if canonical_classes[name] in ap else 0.0,
        )
        for name in class_names
    }


def _operating_counts(
    ground_truth: dict[str, list[Detection]],
    predictions: dict[str, list[Detection]],
    image_ids: list[str],
    class_names: tuple[str, ...],
    fused: bool,
    iou_threshold: float = 0.50,
) -> dict[str, dict[str, int]]:
    support = _support(ground_truth, class_names)
    counts = {
        name: {"support": support[name], "true_positives": 0, "false_positives": 0}
        for name in class_names
    }
    for image_id in image_ids:
        for class_name in class_names:
            targets = [
                detection for detection in ground_truth[image_id]
                if detection.class_name == class_name
            ]
            candidates = [
                detection for detection in predictions[image_id]
                if detection.class_name == class_name
            ]
            candidates.sort(key=lambda item: _rank_key(item, fused))
            matched_targets: set[int] = set()
            for prediction in candidates:
                available = [
                    index for index in range(len(targets)) if index not in matched_targets
                ]
                best = max(
                    available,
                    key=lambda index: _iou(
                        prediction.bbox_xyxy, targets[index].bbox_xyxy
                    ),
                    default=None,
                )
                if (best is not None
                        and _iou(prediction.bbox_xyxy, targets[best].bbox_xyxy)
                        >= iou_threshold):
                    matched_targets.add(best)
                    counts[class_name]["true_positives"] += 1
                else:
                    counts[class_name]["false_positives"] += 1
    for class_name in class_names:
        counts[class_name]["false_negatives"] = (
            counts[class_name]["support"] - counts[class_name]["true_positives"]
        )
    return counts


def _summary_counts(
    counts: dict[str, dict[str, int]],
    ap: dict[str, tuple[float, float]],
) -> dict[str, Any]:
    true_positives = sum(row["true_positives"] for row in counts.values())
    false_positives = sum(row["false_positives"] for row in counts.values())
    false_negatives = sum(row["false_negatives"] for row in counts.values())
    precision = true_positives / (true_positives + false_positives) if (
        true_positives + false_positives
    ) else 0.0
    recall = true_positives / (true_positives + false_negatives) if (
        true_positives + false_negatives
    ) else 0.0
    supported = [name for name, row in counts.items() if row["support"] > 0]
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mAP50": float(np.mean([ap[name][0] for name in supported])) if supported else 0.0,
        "mAP50_95": float(np.mean([ap[name][1] for name in supported])) if supported else 0.0,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "ground_truth_support": sum(row["support"] for row in counts.values()),
        "per_class": {
            name: {
                **row,
                "precision": (
                    row["true_positives"]
                    / (row["true_positives"] + row["false_positives"])
                    if row["true_positives"] + row["false_positives"] else 0.0
                ),
                "recall": row["true_positives"] / row["support"] if row["support"] else 0.0,
                "mAP50": ap[name][0],
                "mAP50_95": ap[name][1],
            }
            for name, row in counts.items()
        },
    }


def evaluate_predictions(
    ground_truth: dict[str, list[Detection]],
    ap_predictions: dict[str, list[Detection]],
    image_ids: list[str],
    class_names: tuple[str, ...],
    canonical_classes: dict[str, int],
    *,
    operating_predictions: dict[str, list[Detection]] | None = None,
    fused: bool = False,
) -> dict[str, Any]:
    ap = _ap_by_class(
        ground_truth, ap_predictions, image_ids, class_names, canonical_classes, fused
    )
    counts = _operating_counts(
        ground_truth,
        ap_predictions if operating_predictions is None else operating_predictions,
        image_ids,
        class_names,
        fused,
    )
    return _summary_counts(counts, ap)


def _filter_single_model(
    predictions: dict[str, list[Detection]],
    threshold: float,
) -> dict[str, list[Detection]]:
    return {
        image_id: [detection for detection in detections if detection.confidence >= threshold]
        for image_id, detections in predictions.items()
    }


def _fuse_predictions(
    predictions_by_model: dict[str, dict[str, list[Detection]]],
    image_ids: list[str],
    model_names: tuple[str, ...],
    thresholds: dict[str, float],
    iou_threshold: float,
    canonical_classes: dict[str, int],
) -> dict[str, list[Detection]]:
    engine = DetectionFusion(canonical_classes, thresholds, iou_threshold)
    return {
        image_id: engine.fuse({
            name: predictions_by_model[name][image_id] for name in model_names
        })
        for image_id in image_ids
    }


def _select_thresholds(
    ground_truth_by_split: dict[str, dict[str, list[Detection]]],
    predictions_by_split: dict[str, dict[str, list[Detection]]],
    ids_by_split: dict[str, list[str]],
    model_name: str,
    class_names: tuple[str, ...],
) -> tuple[float, list[dict[str, Any]]]:
    sweep = []
    for threshold in THRESHOLD_CANDIDATES[model_name]:
        filtered = _filter_single_model(
            predictions_by_split["val"][model_name], threshold
        )
        counts = _operating_counts(
            ground_truth_by_split["val"],
            filtered,
            ids_by_split["val"],
            class_names,
            fused=False,
        )
        result = _summary_counts(counts, {
            name: (0.0, 0.0) for name in class_names
        })
        sweep.append({
            "threshold": threshold,
            "validation": {
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1"],
            },
        })
    best = max(
        sweep,
        key=lambda row: (row["validation"]["f1"], row["threshold"]),
    )
    return float(best["threshold"]), sweep


def _serialize_predictions(
    predictions: dict[str, list[Detection]],
) -> dict[str, list[dict[str, Any]]]:
    return {
        image_id: [
            {
                "class_id": detection.class_id,
                "class_name": detection.class_name,
                "confidence": detection.confidence,
                "bbox_xyxy": list(detection.bbox_xyxy),
                "model_sources": detection.model_sources,
                "model_confidences": detection.model_confidences,
                "model_agreement_count": detection.model_agreement_count,
            }
            for detection in detections
        ]
        for image_id, detections in predictions.items()
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _load_detectors(config: Any, model_names: tuple[str, ...]) -> dict[str, Any]:
    registry = create_default_registry()
    return {
        name: registry.load(name, config)
        for name in model_names
    }


def _predict_split(
    detectors: dict[str, Any],
    image_paths: dict[str, Path],
    image_ids: list[str],
    device: str,
) -> tuple[dict[str, dict[str, list[Detection]]], dict[str, float]]:
    predictions: dict[str, dict[str, list[Detection]]] = {}
    elapsed: dict[str, float] = {}
    for model_name, detector in detectors.items():
        model_predictions = {}
        started = time.perf_counter()
        for index, image_id in enumerate(image_ids, start=1):
            model_predictions[image_id] = detector.predict(
                image_paths[image_id],
                imgsz=640,
                conf=MIN_CONFIDENCE,
                device=device,
            )
            if index % 250 == 0:
                print(f"{model_name}: inferred {index}/{len(image_ids)} images", flush=True)
        elapsed[model_name] = time.perf_counter() - started
        predictions[model_name] = model_predictions
    return predictions, elapsed


def _evaluate_model_set(
    ground_truth_by_split: dict[str, dict[str, list[Detection]]],
    predictions_by_split: dict[str, dict[str, dict[str, list[Detection]]]],
    ids_by_split: dict[str, list[str]],
    model_names: tuple[str, ...],
    thresholds: dict[str, float],
    iou_threshold: float,
    canonical_classes: dict[str, int],
    class_names: tuple[str, ...],
) -> tuple[dict[str, dict[str, list[Detection]]], dict[str, dict[str, Any]]]:
    metrics_by_split: dict[str, dict[str, Any]] = {}
    fused_by_split: dict[str, dict[str, list[Detection]]] = {}
    for split in ("train", "val"):
        ap_predictions = _fuse_predictions(
            predictions_by_split[split],
            ids_by_split[split],
            model_names,
            {name: MIN_CONFIDENCE for name in model_names},
            iou_threshold,
            canonical_classes,
        )
        operating_predictions = _fuse_predictions(
            predictions_by_split[split],
            ids_by_split[split],
            model_names,
            {name: thresholds[name] for name in model_names},
            iou_threshold,
            canonical_classes,
        )
        fused_by_split[split] = ap_predictions
        metrics_by_split[split] = evaluate_predictions(
            ground_truth_by_split[split],
            ap_predictions,
            ids_by_split[split],
            class_names,
            canonical_classes,
            operating_predictions=operating_predictions,
            fused=True,
        )
    return fused_by_split, metrics_by_split


def tune_validation(
    archive_path: Path,
    config_path: Path,
    output_dir: Path,
    cache_dir: Path,
    device: str,
) -> None:
    config = load_pipeline_config(config_path)
    if (output_dir / "test_evaluation_started.json").exists():
        raise RuntimeError(
            "Held-out test evaluation has started; refusing to change the frozen config"
        )
    archive_digest = sha256_file(archive_path)
    evaluation_manifest = json.loads(
        EVALUATION_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    if evaluation_manifest["dataset_archive_sha256"] != archive_digest:
        raise ValueError("Dataset archive differs from the frozen evaluation manifest")
    manifest_hashes = evaluation_manifest["split_manifest_sha256"]
    model_names = OBJECT_MODELS
    ids_by_split = {
        split: read_split_ids(split) for split in ("train", "val")
    }
    for split in ("train", "val"):
        if sha256_file(SPLIT_DIR / f"{split}.txt") != manifest_hashes[split]:
            raise ValueError(f"Saved {split} manifest differs from reconciliation report")
    checkpoint_hashes = _model_checkpoint_hashes(config, model_names)
    all_ids = set(ids_by_split["train"]) | set(ids_by_split["val"])
    if set(ids_by_split["train"]) & set(ids_by_split["val"]):
        raise ValueError("Saved train and validation manifests overlap")
    if len(all_ids) != len(ids_by_split["train"]) + len(ids_by_split["val"]):
        raise ValueError("Saved development manifests contain duplicate IDs")

    ground_truth_by_split = {}
    image_paths_by_split = {}
    for split in ("train", "val"):
        ground_truth_by_split[split], image_paths_by_split[split] = prepare_split(
            archive_path,
            split,
            ids_by_split[split],
            dict(config.canonical_classes),
            cache_dir,
        )

    detectors = _load_detectors(config, model_names)
    predictions_by_split = {}
    inference_seconds: dict[str, dict[str, float]] = {}
    for split in ("train", "val"):
        predictions_by_split[split], inference_seconds[split] = _predict_split(
            detectors, image_paths_by_split[split], ids_by_split[split], device
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        _write_json(
            output_dir / f"{split}_individual_predictions.json",
            {
                "split": split,
                "archive_sha256": archive_digest,
                "model_checkpoint_sha256": checkpoint_hashes,
                "image_ids": ids_by_split[split],
                "predictions": {
                    name: _serialize_predictions(predictions_by_split[split][name])
                    for name in model_names
                },
            },
        )

    class_names = tuple(
        name for name, _ in sorted(
            config.canonical_classes.items(), key=lambda item: item[1]
        )
    )
    thresholds = {}
    threshold_sweeps = {}
    model_class_sets = {
        "primary": class_names,
        "rdd": COMMON_RDD_CLASSES,
        "pothole": ("D40",),
    }
    for name in model_names:
        thresholds[name], threshold_sweeps[name] = _select_thresholds(
            ground_truth_by_split,
            predictions_by_split,
            ids_by_split,
            name,
            model_class_sets[name],
        )

    combinations = (
        ("primary",),
        ("primary", "rdd"),
        ("primary", "pothole"),
        ("primary", "rdd", "pothole"),
    )
    candidates = []
    candidate_predictions: dict[
        tuple[tuple[str, ...], float],
        dict[str, dict[str, list[Detection]]],
    ] = {}
    for model_set in combinations:
        iou_values = (0.55,) if len(model_set) == 1 else FUSION_IOUS
        for iou_threshold in iou_values:
            fused_by_split, metrics_by_split = _evaluate_model_set(
                ground_truth_by_split,
                predictions_by_split,
                ids_by_split,
                model_set,
                thresholds,
                iou_threshold,
                dict(config.canonical_classes),
                class_names,
            )
            score = metrics_by_split["val"]["mAP50_95"]
            candidates.append({
                "models": list(model_set),
                "iou_threshold": iou_threshold,
                "validation_mAP50_95": score,
                "train": metrics_by_split["train"],
                "validation": metrics_by_split["val"],
            })
            candidate_predictions[(model_set, iou_threshold)] = fused_by_split

    chosen = max(
        candidates,
        key=lambda row: (
            row["validation_mAP50_95"],
            -len(row["models"]),
            row["iou_threshold"],
        ),
    )
    selected_models = tuple(chosen["models"])
    selected_iou = float(chosen["iou_threshold"])
    final_fused = candidate_predictions[(selected_models, selected_iou)]
    final_operating_fused = {
        split: _fuse_predictions(
            predictions_by_split[split],
            ids_by_split[split],
            selected_models,
            {name: thresholds[name] for name in selected_models},
            selected_iou,
            dict(config.canonical_classes),
        )
        for split in ("train", "val")
    }
    model_metrics = {}
    for name in model_names:
        individual_metrics = {}
        for split in ("train", "val"):
            operating = _filter_single_model(
                predictions_by_split[split][name], thresholds[name]
            )
            individual_metrics[split] = evaluate_predictions(
                ground_truth_by_split[split],
                predictions_by_split[split][name],
                ids_by_split[split],
                model_class_sets[name],
                dict(config.canonical_classes),
                operating_predictions=operating,
                fused=False,
            )
        model_metrics[name] = {
            "selected_confidence_threshold": thresholds[name],
            "threshold_sweep": threshold_sweeps[name],
            "train": individual_metrics["train"],
            "validation": individual_metrics["val"],
            "inference_seconds": {
                split: inference_seconds[split][name] for split in ("train", "val")
            },
            "milliseconds_per_image": {
                split: inference_seconds[split][name] * 1000 / len(ids_by_split[split])
                for split in ("train", "val")
            },
        }

    selection = {
        "protocol": {
            "training_used_for_selection": False,
            "validation_used_for_selection": True,
            "held_out_test_read": False,
            "threshold_objective": "validation micro F1 at box IoU 0.50",
            "fusion_objective": "validation mAP50-95",
            "fusion_tie_break": "fewer models, then higher IoU threshold",
            "fused_ap_ranking": (
                "source-priority tiers (primary, RDD, specialist), then confidence "
                "within each source; confidence values are not compared across models"
            ),
            "ap_iou_thresholds": [float(value) for value in AP_IOUS],
            "confidence_inference_floor": MIN_CONFIDENCE,
        },
        "archive_sha256": archive_digest,
        "model_checkpoint_sha256": checkpoint_hashes,
        "split_sizes": {split: len(ids) for split, ids in ids_by_split.items()},
        "validation_class_support": _support(
            ground_truth_by_split["val"], class_names
        ),
        "model_metrics": model_metrics,
        "fusion_candidates": candidates,
        "selected": {
            "models": list(selected_models),
            "iou_threshold": selected_iou,
            "confidence_thresholds": {
                name: thresholds[name] for name in OBJECT_MODELS
            },
            "model_checkpoint_sha256": checkpoint_hashes,
            "train": chosen["train"],
            "validation": chosen["validation"],
        },
    }
    _write_json(output_dir / "validation_selection.json", selection)
    _write_json(
        output_dir / "validation_fused_predictions.json",
        {
            "archive_sha256": archive_digest,
            "model_checkpoint_sha256": checkpoint_hashes,
            "selected_models": list(selected_models),
            "iou_threshold": selected_iou,
            "confidence_thresholds": {
                name: thresholds[name] for name in selected_models
            },
            "raw_for_average_precision": {
                split: _serialize_predictions(final_fused[split])
                for split in ("train", "val")
            },
            "at_selected_thresholds": {
                split: _serialize_predictions(final_operating_fused[split])
                for split in ("train", "val")
            },
        },
    )

    updated = json.loads(config_path.read_text(encoding="utf-8"))
    updated["fusion"]["models"] = list(selected_models)
    updated["fusion"]["iou_threshold"] = selected_iou
    updated["fusion"]["confidence_thresholds"] = {
        name: float(thresholds[name]) for name in OBJECT_MODELS
    }
    config_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    config_digest = sha256_file(config_path)
    _write_json(
        output_dir / "validation_freeze.json",
        {
            "archive_sha256": archive_digest,
            "config_sha256": config_digest,
            "model_checkpoint_sha256": checkpoint_hashes,
            "split_manifest_sha256": manifest_hashes,
            "selected_models": list(selected_models),
            "iou_threshold": selected_iou,
            "confidence_thresholds": updated["fusion"]["confidence_thresholds"],
            "test_evaluated": False,
        },
    )
    print(json.dumps({
        "selected_models": selected_models,
        "iou_threshold": selected_iou,
        "confidence_thresholds": thresholds,
        "validation_metrics": chosen["validation"],
        "config_sha256": config_digest,
        "freeze_path": str(output_dir / "validation_freeze.json"),
    }, indent=2))


def evaluate_test_once(
    archive_path: Path,
    config_path: Path,
    output_dir: Path,
    cache_dir: Path,
    freeze_path: Path,
    device: str,
) -> None:
    freeze = _validate_test_freeze(
        archive_path, config_path, output_dir, freeze_path
    )
    config = load_pipeline_config(config_path)
    checkpoint_hashes = _model_checkpoint_hashes(config, OBJECT_MODELS)
    if checkpoint_hashes != freeze["model_checkpoint_sha256"]:
        raise ValueError("Detector checkpoint changed after validation freeze")
    _start_test_evaluation(output_dir, {
        "archive_sha256": freeze["archive_sha256"],
        "config_sha256": freeze["config_sha256"],
        "model_checkpoint_sha256": checkpoint_hashes,
        "status": "started",
    })

    ids = read_split_ids("test")
    canonical_classes = dict(config.canonical_classes)
    class_names = tuple(
        name for name, _ in sorted(canonical_classes.items(), key=lambda item: item[1])
    )
    ground_truth, image_paths = prepare_split(
        archive_path, "test", ids, canonical_classes, cache_dir
    )
    detectors = _load_detectors(config, OBJECT_MODELS)
    predictions, inference_seconds = _predict_split(
        detectors, image_paths, ids, device
    )
    predictions_by_model = {"test": predictions}
    model_metrics = {}
    class_sets = {
        "primary": class_names,
        "rdd": COMMON_RDD_CLASSES,
        "pothole": ("D40",),
    }
    for name in OBJECT_MODELS:
        operating = _filter_single_model(
            predictions[name], config.fusion.confidence_thresholds[name]
        )
        model_metrics[name] = {
            "confidence_threshold": config.fusion.confidence_thresholds[name],
            "metrics": evaluate_predictions(
                ground_truth,
                predictions[name],
                ids,
                class_sets[name],
                canonical_classes,
                operating_predictions=operating,
            ),
            "inference_seconds": inference_seconds[name],
            "milliseconds_per_image": inference_seconds[name] * 1000 / len(ids),
        }

    selected_models = config.fusion.models
    raw_fused = _fuse_predictions(
        predictions_by_model["test"],
        ids,
        selected_models,
        {name: MIN_CONFIDENCE for name in selected_models},
        config.fusion.iou_threshold,
        canonical_classes,
    )
    operating_fused = _fuse_predictions(
        predictions_by_model["test"],
        ids,
        selected_models,
        {
            name: config.fusion.confidence_thresholds[name]
            for name in selected_models
        },
        config.fusion.iou_threshold,
        canonical_classes,
    )
    fused_metrics = evaluate_predictions(
        ground_truth,
        raw_fused,
        ids,
        class_names,
        canonical_classes,
        operating_predictions=operating_fused,
        fused=True,
    )

    archive_digest = freeze["archive_sha256"]
    _write_json(
        output_dir / "test_individual_predictions.json",
        {
            "split": "test",
            "archive_sha256": archive_digest,
            "model_checkpoint_sha256": checkpoint_hashes,
            "image_ids": ids,
            "predictions": {
                name: _serialize_predictions(predictions[name])
                for name in OBJECT_MODELS
            },
        },
    )
    _write_json(
        output_dir / "test_fused_predictions.json",
        {
            "archive_sha256": archive_digest,
            "model_checkpoint_sha256": checkpoint_hashes,
            "image_ids": ids,
            "selected_models": list(selected_models),
            "iou_threshold": config.fusion.iou_threshold,
            "confidence_thresholds": {
                name: config.fusion.confidence_thresholds[name]
                for name in selected_models
            },
            "raw_for_average_precision": _serialize_predictions(raw_fused),
            "at_configured_thresholds": _serialize_predictions(operating_fused),
        },
    )
    result = {
        "archive_sha256": archive_digest,
        "config_sha256": freeze["config_sha256"],
        "model_checkpoint_sha256": checkpoint_hashes,
        "split": "test",
        "images": len(ids),
        "selected_models": list(selected_models),
        "iou_threshold": config.fusion.iou_threshold,
        "confidence_thresholds": {
            name: config.fusion.confidence_thresholds[name]
            for name in selected_models
        },
        "model_metrics": model_metrics,
        "fused_metrics": fused_metrics,
    }
    _write_json(output_dir / "test_metrics.json", result)
    _write_json(output_dir / "test_evaluation_started.json", {
        "archive_sha256": archive_digest,
        "config_sha256": freeze["config_sha256"],
        "status": "completed",
        "test_metrics_sha256": sha256_file(output_dir / "test_metrics.json"),
    })
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Select fusion settings on saved train/validation splits, "
        "then evaluate the held-out test split exactly once."
    )
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "benchmarks" / "fusion",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / "roadlens-datasets" / "prepared",
    )
    parser.add_argument("--freeze", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if args.split == "validation":
        tune_validation(
            args.archive.resolve(),
            args.config.resolve(),
            args.output.resolve(),
            args.cache.resolve(),
            args.device,
        )
        return
    freeze_path = args.freeze or args.output / "validation_freeze.json"
    evaluate_test_once(
        args.archive.resolve(),
        args.config.resolve(),
        args.output.resolve(),
        args.cache.resolve(),
        freeze_path.resolve(),
        args.device,
    )


if __name__ == "__main__":
    main()
