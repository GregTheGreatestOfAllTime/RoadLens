"""Compare frozen Stage 5 fusion on MWPD's explicitly night-tagged images."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path, PurePosixPath
import re
import resource
import time
from typing import Any
from zipfile import ZipFile

import cv2
import numpy as np

from examples.evaluate_fusion import (
    MIN_CONFIDENCE,
    _fuse_predictions,
    _load_detectors,
    _model_checkpoint_hashes,
    evaluate_predictions,
    sha256_file,
)
from src.detectors import Detection
from src.detectors.config import DEFAULT_CONFIG_PATH, ROADLENS_CLASSES, load_pipeline_config
from src.enhancement.config import (
    CHECKPOINT_SHA256,
    HUGGINGFACE_REVISION,
    PREPROCESSING_MODE,
    EnhancementConfig,
)
from src.enhancement.retinexformer import RetinexformerEnhancer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "data/external/mwpd/MWPD_v1.zip"
DEFAULT_OUTPUT = ROOT / "results/benchmarks/retinexformer/mwpd"
FREEZE_PATH = ROOT / "results/benchmarks/fusion/validation_freeze.json"
MWPD_ARCHIVE_SHA256 = "ca4b8369a9d5582cc1ffe6ceb42ed93f4816862b857e83e586bee9a065890979"
MWPD_DOI = "10.17632/d4n32gbmk4.1"
MODEL_NAMES = ("primary", "rdd", "pothole")
CLASS_NAMES = ("D40",)
SOURCE_SPLIT_BY_VIDEO = {
    "Vid_Ca": "validation",
    "Vid_Pr": "locked_evaluation",
}
CONDITION_PATTERN = re.compile(
    r"(?P<video>Vid_[A-Za-z0-9]+)_(?P<condition>night|twilight)_"
    r"(?P<frame>\d+)_jpg$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ImageMetadata:
    image_id: str
    source_image_id: str
    video_id: str
    frame_id: str
    condition: str
    source_split: str
    partition: str
    image_member: str
    label_member: str
    pothole_count: int


def parse_image_metadata(image_member: str) -> tuple[str, str, str, str] | None:
    """Return original source ID, recording, frame ID and explicit condition."""
    path = PurePosixPath(image_member)
    if len(path.parts) != 4 or path.parts[0] != "MWPD" or path.parts[2] != "images":
        return None
    source_image_id = path.stem.split(".rf.", 1)[0]
    match = CONDITION_PATTERN.fullmatch(source_image_id)
    if match is None:
        return None
    return (
        source_image_id,
        match.group("video"),
        match.group("frame"),
        match.group("condition").lower(),
    )


def partition_for_video(video_id: str) -> str:
    try:
        return SOURCE_SPLIT_BY_VIDEO[video_id]
    except KeyError as error:
        raise ValueError(
            f"No group-level MWPD partition is defined for recording {video_id!r}"
        ) from error


def parse_yolo_labels(
    contents: str,
    *,
    width: int,
    height: int,
    image_id: str,
) -> list[Detection]:
    """Parse MWPD's YOLOv9 class/normalized-center-box text labels."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Image dimensions are invalid for {image_id}")
    detections = []
    for line_number, line in enumerate(contents.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(
                f"Expected five YOLO fields in {image_id}:{line_number}"
            )
        try:
            class_id = int(fields[0])
            center_x, center_y, box_width, box_height = map(float, fields[1:])
        except ValueError as error:
            raise ValueError(
                f"Invalid YOLO annotation in {image_id}:{line_number}"
            ) from error
        values = (center_x, center_y, box_width, box_height)
        if class_id != 0:
            raise ValueError(
                f"Unexpected MWPD class {class_id} in {image_id}:{line_number}"
            )
        if (
            not all(math.isfinite(value) for value in values)
            or not 0 <= center_x <= 1
            or not 0 <= center_y <= 1
            or not 0 < box_width <= 1
            or not 0 < box_height <= 1
            or center_x - box_width / 2 < -1e-6
            or center_y - box_height / 2 < -1e-6
            or center_x + box_width / 2 > 1 + 1e-6
            or center_y + box_height / 2 > 1 + 1e-6
        ):
            raise ValueError(
                f"Invalid normalized box in {image_id}:{line_number}"
            )
        detections.append(Detection(
            class_id=ROADLENS_CLASSES["D40"],
            class_name="D40",
            confidence=1.0,
            bbox_xyxy=(
                (center_x - box_width / 2) * width,
                (center_y - box_height / 2) * height,
                (center_x + box_width / 2) * width,
                (center_y + box_height / 2) * height,
            ),
        ))
    return detections


def audit_archive(
    archive_path: Path,
) -> tuple[dict[str, Any], list[ImageMetadata], dict[str, list[Detection]]]:
    if sha256_file(archive_path) != MWPD_ARCHIVE_SHA256:
        raise ValueError("MWPD archive SHA-256 does not match the recorded version.")
    with ZipFile(archive_path) as archive:
        members = set(archive.namelist())
        unsafe = [
            name for name in members
            if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts
        ]
        if unsafe:
            raise ValueError(f"Unsafe paths in MWPD archive: {unsafe[:5]}")

        image_members = sorted(
            name for name in members
            if name.lower().endswith(".jpg") and "/images/" in name
        )
        split_counts: Counter[str] = Counter()
        all_box_count = 0
        class_ids: Counter[int] = Counter()
        empty_label_count = 0
        condition_records = []
        ground_truth: dict[str, list[Detection]] = {}
        source_frame_counts: dict[str, int] = {}
        condition_file_counts: Counter[str] = Counter()
        recording_source_splits: dict[str, set[str]] = defaultdict(set)
        source_group_variants: dict[str, list[tuple[str, int]]] = defaultdict(list)

        for image_member in image_members:
            path = PurePosixPath(image_member)
            if len(path.parts) != 4 or path.parts[0] != "MWPD":
                raise ValueError(f"Unexpected MWPD image path: {image_member}")
            source_split = path.parts[1]
            if source_split not in {"train", "valid", "test"}:
                raise ValueError(f"Unexpected MWPD split in {image_member}")
            label_member = str(path.parent.parent / "labels" / f"{path.stem}.txt")
            if label_member not in members:
                raise FileNotFoundError(f"Missing annotation for {image_member}")

            image_bytes = archive.read(image_member)
            image = cv2.imdecode(
                np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None:
                raise ValueError(f"Could not decode MWPD image {image_member}")
            height, width = image.shape[:2]
            annotation_text = archive.read(label_member).decode("utf-8-sig")
            image_id = path.stem
            labels = parse_yolo_labels(
                annotation_text,
                width=width,
                height=height,
                image_id=image_id,
            )
            split_counts[source_split] += 1
            empty_label_count += int(not labels)
            all_box_count += len(labels)
            class_ids.update(label.class_id for label in labels)

            metadata = parse_image_metadata(image_member)
            if metadata is None:
                continue
            source_image_id, video_id, frame_id, condition = metadata
            partition = partition_for_video(video_id)
            condition_file_counts[condition] += 1
            recording_source_splits[video_id].add(source_split)
            source_group_variants[source_image_id].append((image_member, len(labels)))
            if source_image_id not in source_frame_counts:
                source_frame_counts[source_image_id] = len(labels)
            elif source_frame_counts[source_image_id] != len(labels):
                raise ValueError(
                    f"Annotation object counts differ between variants of {source_image_id}"
                )
            condition_records.append(ImageMetadata(
                image_id=image_id,
                source_image_id=source_image_id,
                video_id=video_id,
                frame_id=frame_id,
                condition=condition,
                source_split=source_split,
                partition=partition,
                image_member=image_member,
                label_member=label_member,
                pothole_count=len(labels),
            ))
            ground_truth[image_id] = labels

        if len(image_members) != 3087 or split_counts != {
            "train": 2730, "valid": 260, "test": 97
        }:
            raise ValueError(
                f"Unexpected MWPD image inventory: {len(image_members)} images, "
                f"splits={dict(split_counts)}"
            )
        if class_ids and set(class_ids) != {ROADLENS_CLASSES["D40"]}:
            raise ValueError(f"MWPD contains unexpected classes: {dict(class_ids)}")
        if len(ground_truth) != len(condition_records):
            raise ValueError("Condition-tagged MWPD image IDs are not unique.")

        tagged_sources: dict[str, set[str]] = defaultdict(set)
        for record in condition_records:
            tagged_sources[record.condition].add(record.source_image_id)
        unique_source_boxes = {
            condition: sum(
                source_frame_counts[source_id]
                for source_id in source_ids
            )
            for condition, source_ids in tagged_sources.items()
        }
        source_split_groups: dict[str, set[str]] = defaultdict(set)
        for source_id, variants in source_group_variants.items():
            source_split_groups[source_id].update(
                PurePosixPath(name).parts[1] for name, _ in variants
            )
        cross_split_source_groups = sum(
            len(splits) > 1 for splits in source_split_groups.values()
        )
        audit = {
            "archive_sha256": MWPD_ARCHIVE_SHA256,
            "archive_image_count": len(image_members),
            "archive_images_by_publisher_split": dict(split_counts),
            "archive_label_files_paired": len(image_members),
            "empty_label_files": empty_label_count,
            "annotation_format": "YOLOv9 text: class_id x_center y_center width height (normalized)",
            "class_ids": dict(class_ids),
            "labelled_pothole_boxes_all_images": all_box_count,
            "explicit_condition_filename_counts": dict(condition_file_counts),
            "explicit_condition_source_frame_counts": {
                condition: len(source_ids)
                for condition, source_ids in tagged_sources.items()
            },
            "source_frame_pothole_counts": unique_source_boxes,
            "source_groups_crossing_publisher_splits": cross_split_source_groups,
            "recording_groups_crossing_publisher_splits": sorted(
                video_id for video_id, splits in recording_source_splits.items()
                if len(splits) > 1
            ),
            "twilight_actual_count": None,
            "twilight_count_note": (
                "No image filenames or per-image metadata explicitly identify "
                "twilight; actual count cannot be determined."
            ),
        }
        return audit, sorted(condition_records, key=lambda row: row.image_id), ground_truth


def _read_image(archive: ZipFile, metadata: ImageMetadata) -> np.ndarray:
    image = cv2.imdecode(
        np.frombuffer(archive.read(metadata.image_member), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError(f"Could not decode MWPD image {metadata.image_member}")
    return image


def _serialize_detections(detections: list[Detection]) -> list[dict[str, Any]]:
    return [
        {
            "class_id": detection.class_id,
            "class_name": detection.class_name,
            "confidence": detection.confidence,
            "bbox_xyxy": list(detection.bbox_xyxy),
            "model_sources": detection.model_sources,
            "model_confidences": detection.model_confidences,
        }
        for detection in detections
    ]


def _draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    output = image.copy()
    colors = {
        "D00": (255, 96, 32),
        "D01": (255, 160, 32),
        "D10": (32, 180, 255),
        "D20": (180, 32, 255),
        "D40": (40, 220, 40),
        "D44": (32, 220, 220),
    }
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection.bbox_xyxy)
        color = colors.get(detection.class_name, (255, 255, 255))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output,
            f"{detection.class_name} {detection.confidence:.2f}",
            (x1, max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    return output


def _titled(image: np.ndarray, title: str) -> np.ndarray:
    output = np.zeros((image.shape[0] + 36, image.shape[1], 3), dtype=np.uint8)
    output[36:] = image
    cv2.putText(
        output, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return output


def _write_comparison(
    output_dir: Path,
    record: ImageMetadata,
    images: dict[str, np.ndarray],
    predictions: dict[str, list[Detection]],
) -> Path:
    original = images["original"]
    tiles = [
        _titled(images["original"], "Original"),
        _titled(images["sdsd_outdoor"], "SDSD_outdoor"),
        _titled(images["ntire"], "NTIRE"),
        _titled(_draw_detections(original, predictions["original"]), "YOLO - Original"),
        _titled(
            _draw_detections(images["sdsd_outdoor"], predictions["sdsd_outdoor"]),
            "YOLO - SDSD_outdoor",
        ),
        _titled(
            _draw_detections(images["ntire"], predictions["ntire"]),
            "YOLO - NTIRE",
        ),
    ]
    top = np.hstack(tiles[:3])
    bottom = np.hstack(tiles[3:])
    panel = np.vstack([top, bottom])
    cv2.putText(
        panel,
        f"{record.condition} | {record.source_image_id}",
        (8, panel.shape[0] - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    target = output_dir / f"{record.image_id}.jpg"
    if not cv2.imwrite(str(target), panel, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not write comparison image {target}")
    return target


def _validate_frozen_config(config: Any, freeze: dict[str, Any]) -> dict[str, str]:
    config_hash = sha256_file(DEFAULT_CONFIG_PATH)
    if config_hash != freeze["config_sha256"]:
        raise ValueError("Detector configuration does not match the Stage 5 freeze.")
    if tuple(config.fusion.models) != tuple(freeze["selected_models"]):
        raise ValueError("Selected detector ensemble differs from the Stage 5 freeze.")
    if config.fusion.confidence_thresholds != freeze["confidence_thresholds"]:
        raise ValueError("Confidence thresholds differ from the Stage 5 freeze.")
    if not math.isclose(config.fusion.iou_threshold, freeze["iou_threshold"]):
        raise ValueError("Fusion IoU threshold differs from the Stage 5 freeze.")
    hashes = _model_checkpoint_hashes(config, MODEL_NAMES)
    if hashes != freeze["model_checkpoint_sha256"]:
        raise ValueError("Detector checkpoint hash differs from the Stage 5 freeze.")
    return hashes


def _evaluate_partition(
    ground_truth: dict[str, list[Detection]],
    ap_predictions: dict[str, list[Detection]],
    operating_predictions: dict[str, list[Detection]],
    image_ids: list[str],
) -> dict[str, Any]:
    partition_ground_truth = {
        image_id: ground_truth[image_id] for image_id in image_ids
    }
    return evaluate_predictions(
        partition_ground_truth,
        ap_predictions,
        image_ids,
        CLASS_NAMES,
        dict(ROADLENS_CLASSES),
        operating_predictions=operating_predictions,
        fused=True,
    )


def run_benchmark(archive_path: Path, output_dir: Path) -> dict[str, Any]:
    audit, records, ground_truth = audit_archive(archive_path)
    if not records:
        raise ValueError("MWPD contains no explicitly condition-tagged images.")
    if any(record.condition != "night" for record in records):
        raise ValueError(
            "Only explicit night-labelled MWPD images are supported by this run."
        )

    config = load_pipeline_config(DEFAULT_CONFIG_PATH)
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    checkpoint_hashes = _validate_frozen_config(config, freeze)
    model_names = tuple(freeze["selected_models"])
    thresholds = dict(freeze["confidence_thresholds"])
    detectors = _load_detectors(config, model_names)
    image_ids = [record.image_id for record in records]
    ids_by_partition = {
        partition: [
            record.image_id for record in records if record.partition == partition
        ]
        for partition in ("validation", "locked_evaluation")
    }
    if not all(ids_by_partition.values()):
        raise ValueError(f"An MWPD group partition is empty: {ids_by_partition}")

    prediction_data: dict[str, dict[str, Any]] = {}
    cached_images: dict[str, dict[str, np.ndarray]] = {
        image_id: {} for image_id in image_ids
    }
    operating_by_variant: dict[str, dict[str, list[Detection]]] = {}
    variants = (
        ("original", None),
        ("sdsd_outdoor", "SDSD_outdoor.pth"),
        ("ntire", "NTIRE.pth"),
    )

    with ZipFile(archive_path) as archive:
        for variant, checkpoint_name in variants:
            enhancer = None
            if checkpoint_name:
                enhancer = RetinexformerEnhancer(EnhancementConfig(
                    enabled=True,
                    checkpoint=ROOT / "models/retinexformer" / checkpoint_name,
                    device="cpu",
                ))
            predictions_by_model: dict[str, dict[str, list[Detection]]] = {
                model_name: {} for model_name in model_names
            }
            enhancement_seconds = 0.0
            detection_seconds = 0.0
            per_image: dict[str, dict[str, Any]] = {}

            for record in records:
                source_image = _read_image(archive, record)
                if enhancer is None:
                    image = source_image
                    enhancement_elapsed = 0.0
                else:
                    start = time.perf_counter()
                    image = enhancer.enhance(source_image, color_order="BGR")
                    enhancement_elapsed = time.perf_counter() - start
                cached_images[record.image_id][variant] = image
                enhancement_seconds += enhancement_elapsed

                image_start = time.perf_counter()
                for model_name, detector in detectors.items():
                    predictions_by_model[model_name][record.image_id] = detector.predict(
                        image,
                        imgsz=640,
                        conf=MIN_CONFIDENCE,
                        device="cpu",
                    )
                image_detection_elapsed = time.perf_counter() - image_start
                detection_seconds += image_detection_elapsed
                per_image[record.image_id] = {
                    "enhancement_seconds": enhancement_elapsed,
                    "detection_seconds": image_detection_elapsed,
                    "raw_by_model": {
                        name: _serialize_detections(
                            predictions_by_model[name][record.image_id]
                        )
                        for name in model_names
                    },
                }

            ap_fused = _fuse_predictions(
                predictions_by_model,
                image_ids,
                model_names,
                {name: MIN_CONFIDENCE for name in model_names},
                config.fusion.iou_threshold,
                dict(config.canonical_classes),
            )
            operating_fused = _fuse_predictions(
                predictions_by_model,
                image_ids,
                model_names,
                thresholds,
                config.fusion.iou_threshold,
                dict(config.canonical_classes),
            )
            operating_by_variant[variant] = operating_fused
            for image_id in image_ids:
                per_image[image_id]["fused_operating_point"] = _serialize_detections(
                    operating_fused[image_id]
                )

            metrics = {}
            for partition, partition_ids in ids_by_partition.items():
                metrics[partition] = _evaluate_partition(
                    ground_truth,
                    ap_fused,
                    operating_fused,
                    partition_ids,
                )
            prediction_data[variant] = {
                "metrics": metrics,
                "enhancement_seconds_total": enhancement_seconds,
                "enhancement_seconds_per_image": (
                    enhancement_seconds / len(records)
                ),
                "enhancement_load_included": checkpoint_name is not None,
                "detection_seconds_total": detection_seconds,
                "detection_seconds_per_image": detection_seconds / len(records),
                "per_image": per_image,
            }
    output_dir.mkdir(parents=True, exist_ok=True)
    comparisons_dir = output_dir / "comparisons"
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    comparison_paths = []
    for record in records:
        comparison_paths.append(str(_write_comparison(
            comparisons_dir,
            record,
            cached_images[record.image_id],
            {
                variant: operating_by_variant[variant][record.image_id]
                for variant, _ in variants
            },
        ).relative_to(ROOT)))

    usage = resource.getrusage(resource.RUSAGE_SELF)
    peak_rss_mb = usage.ru_maxrss / 1024.0
    source_groups = {
        record.source_image_id: record.partition for record in records
    }
    if len(source_groups) != audit["explicit_condition_source_frame_counts"]["night"]:
        raise ValueError("Night source-frame count changed during partition creation.")

    manifest = {
        "dataset": "Multi-Weather Pothole Detection (MWPD)",
        "doi": MWPD_DOI,
        "archive_sha256": MWPD_ARCHIVE_SHA256,
        "condition_source": "explicit condition token in original source filename",
        "source_image_id_rule": "filename stem before the Roboflow .rf.<id> suffix",
        "partition_grouping": "recording/video ID; no recording crosses partitions",
        "recording_partition": SOURCE_SPLIT_BY_VIDEO,
        "records": [asdict(record) for record in records],
    }
    report = {
        "dataset_audit": audit,
        "partitions": {
            partition: {
                "image_files": len(ids),
                "source_frames": len({
                    record.source_image_id for record in records
                    if record.partition == partition
                }),
                "annotated_pothole_boxes": sum(
                    len(ground_truth[image_id]) for image_id in ids
                ),
                "recording_ids": sorted({
                    record.video_id for record in records
                    if record.partition == partition
                }),
            }
            for partition, ids in ids_by_partition.items()
        },
        "frozen_stage5": {
            "config_sha256": freeze["config_sha256"],
            "model_checkpoint_sha256": checkpoint_hashes,
            "models": model_names,
            "fusion_iou_threshold": config.fusion.iou_threshold,
            "confidence_thresholds": thresholds,
        },
        "retinexformer": {
            "huggingface_revision": HUGGINGFACE_REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA256,
            "preprocessing_mode": PREPROCESSING_MODE,
            "manual_override": True,
        },
        "inference": {
            "device": "cpu",
            "imgsz": 640,
            "ap_confidence_floor": MIN_CONFIDENCE,
            "precision_recall_iou": 0.50,
            "map_iou_thresholds": "0.50:0.05:0.95",
            "peak_process_rss_mb": peak_rss_mb,
            "cuda_peak_memory_mb": None,
        },
        "variants": prediction_data,
        "visual_comparisons": comparison_paths,
        "checkpoint_selection": {
            "selected": None,
            "reason": (
                "Do not select a checkpoint: the locked evaluation is one "
                "recording with six source frames and the validation partition "
                "contains one source frame. No twilight-labelled images exist."
            ),
        },
        "limitations": [
            "MWPD archive has 12 filename-tagged night variants but only 7 source frames.",
            "Night frames come from only two source recordings; the locked evaluation contains one recording.",
            "There are no per-image twilight labels; actual twilight support is unknown.",
            "Mendeley publisher page declares CC BY 4.0, but embedded Roboflow data.yaml says 'Private'; clarify before redistribution.",
            "MWPD README.roboflow.txt says 2,406 images, while the downloaded archive contains 3,087 image files.",
            "The 12 tagged night files include multiple Roboflow variants of source frames; metrics are variant-weighted and not independent-frame estimates.",
            "Stage 5 test data was not read or used.",
        ],
    }

    (output_dir / "condition_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "predictions.json").write_text(
        json.dumps(prediction_data, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_benchmark(args.archive, args.output_dir)
    for variant, values in report["variants"].items():
        for partition, metrics in values["metrics"].items():
            print(
                variant,
                partition,
                "P", round(metrics["precision"], 4),
                "R", round(metrics["recall"], 4),
                "mAP50", round(metrics["mAP50"], 4),
                "mAP50-95", round(metrics["mAP50_95"], 4),
                "FP", metrics["false_positives"],
                "FN", metrics["false_negatives"],
            )
    print(f"Saved MWPD comparison to {args.output_dir}")


if __name__ == "__main__":
    main()
