"""Evaluate the independent pothole segmenter on held-out masks and clean roads."""

from dataclasses import replace
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import resource
import statistics
import sys
import time
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
import numpy as np

from src.detectors import create_default_registry, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / (
    "results/benchmarks/pothole-yolov8s-segmentation/evaluation.json"
)
MODEL_REPO = "keremberke/yolov8s-pothole-segmentation"
MODEL_REVISION = "d6d5df4ac1a9e40b0180635b03198ddec88c4875"
MODEL_SHA256 = "0e508c055ce9b1df031207d6fb0b952073a73812d605d8fd60035dc69ac13630"
DATASET_REPO = "manot/pothole-segmentation"
DATASET_REVISION = "f3f59bd298153c2079884b5cea9755f4a469d62d"
TEST_ZIP = "data/test.zip"
TEST_ZIP_SHA256 = "2c3e6e7a068f2217711ced8251e49128a0373423f0d3ae00b26b48f6f6240a73"
NEGATIVE_IMAGES = (
    "India_000006.jpg",
    "India_000009.jpg",
    "India_000015.jpg",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_rss_mb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform.startswith("linux") else peak / (1024 * 1024)


def polygon_to_mask(segmentation, width: int, height: int) -> np.ndarray:
    if not isinstance(segmentation, list):
        raise ValueError("Expected COCO polygon-list segmentation annotations")
    image = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in segmentation:
        if len(polygon) < 6 or len(polygon) % 2:
            raise ValueError("COCO polygon must contain at least three x/y pairs")
        points = list(zip(polygon[0::2], polygon[1::2]))
        draw.polygon(points, fill=1)
    mask = np.asarray(image, dtype=bool)
    if not mask.any():
        raise ValueError("Ground-truth polygon rasterized to an empty mask")
    return mask


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        raise ValueError(f"Cannot compare masks with shapes {first.shape} and {second.shape}")
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 0.0


def encode_uncompressed_rle(mask: np.ndarray) -> dict:
    flat = np.asarray(mask, dtype=np.uint8).ravel(order="F")
    counts = []
    current = 0
    length = 0
    for pixel in flat:
        value = int(pixel)
        if value == current:
            length += 1
        else:
            counts.append(length)
            current = value
            length = 1
    counts.append(length)
    return {"size": list(mask.shape), "counts": counts}


def ap_at_iou(
    predictions: dict[str, list[dict]],
    ground_truth: dict[str, list[np.ndarray]],
    threshold: float,
) -> float:
    total_ground_truth = sum(len(masks) for masks in ground_truth.values())
    if total_ground_truth == 0:
        return 0.0
    ranked = sorted(
        (
            (prediction["confidence"], image_name, prediction["mask"])
            for image_name, image_predictions in predictions.items()
            for prediction in image_predictions
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    matched = {name: set() for name in ground_truth}
    true_positives = []
    false_positives = []
    for _, image_name, predicted_mask in ranked:
        candidates = ground_truth.get(image_name, [])
        unmatched = [
            (
                mask_iou(predicted_mask, gt_mask)
                if gt_mask.shape == predicted_mask.shape else 0.0,
                index,
            )
            for index, gt_mask in enumerate(candidates)
            if index not in matched.get(image_name, set())
        ]
        best_iou, best_index = max(unmatched, default=(0.0, None))
        if best_index is not None and best_iou >= threshold:
            matched[image_name].add(best_index)
            true_positives.append(1)
            false_positives.append(0)
        else:
            true_positives.append(0)
            false_positives.append(1)
    if not ranked:
        return 0.0

    cumulative_tp = np.cumsum(true_positives)
    cumulative_fp = np.cumsum(false_positives)
    recalls = cumulative_tp / total_ground_truth
    precisions = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    recall_points = np.concatenate(([0.0], recalls, [1.0]))
    precision_points = np.concatenate(([0.0], precisions, [0.0]))
    for index in range(len(precision_points) - 2, -1, -1):
        precision_points[index] = max(
            precision_points[index], precision_points[index + 1]
        )
    changes = np.flatnonzero(recall_points[1:] != recall_points[:-1])
    return float(np.sum(
        (recall_points[changes + 1] - recall_points[changes])
        * precision_points[changes + 1]
    ))


def run() -> dict:
    checkpoint = ROOT / "models/pothole-yolov8s-segmentation/best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Segmentation checkpoint not found: {checkpoint}")
    if sha256(checkpoint) != MODEL_SHA256:
        raise ValueError("Segmentation checkpoint SHA-256 does not match the pinned model")

    config = load_pipeline_config()
    if config.switches["use_pothole_segmentation"]:
        raise ValueError("Segmentation is expected to remain disabled by default")
    eval_config = replace(
        config,
        switches={**config.switches, "use_pothole_segmentation": True},
    )
    rss_before_load = process_rss_mb()
    detector = create_default_registry().load("pothole_segmentation", eval_config)
    rss_after_load = process_rss_mb()
    if detector.model.task != "segment" or detector.model.names != {0: "pothole"}:
        raise ValueError(
            f"Unexpected loaded segmentation metadata: task={detector.model.task}, "
            f"names={detector.model.names}"
        )

    dataset_archive = Path(hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        filename=TEST_ZIP,
        revision=DATASET_REVISION,
        token=False,
    ))
    if sha256(dataset_archive) != TEST_ZIP_SHA256:
        raise ValueError("Held-out dataset archive SHA-256 does not match its pinned revision")
    with ZipFile(dataset_archive) as archive:
        annotation_data = json.loads(archive.read("_annotations.coco.json"))
        category_names = {
            category["id"]: category["name"]
            for category in annotation_data["categories"]
        }
        pothole_category_ids = {
            category_id
            for category_id, name in category_names.items()
            if name.casefold().startswith("pothole")
        }
        images_by_id = {image["id"]: image for image in annotation_data["images"]}
        annotations_by_id = {image_id: [] for image_id in images_by_id}
        for annotation in annotation_data["annotations"]:
            annotations_by_id[annotation["image_id"]].append(annotation)

        predictions_by_image: dict[str, list[dict]] = {}
        ground_truth_by_image: dict[str, list[np.ndarray]] = {}
        image_records = []
        excluded_dataset_images = []
        latency_ms = []
        positive_image_ids = set()
        for image_id, image_info in images_by_id.items():
            image_name = image_info["file_name"]
            pothole_annotations = [
                annotation for annotation in annotations_by_id[image_id]
                if annotation["category_id"] in pothole_category_ids
            ]
            if not pothole_annotations:
                other_labels = [
                    category_names[annotation["category_id"]]
                    for annotation in annotations_by_id[image_id]
                ]
                reason = (
                    "This unannotated image was visually found to contain a pothole; "
                    "it is excluded rather than used as a negative."
                    if not other_labels else
                    "Only non-pothole object labels are present; excluded from pothole "
                    "metrics and the clean-road negative cohort."
                )
                excluded_dataset_images.append({
                    "image": image_name,
                    "labels": other_labels,
                    "reason": reason,
                })
                continue
            original = Image.open(io.BytesIO(archive.read(image_name))).convert("RGB")
            width, height = original.size
            if (width, height) != (image_info["width"], image_info["height"]):
                raise ValueError(f"COCO image metadata mismatch for {image_name}")
            gt_masks = [
                polygon_to_mask(annotation["segmentation"], width, height)
                for annotation in pothole_annotations
            ]
            if not gt_masks:
                raise ValueError(f"Held-out positive image has no pothole mask: {image_name}")
            positive_image_ids.add(image_name)
            ground_truth_by_image[image_name] = gt_masks
            source = np.array(original, copy=True)
            started = time.perf_counter()
            detections = detector.predict(source, imgsz=640, device="cpu")
            elapsed = (time.perf_counter() - started) * 1000
            latency_ms.append(elapsed)
            predictions_by_image[image_name] = [
                {
                    "confidence": detection.confidence,
                    "class_name": detection.class_name,
                    "bbox_xyxy": detection.bbox_xyxy,
                    "model_sources": detection.model_sources,
                    "model_confidences": detection.model_confidences,
                    "mask": detection.mask,
                }
                for detection in detections
            ]
            image_records.append({
                "image": image_name,
                "cohort": "held-out-positive",
                "width": width,
                "height": height,
                "ground_truth_instances": len(gt_masks),
                "ground_truth_mask_area_fraction": [
                    float(mask.mean()) for mask in gt_masks
                ],
                "inference_ms": round(elapsed, 3),
            })

    negative_records = []
    for filename in NEGATIVE_IMAGES:
        image_path = ROOT / "sample_images" / filename
        if not image_path.is_file():
            raise FileNotFoundError(f"Curated negative image is missing: {image_path}")
        with Image.open(image_path) as image:
            original = image.convert("RGB")
        source = np.array(original, copy=True)
        started = time.perf_counter()
        detections = detector.predict(source, imgsz=640, device="cpu")
        elapsed = (time.perf_counter() - started) * 1000
        latency_ms.append(elapsed)
        predictions_by_image[filename] = [
            {
                "confidence": detection.confidence,
                "class_name": detection.class_name,
                "bbox_xyxy": detection.bbox_xyxy,
                "model_sources": detection.model_sources,
                "model_confidences": detection.model_confidences,
                "mask": detection.mask,
            }
            for detection in detections
        ]
        negative_records.append({
            "image": f"sample_images/{filename}",
            "cohort": "visually-screened-negative",
            "width": original.width,
            "height": original.height,
            "label_source": "manual visual screening; no authoritative mask annotation",
            "inference_ms": round(elapsed, 3),
        })

    all_records = image_records + negative_records
    per_instance_iou = []
    for image_name, gt_masks in ground_truth_by_image.items():
        image_predictions = predictions_by_image.get(image_name, [])
        best_ious = []
        for gt_mask in gt_masks:
            best = max(
                (mask_iou(prediction["mask"], gt_mask) for prediction in image_predictions),
                default=0.0,
            )
            per_instance_iou.append(best)
            best_ious.append(round(best, 6))
        next(
            record for record in image_records if record["image"] == image_name
        )["best_prediction_iou_by_ground_truth"] = best_ious
    total_ground_truth = sum(len(masks) for masks in ground_truth_by_image.values())
    positive_mask_area_fractions = [
        float(mask.mean())
        for masks in ground_truth_by_image.values()
        for mask in masks
    ]
    clean_negative_fp = {
        record["image"]: len(
            predictions_by_image[Path(record["image"]).name]
        )
        for record in negative_records
    }

    serialized_predictions = []
    for record in all_records:
        image_name = record["image"]
        prediction_key = Path(image_name).name
        serialized_predictions.append({
            "image": image_name,
            "cohort": record["cohort"],
            "inference_ms": record["inference_ms"],
            "detections": [
                {
                    key: value
                    for key, value in prediction.items()
                    if key != "mask"
                } | {"mask_rle": encode_uncompressed_rle(prediction["mask"])}
                for prediction in predictions_by_image[prediction_key]
            ],
        })

    peak_rss = process_rss_mb()
    thresholds = np.arange(0.50, 0.951, 0.05)
    result = {
        "benchmark": "independent segmentation evaluation; no fusion",
        "model": {
            "repository": MODEL_REPO,
            "revision": MODEL_REVISION,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": MODEL_SHA256,
            "task": detector.model.task,
            "architecture": {
                "yaml_file": detector.model.model.yaml.get("yaml_file"),
                "model_class": type(detector.model.model).__name__,
                "parameters": sum(
                    parameter.numel()
                    for parameter in detector.model.model.parameters()
                ),
                "depth_multiple": detector.model.model.yaml.get("depth_multiple"),
                "width_multiple": detector.model.model.yaml.get("width_multiple"),
            },
            "source_names": detector.model.names,
            "class_mapping": detector.class_mapping,
            "confidence_threshold": detector.confidence_threshold,
            "iou_threshold": 0.45,
            "license_status": (
                "No license field or LICENSE file was present in the model repository; "
                "redistribution/use rights are not specified there."
            ),
            "published_metrics_note": (
                "The model card self-reports 0.92833 mAP@0.5(box) and "
                "0.92833 mAP@0.5(mask) on validation. Those values are not this "
                "benchmark's results."
            ),
        },
        "dataset": {
            "repository": DATASET_REPO,
            "revision": DATASET_REVISION,
            "split_archive": TEST_ZIP,
            "split_sha256": TEST_ZIP_SHA256,
            "license": "CC BY 4.0 per dataset card",
            "test_images_in_split": len(annotation_data["images"]),
            "positive_images_with_pothole_masks": len(image_records),
            "positive_instances": total_ground_truth,
            "positive_mask_area_fraction_range": [
                min(positive_mask_area_fractions),
                max(positive_mask_area_fractions),
            ],
            "ground_truth_mask_rasterization": (
                "COCO polygon lists rasterized with PIL.ImageDraw at original-image "
                "dimensions; no pycocotools dependency."
            ),
            "excluded_images_without_pothole_masks": excluded_dataset_images,
            "negative_images": len(negative_records),
            "negative_source_note": (
                "Negative images are manually screened RoadLens road photos with no "
                "visible pothole; they have no authoritative segmentation labels."
            ),
            "positive_image_metadata": image_records,
            "negative_image_metadata": negative_records,
            "viewpoint_metadata": (
                "The source split varies from 640 to 1920 pixels wide and 640 to "
                "1080 pixels tall, with near-ground and street-level views; it has "
                "no formal viewpoint strata. Mask-area fractions are recorded."
            ),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "ultralytics": importlib.metadata.version("ultralytics"),
            "huggingface_hub": importlib.metadata.version("huggingface_hub"),
            "device": "cpu",
            "imgsz": 640,
            "memory_mb": {
                "process_peak_before_model_load": round(rss_before_load, 2),
                "process_peak_after_model_load": round(rss_after_load, 2),
                "process_peak_after_inference": round(peak_rss, 2),
                "incremental_peak_from_preload": round(
                    max(0.0, peak_rss - rss_before_load), 2
                ),
            },
        },
        "metrics": {
            "mask_ap_method": (
                "101-point interpolated precision-recall; confidence-ranked, "
                "one-to-one per-image matching at binary mask IoU thresholds."
            ),
            "detections_on_held_out_positive_images": sum(
                len(predictions_by_image[name]) for name in positive_image_ids
            ),
            "mean_best_mask_iou_per_ground_truth": (
                round(statistics.mean(per_instance_iou), 6)
                if per_instance_iou else None
            ),
            "mask_ap50": round(ap_at_iou(
                predictions_by_image, ground_truth_by_image, 0.50
            ), 6),
            "mask_ap50_95": round(statistics.mean(
                ap_at_iou(predictions_by_image, ground_truth_by_image, threshold)
                for threshold in thresholds
            ), 6),
            "false_positive_detections_on_visual_negatives": sum(
                clean_negative_fp.values()
            ),
            "visual_negative_detections_by_image": clean_negative_fp,
            "negative_false_positives_are_ground_truth_verified": False,
            "mean_inference_ms_per_image": round(statistics.mean(latency_ms), 3),
            "median_inference_ms_per_image": round(statistics.median(latency_ms), 3),
            "per_image_inference_ms_range": [
                round(min(latency_ms), 3),
                round(max(latency_ms), 3),
            ],
        },
        "predictions": serialized_predictions,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    result = run()
    print(
        f"mask IoU={result['metrics']['mean_best_mask_iou_per_ground_truth']} "
        f"AP50={result['metrics']['mask_ap50']} "
        f"AP50:95={result['metrics']['mask_ap50_95']}"
    )
    print(
        "Visual-negative detections:",
        result["metrics"]["false_positive_detections_on_visual_negatives"],
    )
    print(
        f"Mean CPU inference={result['metrics']['mean_inference_ms_per_image']} ms/image; "
        f"peak RSS={result['runtime']['memory_mb']['process_peak_after_inference']} MB"
    )
    print(f"Saved segmentation benchmark to {OUTPUT}")
