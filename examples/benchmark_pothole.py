"""Benchmark the specialist pothole detector independently on local images."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
import time

from PIL import Image

from src.detectors import create_default_registry, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_images"
OUTPUT = ROOT / "results/benchmarks/pothole-yolov8m/sample_predictions.json"
REPO_ID = "Harisanth/Pothole-Finetuned-YOLOv8"
REVISION = "30a4d21de50998dbfa7cc79abb0d7a0d4aa71a4d"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "q1": None,
            "median": None,
            "q3": None,
            "max": None,
            "mean": None,
        }
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        proportion = position - lower
        return ordered[lower] * (1 - proportion) + ordered[upper] * proportion

    return {
        "count": len(ordered),
        "min": ordered[0],
        "q1": round(percentile(0.25), 6),
        "median": round(statistics.median(ordered), 6),
        "q3": round(percentile(0.75), 6),
        "max": ordered[-1],
        "mean": round(statistics.mean(ordered), 6),
    }


def run(source_dir: Path = SAMPLE_DIR, output: Path = OUTPUT) -> dict:
    image_paths = sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported benchmark images found under {source_dir}")

    config = load_pipeline_config()
    detector = create_default_registry().load("pothole", config)
    configured_checkpoint = config.models["pothole"].checkpoint
    if configured_checkpoint is None:
        raise ValueError("Specialist pothole checkpoint is not configured")
    checkpoint = ROOT / configured_checkpoint
    confidence_values = []
    latencies = []
    image_records = []
    for image_path in image_paths:
        with Image.open(image_path) as image:
            width, height = image.size
        started = time.perf_counter()
        detections = detector.predict(image_path, imgsz=640, device="cpu")
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        latencies.append(elapsed_ms)
        confidence_values.extend(detection.confidence for detection in detections)
        image_records.append({
            "image": image_path.relative_to(ROOT).as_posix()
            if image_path.is_relative_to(ROOT) else str(image_path),
            "sha256": sha256(image_path),
            "width": width,
            "height": height,
            "inference_ms": elapsed_ms,
            "detections": [asdict(detection) for detection in detections],
        })

    model_yaml = detector.model.model.yaml
    result = {
        "benchmark": "independent specialist inference; no fusion; smoke set only",
        "evaluation_set": {
            "name": "six existing RoadLens sample images",
            "images": len(image_records),
            "ground_truth_available": False,
            "additional_categories_available": False,
            "additional_categories_checked": [
                "close-up potholes",
                "street-level potholes",
                "ordinary roads without potholes",
                "road patches",
                "manholes",
                "shadows",
            ],
            "false_positives_on_negative_examples": None,
            "note": (
                "No separate categorized pothole evaluation images or labels were present "
                "in the local repository."
            ),
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "ultralytics": importlib.metadata.version("ultralytics"),
            "huggingface_hub": importlib.metadata.version("huggingface_hub"),
            "device": "cpu",
            "imgsz": 640,
        },
        "model": {
            "source_repo": REPO_ID,
            "source_revision": REVISION,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint),
            "hub_license_metadata": "MIT",
            "license_note": (
                "The Hub reports MIT, but the repository listing has no LICENSE file; "
                "the model card says as-is for research and commercial use. Verify "
                "licensing with the publisher before redistribution."
            ),
            "advertised_architecture": "YOLOv8m",
            "actual_task": detector.model.task,
            "actual_names": detector.model.names,
            "actual_architecture": {
                "ultralytics_model_class": type(detector.model.model).__name__,
                "yaml_blocks": sorted({
                    layer[2]
                    for section in ("backbone", "head")
                    for layer in model_yaml.get(section, [])
                }),
                "parameter_count": sum(
                    parameter.numel() for parameter in detector.model.model.parameters()
                ),
                "depth_multiple": model_yaml.get("depth_multiple"),
                "width_multiple": model_yaml.get("width_multiple"),
            },
            "class_mapping": detector.class_mapping,
            "confidence_threshold": detector.confidence_threshold,
            "iou_threshold": 0.5,
        },
        "summary": {
            "images": len(image_records),
            "detections": len(confidence_values),
            "confidence_distribution": distribution(confidence_values),
            "inference_ms_distribution": distribution(latencies),
            "per_image_detection_counts": {
                record["image"]: len(record["detections"]) for record in image_records
            },
        },
        "images": image_records,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SAMPLE_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = run(args.source, args.output)
    print(
        f"{result['summary']['detections']} detections across "
        f"{result['summary']['images']} images"
    )
    print("Confidence:", result["summary"]["confidence_distribution"])
    print("Inference ms:", result["summary"]["inference_ms_distribution"])
    print("Negative-example false positives: not assessed (no labeled negative set available)")
    print(f"Saved independent predictions to {args.output}")


if __name__ == "__main__":
    main()
