"""Sweep the Stage 3 specialist thresholds without changing its config."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from src.detectors import create_default_registry, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_images"
OUTPUT = ROOT / "results/benchmarks/pothole-yolov8m/threshold_sweep.json"
THRESHOLDS = (0.05, 0.10, 0.20, 0.28)
REPO_ID = "Harisanth/Pothole-Finetuned-YOLOv8"
REVISION = "30a4d21de50998dbfa7cc79abb0d7a0d4aa71a4d"
VISUAL_ASSESSMENTS = {
    "India_000004.jpg": "ambiguous shadowed road patch; excluded from negative cohort",
    "India_000006.jpg": "no pothole visually apparent; screened negative",
    "India_000008.jpg": "possible road-edge defect; not ground-truth labeled",
    "India_000009.jpg": "no pothole visually apparent; screened negative",
    "India_000013.jpg": "possible pavement patch; not ground-truth labeled",
    "India_000015.jpg": "no pothole visually apparent; screened negative",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run() -> dict:
    config = load_pipeline_config()
    configured_threshold = config.models["pothole"].confidence_threshold
    detector = create_default_registry().load("pothole", config)
    checkpoint = ROOT / config.models["pothole"].checkpoint
    image_paths = sorted(SAMPLE_DIR.glob("*.jpg"))
    if len(image_paths) != 6:
        raise ValueError(f"Expected the six shared sample images, found {len(image_paths)}")

    results_by_threshold = {}
    for threshold in THRESHOLDS:
        images = []
        for image_path in image_paths:
            started = time.perf_counter()
            detections = detector.predict(
                image_path, imgsz=640, conf=threshold, device="cpu"
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            images.append({
                "image": image_path.relative_to(ROOT).as_posix(),
                "visual_assessment": VISUAL_ASSESSMENTS.get(
                    image_path.name, "not reviewed"
                ),
                "inference_ms": elapsed_ms,
                "detections": [
                    {
                        "class_name": detection.class_name,
                        "confidence": detection.confidence,
                        "bbox_xyxy": detection.bbox_xyxy,
                        "model_sources": detection.model_sources,
                        "model_confidences": detection.model_confidences,
                    }
                    for detection in detections
                ],
            })
        count = sum(len(image["detections"]) for image in images)
        results_by_threshold[str(threshold)] = {
            "detections": count,
            "images_with_detections": sum(bool(image["detections"]) for image in images),
            "inference_ms_mean": round(
                sum(image["inference_ms"] for image in images) / len(images), 3
            ),
            "per_image": images,
        }

    result = {
        "benchmark": "Stage 3 independent threshold sweep; six existing sample images",
        "ground_truth_available": False,
        "visual_assessment_note": (
            "Visual screening found three images with no apparent pothole and three "
            "with ambiguous patches/shadows. These are screening notes, not annotation "
            "ground truth; no accuracy or false-positive rate is inferred."
        ),
        "model": {
            "source_repo": REPO_ID,
            "source_revision": REVISION,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(checkpoint),
            "configured_default_confidence_threshold": configured_threshold,
            "class_mapping": detector.class_mapping,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "ultralytics": importlib.metadata.version("ultralytics"),
            "device": "cpu",
            "imgsz": 640,
        },
        "thresholds": results_by_threshold,
        "configuration_default_after_sweep": (
            load_pipeline_config().models["pothole"].confidence_threshold
        ),
    }
    if result["configuration_default_after_sweep"] != configured_threshold:
        raise RuntimeError("Threshold sweep unexpectedly changed the default configuration")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    data = run()
    for threshold, record in data["thresholds"].items():
        print(
            f"conf={threshold}: {record['detections']} detections across "
            f"{record['images_with_detections']} images"
        )
    print("Default confidence remains", data["configuration_default_after_sweep"])
    print(f"Saved threshold sweep to {OUTPUT}")
