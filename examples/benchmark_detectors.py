"""Run independent YOLO11 and RDD2022 predictions on the same local images."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from src.detectors import create_default_registry, load_pipeline_config


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_images"
OUTPUT = ROOT / "results/benchmarks/rdd2022_yolov8s/sample_predictions.json"
RDD_REPO = "dronefreak/rdd2022-yolov8s"
RDD_REVISION = "9d1f0f8ed5c37c4a891bea0c6b1c59fd82e59691"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(source_dir: Path = SAMPLE_DIR, output: Path = OUTPUT) -> dict:
    image_paths = sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"No supported benchmark images found under {source_dir}")

    config = load_pipeline_config()
    registry = create_default_registry()
    detectors = {name: registry.load(name, config) for name in ("primary", "rdd")}

    summary = {
        name: {
            "confidence_threshold": config.models[name].confidence_threshold,
            "images": 0,
            "detections": 0,
            "class_counts": Counter(),
            "inference_ms": [],
        }
        for name in ("primary", "rdd")
    }
    image_records = []
    for image_path in image_paths:
        from PIL import Image

        with Image.open(image_path) as image:
            width, height = image.size
        model_records = {}
        for name in ("primary", "rdd"):
            started = time.perf_counter()
            detections = detectors[name].predict(
                image_path, imgsz=640, device="cpu"
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            model_records[name] = [asdict(detection) for detection in detections]
            summary[name]["images"] += 1
            summary[name]["detections"] += len(detections)
            summary[name]["inference_ms"].append(round(elapsed_ms, 3))
            summary[name]["class_counts"].update(
                detection.class_name for detection in detections
            )
        image_records.append({
            "image": image_path.relative_to(ROOT).as_posix()
            if image_path.is_relative_to(ROOT) else str(image_path),
            "sha256": sha256(image_path),
            "width": width,
            "height": height,
            "predictions": model_records,
        })

    for values in summary.values():
        values["class_counts"] = dict(sorted(values["class_counts"].items()))
        values["mean_inference_ms"] = round(
            sum(values["inference_ms"]) / len(values["inference_ms"]), 3
        )
    result = {
        "benchmark": "independent detections; no fusion; sample images are not an evaluation set",
        "device": "cpu",
        "imgsz": 640,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": importlib.metadata.version("torch"),
            "ultralytics": importlib.metadata.version("ultralytics"),
        },
        "models": {
            "primary": {
                "checkpoint": "models/best.pt",
                "checkpoint_sha256": sha256(ROOT / "models/best.pt"),
                "architecture": "YOLO11s",
                "source_names": detectors["primary"].model.names,
                "class_mapping": detectors["primary"].class_mapping,
                "confidence_threshold": summary["primary"]["confidence_threshold"],
            },
            "rdd": {
                "source_repo": RDD_REPO,
                "source_revision": RDD_REVISION,
                "checkpoint": "models/rdd2022-yolov8s/best.pt",
                "checkpoint_sha256": sha256(ROOT / "models/rdd2022-yolov8s/best.pt"),
                "architecture": "Ultralytics YOLOv8s",
                "source_names": detectors["rdd"].source_names_by_id,
                "class_mapping": detectors["rdd"].class_mapping,
                "confidence_threshold": summary["rdd"]["confidence_threshold"],
            },
        },
        "summary": summary,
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
    for name, summary in result["summary"].items():
        print(
            f"{name}: {summary['detections']} detections across {summary['images']} images; "
            f"class counts={summary['class_counts']}; "
            f"mean inference={summary['mean_inference_ms']} ms"
        )
    print(f"Saved independent predictions to {args.output}")


if __name__ == "__main__":
    main()
