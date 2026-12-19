"""Run YOLO inference and calculate image-level road damage scores."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd
from ultralytics import YOLO

# Allow running as: python src/predict.py ...
sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import calculate_damage_score


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(source: Path):
    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {source}")
        return [source]

    if not source.is_dir():
        raise FileNotFoundError(f"Source does not exist: {source}")

    return sorted(
        p for p in source.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def main():
    parser = argparse.ArgumentParser(
        description="Detect road damage and calculate image-level damage scores."
    )
    parser.add_argument("--model", required=True, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--source", required=True, help="Image file or directory")
    parser.add_argument("--output", default="results/image_damage_scores.csv")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="For example: 0 or cpu")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    weights_path = project_root / "configs" / "class_weights.json"
    with weights_path.open() as f:
        class_weights = json.load(f)

    model = YOLO(args.model)
    image_paths = collect_images(Path(args.source))

    if not image_paths:
        raise SystemExit("No supported images found in source.")

    rows = []
    for image_path in image_paths:
        prediction_args = {
            "source": str(image_path),
            "imgsz": args.imgsz,
            "conf": args.conf,
            "batch": 1,
            "verbose": False,
        }
        if args.device is not None:
            prediction_args["device"] = args.device

        result = model.predict(**prediction_args)[0]
        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                class_name = model.names[class_id]
                detections.append({
                    "class_name": class_name,
                    "confidence": float(box.conf.item()),
                })

        scores = calculate_damage_score(detections, class_weights)
        row = {
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
            "damage_score": scores["damage_score"],
            "total_detections": scores["total_detections"],
        }
        row.update({f"{k}_count": v for k, v in scores["class_counts"].items()})
        row.update({f"{k}_score": v for k, v in scores["class_scores"].items()})
        rows.append(row)

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)

    print(f"Processed {len(rows)} images.")
    print(f"Saved scores to: {output_path}")


if __name__ == "__main__":
    main()
