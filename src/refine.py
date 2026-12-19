"""Bounded CPU pilot. Never replace the production checkpoint or published baseline."""
import argparse
import csv
import json
import random
import tarfile
from tempfile import mkdtemp
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from .weather import ROOT, CONDITIONS, NAMES, WORK, degrade, yolo_labels

PILOT = ROOT / "data/processed/refinement"


def reviewed_boxes(path):
    """Only allow independently reviewed crops from the separate candidate list."""
    def key(row):
        return (row["source_frame"], *(int(row[k]) for k in ("x1", "y1", "x2", "y2")))

    with (ROOT / "results/reliability/review_candidates.csv").open() as f:
        allowed = {key(r) for r in csv.DictReader(f)}
    with path.open(encoding="utf-8-sig") as f:
        selected = {key(r) for r in csv.DictReader(f)
                    if r["reviewer_label"] == "verified_background" and r["reviewer_notes"].strip()}
    if not selected or not selected <= allowed:
        raise ValueError("Expected verified background crops from review_candidates.csv with notes")
    return sorted(selected)


def add_negatives(folder, boxes):
    with tarfile.open(ROOT / "data/raw/train-00000-of-00646.tar") as archive:
        for j, (name, x, y, r, b) in enumerate(boxes):
            raw = archive.extractfile(name).read()
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            stem = f"reviewed_{j}"
            if not cv2.imwrite(str(folder / "images/train" / (stem + ".png")), image[y:b, x:r]):
                raise OSError(name)
            (folder / "labels/train" / (stem + ".txt")).write_text("")


def prepare_training(review=None):
    negatives = reviewed_boxes(review) if review else []
    ids = (ROOT / "data/splits/train.txt").read_text().splitlines()
    held = set().union(*[(ROOT / f"data/splits/{s}.txt").read_text().splitlines()
                         for s in ("test", "val")])
    if len(set(ids)) != 2920 or held.intersection(ids):
        raise ValueError("Unexpected split or evaluation overlap")
    archive = ROOT / "data/raw/india-road-damage.zip"
    with ZipFile(archive) as z:
        labels = {i: yolo_labels(z.read(f"India/train/annotations/xmls/{i}.xml")) for i in ids}
        # Retain every training example of rare transverse cracking.
        rare = [i for i in ids if any(line.startswith("2 ") for line in labels[i])]
        rng = random.Random(42)
        selected = rare + rng.sample([i for i in ids if i not in rare], 320 - len(rare))
        rng.shuffle(selected)
        PILOT.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(dir=PILOT, prefix="reviewed-")) if negatives else PILOT / "dataset"
        for name in ("images", "labels"):
            (folder / name / "train").mkdir(parents=True, exist_ok=True)
        for j, i in enumerate(selected):
            raw = z.read(f"India/train/images/{i}.jpg")
            stem = folder / "images/train" / i
            stem.with_suffix(".jpg").write_bytes(raw)
            target = folder / "labels/train"
            (target / f"{i}.txt").write_text("\n".join(labels[i]))
            if j < 180:
                condition = CONDITIONS[1 + j % 3]
                img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                result = degrade(img, condition, int(i.split("_")[-1]))
                if not cv2.imwrite(str(stem) + f"_{condition}.png", result):
                    raise OSError(i)
                (target / f"{i}_{condition}.txt").write_text("\n".join(labels[i]))
    if len(list((folder / "images/train").iterdir())) != 500:
        raise ValueError("Unexpected training files")
    if negatives:
        add_negatives(folder, negatives)
        (folder / "verified.json").write_text(json.dumps(negatives))
    spec = folder / "pilot.yaml"
    spec.write_text(yaml.safe_dump(dict(path=folder.as_posix(), names=NAMES, train="images/train",
                                        val=(WORK / "normal/images/val").as_posix())))
    return spec


def main():
    from ultralytics import YOLO
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewed-negatives", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for condition in CONDITIONS:
        if not (WORK / condition / "dataset.yaml").exists():
            raise SystemExit("Prepare all four validation sets with python -m src.weather all")
    spec = prepare_training(args.reviewed_negatives)
    model = YOLO(str(ROOT / "models/best.pt"))
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Unexpected label mapping")
    model.train(data=str(spec), epochs=1, freeze=23, imgsz=416, batch=8, workers=0,
                lr0=.0003, warmup_epochs=0, optimizer="AdamW", seed=42, device="cpu",
                mosaic=0, plots=False, project=str(PILOT), name="candidate", verbose=False,
                save=True, amp=False, val=False)
    candidate = model.trainer.best
    print("Candidate:", candidate, flush=True)
    output = candidate.parents[1] / "comparison.csv"
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition", "baseline_mAP50", "candidate_mAP50", "change_pp",
                         "candidate_mAP50_95", *NAMES])
        for c in CONDITIONS:
            res = YOLO(str(candidate)).val(data=str(WORK / c / "dataset.yaml"), batch=8,
                                           imgsz=640, workers=0, device="cpu", plots=False,
                                           project=str(candidate.parents[1]), name=c, verbose=False)
            baseline = json.loads((WORK / f"{c}.json").read_text())["mAP50"]
            writer.writerow([c, baseline, res.box.map50, 100 * (res.box.map50 - baseline),
                             res.box.map, *res.box.ap50])
            f.flush()
            print(c, res.box.map50, flush=True)


if __name__ == "__main__":
    main()
