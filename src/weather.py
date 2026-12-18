"""Paired weather evaluation of the unchanged RoadLens YOLO11s checkpoint."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "data/processed/weather"
OUTPUT = ROOT / "results/weather"
CLASSES = json.loads((ROOT / "configs/classes.json").read_text())
NAMES = sorted(CLASSES, key=CLASSES.get)
CONDITIONS = ("normal", "darkness", "fog", "rain")
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")


def reconstruct(z):
    """Replay the notebook's final grouped split, using its five saved pHash pairs."""
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    pairs = [(428, 445), (1777, 1782), (4805, 4826), (5857, 5870), (6839, 6863)]
    parent = {f"India_{b:06}": f"India_{a:06}" for a, b in pairs}
    labels, groups = {}, defaultdict(set)
    for path in sorted(z.namelist()):
        if not path.endswith(".xml"):
            continue
        image = Path(path).stem
        names = {obj.text for obj in ET.fromstring(z.read(path)).findall("object/name")}
        if names and names <= CLASSES.keys():
            labels[image] = names
            groups[parent.get(image, image)].update(names)
    keys = sorted(groups)
    y = np.array([[name in groups[key] for name in NAMES] for key in keys], dtype=np.int32)

    def split(matrix, fraction):
        splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=fraction, random_state=42)
        return next(splitter.split(np.zeros((len(matrix), 1)), matrix))

    train, rest = split(y, .20)
    val, test = split(y[rest], .50)
    parts = {}
    for name, indices in zip(("train", "val", "test"), (train, rest[val], rest[test])):
        selected = {keys[i] for i in indices}
        parts[name] = sorted(k for k in labels if parent.get(k, k) in selected)
    with (ROOT / "results/image_damage_scores.csv").open() as f:
        expected = {row["image_id"] for row in csv.DictReader(f)}
    counts = Counter(c for k in parts["val"] for c in labels[k])
    overlap = len(expected.intersection(parts["test"]))
    print("Split sizes", [len(p) for p in parts.values()], "test overlap", overlap, counts)
    if (len(groups) != 3662 or [len(p) for p in parts.values()] != [2920, 373, 371]
            or set(parts["test"]) != expected or [counts[c] for c in NAMES] != [110, 9, 6, 173, 151, 85]):
        raise ValueError("Split differs from saved experiment. Stopping before evaluation.")
    return parts


def yolo_labels(xml):
    root = ET.fromstring(xml)
    w, h = (float(root.findtext("size/" + field)) for field in ("width", "height"))
    lines = []
    for obj in root.findall("object"):
        cls = CLASSES[obj.findtext("name")]
        x, y, r, b = (float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax"))
        coords = ((x + r) / (2*w), (y + b) / (2*h), (r - x) / w, (b - y) / h)
        lines.append(str(cls) + " " + " ".join(f"{v:.6f}" for v in coords))
    return lines


def degrade(frame, condition, seed):
    """Photometric changes only. Each image gets a stable, order-independent seed."""
    import albumentations as A

    transforms = {
        "darkness": A.RandomGamma(gamma_limit=(200, 200), p=1),
        "fog": A.RandomFog(fog_coef_range=(.5, .5), alpha_coef=.08, p=1),
        "rain": A.RandomRain(rain_type="default", blur_value=3, brightness_coefficient=.8, p=1),
    }
    transform = transforms[condition]
    transform.set_random_seed(seed)
    return transform(image=frame)["image"]


def prepare(condition):
    import cv2

    base = WORK / condition
    images, labels = base / "images/val", base / "labels/val"
    for folder in (images, labels):
        folder.mkdir(parents=True, exist_ok=True)
    ids = (ROOT / "data/splits/val.txt").read_text().splitlines()
    if (len(ids) != 373 or len(set(ids)) != 373
            or any(not (s.startswith("India_") and len(s) == 12 and s[6:].isdigit()) for s in ids)):
        raise ValueError("Expected 373 validation IDs")
    with ZipFile(ROOT / "data/raw/india-road-damage.zip") as z:
        count = 0
        for image in ids:
            raw = z.read(f"India/train/images/{image}.jpg")
            lines = yolo_labels(z.read(f"India/train/annotations/xmls/{image}.xml"))
            count += len(lines)
            (labels / f"{image}.txt").write_text("\n".join(lines))
            if condition == "normal":
                (images / f"{image}.jpg").write_bytes(raw)
            else:
                frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                result = degrade(frame, condition, int(image.split("_")[1]))
                if not cv2.imwrite(str(images / f"{image}.png"), result, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(image)
    if count != 779 or len(list(images.iterdir())) != 373:
        raise ValueError("Unexpected image or annotation count")
    (labels.parent / "val.cache").unlink(missing_ok=True)
    spec = base / "dataset.yaml"
    spec.write_text(yaml.safe_dump(dict(path=base.as_posix(), train="images/val",
                                       val="images/val", names=NAMES)))
    return spec


def evaluate(condition):
    from ultralytics import YOLO

    (WORK / f"{condition}.json").unlink(missing_ok=True)
    spec = prepare(condition)
    model = YOLO(str(ROOT / "models/best.pt"))
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Checkpoint class mapping mismatch")
    results = model.val(data=str(spec), split="val", imgsz=640, batch=8, workers=0,
                        device="cpu", plots=False, project=str(WORK), name="eval_" + condition,
                        exist_ok=True, verbose=False)
    box = results.box
    if results.nt_per_class.tolist() != [149, 10, 6, 203, 303, 108]:
        raise ValueError("Class support differs from original validation")
    record = dict(condition=condition, precision=float(box.mp), recall=float(box.mr),
                  mAP50=float(box.map50), mAP50_95=float(box.map),
                  classes={k: dict(instances=int(results.nt_per_class[i]), mAP50=float(box.ap50[i]),
                                   mAP50_95=float(box.ap[i])) for i, k in enumerate(NAMES)})
    print(record)
    (WORK / f"{condition}.json").write_text(json.dumps(record, indent=2))


def comparison_examples():
    """Choose the first labelled image per class before looking at predictions."""
    import matplotlib.pyplot as plt
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "models/best.pt"))
    selected = {}
    for path in sorted((WORK / "normal/labels/val").glob("*.txt")):
        for line in path.read_text().splitlines():
            selected.setdefault(NAMES[int(line.split()[0])], path.stem)
    output = WORK / "examples"
    output.mkdir(exist_ok=True)
    for cls in NAMES:
        image = selected[cls]
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        for ax, condition in zip(axes.flat, CONDITIONS):
            ext = "jpg" if condition == "normal" else "png"
            path = WORK / condition / "images/val" / f"{image}.{ext}"
            result = model.predict(str(path), device="cpu", imgsz=640, conf=.25, verbose=False)[0]
            ax.imshow(result.plot(line_width=2)[:, :, ::-1])
            ax.set_title(f"{condition.title()}  ·  {len(result.boxes)} predictions")
            ax.axis("off")
        fig.suptitle(f"{image}  /  annotated class {cls}  /  confidence ≥ 0.25", fontsize=15)
        fig.savefig(output / f"{cls}.jpg", dpi=130)
        plt.close(fig)


def save_chart(records):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
    for ax, key, title in zip(axes, ["mAP50", "mAP50_95"], ["mAP50", "mAP50–95"]):
        values = [row[key] for row in records]
        bars = ax.barh([r["condition"].title() for r in records], values,
                       color=["#18546b", "#525585", "#659a9a", "#bc5a36"], height=.62)
        ax.bar_label(bars, labels=[f"{v:.2%}" for v in values], padding=6)
        ax.invert_yaxis()
        ax.set_xlim(0, max(values) * 1.3)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_title(title, loc="left", weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle("RoadLens   /   YOLO11s on 373 Indian validation images per condition",
                 fontsize=15, weight="bold")
    fig.supxlabel("Normal uses original images. Darkness, fog and rain are simulated.", fontsize=10)
    fig.savefig(OUTPUT / "comparison.png", dpi=150)
    plt.close(fig)


def report():
    from .video_gps import write_csv

    records = [json.loads((WORK / f"{c}.json").read_text()) for c in CONDITIONS]
    baseline = json.loads((ROOT / "results/validation_summary.json").read_text())
    metrics = ("precision", "recall", "mAP50", "mAP50_95")
    ids = (ROOT / "data/splits/val.txt").read_text().splitlines()
    for name in ids:
        labels = [(WORK / c / "labels/val" / f"{name}.txt").read_bytes() for c in CONDITIONS]
        if len(set(labels)) != 1:
            raise ValueError(f"Different labels across conditions for {name}")
    if any(abs(records[0][k] - baseline[k]) > .001 for k in metrics):
        raise ValueError("Normal run differs from saved metrics by more than 0.1 percentage point")
    with (ROOT / "results/validation_class_metrics.csv").open() as f:
        for row in csv.DictReader(f):
            current = records[0]["classes"][row["class"]]
            if abs(current["mAP50"] - float(row["mAP50"])) > .001:
                raise ValueError("Class AP differs from saved validation by more than 0.1 percentage point")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    summary, breakdown = [], []
    for condition, row in zip(CONDITIONS, records):
        if row["condition"] != condition:
            raise ValueError("Mismatched evaluation file")
        summary.append(dict(condition=condition, images=373,
                            **{k: row[k] for k in metrics},
                            delta_mAP50_pp=100 * (row["mAP50"] - records[0]["mAP50"])))
        for cls, values in row["classes"].items():
            base = records[0]["classes"][cls]["mAP50"]
            breakdown.append(dict(condition=condition, label=cls, **values,
                                  delta_mAP50_pp=100 * (values["mAP50"] - base)))
    write_csv(OUTPUT / "summary.csv", summary)
    write_csv(OUTPUT / "by_class.csv", breakdown)
    save_chart(records)
    files = ["models/best.pt", "data/raw/india-road-damage.zip"]
    manifest = {"data/splits/val.txt (LF)": hashlib.sha256(
        ("\n".join(ids) + "\n").encode()).hexdigest()}
    for name in files:
        with (ROOT / name).open("rb") as f:
            manifest[name] = hashlib.file_digest(f, "sha256").hexdigest()
    (OUTPUT / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    comparison_examples()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["split", *CONDITIONS, "report", "all"])
    step = parser.parse_args().step
    if step == "split":
        with ZipFile(ROOT / "data/raw/india-road-damage.zip") as archive:
            parts = reconstruct(archive)
        for name, ids in parts.items():
            (ROOT / f"data/splits/{name}.txt").write_text("\n".join(ids) + "\n")
    for condition in CONDITIONS:
        if step in ("all", condition):
            evaluate(condition)
    if step in ("report", "all"):
        report()


if __name__ == "__main__":
    main()
