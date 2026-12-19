"""Sample baseline confidence curves on the labelled Indian validation split."""
import csv

import numpy as np

from .weather import ROOT, WORK, NAMES


def main():
    from ultralytics import YOLO

    model = YOLO(str(ROOT / "models/best.pt"))
    if model.names != dict(enumerate(NAMES)):
        raise ValueError("Unexpected label mapping")
    out = ROOT / "data/processed/refinement"
    metrics = model.val(data=str(WORK / "normal/dataset.yaml"), imgsz=640, batch=8,
                        device="cpu", workers=0, plots=False, verbose=False,
                        project=str(out), name="thresholds")
    with (out / "thresholds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class", "instances", "confidence", "precision", "recall", "F1"])
        m = metrics.box
        for i, cls in enumerate(m.ap_class_index):
            for threshold in (.15, .25, .35, .4, .5, .65):
                curves = [round(float(np.interp(threshold, m.px, curve[i])), 5)
                          for curve in (m.p_curve, m.r_curve, m.f1_curve)]
                writer.writerow([NAMES[cls], metrics.nt_per_class[cls], threshold, *curves])


if __name__ == "__main__":
    main()
