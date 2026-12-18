from pathlib import Path

import cv2
import numpy as np


_MODEL = Path(__file__).resolve().parents[1] / 'models' / 'yolop.torchscript'


def _measure(frame, scores):
    start = len(frame) // 2
    background, lane = scores[:, start:]
    mask = (lane >= 0.65) & (lane - background >= 0.15)
    coverage = (mask.sum(axis=1) >= 2).mean()
    if coverage < 0.15 or mask.mean() > 0.2:
        return None

    gray = cv2.cvtColor(frame[start:], cv2.COLOR_BGR2GRAY)
    nearby = cv2.dilate(mask.astype(np.uint8), np.ones((1, 21), np.uint8))
    pavement = nearby.astype(bool) & ~mask
    if not pavement.any():
        return None
    contrast = (np.median(gray[mask]) - np.median(gray[pavement])) / 255
    if contrast < 0.05:
        return None
    return float(coverage), float(contrast)


def load_lane_model():
    if not _MODEL.is_file():
        return lambda frame: None

    import torch

    try:
        from torch.jit import load
    except ImportError:
        from torch.jit._serialization import load
    model = load(str(_MODEL), map_location='cpu').eval()

    @torch.inference_mode()
    def assess(frame):
        h, w = frame.shape[:2]
        scale = min(640 / w, 384 / h)
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        frame = cv2.resize(frame, (w, h))
        x, y = (640 - w) // 2, (384 - h) // 2
        image = np.full((384, 640, 3), 114, dtype=np.float32)
        image[y:y+h, x:x+w] = frame[:, :, ::-1]
        image /= 255
        image -= (0.485, 0.456, 0.406)
        image /= (0.229, 0.224, 0.225)
        tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
        scores = model(tensor)[0, :, y:y+h, x:x+w].numpy()
        return _measure(frame, scores)

    return assess
