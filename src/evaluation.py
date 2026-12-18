import argparse
import json
import re
from pathlib import Path
from xml.etree.ElementTree import ParseError


LABELS = ('D00', 'D01', 'D10', 'D20', 'D40', 'D44')


def parse_ids(text):
    ids = [line.strip() for line in text.splitlines() if line.strip()]
    if not ids or any(not re.fullmatch(r'India_[0-9]+', stem) for stem in ids):
        raise ValueError('Provide real India_<digits> IDs, one per line; no placeholders or extensions')
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate image IDs')
    return ids


def read_voc(path):
    from defusedxml import ElementTree

    root = ElementTree.parse(path).getroot()
    if root.tag != 'annotation':
        raise ValueError(f'Expected VOC annotation: {path}')
    truth = []
    for obj in root.findall('object'):
        label = obj.findtext('name', '').strip()
        if not label:
            raise ValueError(f'Missing object label: {path}')
        if label in LABELS:
            box = tuple(float(obj.findtext('bndbox/' + key, 'nan'))
                        for key in ('xmin', 'ymin', 'xmax', 'ymax'))
            x, y, right, bottom = box
            if not (0 <= x < right < float('inf') and 0 <= y < bottom < float('inf')):
                raise ValueError(f'Invalid {label} box: {path}')
            truth.append((label, box))
    return truth


def iou(a, b):
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    return intersection / (area(a) + area(b) - intersection)


def summarize(rows, threshold):
    classes = {label: dict(tp=0, fp=0, fn=0) for label in LABELS}
    examples = {}
    for stem, truth, predictions in rows:
        remaining = list(truth)
        for label, box, score in sorted(predictions, key=lambda p: p[2], reverse=True):
            candidates = ((iou(box, target), i) for i, (name, target) in enumerate(remaining)
                          if name == label)
            overlap, index = max(candidates, default=(0, None))
            if overlap >= threshold:
                remaining.pop(index)
                classes[label]['tp'] += 1
            else:
                classes[label]['fp'] += 1
                examples.setdefault((label, 'fp'), dict(id=stem, kind='fp', label=label,
                                                        box=box, confidence=score))
        for label, box in remaining:
            classes[label]['fn'] += 1
            examples.setdefault((label, 'fn'), dict(id=stem, kind='fn', label=label, box=box))
    for counts in classes.values():
        tp = counts['tp']
        predicted, actual = tp + counts['fp'], tp + counts['fn']
        counts['precision'] = tp / predicted if predicted else None
        counts['recall'] = tp / actual if actual else None
    return dict(classes=classes, examples=list(examples.values()))


def weather(seed):
    import albumentations as A

    effects = {
        'darkness': A.RandomBrightnessContrast(brightness_limit=(-.4, -.25), contrast_limit=0, p=1),
        'fog': A.RandomFog(fog_coef_range=(.4, .7), p=1),
        'rain': A.RandomRain(rain_type='heavy', p=1),
    }
    return {name: A.Compose([effect], seed=seed) for name, effect in effects.items()}


def changes(original, synthetic):
    delta = {}
    for label in LABELS:
        delta[label] = {}
        for metric in ('precision', 'recall'):
            before = original['classes'][label][metric]
            after = synthetic['classes'][label][metric]
            delta[label][metric] = None if None in (before, after) else after - before
    return delta


def evaluate(args):
    ids = parse_ids(args.ids.read_text(encoding='utf-8-sig'))
    samples = []
    for stem in ids:
        image = args.train / 'images' / f'{stem}.jpg'
        xml = args.train / 'annotations' / 'xmls' / f'{stem}.xml'
        if not image.is_file():
            raise ValueError(f'Missing image: {image}')
        samples.append((image, read_voc(xml)))
    if not args.model.is_file():
        raise ValueError(f'Missing local checkpoint: {args.model}')

    import cv2
    from ultralytics import YOLO

    model = YOLO(str(args.model))
    if model.task != 'detect' or set(model.names.values()) != set(LABELS):
        raise ValueError(f'Expected a detector with classes {LABELS}')

    def rows(transform=None):
        for path, truth in samples:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f'Cannot decode {path}')
            if transform is not None:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                image = cv2.cvtColor(transform(image=rgb)['image'], cv2.COLOR_RGB2BGR)
            result = model.predict(image, conf=args.conf, imgsz=640, device=args.device,
                                   verbose=False)[0]
            predictions = [(result.names[int(cls)], tuple(box), score)
                           for *box, score, cls in result.boxes.data.tolist()]
            yield path.stem, truth, predictions

    original = summarize(rows(), args.iou)
    synthetic = {}
    if args.weather:
        for name, transform in weather(args.seed).items():
            run = summarize(rows(transform), args.iou)
            run['delta'] = changes(original, run)
            synthetic[name] = run
    return dict(model=str(args.model), sample_size=len(ids), ids=ids, confidence=args.conf,
                iou=args.iou, matching='descending confidence, best unused same-class IoU >= threshold per image',
                training_overlap='unknown', seed=args.seed if args.weather else None,
                original=original, synthetic=synthetic)


def main():
    parser = argparse.ArgumentParser(description='Evaluate a labelled RDD2022 India subset')
    parser.add_argument('--train', type=Path, required=True, help='India/train directory')
    parser.add_argument('--ids', type=Path, required=True, help='one image stem per line')
    parser.add_argument('--model', type=Path, default=Path('models/best.pt'))
    parser.add_argument('--output', type=Path, default=Path('results/validation.json'))
    parser.add_argument('--conf', type=float, default=.25)
    parser.add_argument('--iou', type=float, default=.5, help='matching IoU, not NMS')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--weather', action='store_true', help='also simulate darkness, fog and rain')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        parser.error('confidence and IoU must be in (0, 1]')
    try:
        report = evaluate(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    except (OSError, ValueError, ParseError, ImportError) as error:
        parser.error(str(error))
    print(f"Evaluated {report['sample_size']} images: {args.output}")


if __name__ == '__main__':
    main()
