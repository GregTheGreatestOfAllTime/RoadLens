"""Audit Stage 7 external datasets without training or changing frozen results."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ZENODO_ARCHIVE = ROOT / "data/external/road-damage-zenodo/data.zip"
ZENODO_ROOT = ROOT / "data/external/road-damage-zenodo/unpacked/data"
MENDELEY_ROOT = ROOT / "data/external/water-dry-potholes/unpacked"
MENDELEY_ARCHIVE = ROOT / "data/external/water-dry-potholes/Potholes.zip"
MENDELEY_RAW = ROOT / "data/external/water-dry-potholes"
MWPD_MANIFEST = ROOT / "results/benchmarks/retinexformer/mwpd/condition_manifest.json"
DEFAULT_OUTPUT = ROOT / "results/datasets/stage7"

ZENODO_SHA256 = "c7b7247c611efa0a12eb8b998583da496f90c9b4859e9e1de2c1b06adbb80cef"
ZENODO_MD5 = "317862054545467ff00be611db8ff07e"
MENDELEY_ARCHIVE_SHA256 = "a154cab487415c02269041f674e9e790b6ca61afc1c9ac417e9f1aae3e283a22"
MENDELEY_FILES_SHA256 = {
    "Dashcam-Front.mp4": "c396dc8f6285d907a8f8a5eee2a1dae63a737db31fc45680027f8762b7cc88ff",
    "Dashcam-Rear.mp4": "438161b265457e31c411ee930b8e06dea322a61fb2aa05f595be34be0fe75d6c",
    "ReadMe.txt": "ca25222cc4ed48d52f146c7a98d1c161600791046a99cdb23b24babaf6c2e7c8",
}
ROADLENS_CLASSES = {"D00": 0, "D01": 1, "D10": 2, "D20": 3, "D40": 4, "D44": 5}
ZENODO_CLASS_NAMES = {0: "pothole", 1: "crack", 2: "manhole"}
ZENODO_PARTITIONS = {
    "date-2025-02-16": "training",
    "date-2025-02-18": "training",
    "date-2025-02-19": "training",
    "date-2025-02-23": "validation",
    "date-2025-02-26": "validation",
    "date-2025-03-16": "locked_evaluation",
    "undated-vlcsnap-sequence": "locked_evaluation",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_tree(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): sha256_file(item)
        for item in sorted(path.rglob("*"))
        if item.is_file()
    }


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_zenodo_group(filename: str) -> str:
    """Conservatively group timestamped frames by calendar day."""
    stem = Path(filename).stem
    video_date = re.match(r"^vlcsnap[-_](\d{4}-\d{2}-\d{2})", stem)
    if video_date:
        return f"date-{video_date.group(1)}"
    photo_date = re.match(r"^(\d{4})(\d{2})(\d{2})_", stem)
    if photo_date:
        year, month, day = photo_date.groups()
        return f"date-{year}-{month}-{day}"
    if re.match(r"^vlcsnap[-_]\d+", stem):
        return "undated-vlcsnap-sequence"
    return f"unknown-{stem}"


def roadlens_mapping(dataset: str, raw_class: str) -> tuple[str, str]:
    """Map only semantically defensible road-damage classes."""
    if raw_class.strip().lower() == "pothole":
        return "D40", "mapped_pothole"
    if raw_class.strip().lower() == "crack":
        return "", "unmapped_generic_crack"
    if raw_class.strip().lower() == "manhole":
        return "", "excluded_manholes_are_not_damage"
    return "", f"no_defensible_mapping:{dataset}"


def _inspect_yolo(
    path: Path, image_size: tuple[int, int]
) -> tuple[list[tuple[int, tuple[float, ...]]], list[dict[str, Any]]]:
    width, height = image_size
    detections = []
    issues = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            issues.append({
                "file": path.name,
                "line": line_number,
                "raw": line,
                "issue": "expected five YOLO fields",
            })
            continue
        try:
            class_id = int(fields[0])
            cx, cy, bw, bh = map(float, fields[1:])
        except ValueError:
            issues.append({
                "file": path.name,
                "line": line_number,
                "raw": line,
                "issue": "non-numeric YOLO field",
            })
            continue
        if (
            class_id < 0
            or not all(math.isfinite(value) for value in (cx, cy, bw, bh))
            or not 0 <= cx <= 1
            or not 0 <= cy <= 1
            or not 0 <= bw <= 1
            or not 0 <= bh <= 1
        ):
            issues.append({
                "file": path.name,
                "line": line_number,
                "raw": line,
                "issue": "class or coordinates outside normalized YOLO ranges",
            })
            continue
        detections.append((
            class_id,
            (
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ),
        ))
    return detections, issues


def _read_yolo(path: Path, image_size: tuple[int, int]) -> list[tuple[int, tuple[float, ...]]]:
    detections, issues = _inspect_yolo(path, image_size)
    if issues:
        issue = issues[0]
        raise ValueError(f"Invalid YOLO annotation at {path}:{issue['line']}: {issue['issue']}")
    return detections


def _exact_duplicate_groups(records: list[dict[str, Any]]) -> list[list[str]]:
    by_hash: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_hash[record["sha256"]].append(record["image_id"])
    return [sorted(group) for group in by_hash.values() if len(group) > 1]


def _perceptual_hash(image_path: str) -> int:
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not decode image for perceptual hash: {image_path}")
    resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
    coefficients = cv2.dct(np.float32(resized))[:8, :8]
    median = float(np.median(coefficients))
    result = 0
    for index, value in enumerate(coefficients.flatten()):
        if value > median:
            result |= 1 << index
    return result


def _perceptual_duplicate_pairs(
    records: list[dict[str, Any]], *, maximum_distance: int = 4
) -> list[dict[str, Any]]:
    hashed = [
        (record, _perceptual_hash(record["image_path"]))
        for record in records
    ]
    pairs = []
    for left_index, (left, left_hash) in enumerate(hashed):
        for right, right_hash in hashed[left_index + 1:]:
            distance = (left_hash ^ right_hash).bit_count()
            if distance <= maximum_distance:
                pairs.append({
                    "image_a": left["image_id"],
                    "image_b": right["image_id"],
                    "distance": distance,
                    "partition_a": left["partition"],
                    "partition_b": right["partition"],
                    "same_source_group": left["source_group"] == right["source_group"],
                })
    return pairs


def audit_zenodo() -> dict[str, Any]:
    if sha256_file(ZENODO_ARCHIVE) != ZENODO_SHA256:
        raise ValueError("Zenodo archive SHA-256 differs from the audited version.")
    if md5_file(ZENODO_ARCHIVE) != ZENODO_MD5:
        raise ValueError("Zenodo archive MD5 differs from the publisher record.")

    coco = json.loads((ZENODO_ROOT / "annotations_coco.json").read_text(encoding="utf-8"))
    categories = {item["id"]: item["name"] for item in coco["categories"]}
    if categories != ZENODO_CLASS_NAMES:
        raise ValueError(f"Unexpected Zenodo classes: {categories}")
    image_by_id = {item["id"]: item for item in coco["images"]}
    if len(image_by_id) != 2009:
        raise ValueError(f"Unexpected Zenodo image count: {len(image_by_id)}")

    coco_counts: Counter[int] = Counter()
    for annotation in coco["annotations"]:
        if annotation["image_id"] not in image_by_id:
            raise ValueError(f"COCO annotation references unknown image {annotation['image_id']}")
        coco_counts[annotation["category_id"]] += 1

    records: list[dict[str, Any]] = []
    label_counts: Counter[int] = Counter()
    exif_count = 0
    gps_count = 0
    out_of_bounds_boxes: list[dict[str, Any]] = []
    degenerate_boxes: list[dict[str, Any]] = []
    for item in coco["images"]:
        image_id = item["file_name"]
        image_path = ZENODO_ROOT / "images" / image_id
        label_path = ZENODO_ROOT / "labels-YOLO" / f"{Path(image_id).stem}.txt"
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode Zenodo image {image_id}")
        height, width = image.shape[:2]
        if (width, height) != (item["width"], item["height"]):
            raise ValueError(f"COCO dimensions disagree with {image_id}")
        detections = _read_yolo(label_path, (width, height))
        for box_index, (class_id, box) in enumerate(detections, 1):
            if class_id not in categories:
                raise ValueError(f"Unknown YOLO class {class_id} in {image_id}")
            label_counts[class_id] += 1
            x1, y1, x2, y2 = box
            if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                out_of_bounds_boxes.append({
                    "image_id": image_id,
                    "label_index": box_index,
                    "box_xyxy_pixels": [round(value, 3) for value in box],
                })
            if x1 == x2 or y1 == y2:
                degenerate_boxes.append({
                    "image_id": image_id,
                    "label_index": box_index,
                    "box_xyxy_pixels": [round(value, 3) for value in box],
                })
        with Image.open(image_path) as pil_image:
            exif = pil_image.getexif()
            exif_count += bool(exif)
            gps_count += 34853 in exif
        group_id = infer_zenodo_group(image_id)
        if group_id not in ZENODO_PARTITIONS:
            raise ValueError(f"No split assigned to source group {group_id}")
        records.append({
            "dataset_id": "zenodo_road_damage",
            "image_id": image_id,
            "source_group": group_id,
            "partition": ZENODO_PARTITIONS[group_id],
            "partition_basis": "filename date; all undated vlcsnap frames held together",
            "annotation_count": len(detections),
            "sha256": sha256_file(image_path),
            "image_path": str(image_path),
        })

    if label_counts != coco_counts:
        raise ValueError(
            f"YOLO and COCO class counts disagree: yolo={dict(label_counts)}, "
            f"coco={dict(coco_counts)}"
        )
    if len(records) != len(coco["images"]) or sum(label_counts.values()) != len(coco["annotations"]):
        raise ValueError("Zenodo image/annotation inventory does not reconcile.")

    duplicate_groups = _exact_duplicate_groups(records)
    partitions_by_hash: dict[str, set[str]] = defaultdict(set)
    for row in records:
        partitions_by_hash[row["sha256"]].add(row["partition"])
    if any(len(partitions) > 1 for partitions in partitions_by_hash.values()):
        raise ValueError("An exact image duplicate crosses Zenodo partitions.")
    perceptual_pairs = _perceptual_duplicate_pairs(records)
    cross_partition_perceptual_pairs = [
        pair for pair in perceptual_pairs
        if pair["partition_a"] != pair["partition_b"]
    ]
    if cross_partition_perceptual_pairs:
        raise ValueError(
            "Near-duplicate Zenodo frames cross partitions; review grouping before use: "
            f"{cross_partition_perceptual_pairs[:10]}"
        )
    group_counts = Counter(row["source_group"] for row in records)
    split_counts = Counter(row["partition"] for row in records)
    return {
        "id": "zenodo_road_damage",
        "title": "Road Damage Dataset: Potholes, Cracks and Manholes",
        "source_url": "https://zenodo.org/records/18528034",
        "doi": "10.5281/zenodo.18528034",
        "license": "CC BY 4.0",
        "download": {
            "file": "data.zip",
            "bytes": ZENODO_ARCHIVE.stat().st_size,
            "md5": ZENODO_MD5,
            "sha256": ZENODO_SHA256,
            "uncompressed_bytes": sum(
                path.stat().st_size for path in ZENODO_ROOT.rglob("*") if path.is_file()
            ),
        },
        "inventory": {
            "images": len(records),
            "annotated_images": len(records),
            "annotations": len(coco["annotations"]),
            "boxes_outside_image_bounds": {
                "count": len(out_of_bounds_boxes),
                "examples": out_of_bounds_boxes[:20],
                "handling": "Source labels are retained unchanged; boxes are clipped only by image rendering.",
            },
            "zero_area_boxes": {
                "count": len(degenerate_boxes),
                "examples": degenerate_boxes[:20],
                "handling": "Source labels are retained unchanged and flagged as unusable boxes.",
            },
            "format": "JPEG; COCO bbox JSON; four-point polygons; normalized YOLO xywh",
            "image_sizes": {"640x360": len(records)},
            "raw_classes": {
                categories[class_id]: {
                    "class_id": class_id,
                    "instances": label_counts[class_id],
                    "roadlens_class": roadlens_mapping("zenodo", categories[class_id])[0] or None,
                    "mapping_status": roadlens_mapping("zenodo", categories[class_id])[1],
                }
                for class_id in sorted(categories)
            },
            "source_groups": {
                "count": len(group_counts),
                "basis": "provisional calendar-day buckets inferred from filenames, plus one undated frame group; original recording IDs absent",
                "images_per_group": dict(sorted(group_counts.items())),
                "duplicates_exact": duplicate_groups,
                "perceptual_pairs_hamming_le_4": {
                    "pair_count": len(perceptual_pairs),
                    "cross_partition_pair_count": len(cross_partition_perceptual_pairs),
                    "different_group_pair_count": sum(
                        not pair["same_source_group"] for pair in perceptual_pairs
                    ),
                    "examples": perceptual_pairs[:20],
                    "method": "DCT pHash, top-left 8x8 coefficients; Hamming distance <= 4",
                },
            },
            "gps": {
                "jpeg_exif_images": exif_count,
                "jpeg_gps_tags": gps_count,
                "coco_metadata_fields": sorted(coco["images"][0]),
            },
            "video_metadata": "No video files or original recording IDs are included.",
            "conditions": {
                "per_image_condition_labels": False,
                "nighttime": "README says nighttime conditions are excluded; no per-image tags",
                "twilight": "not identified; no per-image tags",
                "rain": "README mentions mild precipitation only at dataset level; no per-image tags",
                "low_light": "no explicit label",
                "sunny_cloudy": "README describes variation, not per-image tags",
            },
        },
        "partitions": {
            name: {
                "images": split_counts[name],
                "source_groups": sorted(
                    group for group, partition in ZENODO_PARTITIONS.items()
                    if partition == name and group in group_counts
                ),
            }
            for name in ("training", "validation", "locked_evaluation")
        },
        "records": records,
    }


def _video_info(path: Path, sample_sheet: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Could not decode video {path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise ValueError(f"Video has invalid timing metadata: {path}")
    duration = frame_count / fps
    review_rows = []
    tiles = []
    for second in range(0, math.ceil(duration), 2):
        if second >= duration:
            continue
        capture.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = capture.read()
        if not ok:
            continue
        frame_index = int(round(second * fps))
        row = {
            "dataset_id": "mendeley_water_dry_potholes",
            "record_type": "sampled_video_frame",
            "source_id": path.name,
            "source_group": path.stem.lower(),
            "image_id": f"{path.name}#t={second:02d}s",
            "frame_index": frame_index,
            "timestamp_seconds": second,
            "partition": "glare_review_only",
            "condition": "daylight_visible_in_sample",
            "windshield_reflection": "not_observed_in_sample",
            "sun_glare": "not_observed_in_sample",
            "review_status": "manually_reviewed_sample",
            "reviewer_notes": (
                "Two-second sample visually reviewed; no clear windshield reflection "
                "or direct sun glare. Not an exhaustive review of intervening frames."
            ),
        }
        review_rows.append(row)

        # The publisher describes coordinate/speed overlays; crop them from review
        # images so the manual glare panels do not expose location text.
        visible = frame[: max(1, height - 90), :]
        visible = cv2.resize(visible, (320, 180), interpolation=cv2.INTER_AREA)
        tile = np.zeros((208, 320, 3), dtype=np.uint8)
        tile[28:] = visible
        cv2.putText(
            tile, f"{path.stem} | {second}s", (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )
        tiles.append(tile)
    capture.release()
    _write_contact_sheet(tiles, sample_sheet, columns=6)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "container": "MP4",
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frame_count,
        "duration_seconds": round(duration, 3),
        "gps": "No structured GPS track exposed by OpenCV; publisher says coordinates/speed are burned into video overlay.",
    }, review_rows


def audit_mendeley(output_dir: Path) -> dict[str, Any]:
    if sha256_file(MENDELEY_ARCHIVE) != MENDELEY_ARCHIVE_SHA256:
        raise ValueError("Mendeley Potholes.zip SHA-256 differs from the file listing.")
    for filename, expected_hash in MENDELEY_FILES_SHA256.items():
        path = MENDELEY_RAW / filename
        if sha256_file(path) != expected_hash:
            raise ValueError(f"Mendeley file hash differs for {filename}")

    image_dir = MENDELEY_ROOT / "IMG"
    txt_dir = MENDELEY_ROOT / "TXT"
    xml_dir = MENDELEY_ROOT / "XML"
    images = sorted(image_dir.glob("*.jpg"))
    txts = {path.stem: path for path in txt_dir.glob("*.txt")}
    xmls = {path.stem: path for path in xml_dir.glob("*.xml")}
    if len(images) != 713 or set(txts) != {p.stem for p in images} or set(xmls) != set(txts):
        raise ValueError("Mendeley image, YOLO, and XML inventories do not pair.")

    records = []
    class_counts: Counter[str] = Counter()
    resolution_counts: Counter[str] = Counter()
    exif_count = 0
    gps_count = 0
    valid_yolo_rows = 0
    raw_yolo_rows = 0
    invalid_yolo_rows: list[dict[str, Any]] = []
    out_of_bounds_voc: list[dict[str, Any]] = []
    for path in images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode Mendeley image {path.name}")
        height, width = image.shape[:2]
        yolo, yolo_issues = _inspect_yolo(txts[path.stem], (width, height))
        invalid_yolo_rows.extend({
            **issue,
            "image_id": path.name,
        } for issue in yolo_issues)
        xml_root = ET.parse(xmls[path.stem]).getroot()
        if (
            int(xml_root.findtext("size/width", "0")) != width
            or int(xml_root.findtext("size/height", "0")) != height
        ):
            raise ValueError(f"XML and JPEG dimensions differ for {path.name}")
        xml_objects = xml_root.findall("object")
        xml_names = [obj.findtext("name", "").strip().lower() for obj in xml_objects]
        yolo_row_count = sum(
            bool(line.strip())
            for line in txts[path.stem].read_text(encoding="utf-8-sig").splitlines()
        )
        raw_yolo_rows += yolo_row_count
        valid_yolo_rows += len(yolo)
        if yolo_row_count != len(xml_objects):
            raise ValueError(f"YOLO/VOC object counts disagree for {path.name}")
        class_counts.update(xml_names)
        for object_index, obj in enumerate(xml_objects, 1):
            bounds = obj.find("bndbox")
            box = {
                key: int(float(bounds.findtext(key, "0")))
                for key in ("xmin", "ymin", "xmax", "ymax")
            }
            if (
                box["xmin"] < 0
                or box["ymin"] < 0
                or box["xmax"] > width
                or box["ymax"] > height
                or box["xmin"] >= box["xmax"]
                or box["ymin"] >= box["ymax"]
            ):
                out_of_bounds_voc.append({
                    "image_id": path.name,
                    "object_index": object_index,
                    "box_xyxy_pixels": box,
                })
        with Image.open(path) as pil_image:
            exif = pil_image.getexif()
            exif_count += bool(exif)
            gps_count += 34853 in exif
        resolution_counts[f"{width}x{height}"] += 1
        records.append({
            "dataset_id": "mendeley_water_dry_potholes",
            "image_id": path.name,
            "source_group": "all-stills-source-unknown",
            "partition": "locked_evaluation",
            "partition_basis": (
                "all still images held together because source recording/session IDs "
                "are absent; no safe train/validation split"
            ),
            "annotation_count": len(xml_objects),
            "sha256": sha256_file(path),
            "image_path": str(path),
        })

    duplicate_groups = _exact_duplicate_groups(records)
    video_root = output_dir / "glare_review_video_frames"
    video_root.mkdir(parents=True, exist_ok=True)
    videos = []
    video_review_rows = []
    for filename in ("Dashcam-Front.mp4", "Dashcam-Rear.mp4"):
        info, review_rows = _video_info(
            MENDELEY_RAW / filename,
            video_root / f"{Path(filename).stem.lower()}_2sec_review.jpg",
        )
        videos.append(info)
        video_review_rows.extend(review_rows)

    zip_video_hashes = {}
    with ZipFile(MENDELEY_ARCHIVE) as archive:
        for filename in ("Dashcam-Front.mp4", "Dashcam-Rear.mp4"):
            zip_video_hashes[filename] = hashlib.sha256(archive.read(filename)).hexdigest()
    if any(
        zip_video_hashes[video["file"]] != video["sha256"] for video in videos
    ):
        raise ValueError("Mendeley standalone dashcam videos differ from archive copies.")

    unique_bytes = MENDELEY_ARCHIVE.stat().st_size + (MENDELEY_RAW / "ReadMe.txt").stat().st_size
    return {
        "id": "mendeley_water_dry_potholes",
        "title": "An Annotated Water-Filled, and Dry Potholes Dataset for Deep Learning Applications",
        "source_url": "https://data.mendeley.com/datasets/tp95cdvgm8/1",
        "doi": "10.17632/tp95cdvgm8.1",
        "license": "CC BY 4.0",
        "download": {
            "publisher_file_bytes_sum": 480384489,
            "unique_bytes_with_embedded_video_deduplicated": unique_bytes,
            "archive": {
                "file": "Potholes.zip",
                "bytes": MENDELEY_ARCHIVE.stat().st_size,
                "sha256": MENDELEY_ARCHIVE_SHA256,
                "uncompressed_bytes": sum(
                    path.stat().st_size for path in MENDELEY_ROOT.rglob("*") if path.is_file()
                ),
            },
            "separate_publisher_files": [
                {
                    "file": name,
                    "bytes": (MENDELEY_RAW / name).stat().st_size,
                    "sha256": sha256_file(MENDELEY_RAW / name),
                    "duplicate_in_archive": name in zip_video_hashes,
                }
                for name in ("Dashcam-Front.mp4", "Dashcam-Rear.mp4", "ReadMe.txt")
            ],
        },
        "inventory": {
            "images": len(images),
            "annotated_images": len(images),
            "annotations": sum(class_counts.values()),
            "format": "JPEG; YOLO normalized xywh TXT; Pascal VOC XML; two MP4 dashcam videos",
            "image_sizes": dict(sorted(resolution_counts.items())),
            "yolo_label_integrity": {
                "raw_rows": raw_yolo_rows,
                "valid_normalized_rows": valid_yolo_rows,
                "invalid_rows": len(invalid_yolo_rows),
                "invalid_examples": invalid_yolo_rows[:20],
            },
            "voc_boxes_outside_image_bounds_or_degenerate": {
                "count": len(out_of_bounds_voc),
                "examples": out_of_bounds_voc[:20],
                "handling": "VOC coordinates retained unchanged; affected source annotations are flagged.",
            },
            "raw_classes": {
                name: {
                    "instances": count,
                    "roadlens_class": roadlens_mapping("mendeley", name)[0] or None,
                    "mapping_status": roadlens_mapping("mendeley", name)[1],
                }
                for name, count in sorted(class_counts.items())
            },
            "water_filled_or_dry_attribute": (
                "Not a distinct label in the supplied TXT/XML annotations; all objects "
                "are named 'pothole'. Dataset title is not used as a per-image condition."
            ),
            "source_groups": {
                "actual_still_image_groups": None,
                "conservative_split_group_count": 1,
                "basis": "Pothole-### filenames contain no source IDs, timestamps, or session metadata; all images remain in one locked partition.",
                "exact_duplicate_group_count": len(duplicate_groups),
                "exact_duplicate_groups": duplicate_groups,
            },
            "gps": {
                "jpeg_exif_images": exif_count,
                "jpeg_gps_tags": gps_count,
                "video_gps_track": "not exposed by OpenCV metadata",
                "video_overlay": "publisher description says coordinates and speed are shown; frames visibly contain a bottom overlay",
            },
            "videos": videos,
            "conditions": {
                "per_image_condition_labels": False,
                "nighttime": "no explicit label; do not infer from the dataset title",
                "twilight": "no explicit label",
                "rain": "no explicit per-image label; water-filled potholes do not establish rainfall",
                "low_light": "no explicit label",
            },
        },
        "partitions": {
            "training": {"images": 0, "source_groups": []},
            "validation": {"images": 0, "source_groups": []},
            "locked_evaluation": {
                "images": len(images),
                "source_groups": ["all-stills-source-unknown"],
                "note": "The collection is kept intact; no claim of independent recording groups.",
            },
        },
        "records": records,
        "video_review_rows": video_review_rows,
    }


def _write_contact_sheet(
    tiles: list[np.ndarray], target: Path, *, columns: int
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if not tiles:
        raise ValueError(f"No visualizations to write to {target}")
    rows = math.ceil(len(tiles) / columns)
    sheet = np.zeros((rows * tiles[0].shape[0], columns * tiles[0].shape[1], 3), dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        y, x = row * tile.shape[0], column * tile.shape[1]
        sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    if not cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise OSError(f"Could not write visualization {target}")


def _annotation_tile(
    image: np.ndarray,
    title: str,
    boxes: list[tuple[str, tuple[float, float, float, float]]],
) -> np.ndarray:
    height, width = image.shape[:2]
    scale = min(320 / width, 180 / height)
    output = cv2.resize(image, (round(width * scale), round(height * scale)))
    colors = {"pothole": (20, 230, 20), "crack": (0, 150, 255), "manhole": (255, 0, 200)}
    for label, (x1, y1, x2, y2) in boxes:
        color = colors.get(label, (255, 255, 255))
        mapped = roadlens_mapping("sample", label)[0]
        suffix = f" {mapped}" if mapped else " unmapped"
        x1 = min(max(x1, 0), width)
        x2 = min(max(x2, 0), width)
        y1 = min(max(y1, 0), height)
        y2 = min(max(y2, 0), height)
        if x1 >= x2 or y1 >= y2:
            continue
        cv2.rectangle(
            output,
            (round(x1 * scale), round(y1 * scale)),
            (round(x2 * scale), round(y2 * scale)),
            color,
            2,
        )
        cv2.putText(
            output,
            f"{label}{suffix}",
            (round(x1 * scale), max(14, round(y1 * scale) - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    tile = np.zeros((214, 320, 3), dtype=np.uint8)
    tile[30:30 + output.shape[0], :output.shape[1]] = output
    cv2.putText(
        tile, title[:44], (4, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
        (255, 255, 255), 1, cv2.LINE_AA,
    )
    return tile


def _make_annotation_visualizations(
    zenodo: dict[str, Any],
    mendeley: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    coco = json.loads((ZENODO_ROOT / "annotations_coco.json").read_text(encoding="utf-8"))
    images_by_id = {item["id"]: item for item in coco["images"]}
    categories = {item["id"]: item["name"] for item in coco["categories"]}
    boxes_by_image: dict[int, list[tuple[str, tuple[float, float, float, float]]]] = defaultdict(list)
    for annotation in coco["annotations"]:
        x, y, width, height = annotation["bbox"]
        boxes_by_image[annotation["image_id"]].append((
            categories[annotation["category_id"]],
            (x, y, x + width, y + height),
        ))

    zenodo_rows = zenodo["records"]
    zenodo_tiles = []
    for index in np.linspace(0, len(zenodo_rows) - 1, 6, dtype=int):
        record = zenodo_rows[int(index)]
        image = cv2.imread(record["image_path"], cv2.IMREAD_COLOR)
        item = images_by_id[
            next(
                key for key, value in images_by_id.items()
                if value["file_name"] == record["image_id"]
            )
        ]
        zenodo_tiles.append(_annotation_tile(
            image,
            f"Zenodo {record['image_id']}",
            boxes_by_image[item["id"]],
        ))
    _write_contact_sheet(
        zenodo_tiles,
        output_dir / "zenodo_road_damage_annotations.jpg",
        columns=3,
    )

    mendeley_tiles = []
    image_paths = sorted((MENDELEY_ROOT / "IMG").glob("*.jpg"))
    for index in np.linspace(0, len(image_paths) - 1, 6, dtype=int):
        path = image_paths[int(index)]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        root = ET.parse(MENDELEY_ROOT / "XML" / f"{path.stem}.xml").getroot()
        boxes = []
        for obj in root.findall("object"):
            bounds = obj.find("bndbox")
            boxes.append((
                obj.findtext("name", "pothole").strip().lower(),
                tuple(float(bounds.findtext(key, "0")) for key in ("xmin", "ymin", "xmax", "ymax")),
            ))
        mendeley_tiles.append(_annotation_tile(image, f"Mendeley {path.name}", boxes))
    _write_contact_sheet(
        mendeley_tiles,
        output_dir / "mendeley_water_dry_annotations.jpg",
        columns=3,
    )


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _mwpd_records() -> list[dict[str, Any]]:
    if not MWPD_MANIFEST.is_file():
        return []
    manifest = json.loads(MWPD_MANIFEST.read_text(encoding="utf-8"))
    rows = []
    for record in manifest.get("records", []):
        rows.append({
            "dataset_id": "mwpd_stage6_reference",
            "record_type": "still_image",
            "image_id": record["image_id"],
            "source_image_id": record["source_image_id"],
            "source_group": record["video_id"],
            "condition": record["condition"],
            "partition": record["partition"],
            "annotation_type": "YOLOv9 pothole boxes; D40",
            "road_damage_labels": "pothole",
            "access_status": "existing_local_archive; Stage 6 result unchanged",
            "image_count": 1,
            "note": "Existing MWPD condition manifest; included as a prior external-night source.",
        })
    return rows


def _license_report(output: Path) -> None:
    text = """# Stage 7 dataset license and attribution notes

This audit does not grant rights beyond the original dataset terms. Raw downloads
and extracted images remain under `data/external/`, which is ignored by Git.
No training or model/configuration changes were made.

## ACDC

Christos Sakaridis, Haoran Wang, Ke Li, René Zurbrügg, Arpit Jadon, Wim
Abbeloos, Daniel Olmeda Reino, Luc Van Gool, and Dengxin Dai, “ACDC: The
Adverse Conditions Dataset with Correspondences for Robust Semantic Driving
Scene Perception,” IEEE TPAMI (2025), [arXiv:2104.13395](https://arxiv.org/abs/2104.13395).
Official dataset: <https://acdc.vision.ee.ethz.ch/>.

The official ETH license grants a non-exclusive, non-transferable,
non-sublicensable license for non-commercial research use only. It prohibits
redistribution of the dataset or modified versions; abstract representations
are permitted only under its stated restrictions. Download is served through
an authenticated account after acceptance. No account was created and no terms
were accepted on the user's behalf, so ACDC files were not downloaded, copied,
or visually inspected. This dataset is not suitable for commercial use under
the published terms.

## Zenodo road damage dataset

Enrico Giordani, Lorenzo Arcioni, Manuel Gil-Martín, and Marco Raoul Marini,
“Road Damage Dataset: Potholes, Cracks and Manholes,” Zenodo record
[10.5281/zenodo.18528034](https://doi.org/10.5281/zenodo.18528034), version 2,
2026. Publisher metadata declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The local `data.zip` SHA-256 is
`c7b7247c611efa0a12eb8b998583da496f90c9b4859e9e1de2c1b06adbb80cef`; publisher
MD5: `317862054545467ff00be611db8ff07e`. The embedded README cites a different
Zenodo DOI (`10.5281/zenodo.17834373`); the record DOI is used here and this
citation discrepancy is retained as an unresolved provenance note.

Only the raw `pothole` class is mapped to RoadLens `D40`. Generic `crack`
annotations are not mapped to D00/D01/D10/D20, and `manhole` is not treated as
damage.

## Annotated Water-Filled and Dry Potholes

Jihad Dib, Konstantinos Sirlantzis, and Gareth Howells, “An Annotated
Water-Filled, and Dry Potholes Dataset for Deep Learning Applications,”
Mendeley Data, version 1 (2023), [10.17632/tp95cdvgm8.1](https://doi.org/10.17632/tp95cdvgm8.1).
The publisher declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The publisher lists `Potholes.zip` (290,505,592 bytes), two MP4 videos
(96,383,988 and 93,494,153 bytes), and `ReadMe.txt` (756 bytes). The video
files are also embedded byte-for-byte in `Potholes.zip`; the listed total
therefore double-counts those copies. The archive's object labels are mostly
named `pothole`; any other raw label is reported separately and not mapped
without a defensible equivalence. Water-filled versus dry is not a per-image
annotation field.

## Existing Stage 6 reference

The Stage 6 MWPD collection is referenced only in the external-night manifest
to preserve continuity. Its existing data, benchmark files, partitions, and
frozen Stage 5/6 outputs were not modified.
"""
    output.write_text(text, encoding="utf-8")


def run_audit(output_dir: Path = DEFAULT_OUTPUT) -> dict[str, Any]:
    classes = json.loads((ROOT / "configs/classes.json").read_text(encoding="utf-8"))
    if classes != ROADLENS_CLASSES:
        raise ValueError("RoadLens class IDs changed; refusing to harmonize labels.")

    zenodo = audit_zenodo()
    mendeley = audit_mendeley(output_dir)
    _make_annotation_visualizations(
        zenodo,
        mendeley,
        output_dir / "sample_annotation_visualizations",
    )
    mendeley_videos = mendeley.pop("video_review_rows")

    zenodo_records = zenodo.pop("records")
    mendeley_records = mendeley.pop("records")
    video_details = mendeley["inventory"].pop("videos")
    mendeley["inventory"]["videos"] = video_details
    all_records = zenodo_records + mendeley_records

    freeze_path = ROOT / "results/benchmarks/fusion/validation_freeze.json"
    freeze_data = json.loads(freeze_path.read_text(encoding="utf-8"))
    split_hashes = {
        split: sha256_file(ROOT / "data/splits" / f"{split}.txt")
        for split in ("train", "val", "test")
    }
    if split_hashes != freeze_data["split_manifest_sha256"]:
        raise ValueError("Frozen Stage 5 split files differ from their recorded hashes.")
    existing_stage5 = {
        "detector_config_sha256": sha256_file(ROOT / "configs/detectors.json"),
        "freeze_file_sha256": sha256_file(freeze_path),
        "rdd_evaluation_manifest_sha256": sha256_file(ROOT / "data/splits/evaluation_manifest.json"),
        "rdd_split_file_sha256": split_hashes,
        "fusion_result_file_sha256": sha256_tree(ROOT / "results/benchmarks/fusion"),
        "preserved": True,
    }
    stage6_report_path = ROOT / "results/benchmarks/retinexformer/mwpd/benchmark.json"
    stage6 = {
        "benchmark_sha256": sha256_file(stage6_report_path),
        "file_sha256": sha256_tree(ROOT / "results/benchmarks/retinexformer/mwpd"),
        "unchanged": True,
        "note": "Only referenced; this audit does not rewrite Stage 6 data or results.",
    }
    mwpd_rows = _mwpd_records()
    mwpd_group_count = len({row["source_group"] for row in mwpd_rows})

    acdc = {
        "id": "acdc",
        "title": "ACDC: The Adverse Conditions Dataset with Correspondences",
        "source_url": "https://acdc.vision.ee.ethz.ch/",
        "paper_url": "https://arxiv.org/abs/2104.13395",
        "license": "ETH ACDC custom license; non-commercial research only",
        "download": {
            "status": "not_downloaded",
            "bytes": None,
            "reason": (
                "Official package access requires an authenticated user and acceptance "
                "of ETH's license. No account was created and no license was accepted."
            ),
        },
        "published_inventory": {
            "total_images": 8012,
            "package_file_format": "unknown; package not obtained",
            "adverse_images": 4006,
            "adverse_condition_counts": {
                "fog": 1000,
                "night": 1006,
                "rain": 1000,
                "snow": 1000,
            },
            "normal_reference_images": 4006,
            "panoptic_annotated_images": 5509,
            "annotations": "pixel-level panoptic; 4006 adverse plus 1503 normal reference images",
            "source_groups": None,
            "gps_metadata": "not established from public metadata",
            "road_damage_annotation": "no dedicated pothole/crack/manhole detection labels documented",
            "notes": (
                "Counts are from the 2025 paper, not a local file audit. Twilight is not "
                "a named condition. Cannot use as RoadLens damage ground truth."
            ),
        },
        "partitions": {
            "training": None,
            "validation": None,
            "locked_evaluation": None,
            "status": "not_created_without_downloaded image IDs",
        },
    }

    summary_rows = [
        {
            "dataset_id": "acdc",
            "status": "metadata_only_license_gated",
            "download_bytes": "",
            "image_annotation_formats": "unknown locally; paper reports pixel-level panoptic annotations",
            "image_count": 8012,
            "annotated_images": 5509,
            "annotation_instances": "",
            "source_group_count": "",
            "explicit_conditions": "fog:1000;night:1006;rain:1000;snow:1000;normal references:4006 (published)",
            "night_images": 1006,
            "twilight_images": "",
            "rain_images": 1000,
            "low_light_labels": "night category only; no separate low-light label",
            "gps_video_metadata": "not locally auditable; download unavailable",
            "partition_status": "not created; no local image IDs",
            "notes": "Published counts only; no damage-specific object labels; ETH license non-commercial and non-redistributable.",
        },
        {
            "dataset_id": zenodo["id"],
            "status": "downloaded_audited",
            "download_bytes": zenodo["download"]["bytes"],
            "image_annotation_formats": "JPEG; polygons, normalized YOLO TXT, COCO JSON",
            "image_count": zenodo["inventory"]["images"],
            "annotated_images": zenodo["inventory"]["annotated_images"],
            "annotation_instances": zenodo["inventory"]["annotations"],
            "source_group_count": zenodo["inventory"]["source_groups"]["count"],
            "explicit_conditions": "No per-image tags; README says nighttime excluded and describes sunny/cloudy/mild precipitation.",
            "night_images": 0,
            "twilight_images": "",
            "rain_images": "",
            "low_light_labels": "none",
            "gps_video_metadata": "0 JPEG EXIF; no video files or source recording IDs",
            "partition_status": "provisional day-group train/validation/locked evaluation",
            "notes": "2009 JPEGs (640x360), 4737 boxes; 63 boxes extend beyond image bounds and one has zero area. Source IDs absent; pHash near-duplicates were checked across partitions.",
        },
        {
            "dataset_id": mendeley["id"],
            "status": "downloaded_audited",
            "download_bytes": mendeley["download"]["publisher_file_bytes_sum"],
            "image_annotation_formats": "JPEG; normalized YOLO TXT; Pascal VOC XML; two MP4 videos",
            "image_count": mendeley["inventory"]["images"],
            "annotated_images": mendeley["inventory"]["annotated_images"],
            "annotation_instances": mendeley["inventory"]["annotations"],
            "source_group_count": "",
            "explicit_conditions": "No per-image lighting/weather labels; title's water-filled/dry distinction is not encoded.",
            "night_images": "",
            "twilight_images": "",
            "rain_images": "",
            "low_light_labels": "none",
            "gps_video_metadata": "2 MP4 with described coordinate/speed overlay; 0 still-image GPS EXIF",
            "partition_status": "all stills held together in locked evaluation; no safe train/validation split",
            "notes": "713 images and 1157 VOC boxes (1156 pothole, one unknown class); four YOLO rows and VOC boxes are out of frame. Standalone videos are also embedded in Potholes.zip.",
        },
        {
            "dataset_id": "mwpd_stage6_reference",
            "status": "preexisting_reference_not_modified",
            "download_bytes": (ROOT / "data/external/mwpd/MWPD_v1.zip").stat().st_size,
            "image_annotation_formats": "JPEG; YOLO TXT (existing Stage 6 source)",
            "image_count": len(mwpd_rows),
            "annotated_images": len(mwpd_rows),
            "annotation_instances": "23 variant boxes; 13 source-frame boxes",
            "source_group_count": mwpd_group_count,
            "explicit_conditions": "night:12 explicit filename variants",
            "night_images": len(mwpd_rows),
            "twilight_images": "",
            "rain_images": "",
            "low_light_labels": "night filename token; no separate low-light label",
            "gps_video_metadata": "not recorded in the source manifest",
            "partition_status": "Stage 6 validation/locked evaluation reused unchanged",
            "notes": "Included only to preserve the external-night collection and document Stage 6 continuity.",
        },
    ]

    class_rows = []
    for report in (zenodo, mendeley):
        for raw_name, details in report["inventory"]["raw_classes"].items():
            class_id = details.get("class_id", "")
            class_rows.append({
                "dataset_id": report["id"],
                "raw_class_id": class_id,
                "raw_class": raw_name,
                "instance_count": details["instances"],
                "roadlens_class": details.get("roadlens_class") or "",
                "mapping_status": details["mapping_status"],
            })
    class_rows.extend([
        {
            "dataset_id": "acdc",
            "raw_class_id": "",
            "raw_class": "panoptic street-scene classes",
            "instance_count": "",
            "roadlens_class": "",
            "mapping_status": "not locally audited; no documented damage-class equivalence",
        },
        {
            "dataset_id": "mwpd_stage6_reference",
            "raw_class_id": "0",
            "raw_class": "Potholes",
            "instance_count": 23,
            "roadlens_class": "D40",
            "mapping_status": "preexisting stage6 variant annotations; not recomputed",
        },
    ])

    lighting_rows = [
        {"dataset_id": "acdc", "condition": "fog", "image_count": 1000, "label_source": "2025 paper; published aggregate", "per_image_tags": "yes", "notes": "not locally audited"},
        {"dataset_id": "acdc", "condition": "night", "image_count": 1006, "label_source": "2025 paper; published aggregate", "per_image_tags": "yes", "notes": "not locally audited; no actual file IDs"},
        {"dataset_id": "acdc", "condition": "rain", "image_count": 1000, "label_source": "2025 paper; published aggregate", "per_image_tags": "yes", "notes": "not locally audited"},
        {"dataset_id": "acdc", "condition": "snow", "image_count": 1000, "label_source": "2025 paper; published aggregate", "per_image_tags": "yes", "notes": "not locally audited"},
        {"dataset_id": "acdc", "condition": "normal_reference", "image_count": 4006, "label_source": "2025 paper; published aggregate", "per_image_tags": "yes", "notes": "1503 of these have panoptic annotations"},
        {"dataset_id": "acdc", "condition": "twilight", "image_count": "", "label_source": "not named in paper categories", "per_image_tags": "no", "notes": "actual count unavailable"},
        {"dataset_id": "zenodo_road_damage", "condition": "night", "image_count": 0, "label_source": "embedded README says nighttime excluded", "per_image_tags": "no", "notes": "not independently condition-classified"},
        {"dataset_id": "zenodo_road_damage", "condition": "sunny_cloudy_mild_precipitation", "image_count": "", "label_source": "embedded README dataset-level description", "per_image_tags": "no", "notes": "no per-image counts or rain labels"},
        {"dataset_id": "zenodo_road_damage", "condition": "twilight_or_low_light", "image_count": "", "label_source": "none", "per_image_tags": "no", "notes": "unknown; not inferred from filenames"},
        {"dataset_id": "mendeley_water_dry_potholes", "condition": "water_filled_vs_dry", "image_count": "", "label_source": "dataset title only", "per_image_tags": "no", "notes": "not encoded in the supplied annotations"},
        {"dataset_id": "mendeley_water_dry_potholes", "condition": "night_twilight_rain_low_light", "image_count": "", "label_source": "none", "per_image_tags": "no", "notes": "unknown; not inferred from image brightness"},
        {"dataset_id": "mendeley_water_dry_potholes", "condition": "daylight_visible_sampled_video_frames", "image_count": len(mendeley_videos), "label_source": "manual review at two-second intervals", "per_image_tags": "sample only", "notes": "not a full-video condition annotation"},
        {"dataset_id": "mwpd_stage6_reference", "condition": "night", "image_count": len(mwpd_rows), "label_source": "explicit filename token", "per_image_tags": "yes", "notes": "12 variants from 7 source frames; no twilight token"},
        {"dataset_id": "mwpd_stage6_reference", "condition": "twilight", "image_count": "", "label_source": "none", "per_image_tags": "no", "notes": "actual count unknown"},
    ]

    partition_rows = []
    for record in zenodo_records + mendeley_records:
        partition_rows.append({
            "dataset_id": record["dataset_id"],
            "image_id": record["image_id"],
            "source_group": record["source_group"],
            "partition": record["partition"],
            "partition_basis": record["partition_basis"],
            "annotation_count": record["annotation_count"],
        })
    for record in _mwpd_records():
        partition_rows.append({
            "dataset_id": record["dataset_id"],
            "image_id": record["image_id"],
            "source_group": record["source_group"],
            "partition": record["partition"],
            "partition_basis": "preexisting Stage 6 recording-level partition",
            "annotation_count": "",
        })

    night_rows = [{
        "dataset_id": "acdc",
        "record_type": "dataset_metadata_only",
        "image_id": "",
        "source_image_id": "",
        "source_group": "",
        "condition": "night",
        "partition": "",
        "annotation_type": "panoptic scene labels; no damage-specific labels",
        "road_damage_labels": "no",
        "access_status": "license_acceptance_required_not_downloaded",
        "image_count": 1006,
        "note": "Published paper count only; no image IDs or local files.",
    }]
    night_rows.extend(mwpd_rows)
    night_rows.extend([
        {
            "dataset_id": "zenodo_road_damage",
            "record_type": "dataset_condition_summary",
            "image_id": "",
            "source_image_id": "",
            "source_group": "",
            "condition": "night",
            "partition": "",
            "annotation_type": "YOLO/COCO road damage boxes",
            "road_damage_labels": "yes",
            "access_status": "downloaded_but_night_excluded_per_readme",
            "image_count": 0,
            "note": "No per-image condition metadata.",
        },
        {
            "dataset_id": "mendeley_water_dry_potholes",
            "record_type": "dataset_condition_summary",
            "image_id": "",
            "source_image_id": "",
            "source_group": "",
            "condition": "night",
            "partition": "",
            "annotation_type": "YOLO/VOC pothole boxes",
            "road_damage_labels": "yes",
            "access_status": "downloaded_no_explicit_night_tags",
            "image_count": "",
            "note": "No night/twilight tags; do not infer from brightness.",
        },
    ])

    glare_rows: list[dict[str, Any]] = []
    for record in zenodo_records + mendeley_records:
        glare_rows.append({
            "dataset_id": record["dataset_id"],
            "record_type": "still_image",
            "source_id": record["image_id"],
            "source_group": record["source_group"],
            "image_id": record["image_id"],
            "frame_index": "",
            "timestamp_seconds": "",
            "partition": record["partition"],
            "windshield_reflection": "",
            "sun_glare": "",
            "review_status": "pending_manual_review",
            "reviewer_notes": "",
        })
    glare_rows.extend({
        **row,
        "partition": "glare_review_only",
    } for row in mendeley_videos)
    for record in mwpd_rows:
        glare_rows.append({
            "dataset_id": record["dataset_id"],
            "record_type": "still_image",
            "source_id": record["source_image_id"],
            "source_group": record["source_group"],
            "image_id": record["image_id"],
            "frame_index": "",
            "timestamp_seconds": "",
            "partition": record["partition"],
            "windshield_reflection": "",
            "sun_glare": "",
            "review_status": "pending_manual_review",
            "reviewer_notes": "",
        })

    audit = {
        "generated_by": "examples/audit_stage7_datasets.py",
        "training_performed": False,
        "raw_downloads_git_ignored": True,
        "roadlens_classes_unchanged": classes,
        "frozen_stage5": existing_stage5,
        "stage6_reference": stage6,
        "datasets": {
            "acdc": acdc,
            "zenodo_road_damage": zenodo,
            "mendeley_water_dry_potholes": mendeley,
        },
        "existing_external_night_source": {
            "dataset_id": "mwpd_stage6_reference",
            "manifest_rows": len(mwpd_rows),
            "source_groups": mwpd_group_count,
            "source_manifest": str(MWPD_MANIFEST.relative_to(ROOT)),
        },
        "glare_review": {
            "still_images_pending": len(zenodo_records) + len(mendeley_records) + len(mwpd_rows),
            "mendeley_video_frames_manually_reviewed": len(mendeley_videos),
            "confirmed_windshield_reflection_frames": 0,
            "confirmed_sun_glare_frames": 0,
            "scope_note": (
                "Only 36 two-second video samples were visually reviewed. No clear "
                "glare was observed in those samples; remaining stills and intervening "
                "video frames remain pending. ACDC was not locally reviewable."
            ),
            "video_coordinate_overlays_cropped_from_review_panels": True,
        },
        "notes": [
            "ACDC counts are published-paper aggregates; the licensed package was not downloaded.",
            "Zenodo source groups are provisional day/filename buckets because original recording IDs are absent.",
            "Mendeley still images lack source IDs; keeping the entire still collection in one locked partition prevents cross-split leakage but leaves no training/validation images from that source.",
            "MWPD rows refer to the unchanged Stage 6 manifest and are not new benchmark results.",
            "No dataset, labels, or generated sample image was uploaded to GitHub.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "dataset_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        output_dir / "dataset_summary.csv",
        list(summary_rows[0]),
        summary_rows,
    )
    _write_csv(
        output_dir / "class_distribution.csv",
        ["dataset_id", "raw_class_id", "raw_class", "instance_count", "roadlens_class", "mapping_status"],
        class_rows,
    )
    _write_csv(
        output_dir / "lighting_distribution.csv",
        ["dataset_id", "condition", "image_count", "label_source", "per_image_tags", "notes"],
        lighting_rows,
    )
    _write_csv(
        output_dir / "dataset_split_manifest.csv",
        ["dataset_id", "image_id", "source_group", "partition", "partition_basis", "annotation_count"],
        partition_rows,
    )
    _write_csv(
        output_dir / "external_night_manifest.csv",
        ["dataset_id", "record_type", "image_id", "source_image_id", "source_group", "condition", "partition", "annotation_type", "road_damage_labels", "access_status", "image_count", "note"],
        night_rows,
    )
    _write_csv(
        output_dir / "glare_review_candidates.csv",
        ["dataset_id", "record_type", "source_id", "source_group", "image_id", "frame_index", "timestamp_seconds", "partition", "windshield_reflection", "sun_glare", "review_status", "reviewer_notes"],
        glare_rows,
    )
    _license_report(output_dir / "license_and_attribution.md")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run_audit(args.output_dir)
    for dataset_id, dataset in report["datasets"].items():
        inventory = dataset.get("inventory", dataset.get("published_inventory", {}))
        print(
            dataset_id,
            "status", dataset.get("download", {}).get("status", "downloaded"),
            "images", inventory.get("images", inventory.get("total_images")),
            "annotations", inventory.get("annotations", inventory.get("panoptic_annotated_images")),
        )
    print(f"Stage 7 audit written to {args.output_dir}")


if __name__ == "__main__":
    main()
