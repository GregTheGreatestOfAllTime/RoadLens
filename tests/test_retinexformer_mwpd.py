import unittest

from examples.benchmark_retinexformer_mwpd import (
    _evaluate_partition,
    parse_image_metadata,
    parse_yolo_labels,
    partition_for_video,
)
from src.detectors import Detection


class MwpdRetinexformerTests(unittest.TestCase):
    def test_explicit_condition_and_source_frame_id_are_preserved(self):
        metadata = parse_image_metadata(
            "MWPD/valid/images/"
            "Vid_Pr_night_00000096_jpg.rf.67815efeeafa2e46059277daa8c4e3b1.jpg"
        )

        self.assertEqual(
            metadata,
            ("Vid_Pr_night_00000096_jpg", "Vid_Pr", "00000096", "night"),
        )
        self.assertEqual(partition_for_video(metadata[1]), "locked_evaluation")
        self.assertIsNone(parse_image_metadata("MWPD/train/images/123_jpg.rf.abc.jpg"))

    def test_yolo_annotation_maps_class_zero_to_roadlens_d40(self):
        detections = parse_yolo_labels(
            "0 0.5 0.5 0.25 0.4\n",
            width=640,
            height=480,
            image_id="sample",
        )

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].class_name, "D40")
        self.assertEqual(detections[0].class_id, 4)
        self.assertEqual(detections[0].bbox_xyxy, (240.0, 144.0, 400.0, 336.0))

    def test_invalid_or_unknown_yolo_annotations_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected MWPD class"):
            parse_yolo_labels(
                "1 0.5 0.5 0.25 0.4\n",
                width=640,
                height=480,
                image_id="sample",
            )
        with self.assertRaisesRegex(ValueError, "Invalid normalized box"):
            parse_yolo_labels(
                "0 0.5 0.5 1.2 0.4\n",
                width=640,
                height=480,
                image_id="sample",
            )

    def test_partition_metrics_exclude_other_partitions_ground_truth(self):
        labels = {
            image_id: [
                Detection(4, "D40", 1.0, (0.0, 0.0, 10.0, 10.0))
            ]
            for image_id in ("validation-image", "evaluation-image")
        }
        no_predictions = {image_id: [] for image_id in labels}

        metrics = _evaluate_partition(
            labels,
            no_predictions,
            no_predictions,
            ["validation-image"],
        )

        self.assertEqual(metrics["ground_truth_support"], 1)
        self.assertEqual(metrics["false_negatives"], 1)


if __name__ == "__main__":
    unittest.main()
