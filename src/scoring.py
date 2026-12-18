"""Image-level road damage scoring utilities."""


def calculate_damage_score(detections, class_weights):
    """Calculate a confidence-weighted score for one image.

    Args:
        detections: Iterable of dicts with ``class_name`` and ``confidence``.
        class_weights: Mapping from class name to non-negative severity weight.

    Returns:
        Dict containing total score, detection count, per-class counts and scores.
    """
    class_counts = {name: 0 for name in class_weights}
    class_scores = {name: 0.0 for name in class_weights}

    for detection in detections:
        class_name = detection["class_name"]
        confidence = float(detection["confidence"])

        if class_name not in class_weights:
            continue
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"Confidence must be in [0, 1], got {confidence}")

        score = float(class_weights[class_name]) * confidence
        class_counts[class_name] += 1
        class_scores[class_name] += score

    return {
        "damage_score": sum(class_scores.values()),
        "total_detections": sum(class_counts.values()),
        "class_counts": class_counts,
        "class_scores": class_scores,
    }
