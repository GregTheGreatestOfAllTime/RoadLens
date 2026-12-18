# Image-level damage scoring

## Route dashboard

The video pipeline sends detections from confidence 0.10 to Ultralytics ByteTrack, which applies its own track confirmation thresholds. Only assigned tracks count. The highest-confidence sighting supplies the box, class, timestamp and evidence. OpenCV frame times fall back to frame index divided by FPS when necessary. Verify alignment on variable-rate recordings.

GPS positions interpolate linearly between fixes. Gaps over 3 seconds break the route. Distance follows the GPS path using the haversine formula. Each 100 m segment (including tails at least 95 m) needs frame times spanning its full duration without gaps over 3 seconds. Others remain visible without ranks. Coverage does not measure image quality.

Primary rank uses distinct damage tracks, with ties sharing a rank. D44 and optional lane observations are separate. The secondary rank uses the weights below once per damage track. In the synthetic example, segment 2 leads by count (2 vs 1), but segment 1 leads by weight (4.5 vs 2.3). Neither rank estimates crash probability.

## Formula

For detection `i`:

`instance_score_i = class_weight_i * confidence_i`

For an image with `N` detections:

`image_damage_score = sum(instance_score_i for i in 1..N)`

The implementation is in `src/scoring.py`; weights are configured in `configs/class_weights.json`.

## Initial class weights

| Class | Weight |
|---|---:|
| D00 | 2 |
| D01 | 1 |
| D10 | 2 |
| D20 | 4 |
| D40 | 5 |
| D44 | 3 |

These weights are initial, manually selected assumptions. They are not fitted to accident data, expert-validated severity ratings or calibrated probabilities.

## Interpretation and limitations

- The score is an image-level prioritization signal for experimentation.
- A higher score can result from more detections, higher confidence or higher assigned class weights.
- It does not account for bounding-box area, physical damage dimensions, road length, traffic exposure, speed, lighting or GPS location.
- It is not an accident probability or a validated road safety risk score.
- Scores from different camera viewpoints or image scales may not be directly comparable.

## Reproducibility

Inference confidence threshold defaults to 0.25 and image size defaults to 640. Change these only when documenting a separate experiment, since they affect detections and scores.
