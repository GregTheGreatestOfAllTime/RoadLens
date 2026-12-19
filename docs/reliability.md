# Indian road audit and reliability checks

The five [ThirdEye Labs Indian Road Dataset](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset) drives
use GPS and 1 Hz JPEG sequences, reconstructed as MP4 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The camera clock is assumed to start at the first fix. These clips have no independently verified six-class
road damage labels. Counts below measure pipeline behaviour. They cannot establish detection accuracy.

## Reproduce the comparison

Follow the [checkout](HANDOFF.md) and [sample download](video_gps.md#indian-road-samples) instructions.
Use a fresh output folder. Raw data, maps, per-frame predictions and trained weights stay local.

```bash
python -m examples.fetch_mask
python examples/india_drives.py
python -m examples.check_india data/processed/india-run
python -m examples.check_india data/processed/india-run --check-only
python -m streamlit run app.py
```

The optional [YOLOP 320 ONNX model](https://github.com/hustvl/YOLOP/tree/main/weights)
provides drivable-area masks on CPU. The download and runtime check its SHA-256.
An absent file disables masks. An empty or implausibly broad mask is treated as unavailable.
Both cases reduce the priority weight and appear in the dashboard. The published comparison used masks.

The check reads the original JSON, verifies frame order, compares every location against the
corresponding source fix and checks box counts against the observation log. It writes `summary.csv`.
The [comparison CSV](../results/reliability/india.csv) adds baseline values from `a1f80f3` on the same inputs.

| Drive | GPS matches | Raw boxes | Before / after tracks | Repeated surface tracks | Ranked / sampled segments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Faridabad | 180/180 | 119 | 59 / 63 | 1 | 1/14 |
| Gurugram | 58/60 | 34 | 32 / 31 | 1 | 1/6 |
| Chandigarh | 60/60 | 25 | 25 / 21 | 0 | 0/8 |
| Delhi | 60/60 | 36 | 29 / 29 | 3 | 2/6 |
| Panipat | 60/60 | 18 | 15 / 14 | 0 | 0/6 |

All 420 frames retained their baseline coordinates, classes, counts and image scores.
Gurugram seconds 58 and 59 stayed unmapped. The Faridabad fix at 180 s was outside the video window.
Of 232 observations, 15 met repeat criteria including ten markings, 137 were unverified,
73 were duplicates and seven were rejected. A track can still split or merge incorrectly.

### Visual spot checks

- **Faridabad, 60–62 s**. The same visible longitudinal feature moves toward the camera. Track S000026 contributes once in segment 8. At 155 s a rough patch is still visible. The final 9.57 m of segment 14 contains 52 frames and 58 boxes. The raw mean ranks it first. Its short span excludes it from priority.
- **Gurugram, 11–13 s**. The D40 box at the far right at 11 s has under 5% road overlap. A narrow seam near the lower edge at 12–13 s remains available as D01. A daylight seam can resemble a reflection.
- **Chandigarh, 22 s**. A box follows a lane marking. D44 stays in the marking count.
- **Delhi, 7 s**. The D20 box covers an overhead structure and is rejected. At 24–25 s the rough patch is visible but the precise crack class is uncertain. Inspect the road before acting on the ranking.
- **Panipat, 15 s**. D20 at 0.623 lacks a repeat. D44 at 0.344 is a possible reflection. The image score remains 3.524. At 55 s a weak D40 in darkness also stays unverified.

## GPS input and quality checks

```bash
python -m src.audit data/processed/gurugram/drive.mp4 data/raw/gps_tracks.json data/processed/gurugram-json --clip 000ebc57-d7e6-4e62-97a6-2cbc399724a1 --interval 1 --tolerance 0.05
```

The JSON reader accepts a clip dictionary or a list of fixes with `ts` in milliseconds and
`lat`, `lon` in degrees. For JSON, `--video-start` is seconds after the first valid fix.
For CSV use the [GPS clock convention](video_gps.md#use-a-real-recording).
Check a landmark near each end of the route. A constant offset or clock drift can still pass a time match.

- `gps_quality.json` records invalid readings, duplicate times, removed spikes, jumps, gaps, suppressed steps, time bounds, unmatched and interpolated frames. Conflicting positions at one timestamp stop the run.
- The conservative jump check uses 120 m/s plus a 10 m allowance. A single out-and-back spike is removed when its neighbours agree within the gap limit. Remaining jumps and gaps over three seconds split the route. Smaller errors can pass.
- A 5 m distance threshold suppresses stationary jitter while retaining original coordinates. Small bends may be underestimated. Distances start at the first valid fix of each leg.
- Nearest-fix matching is the default. Optional `--interpolate` estimates positions between fixes at most two seconds apart on the same leg, only within the nearest-fix tolerance. The signed `gps_delta_s` still refers to the nearest observation. No extrapolation is performed by interpolation.
- Integrated frame and score files carry SHA-256 image hashes. The independent report checks them when both inputs provide hashes. Older CSVs only support ID checks.

## Reading the output

The detector and six-class mapping remain unchanged. At a median sample spacing up to 0.5 s, per-class ByteTrack can use detections from 0.10 to 0.25 to maintain links. All reports and annotations use the original 0.25 cutoff. Slower sampling uses one-to-one matching in consecutive samples with the same class and leg, a maximum gap of two seconds, a maximum movement of 20 m, similar appearance and nearby boxes.

- `observations.csv` preserves every reported box, with coordinates, confidence, track ID, visibility, road overlap, status and reason. `hazards.csv` contains one representative per track. The map shows repeated surface evidence in red, review candidates in amber and markings in purple at **camera positions**. Duplicates and rejected boxes remain in the CSV and frame viewer.
- **Rejected** covers boxes outside the view, under 15% road overlap, intense glare or narrow night-time streaks touching the bottom edge. Masks and heuristics can reject real damage. **Unverified** covers isolated, stationary, weak, uncertain or unlocated evidence. **Duplicate** means another usable observation represents the track.
- **Confirmed** is an automated status. It requires at least two usable sightings, movement of at least 2 m from the representative, peak confidence of at least 0.40 (0.65 under poor visibility) and at least 50% road overlap when assessed. The best usable sighting determines the segment. D44 is excluded from surface priority.
- `audit.csv` and `segments.csv` retain the original image scores and segment means. The raw mean rank and track sum rank are diagnostic. Use **priority_rank** for inspection. Partial spans, fewer than five sampled tenths of a segment, or no confirmed surface evidence leave that rank blank. Equal priority scores share rank.
- Priority multiplies coverage (occupied distance bins divided by ten) by the sum of confirmed surface scores. Each score uses the original class weight times confidence, an area factor of 0.5 to 1 saturating at 2% of the image, a mask factor of 0.5 plus half the overlap (0.75 if unavailable), and a visibility factor of 1, 0.65 for low contrast or 0.55 for darkness. These are heuristics. Apparent area depends on perspective and does not measure physical size.
- `review_queue.csv` highlights difficult sightings for annotation. Independently check missed defects and clean frames too. Keep evaluation clips separate from training.

## Model experiment

Follow [weather setup](weather.md) to prepare the RDD2022 India archive, optional dependencies and four validation sets.

```bash
python -m src.weather all
python -m src.thresholds
python -m src.refine
```

The [threshold sweep](../results/reliability/thresholds.csv) samples interpolated validation curves at six confidence levels.
D20 F1 rose from 0.586 at 0.25 to 0.600 at 0.40 while recall fell from 0.611 to 0.496.
D40 F1 peaked at 0.25 among those tested. D10 had only six labelled instances and no true positive at the sampled thresholds.
Keep the common 0.25 cutoff pending more labels.

The [CPU pilot](../results/reliability/pilot.csv) trained the detection head for one epoch at 416 pixels on
320 training images including all D10 examples plus 180 simulated weather variants. It reused the
373 validation images per condition at 640 pixels. No test images were used. Results are mAP50.

| Condition | Baseline | Candidate |
| --- | ---: | ---: |
| Original | 42.50% | 42.48% |
| Simulated darkness | 36.28% | 34.55% |
| Simulated fog | 3.40% | 3.40% |
| Simulated rain | 2.61% | 2.60% |

The candidate regressed in darkness and did not meaningfully improve fog or rain.
The original checkpoint remains active. Local experiments write under `data/processed/refinement/`.

The [candidate list](../results/reliability/review_candidates.csv) identifies four crops in separate ThirdEye clips.
These came from inspecting predictions on every fifth frame of the other eight clips in the first shard.
They include a painted crossing and night-time streaks. They are unlabelled and excluded from the pilot.
For a subsequent experiment, copy the list locally and label only crops independently verified to contain
none of the six target classes as `verified_background` with reviewer notes. Leave uncertain examples blank.
Run `python -m src.refine --reviewed-negatives data/processed/reviewed.csv` to include only those approved crops.
Labelled real-night positives and independent field validation remain necessary.
