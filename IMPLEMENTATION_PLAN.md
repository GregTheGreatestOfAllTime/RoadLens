# RoadLens implementation plan

**IIT Madras Road Safety Hackathon 2027** · Safer Speeds on Rural Roads and Highways

RoadLens turns dashcam footage and synchronised GPS data into a ranked list of roughly 100 m road segments for inspection. Reviewers can open a segment on a map, see the supporting frames and decide what needs attention.

**Minimum demo** — Process one GPS-linked road sequence, detect road damage, group repeated sightings and show a ranked list with map locations and visual evidence. Add lane analysis and visibility tests once this works. Use pretrained weights throughout.

**Verification, 18 December 2026:** 26 automated tests passed in the fresh Python 3.11 environment. The dashboard example uses scripted tracks. A generated AVI and GPS CSV exercised uploads and YOLO11s inference; controlled boxes exercised ByteTrack separately. Field accuracy remains unverified. See [run instructions](README.md).

## Phase 1 — Verify inputs and set up the project

- [x] Review the [official rules](https://coers.iitm.ac.in/road-safety-hackathon-2027/) and document [licence and attribution checks](docs/submission.md).
- [ ] Resolve remaining redistribution permissions and project licence.
- [x] Set up a Python environment with PyTorch, Ultralytics, OpenCV, Pandas, Streamlit and Folium. Record working versions.
- [x] Verify the existing YOLO11s checkpoint on CPU and match all six labels to `configs/classes.json`. Use it for the dashboard.
- [ ] Recover original train, validation and test IDs from experiment records. Current split files are placeholders.
- [ ] Select a small labelled Indian sample from [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) for detection checks.
- [ ] Find a continuous sequence covering several segments in [ThirdEyeLabs](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset). Verify frame timestamps against the GPS track. Use a geotagged [Mapillary](https://www.mapillary.com/app/) sequence if needed.
- [ ] Optional comparison: run the [RDD2022 YOLOv8s checkpoint](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main) (`yolov8s_seed0_best.pt`) on a few images. Verify the class mapping.

**Checkpoint** — A teammate can reproduce a detection and match a sample frame to its location.

## Phase 2 — Detect hazards

- [x] Extract frames with OpenCV and preserve their source timestamps.
- [x] Run the six-class detector. Export boxes, confidence and annotated evidence for each confirmed track.
- [x] Use [ByteTrack](https://docs.ultralytics.com/modes/track/) to group repeated sightings and count each track once. Verify controlled repeats and resets across frame gaps.
- [ ] Check for split or merged tracks on real footage.
- [x] Implement the optional [lane adapter](models/README.md) and verify unassessed, continuity and contrast behavior with synthetic masks.
- [ ] For marked roads, try [YOLOP](https://github.com/hustvl/YOLOP) with `End-to-end.pth` and OpenCV to estimate marking continuity and contrast. Use the [lane quality study](https://arxiv.org/abs/2610.28508) as a reference. Mark unclear or absent markings as unassessed.

**Checkpoint** — A short sequence produces a reviewable table of distinct defects with supporting images.

## Phase 3 — Map and rank segments

- [x] Match frames to GPS timestamps and flag gaps. Treat the camera position as an approximate defect location.
- [x] Accumulate distance and split into roughly 100 m segments. Assign a mapped track once using highest confidence as a proxy for clarity.
- [x] Rank comparable segments by distinct damage tracks. Show class counts, lane observations and incomplete coverage separately.
- [x] Compare count and weighted ranks on the [synthetic example](docs/scoring_methodology.md). Repeat on field data during manual review.

**Checkpoint** — A reviewer can trace the highest-ranked segment back to individual detections. The ranking indicates inspection priority, not predicted crash risk.

## Phase 4 — Integrate the dashboard

- [x] Accept video with a GPS track or a timestamped frame sequence in Streamlit.
- [x] Link a Folium route map to a ranked table with segment distance, defect counts, lane observations and evidence frames.
- [x] Show unmapped detections separately and export the segment table as CSV.
- [x] Include an interactive synthetic example and exercise upload and selection with Streamlit AppTest.

**Checkpoint** — A user can load a sequence, inspect the top segment and download the results without editing code.

## Phase 5 — Validate the results

- [x] Preserve the [historical metrics](results/validation_summary.json) and document missing split provenance.
- [x] Implement the [evaluation command](docs/validation.md), including one-to-one matching, seeded weather transformations, deltas and failure examples. Test on controlled inputs.

- [ ] Compare detections with labelled Indian images. Record sample size, confidence threshold, matching criteria, precision and recall by class. Disclose any possible overlap with training data.
- [ ] Manually review the demo route for double counting, GPS drift and missed hazards. Compare the top-ranked segments with a human review.
- [ ] Use [Albumentations](https://albumentations.ai/) to simulate darkness, fog and rain on the same images. Report changes separately from real-world performance.
- [ ] Save representative failures and explain where manual inspection is necessary.

**Checkpoint** — Every performance claim has a measurement, sample size and stated limitation.

## Phase 6 — Prepare the submission

- [x] Cover the eight idea points in [submission materials](docs/submission.md).
- [x] Cite MoRTH data via its official PIB release and compare [iRAP-BH](https://arxiv.org/abs/2211.04165) and [V-RoAst](https://arxiv.org/abs/2408.10872).
- [x] Write a README with setup instructions, sample inputs, model sources, credits and limitations. Test installation and app in a new virtual environment.
- [x] Draft the timed demo script and eight-slide pitch outline.
- [ ] Record a demo of at most two minutes showing the route, detections, ranked segments and evidence. Prepare the pitch deck if time permits.
- [ ] Check all submission links and permissions, then submit and save the confirmation.

**Checkpoint** — The submission is confirmed and reviewers can reproduce the demo.
