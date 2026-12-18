# RoadLens implementation plan

**IIT Madras Road Safety Hackathon 2027** · Safer Speeds on Rural Roads and Highways

RoadLens turns dashcam footage and synchronised GPS data into a ranked list of roughly 100 m road segments for inspection. Reviewers can open a segment on a map, see the supporting frames and decide what needs attention.

**Minimum demo** — Process one GPS-linked road sequence, detect road damage, group repeated sightings and show a ranked list with map locations and visual evidence. Add lane analysis and visibility tests once this works. Use pretrained weights throughout.

## Phase 1 — Verify inputs and set up the project

- [ ] Check the [official rules](https://coers.iitm.ac.in/road-safety-hackathon-2027/), data licences and attribution requirements.
- [ ] Set up a Python environment with PyTorch, Ultralytics, OpenCV, Pandas, Streamlit and Folium. Record working versions.
- [ ] Select a small labelled Indian sample from [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) for detection checks.
- [ ] Find a continuous sequence covering several segments in [ThirdEyeLabs](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset). Verify frame timestamps against the GPS track. Use a geotagged [Mapillary](https://www.mapillary.com/app/) sequence if needed.
- [ ] Run the [RDD2022 YOLOv8s checkpoint](https://huggingface.co/SreekarAditya/yolo-rdd2022-benchmark/tree/main) (`yolov8s_seed0_best.pt`) on a few images. Verify the class mapping.

**Checkpoint** — A teammate can reproduce a detection and match a sample frame to its location.

## Phase 2 — Detect hazards

- [ ] Extract frames with OpenCV and preserve their source timestamps.
- [ ] Detect potholes and longitudinal, transverse and alligator cracks. Save bounding boxes, confidence scores and annotated frames.
- [ ] Use [ByteTrack](https://docs.ultralytics.com/modes/track/) to group repeated sightings. Check for split tracks and count each defect once.
- [ ] For marked roads, try [YOLOP](https://github.com/hustvl/YOLOP) with `End-to-end.pth` and OpenCV to estimate marking continuity and contrast. Use the [lane quality study](https://arxiv.org/abs/2610.28508) as a reference. Mark unclear or absent markings as unassessed.

**Checkpoint** — A short sequence produces a reviewable table of distinct defects with supporting images.

## Phase 3 — Map and rank segments

- [ ] Match frames to GPS timestamps and flag gaps. Treat the camera position as an approximate defect location.
- [ ] Accumulate distance along the route and split it into roughly 100 m segments. Assign each track to one segment using its clearest frame.
- [ ] Start by ranking comparable segments by distinct defect count. Show counts by class and lane observations separately. Flag incomplete coverage for review.
- [ ] Document any added severity weights and check whether changing them alters the top priorities.

**Checkpoint** — A reviewer can trace the highest-ranked segment back to individual detections. The ranking indicates inspection priority, not predicted crash risk.

## Phase 4 — Integrate the dashboard

- [ ] Accept video with a GPS track or a timestamped frame sequence in Streamlit.
- [ ] Link a Folium route map to a ranked table with segment distance, defect counts, lane observations and evidence frames.
- [ ] Show unmapped detections separately and export the segment table as CSV.

**Checkpoint** — A user can load a sequence, inspect the top segment and download the results without editing code.

## Phase 5 — Validate the results

- [ ] Compare detections with labelled Indian images. Record sample size, confidence threshold, matching criteria, precision and recall by class. Disclose any possible overlap with training data.
- [ ] Manually review the demo route for double counting, GPS drift and missed hazards. Compare the top-ranked segments with a human review.
- [ ] Use [Albumentations](https://albumentations.ai/) to simulate darkness, fog and rain on the same images. Report changes separately from real-world performance.
- [ ] Save representative failures and explain where manual inspection is necessary.

**Checkpoint** — Every performance claim has a measurement, sample size and stated limitation.

## Phase 6 — Prepare the submission

- [ ] Cover the eight idea points — theme, problem, road users and location, solution, novelty, safety impact, evidence and feasibility.
- [ ] Cite [MoRTH road accident data](https://morth.nic.in/sites/default/files/RA_2022_30_Oct.pdf) and compare the approach with [iRAP-BH](https://arxiv.org/abs/2211.04165) and [V-RoAst](https://arxiv.org/abs/2408.10872).
- [ ] Write a README with setup instructions, sample inputs, model sources, credits and known limitations. Test it in a clean environment.
- [ ] Record a demo of at most two minutes showing the route, detections, ranked segments and evidence. Prepare the pitch deck if time permits.
- [ ] Check all submission links and permissions, then submit and save the confirmation.

**Checkpoint** — The submission is confirmed and reviewers can reproduce the demo.
