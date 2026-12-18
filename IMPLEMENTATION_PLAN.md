# RoadLens implementation plan

**IIT Madras Road Safety Hackathon 2027** · Safer Speeds on Rural Roads and Highways

RoadLens turns dashcam footage and synchronised GPS data into a ranked list of roughly 100 m road segments for inspection. Reviewers can open a segment on a map, see the supporting frames and decide what needs attention.

**Minimum demo** — Process one GPS-linked road sequence, detect road damage, group repeated sightings and show a ranked list with map locations and visual evidence. Add lane analysis and visibility tests once this works. Use pretrained weights throughout.

## Phase 1 — Verify inputs and set up the project

- [ ] Check the [official rules](https://coers.iitm.ac.in/road-safety-hackathon-2027/), data licences and attribution requirements.
- [x] Set up the Python environment and [record working versions](docs/HANDOFF.md).
- [x] Recover the 373-image Indian validation split from [RDD2022](https://doi.org/10.6084/m9.figshare.21431547.v1) and reproduce the baseline.
- [x] Reconstruct the [Chandigarh, Delhi and Panipat sequences](docs/video_gps.md#indian-road-samples) and match the supplied GPS rows assuming aligned starts.
- [x] Run the repository's YOLO11s checkpoint and verify the six-class mapping.

**Checkpoint** — A teammate can reproduce a detection and match a sample frame to its location.

## Phase 2 — Detect hazards

- [x] Extract frames with PyAV and preserve presentation timestamps relative to the first frame.
- [x] Detect damage and save annotated frames, counts and peak track confidence.
- [x] Use ByteTrack to group repeated sightings by class. Field checks for split tracks remain in Phase 5.
- [ ] For marked roads, try [YOLOP](https://github.com/hustvl/YOLOP) with `End-to-end.pth` and OpenCV to estimate marking continuity and contrast. Use the [lane quality study](https://arxiv.org/abs/2610.28508) as a reference. Mark unclear or absent markings as unassessed.

**Checkpoint** — A short sequence produces a reviewable table of distinct defects with supporting images.

## Phase 3 — Map and rank segments

- [x] Match frames to GPS timestamps and flag gaps. Treat the camera position as an approximate defect location.
- [x] Split the route into roughly 100 m segments and assign each mapped track using its highest-confidence observation.
- [x] Rank by mean frame score and summed track score. Flag partial segments.
- [ ] Document any added severity weights and check whether changing them alters the top priorities.

**Checkpoint** — A reviewer can trace the highest-ranked segment back to individual detections. The ranking indicates inspection priority, not predicted crash risk.

## Phase 4 — Integrate the dashboard

- [x] Accept a video and GPS CSV in Streamlit.
- [x] Show a Folium route map, ranked table, segment coverage and annotated evidence frames.
- [x] Show unmatched frames separately and export the segment table as CSV.

**Checkpoint** — A user can load a sequence, inspect the top segment and download the results without editing code.

## Phase 5 — Validate the results

- [x] Compare detections with 373 labelled Indian images. Report overall precision and recall and per-class average precision.
- [ ] Manually review the demo route for double counting, GPS drift and missed hazards. Compare the top-ranked segments with a human review.
- [x] Use [Albumentations](https://albumentations.ai/) to simulate darkness, fog and rain on the same images. Report changes separately from real-world performance.
- [x] Document the [Panipat nighttime review](docs/video_gps.md#panipat-night-review) and flag uncertain observations.
- [ ] Evaluate false-positive filtering on independently reviewed Indian footage, including missed detections and changes in segment ranking.

**Checkpoint** — Every performance claim has a measurement, sample size and stated limitation.

## Phase 6 — Prepare the submission

- [ ] Cover the eight idea points — theme, problem, road users and location, solution, novelty, safety impact, evidence and feasibility.
- [ ] Cite [MoRTH road accident data](https://morth.nic.in/sites/default/files/RA_2022_30_Oct.pdf) and compare the approach with [iRAP-BH](https://arxiv.org/abs/2211.04165) and [V-RoAst](https://arxiv.org/abs/2408.10872).
- [ ] Write a README with setup instructions, sample inputs, model sources, credits and known limitations. Test it in a clean environment.
- [ ] Record a demo of at most two minutes showing the route, detections, ranked segments and evidence. Prepare the pitch deck if time permits.
- [ ] Check all submission links and permissions, then submit and save the confirmation.

**Checkpoint** — The submission is confirmed and reviewers can reproduce the demo.
