# RoadLens team handoff

**Next milestone** — Record one Indian road with a separate GPS log, verify alignment against visible landmarks and compare the ranked segments with an independent human review.

## Get a working checkout

The GPS work is on `feature/india-reliability`. For a fresh checkout, install Git LFS and Python 3.11, then run the following in PowerShell.

```powershell
git lfs install
git clone --branch feature/india-reliability https://github.com/GregTheGreatestOfAllTime/RoadLens.git
cd RoadLens
git lfs pull
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

With an existing checkout, save local edits, run `git fetch origin`, switch to the GPS branch and run `git pull --ff-only`. Start your changes on a new branch from that point. On macOS or Linux use `python3.11` and `.venv/bin/python`.

The tests cover timing, matching, tracking, ranking, the recovered split and weather results. They do not load the trained checkpoint. The transform test skips when optional weather packages are absent. The actual `models/best.pt` file is 19,182,042 bytes. If it is a small text pointer, check Git LFS before running inference.

The current Windows environment uses PyAV 18.1.1, PyTorch 2.12.0, Ultralytics 8.4.246, OpenCV 5.1.0.95, pandas 3.0.3, Streamlit 1.63.0 and Folium 0.20.0. These are observed versions, not a lockfile.

## Reproduce the demo

Follow [Indian road samples](video_gps.md#indian-road-samples) for the two downloads and conversion command. Refresh the dashboard after conversion. Until the data is present, only file upload appears. The built-in samples use real GPS and reconstructed one-frame-per-second videos with the first frame aligned to the first fix.

Run `python -m examples.fetch_mask` for the [road mask and evaluation setup](reliability.md).

1. Select Chandigarh and run the audit. Expect 60 matched frames and eight segments, including a short final segment. Delhi has 60 matches and six segments.
2. Check that Chandigarh shows insufficient evidence. Select Faridabad and inspect segment 8 at 60, 61 and 62 seconds. All three D00 boxes share a track.
3. Export the CSVs. Follow a `track_id` in `hazards.csv` to its representative `frame_id` in `audit.csv`, then use `segment_id` to find its `priority_rank` in `segments.csv`.
4. Rebuild the samples with `python examples/india_drives.py` if Panipat is missing. Review the [nighttime case](video_gps.md#panipat-night-review) before changing filtering rules. Compare false alarms and missed defects on independently reviewed clips.

For a lightweight check without downloading footage, use the [synthetic timing fixture](video_gps.md#check-synchronisation-before-inference). Never report its coordinates as field results.

## Where to make changes

| Task | Entry point | What to preserve |
| --- | --- | --- |
| Video clocks and GPS | [video_gps.py](../src/video_gps.py) | Unmatched frames retain their timestamps and blank coordinates. |
| Detection and tracking | [audit.py](../src/audit.py) | Consult the team before changing the checkpoint or six-class mapping. |
| Image scores | [scoring.py](../src/scoring.py) | Both inference paths use the same confidence-weighted formula. |
| Ranking and maps | [segment_report.py](../src/segment_report.py) and `summarize` in `audit.py` | Preserve frame means and track sums as separate measures. |
| Dashboard | [app.py](../app.py) | Check both upload and demo paths, including missing GPS. |

## First independent field check

1. Pick a short Indian route with visible landmarks and both damaged and intact pavement. Set up a fixed forward-facing camera while parked. Have a passenger handle the equipment.
2. Log one GPS fix per second. Record the GPS clock at video start. Keep original files in `data/raw/`. Use the [CSV format and time examples](video_gps.md#use-a-real-recording). The dashboard accepts CSV, not GPX or SRT.
3. Before looking at predictions, review the footage and record visible defects and the sections you would inspect first. Copy [field_review.csv](field_review.csv) into your local run folder and use one row per reviewed event. Include missed defects and clean stretches.
4. Upload the files. Start with a 0.25 s sample interval and 0.75 s tolerance. Check landmarks near both ends of the route. A high match count alone cannot detect a wrong start time.
5. Compare rankings over complete segments. Record false alarms, missed hazards and split tracks. Separate partial segments and unmatched frames. Keep recordings, coordinates, maps and annotated images local unless cleared for sharing.

## Work available now

| Priority | Deliverable | Ready for review when |
| --- | --- | --- |
| 1 | Indian field validation | A reviewer can trace the human ranking and model ranking to the same route and time range. |
| 2 | Duplicate and coverage checks | Document one repeated sighting and one boundary case with timestamps, track IDs and expected counts. |
| 3 | Visibility field check | Review the [simulated weather results](weather.md) and independently label a real Indian low-visibility recording. Report field results separately. |
| 4 | Submission evidence | Prepare the eight idea points and a two-minute demo. Include limitations and dataset credits. |

The [baseline metrics](../results/validation_summary.json) cover 373 validation images. Keep them separate from GPS match counts and field accuracy. The five built-in routes do not establish rural performance or crash-risk reduction.
