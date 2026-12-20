"""Local RoadLens dashboard. Run with streamlit run app.py."""
import json
import os
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="RoadLens · Route audit", layout="wide")
base = ROOT / "data/processed"
st.title("RoadLens")


def show_weather():
    folder = ROOT / "results/weather"
    if not (folder / "comparison.png").exists():
        st.info("Run the weather evaluation described in docs/weather.md to generate the report.")
        return
    summary = pd.read_csv(folder / "summary.csv").set_index("condition")
    classes = pd.read_csv(folder / "by_class.csv")
    st.subheader("Visibility and detection performance")
    st.write("The same 373 Indian validation images were evaluated in four conditions. "
             "Darkness, rain and fog are simulations. Field performance may differ.")
    for col, (name, row) in zip(st.columns(len(summary)), summary.iterrows()):
        col.metric(name.title() + " · mAP50", f"{row.mAP50:.2%}",
                   None if name == "normal" else f"{row.delta_mAP50_pp:+.2f} pp")
    st.caption("Changes are percentage points relative to the original images. Higher scores are better.")
    st.warning("Under simulated fog and rain the detector missed many labelled defects. "
               "Review low-visibility footage before interpreting a low score as a clear road.")
    overall, details, examples = st.tabs(["Overall results", "By damage class", "Detection examples"])
    with overall:
        st.image(str(folder / "comparison.png"), width="stretch")
        st.dataframe(summary[["precision", "recall", "mAP50", "mAP50_95"]].style.format("{:.2%}"))
        st.caption("Precision and recall use the validation F1 operating point for each run. "
                   "They can change with the confidence threshold.")
    with details:
        wide = classes.pivot(index="label", columns="condition", values="mAP50")[summary.index]
        wide.insert(0, "Boxes", classes[classes.condition == "normal"].set_index("label").instances)
        st.write("Average precision at 50% intersection over union")
        st.dataframe(wide.style.format({c: "{:.2%}" for c in summary.index}))
        st.caption("D10 has only six labelled boxes and D01 has ten. Estimates for these classes are especially uncertain.")
    with examples:
        paths = sorted((base / "weather/examples").glob("D*.jpg"))
        if paths:
            path = st.selectbox("First validation image containing the selected label", paths,
                                format_func=lambda p: p.stem)
            st.image(str(path), width="stretch")
            st.caption("Boxes are predictions at confidence ≥ 0.25. One example can contain several classes.")
        else:
            st.info("Detection images stay local. Follow docs/weather.md to generate them from RDD2022 India.")
    for col, file in zip(st.columns(2), ["summary.csv", "by_class.csv"]):
        col.download_button("Download " + file, (folder / file).read_bytes(), file, mime="text/csv")


if st.sidebar.toggle("Weather evaluation"):
    show_weather()
    st.stop()

if st.sidebar.toggle("Inspection dashboard", value=os.getenv("ROADLENS_DASHBOARD") == "1"):
    from src.inspections.dashboard import show

    show()
    st.stop()

st.caption("ROAD CONDITION AUDIT   /   INDIA")
with st.sidebar:
    st.header("Audit a drive")
    drives = {f"{city.title()} · India": base / city for city in ("faridabad", "gurugram", "chandigarh", "delhi", "panipat")
              if all((base / city / file).is_file() for file in ("drive.mp4", "gps.csv"))}
    mode = st.radio("Input", [*drives, "Upload files"])
    upload = mode == "Upload files"
    clip_id = None
    interpolate = False
    if upload:
        clip = st.file_uploader("Dashcam video", type=["mp4", "mov", "avi", "mkv"])
        fixes = st.file_uploader("GPS track", type=["csv", "json"])
        if fixes and fixes.name.lower().endswith(".json"):
            clip_id = st.text_input("ThirdEye clip ID")
            st.caption("Enter the video start in seconds relative to the first GPS fix.")
        else:
            st.caption("CSV columns · timestamp, latitude, longitude")
        interpolate = st.checkbox("Interpolate short gaps within tolerance")
        start = st.text_input("GPS clock at video start", "0", help="Seconds or ISO 8601 with timezone")
        interval = st.number_input("Sample every (seconds)", .05, 60., .25, .05)
        tolerance = st.number_input("Maximum GPS mismatch (seconds)", 0., 30., .75, .05)
    else:
        start, interval, tolerance = "0", 1., .05
        st.caption("Indian dashcam frames at 1 fps with recorded GPS. First frame aligned to first fix.")
        st.caption("[ThirdEye Labs](https://huggingface.co/datasets/thirdeyelabs/indian-road-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · reconstructed MP4")
    st.caption("Runs stay in data/processed. The map loads online tiles for the route area.")
    submit = st.button("Run audit", type="primary", width="stretch",
                       disabled=upload and (clip is None or fixes is None))

signature = (mode, start, interval, tolerance, clip_id, interpolate,
             tuple(getattr(f, "file_id", None) for f in (clip, fixes)) if upload else ())
if st.session_state.get("inputs") != signature:
    st.session_state.pop("result", None)
    st.session_state.inputs = signature

if submit:
    st.session_state.pop("result", None)
    try:
        from src.audit import run
        from src.video_gps import timestamp

        offset = timestamp(start)
        base.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="audit-", dir=base))
        if upload:
            video = out / ("input" + Path(clip.name).suffix.lower())
            gps = out / ("gps" + Path(fixes.name).suffix.lower())
            video.write_bytes(clip.getbuffer())
            gps.write_bytes(fixes.getbuffer())
        else:
            video = drives[mode] / "drive.mp4"
            gps = video.with_name("gps.csv")
        progress = st.progress(0, text="Extracting frames and matching GPS")
        run(video, gps, out, interval, offset, tolerance, False,
            lambda p: progress.progress(p, text=f"Scoring frames · {p:.0%}"),
            clip=clip_id, interpolate=interpolate)
        progress.empty()
        st.session_state.result = (out, mode if not upload else clip.name)
    except Exception as exc:
        st.error(f"Audit stopped. {exc}")
        st.stop()

if "result" not in st.session_state:
    st.subheader("From dashcam footage to inspection priorities")
    st.write("Choose a video and a GPS track in the sidebar, then run the audit.")
    st.code("timestamp,latitude,longitude\n0.10,12.98000,80.23000\n1.10,12.98019,80.23000", language="csv")
    if not drives:
        st.caption("See docs/video_gps.md to prepare the five Indian samples.")
    st.stop()

out, source = st.session_state.result
frames = pd.read_csv(out / "audit.csv")
segments = pd.read_csv(out / "segments.csv")
hazards = pd.read_csv(out / "hazards.csv")
observations = pd.read_csv(out / "observations.csv")
quality = json.loads((out / "gps_quality.json").read_text())
matched = frames.segment_id.notna().sum()
st.subheader(source)
if source in drives:
    st.caption("ThirdEye Labs · CC BY 4.0 · Reconstructed 1 fps sequence with recorded GPS. Model predictions require review.")
cols = st.columns(4)
cols[0].metric("GPS matches", f"{matched} / {len(frames)}")
cols[1].metric("Segments", len(segments))
cols[2].metric("Box observations", int(frames.total_detections.sum()))
cols[3].metric("Confirmed surface tracks", int((hazards.surface_score > 0).sum()))
st.caption("Confirmed means repeated model evidence while moving. A reviewer must verify the defect. "
           "Markings (D44) are reported separately from surface damage.")
if frames.mask_status.isin(["disabled", "unavailable"]).any():
    st.warning("Road mask unavailable for some frames. See docs/reliability.md for setup.")
if (frames.visibility != "normal").any():
    st.warning("Some frames have poor visibility. Low scores can reflect missed damage.")
with st.expander("GPS and tracking diagnostics"):
    st.json(quality)
    st.write("Observation counts by class and review status")
    st.dataframe(pd.crosstab(observations.class_name, observations.status))
    st.caption("Check the start offset against a known landmark. Time overlap alone cannot verify alignment.")
if matched < len(frames):
    st.warning(f"{len(frames) - matched} frames excluded from ranking. Check timestamps and GPS coverage.")
if matched:
    left, right = st.columns([5, 6])
    with left:
        st.markdown("**Route and observations**")
        st.iframe(out / "map.html", height=370)
    with right:
        st.markdown("**Inspection priorities**")
        order = segments.sort_values(["priority_rank", "priority_score"], ascending=[True, False])
        if order.priority_rank.isna().all():
            st.info("Insufficient evidence to rank any segment. Review individual sightings below.")
        st.dataframe(order[["priority_rank", "segment_id", "priority_score", "confirmed_surface",
                            "coverage", "route_span_m", "evidence"]].rename(columns={
            "priority_rank": "Rank", "segment_id": "Segment", "route_span_m": "Span (m)",
            "confirmed_surface": "Surface tracks", "priority_score": "Priority",
            "coverage": "Coverage", "evidence": "Evidence"
        }).round(3), hide_index=True, width="stretch")
        st.caption("Ranking requires a full segment, samples in at least five of ten distance bins "
                   "and confirmed surface evidence. Scores are screening estimates.")
        with st.expander("Legacy scores and marking counts"):
            st.dataframe(order[["segment_id", "frame_count", "track_count", "track_score",
                                "marking_tracks", "segment_damage_score"]].round(3), hide_index=True)
    choices = list(order.segment_id)
else:
    choices = []
if matched < len(frames):
    choices.append("Unmatched")
st.subheader("Review evidence")
selection = st.selectbox("Segment", choices, key=str(out))
subset = frames[frames.segment_id.fillna("Unmatched") == selection].sort_values(
    "image_damage_score", ascending=False)
segment_boxes = observations[observations.frame_id.isin(subset.frame_id)]
status = st.radio("Show observations", ["All", *sorted(segment_boxes.status.unique())], horizontal=True,
                  key=f"filter-{out}-{selection}")
if status != "All":
    subset = subset[subset.frame_id.isin(segment_boxes[segment_boxes.status == status].frame_id)]
frame = st.selectbox("Frame · highest score first", list(subset.frame_id),
                     key=f"{out}-{selection}")
row = subset[subset.frame_id == frame].iloc[0]
st.caption(f"{row.video_timestamp_s:.3f} s  ·  {row.total_detections} detections  ·  score {row.image_damage_score:.3f}")
st.image(str(out / "annotated" / (frame + ".jpg")), width=800)
details = observations[observations.frame_id == frame]
if len(details):
    st.dataframe(details[["track_id", "class_name", "confidence", "status", "reason",
                          "road_fraction", "visibility", "tracker"]].round(3), hide_index=True)
    with st.expander("Follow sightings across frames"):
        st.dataframe(observations[observations.track_id.isin(details.track_id)][[
            "track_id", "frame_id", "time_s", "segment_id", "confidence", "status", "reason"
        ]].round(3), hide_index=True)
st.subheader("Export results")
files = ["audit.csv", "segments.csv", "hazards.csv", "observations.csv", "review_queue.csv", "gps_quality.json", "map.html"]
for column, file in zip(st.columns(len(files)), files):
    if (out / file).exists():
        column.download_button(file, (out / file).read_bytes(), file_name=file,
                               mime={"csv": "text/csv", "html": "text/html", "json": "application/json"}[file.split(".")[-1]])
st.caption(f"Local run · {out.name}")
