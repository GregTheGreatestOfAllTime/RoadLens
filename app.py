"""Local RoadLens dashboard. Run with streamlit run app.py."""
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd
import streamlit as st

from src.audit import ROOT, run
from src.video_gps import timestamp

st.set_page_config(page_title="RoadLens · Route audit", layout="wide")
base = ROOT / "data/processed"
st.title("RoadLens")
st.caption("ROAD CONDITION AUDIT   /   YOLO11s   /   INDIA")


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

with st.sidebar:
    st.header("Audit a drive")
    drives = {f"{city.title()} · India": base / city for city in ("chandigarh", "delhi", "panipat")
              if all((base / city / file).is_file() for file in ("drive.mp4", "gps.csv"))}
    mode = st.radio("Input", [*drives, "Upload files"])
    upload = mode == "Upload files"
    if upload:
        clip = st.file_uploader("Dashcam video", type=["mp4", "mov", "avi", "mkv"])
        fixes = st.file_uploader("GPS track", type=["csv"])
        st.caption("Required columns: timestamp, latitude, longitude")
        start = st.text_input("GPS clock at video start", "0", help="Seconds or ISO 8601 with timezone")
        interval = st.number_input("Sample every (seconds)", .05, 60., .25, .05)
        tolerance = st.number_input("Maximum GPS mismatch (seconds)", 0., 30., .75, .05)
    else:
        start, interval, tolerance = "0", 1., .05
        st.caption("60 Indian dashcam frames at 1 fps with recorded GPS. First frame aligned to first fix.")
        st.caption("[ThirdEye Labs](https://huggingface.co/datasets/addu1209/indian-road-dataset) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · reconstructed MP4")
    st.caption("Runs stay in data/processed. The map loads online tiles for the route area.")
    submit = st.button("Run audit", type="primary", width="stretch",
                       disabled=upload and (clip is None or fixes is None))

if submit:
    st.session_state.pop("result", None)
    try:
        offset = timestamp(start)
        base.mkdir(parents=True, exist_ok=True)
        out = Path(mkdtemp(prefix="audit-", dir=base))
        if upload:
            video = out / ("input" + Path(clip.name).suffix.lower())
            gps = out / "gps.csv"
            video.write_bytes(clip.getbuffer())
            gps.write_bytes(fixes.getbuffer())
        else:
            video = drives[mode] / "drive.mp4"
            gps = video.with_name("gps.csv")
        progress = st.progress(0, text="Extracting frames and matching GPS")
        run(video, gps, out, interval, offset, tolerance, False,
            lambda p: progress.progress(p, text=f"Scoring frames · {p:.0%}"))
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
        st.caption("See docs/video_gps.md to prepare the Chandigarh, Delhi and Panipat samples.")
    st.stop()

out, source = st.session_state.result
frames = pd.read_csv(out / "audit.csv")
segments = pd.read_csv(out / "segments.csv")
hazards = pd.read_csv(out / "hazards.csv")
matched = frames.segment_id.notna().sum()
st.subheader(source)
if source in drives:
    st.caption("ThirdEye Labs · CC BY 4.0 · Reconstructed 1 fps sequence with recorded GPS. Model predictions require review.")
cols = st.columns(4)
cols[0].metric("GPS matches", f"{matched} / {len(frames)}")
cols[1].metric("Segments", len(segments))
cols[2].metric("Box observations", int(frames.total_detections.sum()))
cols[3].metric("Mapped tracks", int(hazards.segment_id.notna().sum()))
if matched < len(frames):
    st.warning(f"{len(frames) - matched} frames excluded from ranking. Check timestamps and GPS coverage.")
if matched:
    left, right = st.columns([5, 6])
    with left:
        st.markdown("**Route and observations**")
        st.iframe(out / "map.html", height=370)
    with right:
        st.markdown("**Inspection priorities**")
        by_track = st.toggle("Rank by strongest sighting per track", value=True)
        rank = "track_rank" if by_track else "rank"
        order = segments.sort_values(rank)
        st.dataframe(order[[rank, "segment_id", "route_span_m", "frame_count", "track_count", "track_score",
                            "segment_damage_score"]].rename(columns={
            rank: "Rank", "segment_id": "Segment", "route_span_m": "Span (m)", "frame_count": "Frames",
            "track_count": "Tracks", "track_score": "Track sum", "segment_damage_score": "Frame mean"
        }).round(3), hide_index=True, width="stretch")
        if order.partial.any():
            st.warning("Partial segments present. Check the route span before comparing scores.")
        st.caption("Track sum counts each track once at peak confidence. Frame mean includes clean frames. Short segments can change rank sharply.")
    choices = list(order.segment_id)
else:
    choices = []
if matched < len(frames):
    choices.append("Unmatched")
st.subheader("Review evidence")
selection = st.selectbox("Segment", choices, key=str(out))
subset = frames[frames.segment_id.fillna("Unmatched") == selection].sort_values(
    "image_damage_score", ascending=False)
frame = st.selectbox("Frame · highest score first", list(subset.frame_id),
                     key=f"{out}-{selection}")
row = subset[subset.frame_id == frame].iloc[0]
st.caption(f"{row.video_timestamp_s:.3f} s  ·  {row.total_detections} detections  ·  score {row.image_damage_score:.3f}")
st.image(str(out / "annotated" / (frame + ".jpg")), width=800)
st.subheader("Export results")
files = ["audit.csv", "segments.csv", "hazards.csv", "map.html"]
for column, file in zip(st.columns(4), files):
    if (out / file).exists():
        column.download_button(file, (out / file).read_bytes(), file_name=file,
                               mime="text/csv" if file.endswith("csv") else "text/html")
st.caption(f"Local run · {out.name}")
