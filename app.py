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
st.caption("ROAD CONDITION AUDIT   /   YOLO11s   /   100 m segments")

with st.sidebar:
    st.header("Audit a drive")
    drives = {f"{city.title()} · India": base / city for city in ("chandigarh", "delhi")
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
        st.caption("See docs/video_gps.md to prepare the Chandigarh and Delhi samples.")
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
