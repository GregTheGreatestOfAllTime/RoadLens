"""Streamlit client for the RoadLens REST service."""
import os
from io import BytesIO

import folium
import pandas as pd
import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError
from streamlit_folium import st_folium

API = os.getenv("ROADLENS_API", "http://127.0.0.1:8000/api/v1").rstrip("/")
LABELS = {"D00": "Longitudinal crack", "D01": "Construction joint", "D10": "Transverse crack",
          "D20": "Alligator crack", "D40": "Pothole", "D44": "White-line wear"}
COLORS = {"D00": "#1377ba", "D01": "#8b5ccc", "D10": "#c07217",
          "D20": "#dc5234", "D40": "#ba2154", "D44": "#008573"}


def get(path, **params):
    response = requests.get(f"{API}/{path}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


def route_map(segments, rows, key):
    chart = folium.Map(tiles="OpenStreetMap", control_scale=True, prefer_canvas=True)
    for segment in segments:
        folium.PolyLine(segment["route"], color="#304b65", weight=5, opacity=.75,
                        tooltip=f"{segment['segment_id']} · {segment['priority']}").add_to(chart)
    for row in rows:
        code = row["class_name"]
        tooltip = f"{row['detection_id']} · {code} · {row['confidence']:.0%}"
        folium.CircleMarker([row["latitude"], row["longitude"]], radius=8,
                            color="white", weight=2, fill=True, fill_opacity=1,
                            fill_color=COLORS[code], tooltip=tooltip).add_to(chart)
    chart.fit_bounds(chart.get_bounds(), padding=(25, 25), max_zoom=18)
    event = st_folium(chart, height=388, use_container_width=True, key="map-" + key,
                      returned_objects=["last_object_clicked_tooltip", "last_object_clicked_count"])
    return event or {}


def show_defect(row_id, segment):
    item = get("detections/" + row_id)
    code = item["class_name"]
    st.markdown(f"**{code} · {LABELS[code]}**")
    if item["evidence_path"]:
        try:
            photo = requests.get(f"{API}/detections/{row_id}/evidence", timeout=10)
            photo.raise_for_status()
            st.image(Image.open(BytesIO(photo.content)), width="stretch")
        except (requests.RequestException, UnidentifiedImageError, OSError):
            st.warning("Evidence file unavailable. The observation is still saved.")
    else:
        st.info("No evidence image attached.")
    left, right = st.columns(2)
    left.metric("Confidence", f"{item['confidence']:.1%}")
    right.metric("Priority", segment["priority"])
    st.caption(f"{item['segment_id']}  ·  {item['distance_m']:.1f} m along drive  ·  "
               f"{item['video_timestamp_s']:.2f} s")
    st.caption(f"GPS  {item['latitude']:.6f}, {item['longitude']:.6f}")
    with st.expander("Frame and bounding box"):
        st.json({k: item[k] for k in ("frame_id", "track_id", "bbox_xyxy", "evidence_path")})


def render():
    drives = get("drives")
    st.sidebar.divider()
    st.sidebar.subheader("Inspection filters")
    if st.sidebar.button("Refresh data", width="stretch"):
        st.session_state.pop("map_event", None)
    if not drives:
        st.info("No drives yet. Add a drive through the API or run the sample in the README.")
        return
    names = {drive["drive_id"]: drive["name"] for drive in drives}
    drive_id = st.sidebar.selectbox("Inspection drive", [None, *names],
                                    format_func=lambda k: names.get(k, "All drives"))
    code = st.sidebar.selectbox("Defect class", [None, *LABELS],
                                format_func=lambda k: f"{k} · {LABELS[k]}" if k else "All classes")
    filters = dict(drive_id=drive_id, class_name=code)
    key = f"{drive_id}-{code}"
    stats = get("stats", **filters)
    rows = get("detections", **filters)
    segments = get("segments", **filters)
    by_segment = {s["segment_id"]: s for s in segments}
    mock = any(d["is_mock"] and drive_id in (None, d["drive_id"]) for d in drives)
    if mock:
        st.sidebar.info("Includes mock drives in Chennai. Sample coordinates and illustrations are synthetic.")
    st.sidebar.caption("Map tiles are loaded online. Class filters recalculate scores for the selected defects.")
    st.caption("INSPECTION OVERVIEW   /   " + ("SAMPLE DATA" if mock else "RECORDED DRIVES"))
    cols = st.columns(4)
    for col, (name, value) in zip(cols, [
            ("Distance", f"{stats['distance_m']/1000:.2f} km"), ("Observations", stats["observations"]),
            ("Distinct defects", stats["defects"]), ("High priority", stats["high_priority"])]):
        col.metric(name, value, border=True)
    left, right = st.columns([1.8, 1], gap="medium")
    with left:
        st.subheader("Defect map")
        event = route_map(segments, rows, key)
        st.markdown(" &nbsp; ".join(
            f'<span style="color:{COLORS[c]}">●</span> {c}' for c in LABELS), unsafe_allow_html=True)
        st.caption("Click a marker to inspect its evidence. The line follows the drive.")
    with right:
        st.subheader("Defect evidence")
        choices = {r["detection_id"]: r for r in rows}
        if choices:
            label = event.get("last_object_clicked_tooltip") or ""
            clicked = label.split(" · ")[0].strip()
            token = (key, label, event.get("last_object_clicked_count"))
            widget = "observation-" + key
            if token != st.session_state.get("map_event"):
                st.session_state.map_event = token
                if clicked in choices:
                    st.session_state[widget] = clicked
            selected = st.selectbox("Observation", list(choices), key=widget,
                                    format_func=lambda k: f"{k}  ·  {choices[k]['class_name']}",
                                    label_visibility="collapsed")
            show_defect(selected, by_segment[choices[selected]["segment_id"]])
        else:
            st.info("No matching defects. Try another class or drive.")
    st.divider()
    table, chart = st.columns([1.8, 1], gap="medium")
    with table:
        st.subheader("Inspection priorities")
        st.caption("Select a row for segment details. Partial segments are flagged for review.")
        listing = pd.DataFrame([{"Rank": s["rank"], "Segment": s["segment_id"],
                                 "Length (m)": round(s["end_m"]-s["start_m"], 1),
                                 "Partial": s["partial"], "Defects": s["defects"],
                                 "Score": s["score"], "Priority": s["priority"],
                                 "Condition": s["condition"]} for s in segments])
        pick = st.dataframe(listing, hide_index=True, width="stretch", on_select="rerun",
                            selection_mode="single-row", key="segments-" + key, height=270)
        if pick.selection.rows:
            sid = listing.iloc[pick.selection.rows[0]]["Segment"]
            detail = get("segments/" + sid, **filters)
            st.markdown(f"**{sid}** · {detail['condition']} · {detail['priority']} priority")
            st.caption(f"{detail['start_m']:.1f}–{detail['end_m']:.1f} m · {detail['observations']} observations")
            if detail["detections"]:
                st.dataframe(pd.DataFrame(detail["detections"])[
                    ["detection_id", "class_name", "confidence", "frame_id"]], hide_index=True)
    with chart:
        st.subheader("Observations by class")
        for c, n in stats["by_class"].items():
            st.progress(n/max(1, stats["observations"]), text=f"{c}  ·  {LABELS[c]}  ·  {n}")
    st.caption("Priority uses class weight and confidence. Repeated sightings of the same track count once. "
               "An unranked segment has no scored evidence under these filters.")


def show():
    try:
        render()
    except requests.RequestException as exc:
        st.error("Could not load inspection data. Check the RoadLens API and refresh.")
        st.code(f"{API}  ·  {exc}")
        st.code("python -m examples.inspection_demo")
