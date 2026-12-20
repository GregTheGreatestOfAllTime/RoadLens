"""Streamlit client for the RoadLens REST service."""
import os
from io import BytesIO

import folium
import pandas as pd
import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError
from streamlit_folium import st_folium

from .reports import LABELS, inspection_workbook, report_rows, summary_csv

API = os.getenv("ROADLENS_API", "http://127.0.0.1:8000/api/v1").rstrip("/")
COLORS = {"D00": "#1377ba", "D01": "#8b5ccc", "D10": "#c07217",
          "D20": "#dc5234", "D40": "#ba2154", "D44": "#008573"}


def get(path, **params):
    response = requests.get(f"{API}/{path}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


CONDITION = {"Critical": "#cb344c", "Poor": "#d87719", "Fair": "#218691",
             "Unknown": "#788497", "No detections": "#4779bc", "Adjacent track": "#905ba9"}


def fraction(n):
    return "Unknown" if n is None else f"{n:.0%}"


def assessment(sid, photos=False):
    s = get("segments/" + sid)
    with st.container(border=True):
        st.subheader(f"{s['condition']} · {sid}")
        st.caption(f"All classes · {s['status']} · {s['start_m']:.0f}–{s['end_m']:.0f} m")
        for col, (label, value) in zip(st.columns(4), [
                ("Priority points", s["priority_score"]), ("Distinct defects", s["defects"]),
                ("Coverage", fraction(s["coverage"])), ("GPS quality", fraction(s["gps_quality"]))]):
            col.metric(label, value)
        speed = s["advisory_kmh"]
        value = f"{speed} km/h" if speed else "Unavailable"
        notify = st.error if s["condition"] == "Critical" else st.info
        prefix = "Simulation · " if s["is_mock"] else ""
        notify(f"{prefix}**Speed advisory · {value}**  \n{s['advisory_reason']}")
        st.caption(s["advisory_notice"])
        if s["contributors"]:
            st.dataframe([{"Class": d["class_name"], "Confidence": f"{d['confidence']:.0%}",
                           "Sightings": len(d["observations"]), "Photo": d["evidence"],
                           "Points": d["points"], "Observation": d["detection_id"]}
                          for d in s["contributors"]], hide_index=True, width="stretch")
        if photos and s["detections"]:
            selected = st.selectbox("Evidence frame", [d["detection_id"] for d in s["detections"]])
            show_defect(selected, s)


def route_map(segments, rows, key):
    chart = folium.Map(tiles="OpenStreetMap", control_scale=True, prefer_canvas=True)
    for segment in segments:
        folium.PolyLine(segment["route"], color=CONDITION[segment["condition"]], weight=8, opacity=.75,
                        tooltip=f"{segment['segment_id']} · {segment['condition']} · {fraction(segment['coverage'])} coverage").add_to(chart)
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
    st.caption("Source · " + (", ".join(item.get("model_sources") or []) or "Unspecified"))
    st.text(item.get("model_version") or "Version unavailable")
    with st.expander("Frame and bounding box"):
        st.json({k: item[k] for k in ("frame_id", "track_id", "bbox_xyxy", "evidence_path")})


def render():
    st.markdown("""<style>
    .block-container{max-width:1520px;padding-top:3.8rem}
    [data-testid=stMetric]{border-radius:14px;border-top:3px solid #16a7a2;
      box-shadow:0 5px 15px #1338570a;padding:12px}
    [data-testid=stMetricValue]{font-weight:650;letter-spacing:-.035em}
    [data-testid=stSidebar]{border-right:1px solid #72879e35}
    .banner{background:linear-gradient(110deg,#102640,#174a5c);border-radius:16px;
      padding:20px 26px;color:white;font-size:1.65rem;font-weight:650;margin-bottom:14px}
    .banner small{display:block;font-size:11px;color:#7fe1d4;letter-spacing:.16em}
    </style>""", unsafe_allow_html=True)
    page = st.sidebar.radio("Workspace", ["Overview", "Condition map", "Segments", "Inspect drive", "Reports"])
    st.markdown(f'<div class="banner"><small>ROADLENS &nbsp; / &nbsp; NETWORK INSPECTION</small>{page}</div>',
                unsafe_allow_html=True)
    if page == "Inspect drive":
        from .ingest import upload_screen
        upload_screen(API)
        return
    drives = get("drives")
    st.sidebar.divider()
    st.sidebar.subheader("Inspection filters")
    if st.sidebar.button("Refresh data", width="stretch"):
        st.session_state.pop("map_event", None)
    if not drives:
        st.info("No drives yet. Open Inspect drive to upload a video and GPX track.")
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
    segments = get("segments", drive_id=drive_id)
    severity = st.sidebar.selectbox("Segment condition", [None, *CONDITION],
                                    format_func=lambda k: k or "All conditions") if page == "Condition map" else None
    if severity:
        segments = [s for s in segments if s["condition"] == severity]
        visible = {s["segment_id"] for s in segments}
        rows = [r for r in rows if r["segment_id"] in visible]
    key += f"-{severity}-{page}"
    by_segment = {s["segment_id"]: s for s in segments}
    mock = any(d["is_mock"] and drive_id in (None, d["drive_id"]) for d in drives)
    if mock:
        st.sidebar.info("Includes mock drives in Chennai. Sample coordinates and illustrations are synthetic.")
    st.sidebar.caption("Class filters narrow observations. Segment assessments always include every class.")
    st.caption("Missed hazards are possible. No detections does not establish safety.")
    if not segments:
        st.info("No segments match this selection.")
        return
    if page == "Segments":
        ids = list(by_segment)
        sid = st.selectbox("Road segment", ids, format_func=lambda k: f"{k} · {by_segment[k]['condition']}")
        assessment(sid, photos=True)
        return
    if severity:
        st.caption("Totals cover the selected drive and class. The condition filter applies to the map.")
    st.caption("INSPECTION OVERVIEW   /   " + ("SAMPLE DATA" if mock else "RECORDED DRIVES"))
    cols = st.columns(4)
    for col, (name, value) in zip(cols, [
            ("Inspected estimate", f"{stats['inspected_m']/1000:.2f} km"), ("Observations", stats["observations"]),
            ("Distinct defects", stats["defects"]), ("Potholes", stats["potholes"])]):
        col.metric(name, value, border=True)
    critical = [s["segment_id"] for s in segments if s["condition"] == "Critical"]
    if critical:
        st.error(f"Urgent inspection · {len(critical)} critical sections · " + ", ".join(critical[:4]))
    if page != "Reports":
        explore(segments, rows, key, by_segment)
        if page == "Condition map":
            return
    reports(segments, stats, drives, drive_id, key)


def explore(segments, rows, key, by_segment):
    left, right = st.columns([1.8, 1], gap="medium")
    with left:
        st.subheader("Defect map")
        event = route_map(segments, rows, key)
        st.markdown(" &nbsp; ".join(
            f'<span style="color:{COLORS[c]}">●</span> {c}' for c in LABELS), unsafe_allow_html=True)
        st.markdown(" &nbsp; ".join(
            f'<span style="color:{color}">━</span> {label}' for label, color in CONDITION.items()),
            unsafe_allow_html=True)
        st.caption("Select a route line for its assessment or a marker for evidence.")
        sid = (event.get("last_object_clicked_tooltip") or "").split(" · ")[0].strip()
        if sid in by_segment:
            assessment(sid)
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


def reports(segments, stats, drives, drive_id, key):
    st.divider()
    table, chart = st.columns([1.8, 1], gap="medium")
    with table:
        st.subheader("Inspection priorities")
        st.caption("Select a row for segment details. Partial segments are flagged for review.")
        listing = pd.DataFrame([{"Rank": s["rank"], "Segment": s["segment_id"],
                                 "Length (m)": round(s["end_m"]-s["start_m"], 1),
                                 "Partial": s["partial"], "Defects": s["defects"],
                                 "Score": s["priority_score"], "Priority": s["priority"],
                                 "Condition": s["condition"]} for s in segments])
        pick = st.dataframe(listing, hide_index=True, width="stretch", on_select="rerun",
                            selection_mode="single-row", key="segments-" + key, height=270)
        if pick.selection.rows:
            sid = listing.iloc[pick.selection.rows[0]]["Segment"]
            assessment(sid)
        st.subheader("Recent inspections")
        st.dataframe([{k: d.get(k) for k in ("name", "created_at", "length_m", "drive_id")}
                      for d in drives if not drive_id or d["drive_id"] == drive_id], hide_index=True)
        st.subheader("Download inspection report")
        st.caption("Includes all defect classes for the selected drives. "
                   "Excel includes a second tab with defect scores and evidence availability.")
        summary, details = report_rows(segments, drives)
        st.download_button("Download Excel report", inspection_workbook(summary, details),
                           "roadlens-inspection.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary")
        st.download_button("Download segment summary (CSV)", summary_csv(summary),
                           "roadlens-segments.csv", "text/csv")
    with chart:
        st.subheader("Segment conditions")
        distribution = pd.Series([s["condition"] for s in segments]).value_counts()
        st.bar_chart(distribution, horizontal=True, color="#14847f", height=210)
        st.subheader("Observations by class")
        for c, n in stats["by_class"].items():
            st.progress(n/max(1, stats["observations"]), text=f"{c}  ·  {LABELS[c]}  ·  {n}")
    st.caption("Points reflect class weight, confidence, repeated sightings, image evidence and coverage.")


def show():
    try:
        render()
    except requests.RequestException as exc:
        st.error("Could not load inspection data. Check the RoadLens API and refresh.")
        st.code(f"{API}  ·  {exc}")
        st.code("python -m examples.inspection_demo")
