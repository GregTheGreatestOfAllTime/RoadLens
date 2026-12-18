from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from src.pipeline import demo, inspect_route, video_frames, image_frames
from src.route import read_gps


LANE_MODEL = Path(__file__).resolve().parent / 'models/yolop.torchscript'


def inspect(media, video, upload, offset, lanes, progress):
    gps = [(t + offset, lat, lon) for t, lat, lon in read_gps(upload.getvalue())]
    if not gps or not all(isfinite(t) and -90 <= lat <= 90 and -180 <= lon <= 180
                          for t, lat, lon in gps):
        raise ValueError('Check GPS timestamps, latitude and longitude.')
    if not video:
        try:
            if not all(isfinite(float(Path(f.name).stem)) for f in media):
                raise ValueError
        except ValueError:
            raise ValueError('Name each frame in seconds, for example 1.25.jpg.') from None
        return inspect_route(image_frames(media), gps, progress, lanes=lanes)

    with TemporaryDirectory() as folder:
        path = Path(folder) / ('route' + Path(media.name).suffix)
        path.write_bytes(media.getbuffer())
        return inspect_route(video_frames(str(path)), gps, progress, lanes=lanes)


def inputs():
    st.header('New inspection')
    video = st.radio('Footage', ['Video', 'Image sequence'], horizontal=True) == 'Video'
    if video:
        media = st.file_uploader('Dashcam video', ['mp4', 'mov', 'avi', 'mkv'], key='video')
    else:
        media = st.file_uploader('Frames named in seconds (e.g. 1.25.jpg)',
                                 ['jpg', 'jpeg', 'png'], accept_multiple_files=True)
    upload = st.file_uploader('GPS track', ['csv', 'gpx'], key='gps')
    st.caption('CSV: timestamp,lat,lon in seconds and degrees. GPX starts at the first timed point.')
    offset = st.number_input('GPS offset (seconds)', value=0.0, step=0.1,
                             help='Added to each GPS timestamp. Positive values move GPS later.')
    lanes = LANE_MODEL.is_file() and st.checkbox('Include lane observations')
    if st.button('Inspect route', key='inspect', type='primary'):
        if not media or not upload:
            st.warning('Add footage and a GPS track to start.')
            return
        status = st.empty()
        status.info('Opening footage…')
        try:
            result = inspect(media, video, upload, offset, lanes,
                             lambda n: status.info(f'Processed frames: {n:,}'))
        except Exception as exc:
            status.error(f'Inspection failed. Check the footage and GPS track. {exc}')
            return
        status.success('Inspection complete')
        st.session_state.uploaded = result
        st.session_state.pop('segment', None)
    if 'uploaded' in st.session_state and st.button('Show synthetic route'):
        del st.session_state.uploaded
        st.session_state.pop('segment', None)


def route_map(rows, selected):
    route = folium.Map(tiles='OpenStreetMap', control_scale=True, scroll_wheel_zoom=False)
    for row in sorted(rows, key=lambda r: r is selected):
        active = row is selected
        path = row['path']
        label = f"Segment {row['segment']} · {row['coverage']} · Count {row['count']}"
        color = '#1E40AF' if active else '#B45309' if row['rank'] == 1 else '#475569'
        if len(path) > 1:
            folium.PolyLine(path, color=color, weight=9 if active else 4, tooltip=label,
                            dash_array='6 6' if row['rank'] is None else None).add_to(route)
        else:
            folium.CircleMarker(path[0], radius=5, color=color, tooltip=label).add_to(route)
    name = f"Selected segment {selected['segment']}"
    folium.Marker(selected['path'][0], tooltip=name, alt=name, title=name).add_to(route)
    route.fit_bounds(route.get_bounds(), padding=(24, 32), max_zoom=18)
    st_folium(route, height=350, use_container_width=True, returned_objects=[])
    st.caption(f'{name} starts at the pin (blue). Other first-ranked stretches are amber. Dashed lines indicate incomplete coverage.')


def evidence(records, key):
    if not records:
        st.info('No detections on this segment.')
        return
    index = st.selectbox('Evidence frame', range(len(records)), key=key,
                         format_func=lambda i: f"{records[i]['label']} · {records[i]['timestamp']:.2f} s · Track {records[i]['track']}")
    item = records[index]
    st.image(item['evidence'])
    st.caption(f"Best of {item['sightings']} tracked sightings")
    st.download_button('Save evidence JPEG', item['evidence'], f"track-{item['track']}.jpg", 'image/jpeg', key='save_'+key)
    st.caption(f"Track {item['track']} · {item['label']} · {item['confidence']:.1%} confidence "
               f"at {item['timestamp']:.2f} s · Box {item['box']}")
    if item['segment'] is not None:
        st.caption(f"Latitude {item['lat']:.6f} · Longitude {item['lon']:.6f}")


def download(table, name):
    st.download_button(f'Download {name} CSV', table.to_csv(index=False),
                       f'{name}.csv', 'text/csv')


def review(segments, defects):
    rows = sorted(segments, key=lambda r: (r['rank'] is None, r['rank'], r['segment']))
    unmapped = [d for d in defects if d['segment'] is None]
    distance, complete, gaps = st.columns(3)
    distance.metric('Mapped distance', f"{sum(r['length_m'] for r in rows):,.0f} m")
    complete.metric('Ranked segments', f"{sum(r['rank'] is not None for r in rows)} / {len(rows)}")
    gaps.metric('Unmapped detections', len(unmapped))

    if rows:
        choices = {}
        for row in rows:
            rank = f"Rank {row['rank']}" if row['rank'] else 'Unranked'
            choices[f"{rank} · Segment {row['segment']} · {row['length_m']:.0f} m · Count {row['count']}"] = row
        selected = choices[st.selectbox('Review segment by defect count', list(choices), key='segment')]
        number = selected['segment']
        left, right = st.columns([3, 2])
        with left:
            st.subheader('Route map')
            route_map(rows, selected)
        with right:
            st.subheader(f'Evidence · Segment {number}')
            st.write(f"Coverage: {selected['coverage']} · Lane: {selected['lane']}")
            evidence([d for d in defects if d['segment'] == number], f'frame_{number}')

        st.subheader('Segment rankings')
        st.caption('Only complete segments are ranked. Counts and weighted scores exclude D44.')
        table = pd.json_normalize(rows).drop(columns='path')
        table = table[['rank', 'segment', 'length_m', 'count', 'coverage', 'lane',
                       'weighted_score', 'weighted_rank', *table.filter(regex=r'^class_counts\.')]]
        table.columns = table.columns.str.removeprefix('class_counts.')
        st.dataframe(table, hide_index=True, column_config={
            'length_m': st.column_config.NumberColumn('Distance', format='%.1f m'),
            'weighted_score': st.column_config.NumberColumn('Weighted score', format='%.2f'),
            'weighted_rank': 'Weighted rank', 'segment': 'Segment', 'rank': 'Rank',
            'count': 'Count', 'coverage': 'Coverage', 'lane': 'Lane',
        })
        download(table, 'segments')
    else:
        st.info('No mapped segments. Check the GPS track and offset.')

    if defects:
        details = pd.DataFrame(defects).drop(columns='evidence')
        download(details, 'detections')
        if unmapped:
            st.subheader('Unmapped detections')
            st.caption('No GPS position at these timestamps. Check track gaps and the GPS offset.')
            listing = details[details.segment.isna()]
            st.dataframe(listing[['track', 'timestamp', 'label', 'confidence']], hide_index=True)
            evidence(unmapped, 'unmapped')
            download(listing, 'unmapped')


st.set_page_config(page_title='RoadLens · Route review', layout='wide')
with st.sidebar:
    inputs()
if 'uploaded' in st.session_state:
    st.title('RoadLens · Uploaded route')
    review(*st.session_state.uploaded)
else:
    st.title('RoadLens · Synthetic route')
    st.caption('Demo data only. Upload footage and GPS in the sidebar to inspect your own route.')
    if 'sample' not in st.session_state:
        st.session_state.sample = demo()
    review(*st.session_state.sample)
