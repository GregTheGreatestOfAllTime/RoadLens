# RoadLens implementation review

The integration starts from detection-pipeline-v2 at 0b81b6e and includes the Streamlit, Folium, FastAPI and SQLite application at b1a23c3. The existing API already accepts images by relative path, GPS positions, frame times and boxes. It splits paths into 100 m sections and groups exact track IDs. Its sample dashboard and the local video audit previously ran independently.

## Review findings and implementation plan

1. The incoming detector loader rejects both JSON profiles and the package omits the optional adapter export. Repair the loader and public import while preserving model code, fusion settings and default switches.
2. Migrate SQLite additively. Retain raw evidence, source, version and coverage separately from derived assessments. Add conservative grouping across frames and auditable contributions.
3. Distinguish missing coverage, negative observations and detected damage. Keep speed advice conditional on evidence and a known limit. Require locally validated settings before showing numeric advice on real roads.
4. Extend the current client with inspection, map, segment, upload and reporting views. Bridge GPX and video to the existing timestamp sampler and detector interface.
5. Exercise the application against mock observations and a small, non-locked Indian drive. Exclude locked evaluation data, models and frozen results from edits. Remove the tracked Python bytecode cache.

## Verification

The default detector profile processed a 12-frame Faridabad smoke clip with GPX reconstructed from the companion GPS rows on a controlled one-second clock. All 12 timestamps matched. The API saved 30 observations across two segments and returned an evidence image. This tests connectivity and timestamp handling only. No independent accuracy measurement was made. The optional P2 checkpoint was absent locally, so its adapter was tested separately without running P2 inference on the clip.

The database migration supplies unknown quality for old records. This keeps historical detections available while withholding unsupported numeric advisories. Review source images before dispatching inspection crews. The app is intended for a single local operator.
