"""Human-readable downloads for the inspection dashboard."""
import csv
from io import BytesIO, StringIO

import xlsxwriter


LABELS = {"D00": "Longitudinal crack", "D01": "Construction joint", "D10": "Transverse crack",
          "D20": "Alligator crack", "D40": "Pothole", "D44": "White-line wear"}

SUMMARY = ("Rank", "Drive", "Section (m)", "Condition", "Priority", "Points", "Defects",
           "Potholes", "Coverage", "GPS quality", "Observations", "Advisory (km/h)",
           "Posted limit (km/h)", "Advisory explanation", "Status", "Partial section",
           "Sufficient data", "Start latitude", "Start longitude", "Data source",
           "Segment ID", "Drive ID", "Advisory notice")
DETAIL = ("Drive", "Section (m)", "Code", "Defect type", "Confidence", "Points",
          "Evidence available", "Sightings", "Detection ID", "Segment ID", "Other observation IDs")


def report_rows(segments, drives):
    names = {d["drive_id"]: d["name"] for d in drives}
    summary, details = [], []
    for s in segments:
        name = names[s["drive_id"]]
        if s["is_mock"]:
            name = f"Simulation - {name}"
        section = "–".join(f"{s[k]:.2f}".rstrip("0").rstrip(".") for k in ("start_m", "end_m"))
        lat, lon = s["route"][0]
        summary.append((s["rank"], name, section, s["condition"], s["priority"],
                        s["priority_score"], s["defects"], s["potholes"], s["coverage"],
                        s["gps_quality"], s["observations"], s["advisory_kmh"] or "Unavailable",
                        s["posted_limit_kmh"] or "Unknown", s["advisory_reason"], s["status"],
                        s["partial"], s["sufficient"], lat, lon,
                        "Simulation" if s["is_mock"] else "Recorded", s["segment_id"],
                        s["drive_id"], s["advisory_notice"]))
        for defect in s["contributors"]:
            code = defect["class_name"]
            others = [k for k in defect["observations"] if k != defect["detection_id"]]
            details.append((name, section, code, LABELS[code], defect["confidence"],
                            defect["points"], defect["evidence"], len(defect["observations"]),
                            defect["detection_id"], s["segment_id"], ", ".join(others)))
    return summary, details


PERCENTAGES = {"Coverage", "GPS quality", "Confidence"}


def summary_csv(rows):
    buf = StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(SUMMARY)
    for row in rows:
        cells = []
        for heading, value in zip(SUMMARY, row, strict=True):
            if value is not None and heading in PERCENTAGES:
                value = f"{value:.1%}"
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                value = "'" + value
            cells.append(value)
        writer.writerow(cells)
    return buf.getvalue().encode("utf-8-sig")


def inspection_workbook(summary, details):
    output = BytesIO()
    with xlsxwriter.Workbook(output, {"in_memory": True, "strings_to_formulas": False,
                                      "strings_to_urls": False}) as book:
        title = book.add_format({"bold": True, "font_size": 16, "font_color": "white",
                                 "bg_color": "#153849", "valign": "vcenter"})
        subtitle = book.add_format({"font_color": "#184F47", "bg_color": "#E6F3F0",
                                    "valign": "vcenter"})
        header = book.add_format({"bold": True, "font_color": "white", "bg_color": "#126B68",
                                  "valign": "vcenter", "text_wrap": True})
        styles = {}
        for band, background in enumerate(("#FFFFFF", "#F0F5F7")):
            for kind, options in {
                "default": {}, "percent": {"num_format": "0.0%"},
                "Points": {"num_format": "0.000"}, "gps": {"num_format": "0.000000"},
                "Critical": {"bold": True, "bg_color": "#FCE0E2", "font_color": "#9B1832"},
                "Poor": {"bold": True, "bg_color": "#FCECD4", "font_color": "#854509"},
            }.items():
                styles[band, kind] = book.add_format({"bg_color": background, "text_wrap": True,
                                                       "valign": "vcenter", **options})

        def sheet(name, note, columns, widths, rows, frozen):
            ws = book.add_worksheet(name)
            ws.hide_gridlines(2)
            ws.freeze_panes(3, frozen)
            ws.set_landscape()
            ws.fit_to_pages(1, 0)
            ws.repeat_rows(0, 2)
            ws.print_area(0, 0, max(3, len(rows) + 2), 8 if columns == SUMMARY else 7)
            ws.set_row(0, 34)
            ws.set_row(1, 26)
            ws.set_row(2, 36)
            ws.merge_range(0, 0, 0, 7, "RoadLens   /   " + name, title)
            ws.merge_range(1, 0, 1, 7, note, subtitle)
            for col, width in enumerate(widths):
                ws.set_column(col, col, width)
            ws.write_row(2, 0, columns, header)
            if not rows:
                ws.merge_range(3, 0, 3, 7, "No scored defects in this selection.", subtitle)
                return
            ws.autofilter(2, 0, len(rows) + 2, len(columns) - 1)
            for i, row in enumerate(rows, 3):
                ws.set_row(i, 66 if len(row[columns.index("Drive")]) > 50 else 46)
                for col, (key, value) in enumerate(zip(columns, row, strict=True)):
                    kind = "default"
                    if key in PERCENTAGES:
                        kind = "percent"
                    elif key in ("Start latitude", "Start longitude"):
                        kind = "gps"
                    elif key == "Points":
                        kind = key
                    elif key == "Condition" and value in ("Critical", "Poor"):
                        kind = value
                    ws.write(i, col, value, styles[i % 2, kind])

        sheet("Inspection priorities", "All classes. Distances start at the beginning of each drive. "
              "Missed hazards are possible.", SUMMARY,
              [9, 30, 17, 18, 15, 12, 11, 13, 13, 14, 16, 19, 20, 49, 26, 15, 16, 17, 17,
               16, 44, 38, 44], summary, 3)
        sheet("Defect details", "One row per scored defect. Sightings include repeated observations.",
              DETAIL, [30, 17, 10, 24, 15, 12, 19, 13, 44, 44, 48], details, 2)
    return output.getvalue()
