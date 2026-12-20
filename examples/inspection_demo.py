"""Run the local inspection dashboard and API with isolated mock data."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

import uvicorn
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.inspections.api import HOME, create_app
from src.inspections.domain import CLASSES, ROOT


def illustration(code, folder):
    """An illustrative road diagram, never passed to inference."""
    folder.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (640, 360), "#c0d9df")
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 90, 640, 360), fill="#7b9277")
    draw.polygon([(265, 90), (375, 90), (720, 360), (-80, 360)], fill="#57636c")
    for a, b in [(274, 15), (366, 625)]:
        draw.line((a, 90, b, 360), fill="#d9ded5", width=6)
    for y in (100, 122, 322):
        draw.line((320, y, 320, y + (10 if y < 300 else 34)), fill="#f5edd8", width=6)
    dark = "#202832"
    if code == "D40":
        draw.ellipse((232, 180, 410, 287), fill="#91928d")
        draw.ellipse((240, 185, 398, 273), fill=dark)
        draw.ellipse((260, 216, 384, 268), fill="#3f4647")
    elif code == "D44":
        for y in range(161, 293, 22):
            draw.polygon([(310, y), (331, y+4), (328, y+18), (313, y+14)], fill="#dfdfcc")
    elif code == "D20":
        for i in range(4):
            for j in range(3):
                x, y = 236 + i*42, 163 + j*43
                draw.line([(x,y), (x+27,y+5), (x+42,y), (x+38,y+30), (x+42,y+43),
                           (x+15,y+37), (x,y+43), (x,y)], fill=dark, width=4)
    else:
        line = [(320,158), (309,187), (322,211), (303,249), (311,271), (292,296)]
        if code == "D10":
            line = [(235,220), (280,210), (300,231), (353,218), (405,237)]
        if code == "D01":
            draw.line((321,154,321,300), fill="#b6b9b9", width=3)
        draw.line(line, fill=dark, width=6)
    draw.rectangle((220, 151, 420, 303), outline="#5ef2d0", width=4)
    draw.rectangle((0, 0, 640, 38), fill="#163449")
    draw.text((16, 10), f"MOCK  /  {code}   SAMPLE ILLUSTRATION", fill="white", font_size=17)
    image.save(folder / f"{code}.png")


def seed(app, root):
    data = json.loads(Path(__file__).with_name("inspection_mock.json").read_text(encoding="utf8"))
    for code in CLASSES:
        illustration(code, root / "mock")
    with TestClient(app, base_url="http://testserver/api/v1/") as client:
        existing = {d["drive_id"] for d in client.get("drives").raise_for_status().json()}
        for drive in data["drives"]:
            if drive["drive_id"] not in existing:
                client.post("drives", json=drive).raise_for_status()
        seen = {d["detection_id"] for d in client.get("detections").raise_for_status().json()}
        missing = [d for d in data["detections"] if d["detection_id"] not in seen]
        if missing:
            client.post("detections", json=missing).raise_for_status()


def main():
    root = HOME / "demo-evidence"
    app = create_app(HOME / "demo-v2.sqlite3", root)
    seed(app, root)
    port = int(os.getenv("ROADLENS_DEMO_PORT", "8010"))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port))
    thread = Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise SystemExit("API failed to start. Check ROADLENS_DEMO_PORT.")
        time.sleep(.05)
    env = dict(os.environ, ROADLENS_EVIDENCE=str(root), ROADLENS_API=f"http://127.0.0.1:{port}/api/v1", ROADLENS_DASHBOARD="1")
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"),
                        "--server.address=127.0.0.1", "--server.headless=true",
                        "--server.port=" + os.getenv("ROADLENS_UI_PORT", "8518")],
                       env=env, cwd=ROOT, check=True)
    finally:
        server.should_exit = True
        thread.join(5)


if __name__ == "__main__":
    main()
