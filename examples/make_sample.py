"""Build a local timing fixture from the notebook's unlabelled comparison images."""
import base64
import csv
import io
import json
from pathlib import Path

import av
from PIL import Image


def main():
    root = Path(__file__).resolve().parents[1]
    dest = root / "data/processed/sample"
    dest.mkdir(parents=True, exist_ok=True)
    notebook = json.loads((root / "notebooks/v1ipynb.ipynb").read_text(encoding="utf8"))
    tiles = []
    for cell in notebook["cells"]:
        if "compare_images(" not in "".join(cell["source"]):
            continue
        for output in cell.get("outputs", []):
            png = output.get("data", {}).get("image/png")
            if png:
                pair = Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB")
                half = pair.width // 2
                tiles.append(pair.crop((15, 40, half - 15, pair.height - 10)))
    if len(tiles) < 12:
        raise ValueError("Expected at least 12 notebook image pairs")
    with av.open(str(dest / "sample.mp4"), "w") as video:
        stream = video.add_stream("mpeg4", rate=10)
        stream.bit_rate = 8_000_000
        stream.codec_context.qmax = 3
        stream.width, stream.height = 426, 376
        stream.pix_fmt = "yuv420p"
        for i, tile in enumerate(tiles[:12]):
            tile = tile.resize((426, 376))
            for j in range(10):
                frame = av.VideoFrame.from_image(tile)
                frame.pts = 10 * i + j
                video.mux(stream.encode(frame))
        video.mux(stream.encode())

    # Artificial northbound track, ~21 m/s. No relation to the images' actual locations.
    with (dest / "gps.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "latitude", "longitude"])
        for i in range(12):
            writer.writerow([i + 0.1, "" if i == 4 else round(12.98 + i * .00019, 6), 80.23])
    print(dest)


if __name__ == "__main__":
    main()
