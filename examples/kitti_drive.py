"""Convert a local KITTI sync archive to a timestamp-preserving video and GPS CSV."""
import argparse
import csv
from datetime import datetime
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import av
from PIL import Image


def convert(archive, out):
    out.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as z:
        root = next(n.removesuffix("image_02/timestamps.txt") for n in z.namelist()
                    if n.endswith("/image_02/timestamps.txt"))

        def times(sensor):
            data = z.read(root + sensor + "/timestamps.txt").decode().splitlines()
            return [datetime.fromisoformat(s[:26]) for s in data]

        camera, gps = times("image_02"), times("oxts")
        with (out / "gps.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "latitude", "longitude"])
            for i, t in enumerate(gps):
                fields = z.read(root + f"oxts/data/{i:010}.txt").decode().split()
                writer.writerow([(t - camera[0]).total_seconds(), *fields[:2]])

        with av.open(str(out / "drive.mp4"), "w") as video:
            stream = video.add_stream("mpeg4", rate=10)
            stream.codec_context.time_base = Fraction(1, 10000)
            stream.bit_rate = 10_000_000
            for i, t in enumerate(camera):
                im = Image.open(BytesIO(z.read(root + f"image_02/data/{i:010}.png")))
                if not i:
                    stream.width, stream.height = im.width // 2 * 2, im.height // 2 * 2
                frame = av.VideoFrame.from_image(im.crop((0, 0, stream.width, stream.height)))
                frame.time_base = Fraction(1, 10000)
                frame.pts = round((t - camera[0]).total_seconds() * 10000)
                video.mux(stream.encode(frame))
            video.mux(stream.encode())
    print(f"{len(camera)} camera frames, {len(gps)} GPS fixes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    convert(args.archive, args.out)
