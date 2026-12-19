"""Download and verify the optional YOLOP road segmentation model."""
import hashlib
import urllib.request

from src.evidence import MASK, SHA256

URL = "https://raw.githubusercontent.com/hustvl/YOLOP/main/weights/yolop-320-320.onnx"


def main():
    if MASK.exists():
        if hashlib.sha256(MASK.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Unexpected existing file at {MASK}. Check it before retrying.")
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("Unexpected YOLOP hash. Check upstream weights before using them.")
        MASK.parent.mkdir(parents=True, exist_ok=True)
        with MASK.open("xb") as output:
            output.write(data)
    print("Verified YOLOP weights", MASK)


if __name__ == "__main__":
    main()
