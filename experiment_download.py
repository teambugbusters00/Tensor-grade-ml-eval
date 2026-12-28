"""Fetch the official UCI split without redistributing the archive."""
import argparse
import hashlib
import urllib.request
import zipfile
import io
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SHA256 = {
    "archive": "0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0",
    "optdigits.tra": "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd",
    "optdigits.tes": "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8",
}

def checked_bytes(data, label):
    actual = hashlib.sha256(data).hexdigest()
    if actual != SHA256[label]:
        raise ValueError(f"{label} checksum mismatch: {actual}")
    return data

def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = checked_bytes(response.read(), "archive")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        for name in ("optdigits.tra", "optdigits.tes"):
            data = checked_bytes(z.read(name), name)
            (directory / name).write_bytes(data)
            print(name, len(data.splitlines()), SHA256[name])

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    download(parser.parse_args().data)
