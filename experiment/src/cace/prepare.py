"""Restore the MNIST test images for offline inference using Python alone."""
import argparse
import gzip
import hashlib
import struct
import tempfile
import urllib.request
from pathlib import Path

ARCHIVE = "t10k-images-idx3-ubyte.gz"
SHA256 = "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"
URL = "https://storage.googleapis.com/cvdf-datasets/mnist/" + ARCHIVE


def validate(blob):
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError("MNIST SHA-256 mismatch")
    raw = gzip.decompress(blob)
    if len(raw) != 16 + 10000 * 784 or struct.unpack(">4I", raw[:16]) != (2051, 10000, 28, 28):
        raise ValueError("invalid MNIST IDX images")
    return raw


def download():
    with urllib.request.urlopen(URL, timeout=60) as response:  # noqa: S310 - fixed HTTPS source
        return response.read(2_000_000)


def prepare(folder, check=False):
    target = folder / ARCHIVE
    if check or target.exists():
        validate(target.read_bytes())
        return target
    blob = download()
    validate(blob)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as staging:
        tmp = Path(staging) / ARCHIVE
        tmp.write_bytes(blob)
        try:
            target.hardlink_to(tmp)
        except FileExistsError:
            validate(target.read_bytes())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--check", action="store_true", help="verify offline")
    args = parser.parse_args()
    try:
        target = prepare(args.data_dir, args.check)
    except (OSError, ValueError) as exc:
        parser.error(f"{exc}. Check the data directory or use another --data-dir.")
    print(f"Verified {target} (10000 images, SHA-256 {SHA256})")


if __name__ == "__main__":
    main()
