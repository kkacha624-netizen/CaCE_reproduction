"""Create an offline source and data archive from a committed revision."""
import argparse
import hashlib
import io
import shutil
import subprocess
import zipfile
from pathlib import Path

from .prepare import ARCHIVE, validate


def manifest(files):
    return "".join(f"{hashlib.sha256(content).hexdigest()}  {name}\n"
                   for name, content in sorted(files.items()))


def bundle(data, output):
    git = shutil.which("git")
    if not git:
        raise SystemExit("Git is required to build the archive")
    revision = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()  # noqa: S603
    source = subprocess.check_output([git, "archive", "--format=zip", revision])  # noqa: S603
    with zipfile.ZipFile(io.BytesIO(source)) as archive:
        files = {name: archive.read(name) for name in archive.namelist()
                 if name.startswith(("src/", "docs/", "scripts/", "tests/", "formal/", "specs/",
                                     "README.md", "requirements", "lake", "lean-toolchain"))
                 and not name.endswith("/")}
    blob = (data / ARCHIVE).read_bytes()
    validate(blob)
    files[f"data/{ARCHIVE}"] = blob
    files["VERSION"] = (revision + "\n").encode()
    files["CHECKSUMS.sha256"] = manifest(files).encode()
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle(args.data_dir, args.output)
