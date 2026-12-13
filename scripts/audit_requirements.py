"""Convert a pip installation report into pinned versions for PyPI advisories."""

import json
import sys
from pathlib import Path


report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
if report["version"] != "1" or not report["install"]:
    raise SystemExit("Expected a nonempty pip installation report (version 1)")

for package in report["install"]:
    metadata = package["metadata"]
    # PyTorch's CPU/CUDA wheels add a local build label to the upstream version.
    version = metadata["version"].split("+", 1)[0]
    print(f'{metadata["name"]}=={version}')
