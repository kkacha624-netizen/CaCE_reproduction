"""Rebuild a K3 history from trial records without editing the original results."""
import argparse
import json
from pathlib import Path


def recover(folder):
    dest = folder / "search-history.json"
    if dest.exists():
        raise FileExistsError(dest)
    trials = folder / "trials"
    files = sorted((p for p in trials.glob("*.evidence.json")
                    if p.name != "serial.evidence.json"),
                   key=lambda p: int(p.name.split(".")[0]))
    if not 52 <= len(files) <= 76 or not (trials / "serial.evidence.json").is_file():
        raise ValueError("missing reference or unexpected K3 trial count")
    rows = []
    for i, path in enumerate(files):
        if path.name != f"{i}.evidence.json":
            raise ValueError(f"expected contiguous trial {i}")
        rows.append(json.loads(path.read_text(encoding="utf8"))["trial"])
    data = json.dumps(rows, indent=2, allow_nan=False)
    with dest.open("x", encoding="utf8") as out:
        out.write(data)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(recover(parser.parse_args().folder))
