import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.sweep import IDENTITY, rank, run, schedule
from scripts.profile_summary import coverage


class Sweep(unittest.TestCase):
    def test_schedule(self):
        cases = list(schedule())
        self.assertEqual(len(cases), 20)
        self.assertEqual(len(set(cases)), 20)
        self.assertEqual([b for _, b in cases[:5]], [128, 256, 512, 1024, 2048])
        self.assertEqual([b for _, b in cases[5:10]], [2048, 1024, 512, 256, 128])

    def test_selection(self):
        rows = {128: [(120, 101, 10)] * 4, 256: [(120, 100, 20)] * 4,
                512: [(120, 102, 5)] * 4, 1024: [(120, 80, 5)] * 3,
                2048: [(120, 60, 5)] * 3 + [(100, 100, 5)]}
        self.assertEqual(rank(rows), [128, 256, 512])

    def test_overlap(self):
        self.assertEqual(coverage([(7, 8), (1, 4), (3, 5)]), (5, 2, 2))

    def test_stages(self):
        def simulate(folder, label, args, batch):
            row = dict.fromkeys(IDENTITY, "fixed")
            row.update(images=2048, checked_pairs=1024, max_abs=0, effect_error=0,
                       options=dict(batch=batch, warmup=5, repeat=15, seed=42),
                       compile_errors=dict(max_abs=0, effect_error=0, serial_max_abs=0,
                                           serial_effect_error=0), compile_first_s=2, speedup=2)
            for method, seconds in (("batch", 2), ("compiled", 1)):
                row[method] = dict(seconds=[seconds]*15, median_s=seconds, stdev_s=0,
                                   peak_bytes=batch, calls=2048//batch, images_s=2048/seconds, cace=0)
            if "--trace" in args:
                row["pipeline_s"] = [dict(transfer=1, predict=1, readback=1, contrast=1, total=4)]*15
                events = [dict(cat="gpu_user_annotation", name="predict", ts=1, dur=10),
                          dict(cat="kernel", name="kernel", ts=2, dur=5, args={"stream": 1})]
                Path(args[args.index("--trace")+1]).write_text(json.dumps(dict(traceEvents=events)))
            return row

        with tempfile.TemporaryDirectory() as tmp, patch("scripts.sweep.run_case", simulate), \
                patch("builtins.print"):
            root = Path(tmp)
            run(root)
            self.assertEqual(json.loads((root / "selection.json").read_text())["profile_batches"], [128, 512])
            for filename, expected in (("profiles.csv", 4), ("sweep.csv", 20)):
                with (root / filename).open() as source:
                    self.assertEqual(len(list(csv.DictReader(source))), expected)
