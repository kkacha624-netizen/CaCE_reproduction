import unittest
from unittest.mock import patch
import json
import io
import torch
from cace.__main__ import main


class CompileTest(unittest.TestCase):
    def test_C1(self):
        compile_fn = torch.compile

        def checked_compile(fn, **options):
            self.assertEqual(options, {"backend": "inductor", "fullgraph": True})
            return compile_fn(fn, backend="eager", fullgraph=True)

        for order, extra in [("original-first", []), ("compiled-first", ["--fold-before-compile"])]:
            args = ["cace", "--model", "resnet100", "--mode", "benchmark", "--pairs", "2",
                    "--batch", "3", "--repeat", "1", "--compile-order", order, *extra]
            with patch("sys.argv", args), patch("torch.compile", checked_compile), \
                    patch("sys.stdout", new_callable=io.StringIO) as out:
                main()
            row = json.loads(out.getvalue())
            self.assertLessEqual(max(row["compile_errors"].values()), 1e-5)
            self.assertGreater(row["compile_first_s"], 0)
            self.assertEqual(row["speedup"], row["batch"]["median_s"] / row["compiled"]["median_s"])
            self.assertEqual("fold_s" in row, bool(extra))
