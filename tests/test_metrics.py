import random
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.test_verify import verify

from cace.metrics import effect


class Metrics(unittest.TestCase):
    def test_M1(self):
        self.assertEqual(effect([0, 1], [.5, .25]), -.125)
        self.assertEqual(effect([0, 1], [1, 0]), 0)
        self.assertEqual(effect([0], [1]), 1)
        for x in ([], [1, 0], [-.1], [1.1], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                effect(x, [0])
        with self.assertRaises(ValueError):
            effect([], [])

    def test_M1_properties(self):
        rng = random.Random(77)
        cases = []
        for n in range(1, 101):
            a, b = [[rng.randrange(101) for _ in range(n)] for _ in range(2)]
            x, y = [[v / 100 for v in z] for z in (a, b)]
            cases.append(dict(red=a, green=b, actual=effect(x, y), same=effect(x, x),
                              reverse=effect(y, x), repeat=effect(x+x, y+y)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.json"
            path.write_text(json.dumps(cases, allow_nan=False), encoding="utf8")
            verify("metrics", path)
