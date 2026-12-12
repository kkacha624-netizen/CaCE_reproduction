import random
import unittest
from fractions import Fraction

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
        for n in range(1, 101):
            a, b = [[rng.randrange(101) for _ in range(n)] for _ in range(2)]
            x, y = [[v / 100 for v in z] for z in (a, b)]
            actual = effect(x, y)
            self.assertAlmostEqual(actual, float(Fraction(sum(b)-sum(a), 100*n)), delta=1e-12)
            self.assertEqual(effect(x, x), 0)
            self.assertEqual(effect(y, x), -actual)
            self.assertAlmostEqual(effect(x+x, y+y), actual)
