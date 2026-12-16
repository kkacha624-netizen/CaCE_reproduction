"""Run from the repository root with PYTHONPATH=src."""
import subprocess
from fractions import Fraction
from pathlib import Path

from cace.metrics import effect


def run(*args):
    return subprocess.run(args, text=True, capture_output=True)


for path in Path("formal").glob("*.lean"):
    import re
    if re.search(r"\b(sorry|admit|axiom|unsafe|native_decide)\b", path.read_text(encoding="utf8")):
        raise SystemExit(f"unapproved declaration in {path}")

audit = run("lake", "env", "lean", "-DwarningAsError=true", "formal/CaCE.lean")
audit.check_returncode()
for theorem in ("paired", "split", "unchanged", "reverseSign"):
    line = f"'CaCE.{theorem}' depends on axioms: [propext, Quot.sound]"
    if line not in audit.stdout:
        raise SystemExit(audit.stdout)
    print(line)

for scale, values in [(1, [0, 1]), (4, [0, 2, 4, 1]), (10, [8, 3, 3, 8]),
                      (7, [1, 6, 0, 0, 6, 5]), (2, []), (0, [0, 0]), (1, [2, 1]), (2, [1])]:
    ref = run("lake", "env", "lean", "-DwarningAsError=true", "--run",
              "formal/Reference.lean", str(scale), *map(str, values))
    if not values or not scale or max(values) > scale or len(values) % 2:
        if not ref.returncode or not any(msg in ref.stderr for msg in ("bad pairs", "zero denominator")):
            raise SystemExit(f"unexpected rejection behavior {ref}")
        continue
    ref.check_returncode()
    actual = effect(*[[v / scale for v in values[k::2]] for k in range(2)])
    expected = Fraction(ref.stdout.strip())
    if not abs(actual - expected) <= 1e-12:
        raise SystemExit(f"{actual} != {expected}")
    print(expected, actual)
print("4 comparisons and 4 invalid inputs passed")
