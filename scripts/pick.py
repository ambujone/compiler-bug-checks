#!/usr/bin/env python3
"""Ten cells at random for the repeat: seed 20261228, from all cells of checks a, b, d to j that were run."""
import random
from table import ROOT, cells
import glob, os
ran = [(os.path.basename(p)[:-4], k) for p in sorted(glob.glob(f"{ROOT}/cells/*.tsv")) if "clean" not in p
       for k in ("a", "b", "d", "e", "f", "g", "h", "i", "j") if cells(os.path.basename(p)[:-4]).get(k, ("",))[0] in ("caught", "error", "missed")]
print(f"# from {len(ran)} cells")
for bug, check in sorted(random.Random(20261228).sample(ran, 10)):
    print(bug, check)
