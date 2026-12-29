#!/usr/bin/env python3
"""For each bug: how many tests of e, i, j (without the left-out ones) and seeds of b reach its changed place (reach.tsv), and if a check found it."""
import collections, re
from table import ROOT, cells
left = {}
for line in filter(lambda l: "\t" in l and l[0] != "#", open(f"{ROOT}/scripts/left_out.tsv")):
    id_, names = line.rstrip("\n").split("\t")[:2]
    left[id_] = re.compile(rf"(^|::)({names})$") if names else None
tests, seeds = collections.Counter(), collections.Counter()
for line in open(f"{ROOT}/scripts/reach.tsv"):
    binary, name, ids = line.rstrip("\n").split("\t")
    for i in ids.split():
        if left.get(i) and left[i].search(name):  # came with the fix
            tests[i] += 0
        elif binary != "-":
            (seeds if binary == "b" else tests)[i] += 1
        else:
            tests[i] += 0
print("bug\ttests\tseeds of 2000\tfound")
for i in sorted(tests):
    if i != "*":
        c = cells(i)
        print(i, tests[i], seeds[i], "yes" if any(c.get(k, ("",))[0] in ("caught", "error") for k in "abdefghij") else "no", sep="\t")
