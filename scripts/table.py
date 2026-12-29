#!/usr/bin/env python3
"""Makes TABLE.md, TABLE.tsv and COUNTS.md from cells/*.tsv.   python3 table.py [folder]"""
import csv, glob, os, sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHECKS = ["a", "b", "d", "e", "f", "g", "h", "i", "j"]
LOOSE = ["c-a-1e-5", "c-a-1e-3", "c-b-1e-5", "c-b-1e-3"]
NAMES = {
    "a": "60 fixed seeds, same bits", "b": "10 minutes of new seeds, same bits",
    "c-a-1e-5": "a with 1e-5", "c-a-1e-3": "a with 1e-3", "c-b-1e-5": "b with 1e-5", "c-b-1e-3": "b with 1e-3",
    "d": "finite differences, 60 and new seeds", "e": "PyTorch, stored values and to_torch",
    "f": "Z3 proofs and all 2^32 inputs", "g": "checks of plan and schedule in each build",
    "h": "loads and stores of the C", "i": "CUDA code run as C", "j": "hand-written tests that are left"}
NOT_RUN = {"R07": "needs Windows", "R28": "needs real GPUs", "R33": "needs arm64 with pages of 64 KiB", "R34": "needs Android"}
MARK = {"caught": "**caught**", "error": "error", "missed": "-", "not run": "not run"}


def rows(name):
    return list(csv.DictReader(open(f"{ROOT}/lists/{name}.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))


def cells(bug):
    path, out = f"{ROOT}/cells/{bug}.tsv", {}
    if os.path.exists(path):
        for line in open(path):
            check, result, why = (line.rstrip("\n").split("\t") + [""])[:3]
            out[check] = (result, why)
    return out


def main():
    real, planted = rows("REAL"), rows("PLANTED")
    what = {r["id"]: r["what a user sees"] for r in real}
    what |= {r["id"]: r[next(k for k in r if k.startswith("name"))] for r in planted}
    got = {i: cells(i) for i in what}
    for i, why in NOT_RUN.items():
        got[i] = {c: ("not run", why) for c in CHECKS + LOOSE}
    for c in got.values():
        if c.get("show", ("",))[0] != "shown" and any(c.get(k, ("",))[0] in ("caught", "error") for k in CHECKS):
            first = next(k for k in CHECKS if c.get(k, ("",))[0] in ("caught", "error"))
            c["show"] = ("shown", "by check " + first)

    old = {i: cells(i) for i in ("S7-old", "S2-old", "C3-old", "C1-old", "M2-old", "C5-old")}
    order = CHECKS[:2] + LOOSE + CHECKS[2:]
    with open(f"{ROOT}/TABLE.tsv", "w") as f:
        f.write("\t".join(["id", "shown", *order, "what decided it", "bug"]) + "\n")
        for i in [*what, *old]:
            c = got.get(i) or old.get(i) or {}
            why = "; ".join(f"{k}: {c[k][1]}" for k in order if k in c and c[k][1] and c[k][0] != "missed")
            f.write("\t".join([i, c.get("show", ("", ""))[0], *(c.get(k, ("",))[0] for k in order), why, what.get(i, "without the tests of 24 December")]) + "\n")
    with open(f"{ROOT}/TABLE.md", "w") as f:
        heads = ["bug", "a", "a 1e-5", "a 1e-3", "b", "b 1e-5", "b 1e-3", *CHECKS[2:]]
        keys = ["a", *LOOSE[:2], "b", *LOOSE[2:], *CHECKS[2:]]
        f.write("| " + " | ".join(heads) + " |\n" + "|---" * len(heads) + "|\n")
        for i in [*what, *old]:
            c = got.get(i) or old.get(i) or {}
            f.write(f"| {i} {what.get(i, '')[:60]} | " + " | ".join(MARK.get(c.get(k, ("",))[0], "?") for k in keys) + " |\n")


    def count(ids, ok):
        hit = {k: {i for i in ids if got[i].get(k, ("",))[0] in ok} for k in CHECKS + LOOSE}
        only = {k: sorted(i for i in hit[k] if not any(i in hit[o] for o in CHECKS if o != k)) for k in CHECKS}
        return hit, only


    def ran(ids, k):
        return sum(got[i].get(k, ("not run",))[0] in ("caught", "error", "missed") for i in ids)

    with open(f"{ROOT}/COUNTS.md", "w") as f:
        for title, ok in (("caught", {"caught"}), ("caught or stopped with an internal error", {"caught", "error"})):
            f.write(f"\n## {title}\n\n| check | real | only it, real | planted | only it, planted |\n|---|---|---|---|---|\n")
            run = [i for i in what if i[0] == "R" and i not in NOT_RUN]
            plants = [i for i in what if i[0] != "R"]
            (rh, ro), (ph, po) = count(run, ok), count(plants, ok)
            for k in order:
                f.write(f"| {k} {NAMES[k]} | {len(rh[k])} of {ran(run, k)} | {len(ro[k]) if k in ro else ''} {' '.join(ro.get(k, []))} | {len(ph[k])} of {ran(plants, k)} | {len(po[k]) if k in po else ''} {' '.join(po.get(k, []))} |\n")
            for ids, hit, name in ((run, rh, "real"), (plants, ph, "planted")):
                none = [i for i in ids if not any(i in hit[k] for k in CHECKS)]
                f.write(f"\n{name}: {len(ids) - len(none)} of {len(ids)} by any check, by none: {' '.join(none) or 'no bug'}\n")
        shown = [i for i in what if i[0] == "R" and got[i].get("show", ("",))[0] == "shown"]
        f.write(f"\nreal bugs shown to be there: {len(shown)} of {len([i for i in what if i[0] == 'R'])}\n")
        missing = [f"{i}:{k}" for i in what for k in CHECKS if k not in got[i]]
        bad = [f"{i}:{k}" for i in [*what, *old] for k, v in (got.get(i) or old.get(i) or {}).items() if v[0] == "FAILED"]
        f.write(f"\ncells without a result: {len(missing)} {' '.join(missing[:20])}\nfailed: {' '.join(bad)}\n")
    print(open(f"{ROOT}/COUNTS.md").read())


if __name__ == "__main__":
    main()
