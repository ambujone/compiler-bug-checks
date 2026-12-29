"""python go.py clean | recent COMMIT | bugs TAG CHECKS CUT GROUP...  where a group is R38,R39 and CHECKS c1,cuda1"""
import sys, modal
f = lambda n: modal.Function.from_name("frugl-rq3", n)
a = sys.argv[1:]
if a[0] == "clean": print(f("clean").spawn().object_id)
elif a[0] == "recent": print(f("recent").spawn(a[1]).object_id)
elif a[0] == "digests":
    new = [["c", "1"], ["cuda", "1"], ["cuda", "0"]]
    old = [["cuda", "0"]]
    print(f("digests").spawn([[b, new] for b in a[1].split(",")] + [[b, old] for b in a[2].split(",")]).object_id)
else:
    checks = [(c[:-1], c[-1]) for c in a[2].split(",")]
    for g in a[4:]: print(g, f("bugs").spawn(g.split(","), checks, int(a[3]), a[1]).object_id)
