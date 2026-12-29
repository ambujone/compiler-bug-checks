import json, collections
F = {"PyTorch": ["mac-torch", "x86-torch"], "JAX": ["mac-jax", "x86-jax"], "tinygrad": ["mac-tinygrad-cpu", "mac-tinygrad-metal", "x86-tinygrad"]}
for fw, fs in F.items():
    for f in fs:
        R = [json.loads(l) for l in open("out/%s.jsonl" % f)]; print("\n==", f, "rows", len(R), "unique", len({(r["name"], r["mode"]) for r in R}))
        print("kind  T: run diff cancel loud | C: run diff cancel loud | T sites / C sites with a difference")
        tot = collections.Counter()
        for k in sorted({r["kind"] for r in R}):
            o = []; ss = []
            for t in (True, False):
                x = [r for r in R if r["kind"] == k and r["trig"] == t]; w = "cr" if fw == "tinygrad" else "ce"
                loud = [r for r in x if r["ec"]]; d = [r for r in x if r[w] and r[w][0] != "cancel" or fw == "tinygrad" and r["ce"] and r["ce"][0] != "cancel"]
                c = [r for r in x if r not in d and (r[w] and r[w][0] == "cancel")]; nocmp = [r for r in x if not r["ec"] and not r["checked_ce"] and not r["checked_cr"]]
                v = (len(x) - len(loud), len(d), len(c), len(loud)); o.append("%4d %4d %4d %4d" % v + (" NOCMP %d" % len(nocmp) if nocmp else "")); ss.append(dict(collections.Counter(r["name"].split("-")[-1] + "/" + r["mode"] for r in d)))
                for n, q in zip(("run", "diff", "cancel", "loud"), v): tot[("T" if t else "C") + n] += q
            print(k, " | ".join(o), "|", ss[0], "/", ss[1])
        print("total", dict(tot)); print("both agree but differ from the reference:", sum(1 for r in R if r["cr"] and r["cr"][0] != "cancel" and not r["ce"]))
