"""run.py <torch|jax|tinygrad> <kinds,comma> <from> <to> <out.jsonl> [fault]. One line for each program."""
import sys, json, time, os, warnings
warnings.filterwarnings("ignore")
fw, kinds, lo, hi, out = sys.argv[1], sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
fault = sys.argv[6] if len(sys.argv) > 6 else ""
import numpy as np
np.seterr(all="ignore")
import gen, ops

BREAK = [None]
def cmp(a, b):
    """'' if equal under the rules of PLAN.md, else (class, text)"""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return "shape", "%s %s" % (a.shape, b.shape)
    if a.size == 0: return None
    if a.dtype.kind in "iub" or b.dtype.kind in "iub":
        m = a != b
        if (a.dtype.kind == "f") != (b.dtype.kind == "f"): return "dtype", "%s %s" % (a.dtype, b.dtype)
    else:
        fa, fb = np.isfinite(a), np.isfinite(b)
        m = (fa != fb) | (~fa & ~fb & ~((np.isnan(a) & np.isnan(b)) | (a == b)))
        with np.errstate(all="ignore"):
            d = np.abs(a.astype(np.float64) - b.astype(np.float64)); big = np.maximum(np.abs(a), np.abs(b))
            f = fa & fb & (d > 1e-4 * big)
        if f.any() and not m.any():
            sc = max(1.0, float(np.max(np.where(fa & fb, big, 0))))
            if (d[f] <= 2e-6 * sc).all(): return "cancel", "%g" % d[f].max()
        m = m | f
    if not m.any(): return None
    i = tuple(int(v[0]) for v in np.nonzero(m)) if m.ndim else ()
    return "WRONG", "at %s: %r against %r, %d of %d" % (i, a[i].item(), b[i].item(), int(m.sum()), m.size)

def pick(rs):
    rs = [r for r in rs if r]
    for c in ("WRONG", "shape", "dtype", "cancel"):
        for r in rs:
            if r[0] == c: return r
    return None

def weights(outs): return [np.asarray(np.cos(np.arange(int(np.prod(np.shape(o)))) * 1.7 + 0.3), np.float32).reshape(np.shape(o)) for o in outs]

def lossy(B, p, ws):
    def L(*xs):
        o = p.fn(B, *xs); tot = None
        for a, w in zip(o, ws):  # w None: not a float output. The weights follow the shape of this call
            if w is None: continue
            v = B.sum(a * w_conv(B, weights([np.empty(tuple(a.shape))])[0])); tot = v if tot is None else tot + v
        return tot
    return L

if fw == "torch":
    import torch; torch.set_num_threads(int(os.environ.get("NT", "2")))
    B = ops.T(); w_conv = lambda B, w: torch.from_numpy(np.array(w))
    def arr(x): return torch.from_numpy(np.array(x))
    def run(p, compiled, grad, PB):
        torch._dynamo.reset()
        if p.states:
            def step(*xs):
                with torch.no_grad() if not needs_grad(p) else torch.enable_grad():
                    o, new = p.fn(PB if compiled else B, *xs)
                    for i, n in zip(p.states, new): xs[i].copy_(n)
                return list(o)
            f = tc(step) if compiled else step
            xs = [arr(x) for x in p.xs]; res = []
            for _ in range(3): res += [np.array(v.detach().numpy()) if torch.is_tensor(v) else np.asarray(v) for v in f(*xs)]; res += [np.array(xs[i].numpy()) for i in p.states]
            return res
        g = lambda *xs: p.fn(PB if compiled else B, *xs)
        f = tc(g) if compiled else g
        for data in list(p.warm[:3] if p.name.startswith("K09") else []) + [p.xs]:
            xs = [arr(x) for x in data]
            if grad:
                for i in p.diff: xs[i].requires_grad_(True)
            o = f(*xs)
        if not grad: return [v.numpy() for v in o]
        ws = grad
        L = sum((v * torch.from_numpy(w)).sum() for v, w in zip(o, ws) if w is not None and v.requires_grad)
        gs = torch.autograd.grad(L, [xs[i] for i in p.diff], allow_unused=True)
        return [np.zeros(0) if v is None else v.numpy() for v in gs]
    def tc(f):  # one graph if possible, the mark BREAK[0] says when not
        a = torch.compile(f, fullgraph=True); b = []
        def h(*xs):
            if not b:
                keep = [x.detach().clone() for x in xs]
                try: return a(*xs)
                except torch._dynamo.exc.Unsupported as e:
                    BREAK[0] = str(e).split("\n")[0][:80]; torch._dynamo.reset(); b.append(torch.compile(f))
                    with torch.no_grad():
                        for x, k in zip(xs, keep): x.copy_(k)
            return b[0](*xs)
        return h
    def needs_grad(p): return p.note == "grad-in-step" or p.name.startswith("K07")
elif fw == "jax":
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false")
    import jax; jax.config.update("jax_enable_x64", os.environ.get("X64", "1") == "1"); jax.config.update("jax_platforms", "cpu")
    import jax.numpy as jnp
    B = ops.J(); w_conv = lambda B, w: jnp.asarray(w)
    def run(p, compiled, grad, PB):
        import contextlib
        Q = PB if compiled else B
        with (contextlib.nullcontext() if compiled else jax.disable_jit()):
            if p.states:
                g = lambda *xs: p.fn(Q, *xs); f = jax.jit(g, donate_argnums=tuple(p.states)) if compiled else g
                xs = [jnp.array(x) for x in p.xs]; res = []
                for _ in range(3):
                    o, new = f(*xs); res += [np.array(v) for v in o]
                    for i, n in zip(p.states, new): xs[i] = n
                    res += [np.array(xs[i]) for i in p.states]
                    if compiled and len({id(x) for x in xs}) < len(xs): xs = [jnp.array(np.array(x)) for x in xs]
                return res
            g = (lambda *xs: jax.grad(lossy(Q, p, grad), argnums=tuple(p.diff))(*xs)) if grad else (lambda *xs: p.fn(Q, *xs))
            f = jax.jit(g) if compiled else g
            for data in list(p.warm[:3] if p.name.startswith("K09") else []) + [p.xs]: o = f(*[jnp.asarray(x) for x in data])
            return [np.array(v) for v in o]
else:
    from tinygrad import Tensor, TinyJit
    B = ops.G(); w_conv = lambda B, w: Tensor(np.array(w))
    def num(v): return v.numpy()
    def run(p, compiled, grad, PB):
        """compiled: TinyJit, else a plain realize"""
        Q = PB if compiled else B
        if p.states:
            def step(*xs):
                o, new = p.fn(Q, *xs)
                o = [v.clone() for v in o]
                as_ = [xs[i].assign(n) for i, n in zip(p.states, new)]
                Tensor.realize(*o, *as_); return o
            f = TinyJit(step) if compiled else step
            xs = [Tensor(np.array(x)).clone().realize() for x in p.xs]; res = []
            for _ in range(4): res += [np.array(num(v)) for v in f(*xs)]; res += [np.array(num(xs[i])) for i in p.states]
            return res
        def g(*xs):
            if grad:
                L = lossy(Q, p, grad)(*xs); o = L.gradient(*[xs[i] for i in p.diff])
            else: o = p.fn(Q, *xs)
            o = [v.clone() for v in o]; Tensor.realize(*o); return o
        f = TinyJit(g) if compiled else g
        for data in (p.warm + [p.xs] if compiled else [p.xs]): o = f(*[Tensor(np.array(x)).clone().realize() for x in data])
        return [np.array(num(v)) for v in o]

def tiny_var(p, compiled):
    """K09 for tinygrad: a Variable gives the length, the buffer keeps the full length. Sums only, since outputs need a fixed shape."""
    from tinygrad import Variable
    full = [np.array(x) for x in p.warm[0]]; n = full[0].shape[1]; m = p.xs[0].shape[1]; v = Variable("n", 1, n)
    def g(x, y, b):
        a, c = x[:, :b], y[:, :b]
        o = [a.sum(1), (a * c + 1.0).sum(1), a.max(1), (a > c).where(a, c).sum()]; o = [q.contiguous() for q in o]; Tensor.realize(*o); return o
    f = TinyJit(g) if compiled else g; X = [Tensor(x).clone().realize() for x in full]
    for q in ([n, n - 1, m] if compiled else [m]): o = f(X[0], X[1], v.bind(q))
    x, y = full[0][:, :m], full[1][:, :m]
    return [np.array(q.numpy()) for q in o], [x.sum(1), (x * y + 1).sum(1), x.max(1), np.maximum(x, y).sum()]

def np_ref(p):
    n = ops.N(); xs = [np.array(x) for x in p.xs]
    if not p.states: return [np.asarray(v) for v in p.fn(n, *xs)]
    res = []
    for _ in range(4 if fw == "tinygrad" else 3):
        o, new = p.fn(n, *xs); o = [np.array(v) for v in o]
        for i, v in zip(p.states, new): np.copyto(xs[i], v)
        res += o + [np.array(xs[i]) for i in p.states]
    return res

def torch_grad(p, ws):
    import torch
    b = ops.T(); xs = [torch.from_numpy(np.array(x)) for x in p.xs]
    for i in p.diff: xs[i].requires_grad_(True)
    o = p.fn(b, *xs); L = sum((v * torch.from_numpy(w)).sum() for v, w in zip(o, ws) if w is not None and v.requires_grad)
    return [np.zeros(tuple(x.shape), np.float32) if v is None else v.numpy() for v, x in zip(torch.autograd.grad(L, [xs[i] for i in p.diff], allow_unused=True), [xs[i] for i in p.diff])]
def torch_state(p):
    import torch
    b = ops.T(); xs = [torch.from_numpy(np.array(x)) for x in p.xs]; res = []
    for _ in range(4):
        o, new = p.fn(b, *xs); res += [np.array(v.detach().numpy()) for v in o]
        for i, v in zip(p.states, new): xs[i].copy_(v)
        res += [np.array(xs[i].numpy()) for i in p.states]
    return res

class Fault:
    """a planted fault in the compiled side, to check the harness"""
    def __init__(s, b): s.b = b
    def __getattr__(s, k):
        f = getattr(s.b, k)
        if fault == "f32const" and k == "full": return lambda sh, v, d: f(sh, int(np.float32(v)) if d[0] == "i" and v < 1 << 60 else v, d)
        if fault == "zeropad" and k == "pad": return lambda x, a, b: f(x, a, b) * (0.0 if a == b == 0 else 1.0)
        if fault == "signzero" and k == "abs": return lambda x: -f(x)
        if fault == "wherefault" and k == "where": return lambda c, a, b: f(c, a, a * 0)
        return f

FB = Fault(B) if fault else B
def attempt(f, *a):
    signal.alarm(90)
    try: return f(*a), None
    except BaseException as e:
        if isinstance(e, KeyboardInterrupt): raise
        return None, "%s: %s" % (type(e).__name__, str(e).strip().split("\n")[0][:200])
    finally: signal.alarm(0)

import signal
def late(*a): raise TimeoutError("over 90 s")
signal.signal(signal.SIGALRM, late)
fo = open(out, "a")
for k in kinds:
    for n in range(lo, hi):
        for trig in (True, False):
            p = gen.make(k, n, trig); modes = ["fwd"] + (["grad"] if p.diff and not p.states else [])
            if fw == "jax" and "virtual" in p.name and trig: continue  # op by op needs more than 30 GB
            if fw == "tinygrad" and k == "K09" and p.xs[0].shape[1] > 0: modes.append("var")
            ref, eref = attempt(np_ref, p); src = "numpy"
            for mode in modes:
                t0 = time.time(); ws = None
                if mode == "grad":
                    if ref is None: continue
                    ws = weights(ref); ws = [w if np.asarray(o).dtype.kind == "f" else None for w, o in zip(ws, ref)]
                if mode == "var":
                    cc, ec = attempt(tiny_var, p, True); e2, ee = attempt(tiny_var, p, False)
                    c, e, r, er = cc and cc[0], e2 and e2[0], (cc or e2 or (0, None))[1], ""
                else: c, ec = attempt(run, p, True, ws, FB); e, ee = attempt(run, p, False, ws, FB)
                if mode != "var": r, er = (ref, eref) if mode == "fwd" else (None, "")
                if r is None and mode == "fwd" and p.states and fw != "torch": r, er = attempt(torch_state, p); src = "torch"
                if mode == "grad" and fw == "tinygrad": r, er = attempt(torch_grad, p, ws); src = "torch"
                if c is not None and fault == "secondstate" and len(p.states) > 1 and len(c) > 1: c[-1] = np.array(p.xs[p.states[-1]])
                rec = dict(fw=fw, kind=k, num=n, trig=trig, name=p.name, mode=mode, note=p.note, ec=ec, ee=ee, er=er, ref=src, s=0)
                rec["ce"] = pick([cmp(a, b) for a, b in zip(c, e)]) if c is not None and e is not None else None
                rec["cr"] = pick([cmp(a, b) for a, b in zip(c, r)]) if c is not None and r is not None else None
                rec["er_"] = pick([cmp(a, b) for a, b in zip(e, r)]) if e is not None and r is not None else None
                rec["checked_ce"] = c is not None and e is not None; rec["checked_cr"] = c is not None and r is not None
                rec["brk"] = BREAK[0]; BREAK[0] = None
                rec["s"] = round(time.time() - t0, 2)
                fo.write(json.dumps(rec) + "\n"); fo.flush()
