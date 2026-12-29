"""Programs for each kind. site(r, g, t) -> P. r: random.Random for structure, g: NumPy generator for data, t: trigger or control."""
import random, zlib
import numpy as np
F, I, L = np.float32, np.int32, np.int64
KINDS = "K01 K02 K03 K04 K05 K06 K07 K08 K09 K10 K11 K12 K13".split()

class P:
    """fn(B, *xs) -> list of outputs. With states: fn -> (outputs, new values of the states)."""
    def __init__(s, fn, xs, warm=None, diff=(), states=(), note=""):
        s.fn, s.xs, s.warm, s.diff, s.states, s.note = fn, xs, warm, list(diff), list(states), note

def post(r):
    """An operation after the site, so the site sits inside a larger kernel."""
    k = r.choice(["id", "id", "affine", "tanh", "sumlast", "twice"])
    def f(B, x):
        if k == "affine": return x * 2.0 + 1.0
        if k == "tanh": return B.fn("tanh", x * 0.25)
        if k == "sumlast" and x.ndim > 0: return B.sum(x, -1)
        if k == "twice" and x.ndim > 0: return B.cat([x, x * 3.0], 0)
        return x
    f.k = k
    return f

def shape(r, nd=None):
    nd = nd or r.choice([1, 2, 2, 3])
    return tuple(r.choice([1, 2, 3, 4, 5, 8, 17]) for _ in range(nd - 1)) + (r.choice([4, 7, 8, 16, 19, 33]),)

def fl(g, sh, lo=0.3, hi=2.0, sign=True):
    x = g.uniform(lo, hi, sh).astype(F)
    return x * g.choice(np.array([-1, 1], F), sh) if sign else x

S = {k: [] for k in KINDS}
def site(kind):
    def d(f): S[kind].append(f); return f
    return d

# K01 -------------------------------------------------------------------------------------------
def big(r, t):
    d, c = r.choice([("i32", 1 << 24), ("i32", (1 << 31) - 9), ("i64", 1 << 24), ("i64", 1 << 31), ("i64", 1 << 53), ("i64", (1 << 63) - 9)])
    return d, (c if t else 500)
def near(g, sh, c, d): return (np.int64(c) + g.integers(-3, 4, sh)).astype({"i32": I, "i64": L}[d])

@site("K01")
def cmp_const(r, g, t):
    sh = shape(r); d, c = big(r, t); k = c + r.choice([1, -1, 3]); op = r.choice(["eq", "ne", "lt", "ge", "gt", "le"]); p = post(r)
    def fn(B, x, w):
        m = {"eq": lambda: x == k, "ne": lambda: x != k, "lt": lambda: x < k, "ge": lambda: x >= k, "gt": lambda: x > k, "le": lambda: x <= k}[op]()
        return [m, p(B, B.where(m, w, w * 0.5))]
    return P(fn, [near(g, sh, c, d), fl(g, sh)], diff=[1])
@site("K01")
def cmp_two(r, g, t):
    sh = shape(r); d, c = big(r, t)
    return P(lambda B, x, y, w: [x == y, x < y, B.where(x > y, w, 0.0 * w), B.sum(B.cast(x == y, "i32"))], [near(g, sh, c, d), near(g, sh, c, d), fl(g, sh)], diff=[2])
@site("K01")
def minmax(r, g, t):
    sh = shape(r, 2); d, c = big(r, t); k = c + 1
    return P(lambda B, x, y: [B.maximum(x, y), B.minimum(x, B.full((), k, d)), B.clamp(x, c - 1, c + 1), B.amax(x, -1), B.argmax(x, -1)], [near(g, sh, c, d), near(g, sh, c, d)])
@site("K01")
def arith(r, g, t):
    sh = shape(r, 2); d, c = big(r, t); k = r.choice([2, 3, 7, 16]); 
    return P(lambda B, x: [x // k, x % k, x - (c - 2), (x // 2) + (x // 2), B.sum(x // 64, -1), B.cumsum(x // 64, -1)], [near(g, sh, c, d)])
@site("K01")
def const_fold(r, g, t):
    sh = shape(r, 1); d, c = big(r, t); k = c + 1
    def fn(B, x):
        z = B.full(sh, k, d)
        return [z, z - x, B.where(x > 0, z, z - 2), B.cast(z % 1000, "f32"), B.sum(z // 64)]
    return P(fn, [near(g, sh, 5, d)])
@site("K01")
def index_value(r, g, t):
    n = r.choice([4, 8, 19]); d, c = big(r, t)
    return P(lambda B, x, w: [B.take(w, B.cast(x % n, "i64"), 0), B.where(B.arange(0, n, d) + (c - 3) == c + 1, w, 0.0 * w)], [near(g, (n,), c, d), fl(g, (n,))], diff=[1])
@site("K01")
def cast_back(r, g, t):
    sh = shape(r, 2); d, c = big(r, t); o = "i64" if d == "i32" else "i32"
    def fn(B, x):
        y = B.cast(x, "i64"); return [y + 1, (y * 1) == c + 1, B.cast(y % 1024, o), B.cast(x == c, "f32")]
    return P(fn, [near(g, sh, c, d)])

# K02 -------------------------------------------------------------------------------------------
def k02(core):
    @site("K02")
    def s(r, g, t):
        sh = shape(r, 2); z = 0 if t else r.choice([1, 2]); p = post(r); lr = r.choice([0.5, 0.1])
        def fn(B, w, x):
            def loss(w): return B.sum(p(B, core(B, w, z, sh)) * 0.5) + B.sum(w * x) * 0.1
            gw, = B.grad(loss, (0,))(w)
            return [gw], [w - gw * lr]
        def fwd(B, w, x):
            q = core(B, w, z, sh); return [p(B, q)], [core(B, w - x * lr, z, sh)[..., z:z + sh[1]] if z else core(B, w - x * lr, z, sh)]
        useg = r.random() < 0.6
        return P(fn if useg else fwd, [fl(g, sh), fl(g, sh)], states=[0], note="grad-in-step" if useg else "forward-step")
    s.__name__ = core.__name__
@k02
def pad_zero(B, w, z, sh): return B.pad(w, z, z)
@k02
def pad_sq(B, w, z, sh): return B.pad(w * w, z, z)
@k02
def cat_empty(B, w, z, sh): return B.cat([w[..., :z], w, w[..., sh[1] - z:]], -1)
@k02
def slice_pad(B, w, z, sh): return B.pad(w[..., z:sh[1]], z, 0) if not z else B.pad(w[..., z:sh[1]], z, 2 * z)
@k02
def roll_zero(B, w, z, sh): return B.pad(B.roll(w, z), z, z)
@k02
def pad_twice(B, w, z, sh): return B.pad(B.pad(w * 2.0, z, 0), 0, z)

# K03 -------------------------------------------------------------------------------------------
def k03(core):
    @site("K03")
    def s(r, g, t):
        sh = shape(r, 2)
        return P(lambda B, a, b, x: core(B, a, b, x, t), [fl(g, sh), fl(g, sh), fl(g, sh)], states=[0, 1])
    s.__name__ = core.__name__
@k03
def same(B, a, b, x, t): v = a * 0.5 + x; return [v], [v, v if t else v + 1.0]
@k03
def same_param(B, a, b, x, t): v = a + b * x; return [], [v, v if t else v * 2.0]
@k03
def input_twice(B, a, b, x, t): return [B.sum(a - b)], [x, x if t else x * 2.0]
@k03
def view(B, a, b, x, t):
    v = a * x + b; w = v if t else v - 1.0; return [], [v, B.swap(B.swap(w, 0, 1), 0, 1)]
@k03
def old_state(B, a, b, x, t): v = a + x; return [b * 1.0], [v, v if t else a * 3.0]
@k03
def cse(B, a, b, x, t): return [], [B.fn("tanh", a * x), B.fn("tanh", a * x if t else b * x)]
@k03
def const_two(B, a, b, x, t):
    z = B.full(x.shape, 0.25, "f32"); return [a + b], [z, z if t else z + 1.0]

# K04 -------------------------------------------------------------------------------------------
def k04(core, nstate=1, diff=()):
    @site("K04")
    def s(r, g, t):
        sh = () if t else (4,); xs = [np.asarray(fl(g, sh), F) for _ in range(3)]; c = r.choice([0.5, 1.5, 3.0])
        return P(lambda B, a, b, x: core(B, a, b, x, c), xs, states=list(range(nstate)), diff=diff)
    s.__name__ = core.__name__
@k04
def ema(B, a, b, x, c): v = a * 0.75 + x * 0.25; return [v * c], [v]
@k04
def chain(B, a, b, x, c): return [a + b], [B.where(x > 0, a * c, b - x)]
def two(B, a, b, x, c): return [a * b], [a + x, b * x + a]
k04(two, 2)
def counter(B, a, b, x, c):
    n = B.cast(B.cast(a, "i32") + 1, "f32"); return [x / n], [n, b * 0.9 + x * x]
k04(counter, 2)
def pure(B, a, b, x, c): return [B.maximum(a, b) * c, B.fn("exp", a * 0.1) + x, B.where(a > b, x, a * b)]
k04(pure, 0, (0, 1, 2))
def reduce0(B, a, b, x, c): return [B.sum(a * b), B.amax(x * c), B.fn("tanh", B.sum(a) + b)]
k04(reduce0, 0, (0, 1, 2))

# K05 -------------------------------------------------------------------------------------------
@site("K05")
def attn(r, g, t):
    b, h, n, d = r.choice([1, 2]), r.choice([1, 2, 3]), r.choice([5, 8, 17]), r.choice([4, 8]); k = r.choice([-2, -1, 1, 2]) if t else 0; sc = r.choice([d ** -0.5, 1.0])
    def fn(B, q, ke, v):
        s = B.matmul(q, B.swap(ke, 2, 3)) * sc
        s = B.where(B.tril(n, n, k), s, B.full((), -1e9, "f32")); return [B.matmul(B.softmax(s), v)]
    return P(fn, [fl(g, (b, h, n, d)) for _ in range(3)], diff=[0, 1, 2])
@site("K05")
def attn_linear(r, g, t):
    n, d = r.choice([5, 8, 17]), r.choice([4, 8]); k = r.choice([-2, -1, 1, 2]) if t else 0; h = 2
    def fn(B, x, wq, wk, wv):
        f = lambda w: B.swap(B.reshape(B.matmul(x, w), (2, n, h, d // h)), 1, 2)
        s = B.matmul(f(wq), B.swap(f(wk), 2, 3)) / float((d // h) ** 0.5)
        o = B.matmul(B.softmax(B.where(B.tril(n, n, k), s, B.full((), -1e9, "f32"))), f(wv))
        return [B.reshape(B.swap(o, 1, 2), (2, n, d))]
    return P(fn, [fl(g, (2, n, d))] + [fl(g, (d, d), 0.1, 0.6) for _ in range(3)], diff=[0, 1, 2, 3])
@site("K05")
def cached(r, g, t):
    n, d = r.choice([6, 9]), 4; k = r.choice([-2, -1, 1, 2]) if t else 0
    def fn(B, K, V, pos, q, x):  # one decode step with a cache, keys j <= pos + k
        j = B.arange(0, n, "i64"); here = B.reshape(j == pos, (n, 1))
        K2, V2 = B.where(here, x, K), B.where(here, x * 0.5, V)
        s = B.matmul(q, B.swap(K2, 0, 1)); s = B.where(j <= pos + k, s, B.full((), -1e9, "f32"))
        return [B.matmul(B.softmax(s), V2)], [K2, V2, pos + 1]
    return P(fn, [fl(g, (n, d)), fl(g, (n, d)), np.asarray(2, L), fl(g, (1, d)), fl(g, (1, d))], states=[0, 1, 2])
@site("K05")
def window(r, g, t):
    n, d = r.choice([6, 9, 16]), 4; k = r.choice([-2, -1, 1, 2]) if t else 0; w = r.choice([2, 3])
    def fn(B, q, v):
        m = B.tril(n, n, k) & ~B.tril(n, n, k - w)
        s = B.where(m, B.matmul(q, B.swap(q, 0, 1)), B.full((), -1e9, "f32")); return [B.matmul(B.softmax(s), v), m]
    return P(fn, [fl(g, (n, d)), fl(g, (n, d))], diff=[0, 1])
@site("K05")
def sum_mask(r, g, t):
    n = r.choice([5, 8, 19]); k = r.choice([-2, -1, 1, 2]) if t else 0
    return P(lambda B, x, y: [B.matmul(x * B.cast(B.tril(n, n, k), "f32"), y), B.sum(B.where(B.tril(n, n, k), x, 0.0 * x), 0)], [fl(g, (n, n)), fl(g, (n, 3))], diff=[0, 1])

# K06 -------------------------------------------------------------------------------------------
def perm(g, b, n): return np.stack([g.permutation(n) for _ in range(b)]).astype(L)
def distinct(g, b, n): return (np.stack([g.permutation(n) for _ in range(b)]) * 0.37 - 1.1).astype(F)
@site("K06")
def gather_shared(r, g, t):
    b, n = r.choice([2, 3, 5]), r.choice([4, 8, 19]); p = post(r); i = perm(g, 1 if t else b, n)
    return P(lambda B, x, i: [p(B, B.gather(x, B.broadcast(i, (b, n)), 1))], [fl(g, (b, n)), i], diff=[0])
@site("K06")
def argsort_shared(r, g, t):
    b, n = r.choice([2, 3, 5]), r.choice([4, 8, 19]); k = distinct(g, 1 if t else b, n)
    return P(lambda B, x, k: [B.gather(x, B.broadcast(B.argsort(k), (b, n)), 1), B.broadcast(B.sort(k), (b, n)) * x], [fl(g, (b, n)), k], diff=[0])
@site("K06")
def sort_broadcast(r, g, t):
    b, n = r.choice([2, 3, 5]), r.choice([4, 8, 19]); k = distinct(g, 1 if t else b, n); p = post(r)
    return P(lambda B, x, k: [B.argsort(B.broadcast(k, (b, n)) * 1.0), p(B, B.sort(B.broadcast(k, (b, n))) + x)], [fl(g, (b, n)), k], diff=[0, 1])
@site("K06")
def take_shared(r, g, t):
    b, n = r.choice([2, 3]), r.choice([4, 8, 17]); d = 3; i = perm(g, 1 if t else b, n)
    return P(lambda B, x, i: [B.gather(x, B.broadcast(B.reshape(i, (-1, n, 1)), (b, n, d)), 1), B.take(x, i[0], 1) * 2.0], [fl(g, (b, n, d)), i], diff=[0])
@site("K06")
def inverse(r, g, t):
    b, n = r.choice([2, 4]), r.choice([5, 8, 16]); i = perm(g, 1 if t else b, n)
    def fn(B, x, i):
        j = B.broadcast(i, (b, n)); return [B.gather(B.gather(x, j, 1), B.argsort(j), 1), B.cumsum(B.gather(x, j, 1), 1)]
    return P(fn, [fl(g, (b, n)), i], diff=[0])

# K07 -------------------------------------------------------------------------------------------
def k07(core):
    @site("K07")
    def s(r, g, t):
        b, d, m = r.choice([2, 3, 4]), r.choice([3, 4, 8]), r.choice([2, 3])
        def fn(B, w, acc, x, y):
            a = acc * 0.0; ls = 0.0
            for q in range(m):
                f = lambda w: core(B, w, x[q], y[q], b, t)
                gr, = B.grad(f, (0,))(w); a = a + gr; ls = ls + f(w)
            return [a, ls], [w - a * 0.1, a]
        return P(fn, [fl(g, (d,)), fl(g, (d,)), fl(g, (m, b, d)), fl(g, (m, b), sign=False)], states=[0, 1])
    s.__name__ = core.__name__
@k07
def weighted(B, w, x, y, b, t): return B.sum(B.matmul(x, w) * y) / (B.sum(y) if t else float(b))
@k07
def squares(B, w, x, y, b, t):
    e = B.matmul(x, w) - y; return B.sum(e * e) / (B.sum(B.abs(x)) if t else float(b))
@k07
def rowshare(B, w, x, y, b, t):
    q = x * w; return B.sum(q * q / (B.sum(x * x, 0) if t else float(b)))
@k07
def of_param(B, w, x, y, b, t):
    q = B.fn("exp", B.matmul(x, w) * 0.2); return B.sum(q * y / (B.sum(q) if t else float(b)))
@k07
def centered(B, w, x, y, b, t):
    q = B.matmul(x, w); q = q - (B.sum(q, 0) / float(b) if t else 0.5); return B.sum(q * q * y)

# K08 -------------------------------------------------------------------------------------------
@site("K08")
def mul_wrap(r, g, t):
    sh = shape(r, 2); a = r.choice([1 << 40, 3037000500, (1 << 62) + 1]) if t else 77; n = r.choice([7, 16])
    return P(lambda B, x: [x * a, x * a + x, (x * a) >> 3, B.sum(x * a, -1), B.cumsum(x * a, -1)], [g.integers(1 << 20, 1 << 33, sh) if t else g.integers(1, 90, sh)])
@site("K08")
def add_wrap(r, g, t):
    sh = shape(r, 1); d = r.choice(["i32", "i64"]); m = (1 << 31 if d == "i32" else 1 << 63) - 1 if t else 900; k = r.choice([1, 5, 100])
    return P(lambda B, x: [x + k, (x + k) > x, (x + k) - k, -x - k, B.where(x + k < 0, x, x * 0)], [(m - g.integers(0, 4, sh)).astype({"i32": I, "i64": L}[d])])
@site("K08")
def slice_end(r, g, t):
    n = r.choice([8, 17]); e = (1 << 63) - 1 if t else n; s0 = -(1 << 62) if t else 0; k = r.choice([1, 2])
    return P(lambda B, x: [x[..., k:e] * 2.0, x[..., s0:n - k] + 1.0, x[..., s0:e]], [fl(g, (2, n))], diff=[0])
@site("K08")
def virtual(r, g, t):
    n = 1 << r.choice([31, 33, 40, 62]) if t else 64; m = r.choice([4, 9]); d = r.choice([1, 2])
    def fn(B, x):
        v = B.broadcast(B.reshape(x, (m, 1)), (m, n)); return [v[:, n - 5:n - 1] * 2.0, B.sum(v[1:3, n - 7:], 1)]
    return P(fn, [fl(g, (m,))])  # no gradient: it would fill 2^33 values
@site("K08")
def far_range(r, g, t):
    a = r.choice([1 << 31, 1 << 53, (1 << 63) - 40]) if t else 100; n = r.choice([5, 16])
    return P(lambda B, x: [B.arange(a, a + n, "i64"), B.arange(a, a + n, "i64") + x, B.arange(a, a + n, "i64") % 7, B.arange(a, a + n, "i64") > a + 2], [g.integers(0, 9, (n,))])
@site("K08")
def index_math(r, g, t):
    n = r.choice([7, 12]); a = r.choice([1 << 31, 1 << 40]) if t else 3
    return P(lambda B, w, i: [B.take(w, (i * a + 5) % n, 0), B.take(w, (i * a) // a, 0) * 2.0], [fl(g, (n, 2)), g.integers(0, n, (6,))], diff=[0])

# K09 -------------------------------------------------------------------------------------------
def k09(core, minlen=0):
    @site("K09")
    def s(r, g, t):
        n = r.choice([8, 16, 33]); sm = r.choice([v for v in (0, 1, 2, 5, 7) if v >= minlen]) if t else n; p = post(r)
        mk = lambda m: [fl(g, (3, m)), fl(g, (3, m))]
        return P(lambda B, x, y: [p(B, o) for o in core(B, x, y)], mk(sm), warm=[mk(n), mk(n), mk(n - 1)] if t else [mk(n), mk(n)], diff=[0, 1])
    s.__name__ = core.__name__
@k09
def plain(B, x, y): return [x * y + 1.0, B.sum(x, 1)]
@k09
def rev_cat(B, x, y): return [B.cat([x, y], 1), B.cumsum(x, 1)]
@k09
def norm_len(B, x, y): return [B.sum(x * y, 1) / float(x.shape[1] + 1), B.softmax(x)]
k09(lambda B, x, y: [B.amax(x, 1), B.matmul(x, B.swap(y, 0, 1))], 1)
@k09
def tail(B, x, y): return [x[:, -3:] * 2.0, B.pad(y, 1, 1)]
@k09
def pos(B, x, y): return [x + B.cast(B.arange(0, x.shape[1], "i64"), "f32"), B.where(x > y, x, y)]

# K10 -------------------------------------------------------------------------------------------
def tied(r, g, t):
    sh = shape(r, 2); a = fl(g, sh); b = fl(g, sh)
    if t: m = g.random(sh) < 0.6; b = np.where(m, a, b)
    return sh, a, b
@site("K10")
def max_tie(r, g, t):
    sh, a, b = tied(r, g, t); p = post(r); return P(lambda B, a, b: [p(B, B.maximum(a, b)), B.minimum(a, b) * 2.0], [a, b], diff=[0, 1])
@site("K10")
def amax_tie(r, g, t):
    sh = shape(r, 2); x = g.integers(0, 3, sh).astype(F) if t else distinct(g, *sh); ax = r.choice([-1, None]); return P(lambda B, x: [B.amax(x, ax) * 3.0], [x], diff=[0])
@site("K10")
def argmax_tie(r, g, t):
    sh = shape(r, 2); x = g.integers(0, 3, sh).astype(r.choice([F, I])) if t else distinct(g, *sh); return P(lambda B, x: [B.argmax(x, -1), B.argmax(x * 2, -1)], [x])
@site("K10")
def clamp_tie(r, g, t):
    sh = shape(r, 2); x = g.integers(-2, 3, sh).astype(F) + (0 if t else F(0.25)); p = post(r); return P(lambda B, x: [p(B, B.clamp(x, -1.0, 1.0)), B.maximum(x, 0.0 * x)], [x], diff=[0])
@site("K10")
def abs_tie(r, g, t):
    sh = shape(r, 2); x = g.integers(-1, 2, sh).astype(F) + (0 if t else F(0.25)); return P(lambda B, x: [B.abs(x), B.maximum(x, -x) * 2.0], [x], diff=[0])

# K11 -------------------------------------------------------------------------------------------
def base(r, g, sh, t):
    x = fl(g, sh, sign=False)
    return np.where(g.random(sh) < 0.35, F(0), x * g.choice(np.array([-1, 1], F), sh)) if t else x
@site("K11")
def pow_tensor(r, g, t):
    sh = shape(r, 2); z = g.choice(np.array([0, 1, 2, -1, 3, 0.5], F) if t else np.array([1.5, 2, -1, 3], F), sh); p = post(r); return P(lambda B, x, z: [p(B, B.pow(x, z))], [base(r, g, sh, t), z], diff=[0, 1])
def k11(e):
    @site("K11")
    def s(r, g, t):
        sh = shape(r, 2); p = post(r); return P(lambda B, x: [p(B, x ** e), x ** e * x], [base(r, g, sh, t)], diff=[0])
    s.__name__ = "pow_%s" % e
for e in (0, 2, -1, 0.5, 3, 0.0, 1): k11(e)
@site("K11")
def const_base(r, g, t):
    sh = shape(r, 2); c = r.choice([0.0, 0.0, -2.0]) if t else 2.0; z = g.integers(0, 4, sh).astype(F); return P(lambda B, z: [c ** z] if B.name != "numpy" else [np.power(F(c), z)], [z], diff=[0])
@site("K11")
def int_pow(r, g, t):
    sh = shape(r, 2); e = 0 if t else 2; return P(lambda B, x: [x ** e, x ** 3], [g.integers(-3, 4, sh).astype(r.choice([I, L])) if t else g.integers(1, 5, sh).astype(I)])

# K12 -------------------------------------------------------------------------------------------
def nn(g, sh, t):
    x = fl(g, sh, sign=False); return np.where(g.random(sh) < 0.4, F(0), x) if t else x
def k12(core, pre=lambda B, x: x):
    @site("K12")
    def s(r, g, t):
        sh = shape(r, 2); p = post(r); x = nn(g, sh, t)
        if t: x[0] = 0
        return P(lambda B, x: [p(B, o) for o in core(B, x)], [x], diff=[0])
    s.__name__ = getattr(core, "__name__", "lam")
@k12
def sqrt(B, x): return [B.fn("sqrt", x), x * 2.0]
@k12
def norm(B, x): return [B.fn("sqrt", B.sum(x * x, -1))]
@k12
def rsqrt(B, x): return [B.rsqrt(x)]
@k12
def unit(B, x): return [x / B.abs(x)]
@k12
def sqrt_sq(B, x): return [B.fn("sqrt", x * x), B.fn("sqrt", x) * B.fn("sqrt", x)]
@k12
def safe(B, x): return [B.where(x > 0, B.fn("sqrt", x), 0.0 * x)]
@k12
def logx(B, x): return [B.fn("log", x), B.fn("exp", B.fn("log", x))]

# K13 -------------------------------------------------------------------------------------------
def zz(g, sh, t): return g.choice(np.array([0.0, -0.0], F), sh) if t else fl(g, sh)
def k13(core):
    @site("K13")
    def s(r, g, t):
        sh = shape(r, 2); return P(lambda B, a, b: [1.0 / o for o in core(B, a, b)], [zz(g, sh, t), zz(g, sh, t)])
    s.__name__ = core.__name__
@k13
def neg(B, a, b): return [-a, 0.0 - a, a * -1.0]
@k13
def addzero(B, a, b): return [a + 0.0, a - 0.0, a + b, a - b]
@k13
def mulz(B, a, b): return [a * 1.0, a * b, a * 0.5, a / 2.0]
@k13
def absz(B, a, b): return [B.abs(a), B.abs(-a), B.fn("sqrt", a * a)]
@k13
def wherez(B, a, b): return [B.where(a == b, a, b), B.where(a > b, a, b), B.where(a == 0.0, a, b * 1.0)]
@k13
def sumz(B, a, b): return [B.sum(a, -1), B.cumsum(a, -1), B.cat([a, b], 0) * 1.0]
@k13
def fnz(B, a, b): return [B.fn("sin", a), B.fn("tanh", a), B.fn("trunc", a), B.fn("floor", a), B.fn("ceil", a), B.fn("round", a)]
@k13
def distr(B, a, b): return [a * 2.0 + a * 3.0, (a + b) * 2.0, -(a - b), -(a + b)]
# maximum and minimum of +0 and -0 stand apart: IEEE 754-2008 maxNum allows either sign
@k13
def maxz(B, a, b): return [B.maximum(a, b), B.minimum(a, b), B.amax(a, -1)]

def make(kind, num, trig):
    seed = "%s-%d" % (kind, num); sites = S[kind]; f = sites[num % len(sites)]
    r = random.Random(seed); g = np.random.default_rng(zlib.crc32(seed.encode()))
    p = f(r, g, trig); p.name = "%s-%02d-%s-%s" % (kind, num, "T" if trig else "C", f.__name__.replace("<lambda>", "amax_mm"))
    if p.warm is None:  # two more data sets of the same distribution
        p.warm = []
        for q in (1, 2):
            r2 = random.Random(seed); g2 = np.random.default_rng(zlib.crc32((seed + str(q)).encode())); p.warm.append(f(r2, g2, trig).xs)
    return p
