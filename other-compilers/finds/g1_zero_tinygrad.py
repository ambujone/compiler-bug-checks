import numpy as np, tinygrad
from tinygrad import Tensor
z = np.array([-0.0, 0.0, -0.5], np.float32); one = np.float32(1)
F = {"x": (lambda x: x, lambda x: x), "-x": (lambda x: -x, lambda x: -x), "x*-1.0": (lambda x: x * -1.0, lambda x: x * -1.0), "0.0-x": (lambda x: 0.0 - x, lambda x: 0.0 - x), "x+0.0": (lambda x: x + 0.0, lambda x: x + 0.0),
     "x-x": (lambda x: x - x, lambda x: x - x), "abs": (lambda x: x.abs(), np.abs), "sqrt(x*x)": (lambda x: (x * x).sqrt(), lambda x: np.sqrt(x * x)),
     "relu/max(x,0)": (lambda x: x.maximum(0.0 * x), lambda x: np.maximum(x, np.float32(0) * x)),
     **{n: ((lambda n: lambda x: getattr(x, n)())(n), getattr(np, n)) for n in ("sin", "tanh", "trunc", "floor", "ceil", "round")}}
np.seterr(all="ignore")
for k, (f, g) in F.items():
    t, n = f(Tensor(z).clone().realize()).numpy(), g(z); r = (1.0 / f(Tensor(z).clone().realize())).numpy()
    print("%-14s tinygrad %-22s numpy %-22s 1/: tinygrad %-22s numpy %-20s %s" % (k, t.tolist(), n.tolist(), r.tolist(), (one / n).tolist(), "" if (np.signbit(t) == np.signbit(n)).all() and np.array_equal(r, one / n) else "DIFFERENT"))
