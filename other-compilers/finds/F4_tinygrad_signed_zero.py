import numpy as np, tinygrad
from importlib.metadata import version
from tinygrad import Tensor
z = np.array([-0.0, -0.4], np.float32); np.seterr(divide="ignore"); print("tinygrad", version("tinygrad"))
for n, f, g in [("x + 0.0", lambda x: x + 0.0, lambda x: x + 0.0), ("0.0 - (-x)", lambda x: 0.0 - (-x), lambda x: 0.0 - (-x)), ("abs(x)", lambda x: x.abs(), np.abs),
                ("tanh(x)", lambda x: x.tanh(), np.tanh), ("round(x)", lambda x: x.round(), np.round)]:
    print("1 / %-11s tinygrad %-32s numpy %s" % (n, (1.0 / f(Tensor(z).clone().realize())).tolist(), (1.0 / g(z)).tolist()))
