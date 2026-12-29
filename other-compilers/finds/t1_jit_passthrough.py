import numpy as np
from tinygrad import Tensor, TinyJit
def data(v): return Tensor(np.full(3, v, np.float32)).clone().realize()
def show(name, body, realize=True):
    f = TinyJit(body); out = []
    for v in (1., 2., 3., 4.):
        x = data(v)
        try: out.append((v, f(x).tolist()))
        except Exception as e: out.append((v, type(e).__name__ + ': ' + str(e)[:60]))
    print(name, out)
show("return x             ", lambda x: x)
show("return x.realize()   ", lambda x: x.realize())
show("x[0:3].contiguous()  ", lambda x: x[0:3].contiguous().realize())
show("x.pad((0,0)).contig  ", lambda x: x.pad((0, 0)).contiguous().realize())
def two(x):
    a, b = x * 2, x[0:3].contiguous(); Tensor.realize(a, b); return b
show("with other output    ", two)
def two2(x):
    a, b = x * 2, x[0:2].contiguous(); Tensor.realize(a, b); return b
show("x[0:2] same program  ", two2)
def two3(x):
    a, b = x * 2, x.pad((0, 0)); Tensor.realize(a, b); return b
show("pad(0,0)+other       ", two3)
def two4(x):
    a, b = x * 2, x.pad((0, 1)); Tensor.realize(a, b); return b
show("pad(0,1)+other       ", two4)
def two5(x):
    a, b = x * 2, x[0:3].clone(); Tensor.realize(a, b); return b
show("clone + other        ", two5)
def two6(x):
    a = (x * 2).realize(); return a, x
f = TinyJit(two6)
for v in (1., 2., 3., 4.): a, b = f(data(v)); print("return (x*2, x)", v, a.tolist(), b.tolist())
