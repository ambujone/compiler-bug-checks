from tinygrad import Tensor, TinyJit
def step(x): return (x * 2).realize(), x
f = TinyJit(step)
for v in (1.0, 2.0, 3.0, 4.0):
    x = Tensor([v]).clone().realize(); y, same = f(x); print("x", x.tolist(), "x*2", y.tolist(), "returned x", same.tolist())
