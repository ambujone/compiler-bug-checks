import numpy as np, torch
from tinygrad import Tensor
F = {"x**0.5": lambda x: x ** 0.5, "x**0.5*x": lambda x: x ** 0.5 * x, "log": lambda x: x.log(), "exp(log)": lambda x: x.log().exp(), "clamp(-1,1)": lambda x: x.clamp(-1, 1), "relu": lambda x: x.relu()}
v = [-1., 0., 1., 2.]
for k, f in F.items():
    a = Tensor(v).clone().realize(); b = torch.tensor(v, requires_grad=True); f(b).sum().backward()
    print("%-12s tinygrad %s torch %s" % (k, f(a).sum().gradient(a)[0].tolist(), b.grad.tolist()))
