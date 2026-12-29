import numpy as np, torch
from tinygrad import Tensor
v = [-1., 0., 1.]
F = {"x**0.5 + 2*(x**0.5*x)": lambda x: x ** 0.5 + 2 * (x ** 0.5 * x), "log + 2*exp(log)": lambda x: x.log() + 2 * x.log().exp(), "x**0.5*x": lambda x: x ** 0.5 * x, "tanh(x**.5/4)": lambda x: (x ** 0.5 * 0.25).tanh(), "exp(log)": lambda x: x.log().exp()}
for k, f in F.items():
    a = Tensor(v).clone().realize(); b = torch.tensor(v, requires_grad=True); f(b).sum().backward()
    print("%-24s tinygrad %s torch %s" % (k, f(a).sum().gradient(a)[0].tolist(), b.grad.tolist()))
