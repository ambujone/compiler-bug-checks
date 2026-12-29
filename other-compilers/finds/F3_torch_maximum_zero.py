import torch, numpy as np
f = lambda a, b: 1.0 / torch.maximum(a, b)
g = lambda a, b: 1.0 / torch.minimum(a, b)
a, b = torch.tensor([-0.0]), torch.tensor([0.0])
for n, h in (("maximum(-0, +0)", f), ("minimum(-0, +0)", g)):
    torch._dynamo.reset(); print("1 /", n, "compiled", torch.compile(h)(a, b).tolist(), "eager", h(a, b).tolist())
