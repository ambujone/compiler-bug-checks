import torch, platform
print(torch.__version__, platform.machine())
for n in (1, 2, 8, 19):
    a = torch.full((n,), -0.0); b = torch.zeros(n)
    for k, f in {"maximum(-0,+0)": lambda a, b: torch.maximum(a, b), "maximum(+0,-0)": lambda a, b: torch.maximum(b, a), "minimum(-0,+0)": lambda a, b: torch.minimum(a, b), "minimum(+0,-0)": lambda a, b: torch.minimum(b, a), "amax([-0,+0..])": lambda a, b: torch.cat([a, b]).amax(0, keepdim=True)}.items():
        g = lambda a, b: 1.0 / f(a, b)
        c, e = torch.compile(g)(a, b), g(a, b)
        if not torch.equal(c, e): print("n", n, k, "compiled", c.tolist()[:4], "eager", e.tolist()[:4])
