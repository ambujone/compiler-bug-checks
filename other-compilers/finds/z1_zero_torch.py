import torch, numpy as np
print(torch.__version__)
a = torch.tensor([-0.0, 0.0, 2.0]); z = np.array([-0.0, 0.0, 2.0], np.float32)
F = {"a + 0.0": lambda a: a + 0.0, "a - 0.0": lambda a: a - 0.0, "0.0 - a": lambda a: 0.0 - a, "a * -1.0": lambda a: a * -1.0, "-(-a + 0.0)": lambda a: -(-a + 0.0),
     "-(a - a)": lambda a: -(a - a), "a + zeros": lambda a: a + (torch.zeros(3) if torch.is_tensor(a) else np.zeros(3, np.float32)), "a * 1.0": lambda a: a * 1.0}
for k, f in F.items():
    g = lambda a: 1.0 / f(a)
    with np.errstate(all="ignore"): print("%-12s compiled %s eager %s numpy %s" % (k, torch.compile(g)(a).tolist(), g(a).tolist(), g(z).tolist()))
