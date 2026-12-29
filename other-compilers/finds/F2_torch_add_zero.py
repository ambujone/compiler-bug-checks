import torch, numpy as np
f = lambda x: 1.0 / (x + 0.0)
x = np.array([-0.0, 2.0], np.float32)
print("torch", torch.__version__)
print("compiled", torch.compile(f)(torch.from_numpy(x)).tolist())
print("eager   ", f(torch.from_numpy(x)).tolist())
with np.errstate(divide="ignore"): print("numpy   ", f(x).tolist())
