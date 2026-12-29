import jax, jax.numpy as jnp, numpy as np
print(jax.__version__)
z = np.array([-0.0, 0.0, 2.0], np.float32); a = jnp.asarray(z)
F = {"a + 0.0": lambda a: a + 0.0, "a - 0.0": lambda a: a - 0.0, "0.0 - a": lambda a: 0.0 - a, "a * -1.0": lambda a: a * -1.0, "-(-a + 0.0)": lambda a: -(-a + 0.0),
     "-(a - a)": lambda a: -(a - a), "a * 1.0": lambda a: a * 1.0}
for k, f in F.items():
    g = lambda a: 1.0 / f(a)
    c = jax.jit(g)(a).tolist()
    with jax.disable_jit(), np.errstate(all="ignore"): print("%-12s jit %s op by op %s numpy %s" % (k, c, g(a).tolist(), g(z).tolist()))
