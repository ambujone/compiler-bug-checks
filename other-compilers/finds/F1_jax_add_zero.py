import jax, jax.numpy as jnp, numpy as np
f = lambda x: 1.0 / (x + 0.0)
x = np.array([-0.0, 2.0], np.float32)
print("jax", jax.__version__)
print("jit     ", jax.jit(f)(jnp.asarray(x)))
with jax.disable_jit(): print("op by op", f(jnp.asarray(x)))
with np.errstate(divide="ignore"): print("numpy   ", f(x))
