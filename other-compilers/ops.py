"""The same small set of operations for NumPy, PyTorch, JAX and tinygrad."""
import numpy as np
NPT = {"f32": np.float32, "f64": np.float64, "i32": np.int32, "i64": np.int64, "b": np.bool_}

class N:  # plain NumPy, the reference
    name = "numpy"
    def cast(s, x, d): return np.asarray(x).astype(NPT[d])
    def where(s, c, a, b): return np.where(c, a, b)
    def full(s, shape, v, d): return np.full(shape, v, NPT[d])
    def arange(s, a, b, d): return np.arange(a, b, dtype=NPT[d])
    def sum(s, x, ax=None): return np.asarray(np.sum(x, axis=ax, dtype=np.asarray(x).dtype))
    def amax(s, x, ax=None): return np.asarray(np.max(x, axis=ax))
    def argmax(s, x, ax): return np.argmax(x, axis=ax)
    def cumsum(s, x, ax): return np.cumsum(x, axis=ax, dtype=x.dtype)
    def maximum(s, a, b): return np.maximum(a, b)
    def minimum(s, a, b): return np.minimum(a, b)
    def clamp(s, x, lo, hi): return np.clip(x, np.asarray(x).dtype.type(lo), np.asarray(x).dtype.type(hi))
    def fn(s, name, x): return getattr(np, name)(x)
    def rsqrt(s, x): return np.float32(1) / np.sqrt(x)
    def abs(s, x): return np.abs(x)
    def pow(s, x, z): return np.power(x, z)
    def pad(s, x, lo, hi): return np.pad(x, [(0, 0)] * (x.ndim - 1) + [(lo, hi)])
    def cat(s, xs, ax): return np.concatenate(xs, axis=ax)
    def roll(s, x, k): return np.roll(x, k, axis=-1)
    def reshape(s, x, sh): return np.reshape(x, sh)
    def swap(s, x, a, b): return np.swapaxes(x, a, b)
    def broadcast(s, x, sh): return np.broadcast_to(x, sh)
    def matmul(s, a, b): return np.matmul(a, b)
    def softmax(s, x):
        e = np.exp(x - np.max(x, -1, keepdims=True)); return e / np.sum(e, -1, keepdims=True)
    def tril(s, n, m, k): return np.tril(np.ones((n, m), bool), k)
    def sort(s, x): return np.sort(x, axis=-1)
    def argsort(s, x): return np.argsort(x, axis=-1, kind="stable")
    def gather(s, x, i, ax): return np.take_along_axis(x, i, axis=ax)
    def take(s, x, i, ax): return np.take(x, i, axis=ax)
    def grad(s, f, k): raise NotImplementedError("no gradient in NumPy")

class T:
    name = "torch"
    def __init__(s):
        import torch; s.t = torch
        s.D = {"f32": torch.float32, "f64": torch.float64, "i32": torch.int32, "i64": torch.int64, "b": torch.bool}
    def cast(s, x, d): return x.to(s.D[d])
    def where(s, c, a, b): return s.t.where(c, a, b)
    def full(s, shape, v, d): return s.t.full(tuple(shape), v, dtype=s.D[d])
    def arange(s, a, b, d): return s.t.arange(a, b, dtype=s.D[d])
    def sum(s, x, ax=None): return x.sum(dtype=x.dtype) if ax is None else x.sum(ax, dtype=x.dtype)
    def amax(s, x, ax=None): return x.amax() if ax is None else x.amax(ax)
    def argmax(s, x, ax): return x.argmax(ax)
    def cumsum(s, x, ax): return x.cumsum(ax, dtype=x.dtype)
    def maximum(s, a, b): return s.t.maximum(a, b)
    def minimum(s, a, b): return s.t.minimum(a, b)
    def clamp(s, x, lo, hi): return s.t.clamp(x, lo, hi)
    def fn(s, name, x): return getattr(s.t, name)(x)
    def rsqrt(s, x): return s.t.rsqrt(x)
    def abs(s, x): return x.abs()
    def pow(s, x, z): return s.t.pow(x, z)
    def pad(s, x, lo, hi): return s.t.nn.functional.pad(x, (lo, hi))
    def cat(s, xs, ax): return s.t.cat(xs, ax)
    def roll(s, x, k): return s.t.roll(x, k, -1)
    def reshape(s, x, sh): return x.reshape(sh)
    def swap(s, x, a, b): return x.transpose(a, b)
    def broadcast(s, x, sh): return x.expand(sh)
    def matmul(s, a, b): return s.t.matmul(a, b)
    def softmax(s, x): return s.t.softmax(x, -1)
    def tril(s, n, m, k): return s.t.ones(n, m, dtype=s.t.bool).tril(k)
    def sort(s, x): return s.t.sort(x, dim=-1).values
    def argsort(s, x): return s.t.argsort(x, dim=-1, stable=True)
    def gather(s, x, i, ax): return s.t.gather(x, ax, i.long())
    def take(s, x, i, ax): return s.t.index_select(x, ax, i.long())
    def grad(s, f, k): return s.t.func.grad(f, argnums=k)

class J:
    name = "jax"
    def __init__(s):
        import jax, jax.numpy as jnp; s.j, s.n = jax, jnp
        s.D = {"f32": jnp.float32, "f64": jnp.float64, "i32": jnp.int32, "i64": jnp.int64, "b": jnp.bool_}
    def cast(s, x, d): return x.astype(s.D[d])
    def where(s, c, a, b): return s.n.where(c, a, b)
    def full(s, shape, v, d): return s.n.full(shape, v, s.D[d])
    def arange(s, a, b, d): return s.n.arange(a, b, dtype=s.D[d])
    def sum(s, x, ax=None): return s.n.sum(x, axis=ax, dtype=x.dtype)
    def amax(s, x, ax=None): return s.n.max(x, axis=ax)
    def argmax(s, x, ax): return s.n.argmax(x, axis=ax)
    def cumsum(s, x, ax): return s.n.cumsum(x, axis=ax, dtype=x.dtype)
    def maximum(s, a, b): return s.n.maximum(a, b)
    def minimum(s, a, b): return s.n.minimum(a, b)
    def clamp(s, x, lo, hi): return s.n.clip(x, lo, hi)
    def fn(s, name, x): return getattr(s.n, name)(x)
    def rsqrt(s, x): return s.j.lax.rsqrt(x)
    def abs(s, x): return s.n.abs(x)
    def pow(s, x, z): return s.n.power(x, z)
    def pad(s, x, lo, hi): return s.n.pad(x, [(0, 0)] * (x.ndim - 1) + [(lo, hi)])
    def cat(s, xs, ax): return s.n.concatenate(xs, axis=ax)
    def roll(s, x, k): return s.n.roll(x, k, axis=-1)
    def reshape(s, x, sh): return s.n.reshape(x, sh)
    def swap(s, x, a, b): return s.n.swapaxes(x, a, b)
    def broadcast(s, x, sh): return s.n.broadcast_to(x, sh)
    def matmul(s, a, b): return s.n.matmul(a, b)
    def softmax(s, x): return s.j.nn.softmax(x, -1)
    def tril(s, n, m, k): return s.n.tril(s.n.ones((n, m), bool), k)
    def sort(s, x): return s.n.sort(x, axis=-1)
    def argsort(s, x): return s.n.argsort(x, axis=-1)
    def gather(s, x, i, ax): return s.n.take_along_axis(x, i, axis=ax)
    def take(s, x, i, ax): return s.n.take(x, i, axis=ax)
    def grad(s, f, k): return s.j.grad(f, argnums=k)

class G:
    name = "tinygrad"
    def __init__(s):
        from tinygrad import Tensor, dtypes; s.T = Tensor
        s.D = {"f32": dtypes.float32, "f64": dtypes.float64, "i32": dtypes.int32, "i64": dtypes.int64, "b": dtypes.bool}
    def cast(s, x, d): return x.cast(s.D[d])
    def where(s, c, a, b):
        return c.where(a, b)
    def full(s, shape, v, d): return s.T.full(tuple(shape), v, dtype=s.D[d])
    def arange(s, a, b, d): return s.T.arange(a, b, dtype=s.D[d])
    def sum(s, x, ax=None): return x.sum(ax, dtype=x.dtype)
    def amax(s, x, ax=None): return x.max(ax)
    def argmax(s, x, ax): return x.argmax(ax)
    def cumsum(s, x, ax): return x.cumsum(ax)
    def maximum(s, a, b): return a.maximum(b)
    def minimum(s, a, b): return a.minimum(b)
    def clamp(s, x, lo, hi): return x.clamp(lo, hi)
    def fn(s, name, x): return getattr(x, name)()
    def rsqrt(s, x): return x.rsqrt()
    def abs(s, x): return x.abs()
    def pow(s, x, z): return x.pow(z)
    def pad(s, x, lo, hi): return x.pad((lo, hi))
    def cat(s, xs, ax): return xs[0].cat(*xs[1:], dim=ax)
    def roll(s, x, k): return x.roll(k, -1)
    def reshape(s, x, sh): return x.reshape(sh)
    def swap(s, x, a, b): return x.transpose(a, b)
    def broadcast(s, x, sh): return x.expand(sh)
    def matmul(s, a, b): return a.matmul(b)
    def softmax(s, x): return x.softmax(-1)
    def tril(s, n, m, k): return s.T.ones(n, m, dtype=s.D["b"]).tril(k)
    def sort(s, x): return x.sort(-1)[0]
    def argsort(s, x): return x.argsort(-1)
    def gather(s, x, i, ax): return x.gather(ax, i)
    def take(s, x, i, ax): return x[(slice(None),) * (ax % x.ndim) + (i,)]
    def grad(s, f, k):
        def g(*a):
            r = f(*a).gradient(*[a[i] for i in k]); return tuple(r)
        return g
