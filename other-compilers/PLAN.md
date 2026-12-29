# Plan, written before the first run (2026-12-29)

Question: do the kinds of input that hid real bugs in frugl make other compilers give wrong results without an error?

## Compilers and versions
- PyTorch 2.16.0: `torch.compile` (inductor, CPU) against eager.
- JAX 0.12.2: `jax.jit` against `jax.disable_jit()`. 64-bit types are switched on so that int64 means int64. All floats are float32 by explicit type.
- tinygrad 0.15.0: `TinyJit` and plain realize against NumPy (forward) and PyTorch eager (gradient).
- Machines: Apple M4 (arm64). A second run on Linux x86-64 (Modal, CPU) with the same seeds if the budget allows. tinygrad also on Metal.
- Every forward result is also compared with a plain NumPy version of the same program.

## Kinds of input (T = trigger, C = control: same program and shape with ordinary values)
| kind | T | C |
|---|---|---|
| K01 bigint | integers next to 2^24, 2^31 or 2^53 as constants, in comparisons, min, max, mod, sums | the same with integers under 1000 |
| K02 zeropad | pad, slice, concat or roll of size zero on a trained value that is then updated | size 1 or 2 |
| K03 twostates | one value written into two states, three steps | two different values |
| K04 scalar | states, params and inputs with zero dimensions, no loops | shape (4,) |
| K05 shiftmask | causal mask shifted by -2, -1, 1 or 2, also with a cache of keys and values | the plain causal mask (shift 0) |
| K06 sharedindex | one sort or index broadcast over all batches | an own index for each batch |
| K07 accum | gradients of micro-batches added up, the loss divides by a sum over rows | divides by the number of rows |
| K08 wrap64 | sizes, slice ends, indices or products near or over 2^63 or 2^64 | small numbers |
| K09 shorter | the function first runs on the full length and then on shorter inputs (also 1 and 0) | the full length again |
| K10 ties | equal values in maximum, minimum, amax, argmax, clamp | distinct values |
| K11 pow | x**0, x**z, x**2, x**-1 at x = 0 and x < 0, z = 0 | x > 0 and z not 0 |
| K12 sqrt0 | sqrt, norm, rsqrt, x/|x| at 0 | x > 0 |
| K13 signedzero | +0 and -0 in max, min, neg, sum, abs, mul, where. The sign is made visible with 1/x or atan2 | nonzero values |

## Programs
- For each kind several small program sites. For each number 0 to 29: site = number mod sites. The rest (shape, type, constant, axis, operation before and after the site) comes from `random.Random("<kind>-<number>")`. The trigger and the control of one number use the same structure.
- So 30 trigger and 30 control programs for each kind and compiler, forward. Where the site has float inputs a gradient program is run as well (gradient of the weighted sum of the outputs).
- Programs with states run three steps. States are written in place in PyTorch, with `assign` in tinygrad and with donated buffers in JAX.
- `TinyJit` is called on other data first (it records the second call) and then on the data that is compared.

## What counts as a silent wrong result
No error or crash, and against the reference:
- a different integer or boolean,
- a finite value that differs by more than a relative 1e-4,
- NaN or inf on one side alone, or inf of another sign,
- a state not written.

## What does not count
- Documented behaviour, also when two frameworks document different rules (type promotion, index clamping in JAX, share of the gradient at a tie).
- Last-bit rounding. A float difference over 1e-4 relative is also rounding if it is at most 2e-6 times the largest value of the tensor (or of 1 if that is larger). These get the mark `cancel` and are listed, not hidden.
- float32 defaults, ties where the documentation allows any choice, integer overflow if the documentation calls it undefined.
- Errors, crashes, unsupported operations. They are counted apart as `loud`.
- A difference between the framework and NumPy where the compiled and the uncompiled run agree. It is listed apart (`both`), it is not a compiler difference. For tinygrad both runs use the compiler, so there `both` can be a find.

## From a difference to a confirmed find
1. Make it as small as possible. 2. Run it twice in a fresh process. 3. Say from the documentation or from arithmetic which side is right. 4. Compare with NumPy. 5. Search the public issue tracker, reading only. A find is `known` if a report or the documentation describes it.
Several programs with the same cause are one find. Counts are given for programs and for causes.

## Check of the harness
Faults are planted in the compiled side (constant through float32, second state not written, zero pad gives zeros, sign of zero lost). The harness must report each of them.
