# RQ3: do more kinds of input find the missed bugs?

Written and committed before any run on a bug.

## Not blind

The author of the rules (an AI agent) had read the list of bugs, their patches and some of the tests that show
them. The brief itself named some kinds of input. So this shows what the advice can give when you know what was
missing. It does not show what a person would think of without that list.

## The rules (`rules.patch`, on with `FRUGL_RULES=1`)

Each one is a random choice in the generator. Without the switch each seed gives the program it always gave.

1. Values of a small set. Half of the programs (not the exact ones) draw params, inputs, states and constants from
   -2, -1, -0.5, -0, 0, 0.5, 1, 2. So ties, zeros and signed zeros are common.
2. Pads of width zero on every side, of any f32 value.
3. Programs without an optimizer give their f32 params a new value themselves. One program in four has no loss (it
   was one in eight).
4. One to four states of any shape, scalars too, read anywhere in the program. A new value comes from one or two
   ops on the old one, from another value, from a sum or from a write at one index.
5. Two states of one shape may get the same value.
6. Whole numbers of 2^24 and more in i32 inputs and constants, compared with each other. Only numbers that f32
   holds, since the f32 interpreter refuses the others.
7. Each batch multiplies by one matrix of a stack. The batches have an index each or share one.
8. Powers with a constant exponent of common use: 2, 3, 4, 1, 0, -1, -2, 0.5, 1.5.

How common they are in 2,000 programs of seeds 5,000,000 on (used only to write the rules, never for a bug):
pad of nothing 885 (old generator 42), a param with its own update 460 (0), one value for two updates 272 (10),
scalar state 519 (0), large whole numbers 715 (0), power with 2, 3 or -1 309 (6), a picked matrix 885 (9), with a
shared index 502 (1).

## The runs

- Bugs: the 27 real ones that no check caught. R02 R03 R08 R09 R10 R14 R16 R17 R18 R19 R20 R22 R23 R24 R25 R26 R27
  R29 R30 R31 R32 R35 R37 R38 R39 R40 R41.
- Programs: 2,000, seeds 1,000,000 to 1,001,999, as in check C1b. No early end.
- Check C: `measure` of harness.patch, as C1b: rewrite, bits, own kernels, OpenBLAS where sums are exact.
- Check CUDA: the random harness that frugl has for the CUDA code run as C, as it is on 0fb76316. The paper ran it
  with 24 seeds inside check i. It wants the same bits where sums are exact and for another thread order, and
  else values within 1e-3 (3e-2 with f16) of the largest one.
- Baseline: the old generator with the same seeds. For C the result of C1b in TABLE.tsv counts. Where it is
  missing it runs here. For CUDA it runs here for each bug that the new rules catch there, and for the others as
  far as the money goes.
- If the test binary has the same hash as on clean, it runs no changed code. It is not run and counts as missed.
- Linux, GCC 13.3, x86-64 on Modal. R18 shows only on a processor with AVX-512, so it runs on one.

## What counts

- Caught: at least one value with other bits than it must have by the check. For CUDA that is `exact`, `far` or
  `order`. A data race that the harness reports is counted apart.
- Internal error (panic, refused plan, C that does not compile, a crash of the program): counted apart.
- A seed that differs or stops on clean 0fb76316 is left out for every bug, in that check and generator.
- A bug that the harness can not reach stays in the 27 and counts as missed.
- For each catch: the program is cut down, its wrong and right value are read and the same small program and the
  whole one must be fine on clean.

## The clean run (before the first run on a bug)

C: 0 differences in 2,000 programs with the new rules. CUDA: 7 programs with the new rules and 5 with the old generator
differ. Each is `far` in a build with f16 or with AdamW, where the true value is exactly 0 or the size is at the
rounding of f16. They are left out by the rule above. A catch by `far` in CUDA is looked at by hand for that reason:
if the same program differs only by such rounding, it does not count.

## Changes after the first run on a bug

The rules, the seeds, the checks and what counts did not change. How the last bugs run did: the compiler cache did
not save time, a bug took 14 minutes and the money was not enough. So for the bugs without a full run a build of the
compiler prints a hash of the generated files, the inputs and the reference values of each program. A program with the
hash of clean has the result of clean. Only the others run. The same way gives the baseline of the CUDA check for all 27.
