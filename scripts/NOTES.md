# What was planted

The 40 names are from an earlier test whose scripts are lost. An AI agent chose them then and the
places in the code were chosen by an AI agent now, so they are no sample of the mistakes that people make.

- A4 is the same change as R15: the first operand takes the whole gradient at a tie. No test is left
  out for A4, so its row and the one of R15 differ in j and e only by the tests of the fix.
- A6: the gradient of the decay adds back what its own step wrote.
- C1: the last chunk always runs FRUGL_CHUNK iterations.
- C2: `joined()` keeps the outer stride of joined loops.
- C3: every pointer of a kernel is restrict.
- C4: the last block of k starts from 0 too. C5: the wide sum is rounded to float at each add.
- C6: the last column of the output is set to 0 for a stride above 1.
- M1: bf16 and f16 stores cut the low bits. M4: the + 0.5 before the cast is dropped.
- M5: only the load of one q4 value is swapped. The vector code is as it was.
- O1 to O3: in the AdamW that Rust builds. The AdamW template of the language is other code.
- O7: a divisor is never seen. P3: reads in passes after the one that stores are not checked.
- P6: the first piece in place of the last. P7: a gap that is 64 bytes too small is taken.
- S1: one more element along axes with a start above 0. S2: the inner offset is 0.
- S4: one stride too early. S5: a base that is read later counts as dying. S6: stride 0 for a pick.

# Real bugs

Taken off today's main with `git apply -R` on crates/*/src: R05 R11 R12 R13 R14 R15 R18 R20 R22 R24 R26
R27 R29 R30 R31 R32 R37 R38 R39 R40. R22 needed another name for one function.
Undone by hand in today's code, since later commits moved it: R01 R02 R03 R04 R06 R08 R09 R10 R16 R17
R19 R21 R23 R25 R35 R36 R41. No parent of a fix was used.

- R04: C uses fmaxf and fminf and the interpreter Rust's max and min, as before the fix.
- R06: noinline in place of noipa. It shows only with the GCC versions of the message, 13.3 is one.
- R09: only the check of the pad end wraps around. R10: sums of sizes wrap. Both need a release build.
- R17: rounds through f32. It shows only in f64 runs.
- R19: -fno-builtin-powf of a later commit comes off too. With it both sides call the same powf and the
  bug is not there. R23 has the older of the two functions of R22.
- R21: any number of the batch is taken as the weight of the batch.
- R35: the literal goes through f32 and the error for large numbers is off.
- R36: today's `ties_teach_nothing` decides, the skipped step has loss 0.
- No patch: R07 needs Windows, R28 the streams of real GPUs, R33 arm64 with pages of 64 KiB, R34
  Android. They are rows with "not run".

# Close work, searched for about 16 minutes

No paper was found that puts the same bugs through all these kinds of checks.
- https://arxiv.org/abs/2604.08720 : 116 correctness bugs of torch.compile, five fuzzers together find 33.8 %.
- https://arxiv.org/pdf/2609.22220 : 10,303 planted faults in CUDA kernels against one checker.
- https://arxiv.org/pdf/2611.15441 : KernelMutate. https://arxiv.org/pdf/2611.00624 : bugs of XLA.
- https://arxiv.org/pdf/2610.22003 : random tests of deep learning compilers, 31 finds by crashes alone, 539 with all oracles.
- https://arxiv.org/pdf/2511.18918 : OATest compares with a tolerance of 1e-3, as TVM's tests do.
- https://tjusail.github.io/people/chenjunjie/files/ICSE16.pdf : three ways to test GCC and LLVM compared (ICSE 2016).
- https://arxiv.org/html/2509.10694v1 : Scalify, 17 of 19 bugs put back, one check.

## Catches that lean on later work
- R36 j: `the_shortest_step_counts_its_tokens` came one day after the fix, for another bug that follows
  from the same change (79b8da82). It is not a test of R36, but it would not exist without that work.
- R13 f, R15 f: the proofs came three days after the fixes, in one commit for all rules (38b6a89d). The
  rule that they prove (a tie is split evenly, the slope of sqrt at 0 is 0) is what the fixes decided.
- R12, R14, R16 e: the stored PyTorch values came on 23 December for all rules at once (15eb9403). The
  cases that a fix added or changed are left out (left_out.tsv).

## Found on clean main (not planted, not fixed)
- `decay_solve` with x = -0 and nothing to subtract gives +0 on the GPU schedule and -0 in the interpreter
  and in the CPU schedule. `scan_column` (schedule.rs) hands x to the next pass through a sum of one term,
  and 0 + -0 is +0. Measured with the CUDA code run as C: k = 1 for all rows, g = 0, x = const(-0.0), a = -0.
  The CUDA code promises a tolerance and not the same bits, so this is the sign of a zero and no broken
  promise. Found by reading the code, by no check. Not a matter of security.

## What a fresh reviewer found (table, lists and claim only) and what was done

- "Planted bugs do not tell how good the checks are on real ones" says too much. Real bugs run without the tests of
  their fixes, planted ones with all tests, A4 is the fault of R15 and P3 that of R38. A real bug also got past the checks
  of its day. The claim now says only that the shares differ in this table.
- Internal errors were counted in one line and not in another. Each number now says which.
- The window has data from 4 December only, because the public history starts there. The report says so.
- S5 was not shown. A new seed of b shows it now (1000094).
- Related bugs count one by one: R21 to R24 (accumulate), R25 R26 (KV cache), R15 R16 (ties), R36 R37 (GRPO). As one bug for
  each group there are 31 and 11 of them have a catch.
- C1 a and C1-old a differ because the check itself changed on 24 December: the programs got the flags with OpenBLAS.
- d has the new seeds too. Its one real catch, R12, is at seed 1000068: with 60 seeds d catches no real bug.
- Many checks can not reach some bugs. REACHED.tsv counts it: 11 of the 19 missed real bugs with a probe are reached by no
  test of e, i, j that is left and by no seed of 2000. A better oracle would not help there, another input would.
- Kept as they are, because the lists were frozen: R03, R09, R41 at the edge of the rule and R27, R32, R40 that change
  the rounding.

## Fixes that came to public main during the run (not in the lists, which were frozen before)

655ef035 (scheduler: a matmul reads a value in f16 after a later product was added to it) and 8e150fc1 (decay_solve
keeps a minus zero on a GPU). The second is the finding "on clean main" above, fixed on main before this run found it.
