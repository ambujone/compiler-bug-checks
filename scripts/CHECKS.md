# The checks, written before the first cell

One bug at a time is a patch (`bugs/<id>.patch`) on frugl 0fb76316, public main on 28 December 2026.
`run.py` puts it in, builds and runs each check alone. The harness of the random programs
(`harness.patch`) changes tests only. It keeps every difference with its size where the test of frugl
stops at the first.

| Check | What runs | Caught if |
|---|---|---|
| a | the random programs of seeds 0 to 59: the plan rewrite in the interpreter, the C with the portable GEMM, frugl's own kernels and the C with OpenBLAS where its sums are exact, each against the interpreter | one value has other bits |
| b | the same for the first N seeds from 1,000,000. N is what clean main does in 10 minutes on 4 threads of this machine (`count_b`). It ends early at a value that is off by more than 1e-3, which decides b and c | as a |
| c | a and b with a tolerance t of 1e-5 and 1e-3: values agree if abs(x - y) <= t * (1 + abs(y)), y from the interpreter. NaN against a number never agrees. `r-` rows use abs(x - y) / max(abs(x), abs(y)) instead | a value is further off |
| d | the gradient check of the same programs: central differences in f64 against autodiff, on the 60 and on the N seeds | a slope differs by the bound of the test |
| e | frugl-autodiff torch, conv2d and hvp (stored values of PyTorch), then the test files of frugl-train whose numbers come from PyTorch, transformers, PEFT or TRL, and to_torch, which runs PyTorch | a test fails |
| f | proofs/prove.py (Z3) and every_input (all 2^32 f32). Tests that run the compiler on unknown numbers are NOT on public main: that half is not run for any bug. The guard that only says that proved code changed is counted apart (`f-guard`) | a proof or an input fails |
| g | what each build of a program checks by itself: verify of the plan, order, sizes and budget, on the 60 and the N seeds and on all examples (every_example_has_a_plan_that_verifies) | the plan or the schedule is refused |
| h | touches.rs: each load and store of the generated C against the Kernel IR, on the 60 seeds and on every test graph | a kernel touches other bytes |
| i | the CUDA code compiled as C: all tests of frugl-codegen-cuda, then the CUDA tests of frugl-train | a test fails |
| j | every other test of autodiff, interp, ir, sched, plan, codegen-c, kernels, then of frugl-train (frugl-cli too if the fix was there) | a test fails |

- Results: `caught` is a wrong number, a wrong byte or a failed assertion. `error` is a stop of the
  compiler itself: a panic in crates/*/src, a refused plan or C that does not compile. A wrong number
  counts before a stop. In g a refusal by the plan check is what the check is for and counts as
  caught. A user gets no wrong number there. `missed` is neither. `not run` has its reason.
- Bits, 1e-5 and 1e-3 come from one run, so they see the same programs.
- The harness is a release build, as the comment of the long search asks for. The tests are debug
  builds with overflow checks and assertions, as `cargo test` makes them.
- e, i and j stop after 6 failures. They go from the crate of the bug to the others and end at the
  first stage with a wrong number.
- Tests that came with a fix or were written for the bug are left out by name (`left_out.tsv`).
  Tests of frugl-train that take more than 20 seconds on clean main on this machine are left out for
  all bugs (`slow_tests.txt`), as are the tests that fail there.
- If the code that a check runs is the same as on clean main, the cell is the one of clean main and
  the log says so. b, d and a compare the hash of the test binary.
- S7, S2, C3, C1, M2 and C5 have a second row `-old` without what was added on 24 December for them.
- mixed_sums (random sums in chunks, in `cargo test`) counts as j. The log names it if it decides.
- A real bug counts as shown if its own small program (`show.tsv`, `show_*.sh`) fails with the bug and
  passes without it, or if a cell shows it.

Written after the clean run and before the first cell:

- `slow_tests.txt` holds the tests of frugl-train over 20 seconds in the clean run (4 threads). The two
  tests of to_torch are over it and stay in, because the row of e names them and they are the only
  ones that run PyTorch itself.
- `f-guard` fails on clean main (the list of its functions is stale there), so it says nothing for
  any bug and is in no count.
- Order: every real bug through show, a, d, g, h, f, e, i, j, then every real bug through b, then the
  planted ones the same way. If b does not fit for all bugs of a list it is not run for that list.
- From R06 on, a stage of e, i or j ends at the first wrong number instead of after 6 failures. The
  cell is decided there. Only the number of failing tests in the log is smaller.
- Four tests of frugl-cli fail on clean main on this machine (no Python packages anthropic and openai,
  ccache in the path of a test that moves the home folder). They said "caught" for R03 in j. They fail
  the same without the bug, so they are left out as CHECKS.md says and R03 j ran again.

Which tests run for which bug (`reach.tsv`, written at 18:11 UTC, before the cells of R08 to R17, R21 to
R41 without R40, and of the planted ones):

- `probes.patch` puts a note at each place that a bug changes, where it is easy only where the wrong and
  the right code differ. `run.py reach` runs the clean main with it: every test of e, i and j and each seed
  of b. A test or seed that never comes to the place runs no changed code and gives what it gives on the
  clean main, as tools for mutation testing do it (PIT, cargo-mutants). It is not run again.
- Without a probe, so with every test: R01 to R06, R18, R19, R20, R40 and P2.
- In b each seed that reaches the place has its own process. The seeds are the same.

Corrected after the first round, at 20:48 UTC on 28 December:

- `reach` does not measure two fixed tests, every_graph_touches_what_its_kernels_say (h) and
  every_example_has_a_plan_that_verifies (g). `run.py` read "not in the map" as "does not reach the
  bug" and skipped both without a word for each bug with a probe. The agent that repeated ten cells
  found it: C2 h said missed and the test fails. The table above always named both tests, so this is an
  error of the script and no new setting. h and g ran again for ALL bugs with a probe, whatever they
  said before. The first results stay in the first lines of `cells/<id>.tsv`, the last line counts.
- b of the planted bugs was stopped for that. Its cells that had ended stay, the others are "not run".
  They ran in the order of the list, so no result decided which.
- The rewrite tests on unknown numbers (frugl-train, `--test rewrites`) came to public main during this
  run, at a commit after 0fb76316. They are not run here: their build takes minutes for each bug. So f is
  Z3 and all inputs only.
