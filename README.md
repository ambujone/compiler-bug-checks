# See which checks catch real compiler bugs

You get 37 real bugs and 40 planted ones, each as a small patch on [frugl](https://github.com/ambujone/frugl), a compiler that trains language models. Put one back and see which check notices.

This is the data of the paper "What Finds Bugs in a Compiler That Trains LLMs?".

- `TABLE.md`: every bug against every check
- `COUNTS.md`: how many bugs each check caught
- `lists/`: what each bug is, which commit fixed it and the rule that chose it
- `bugs/`: one patch for each bug on commit `0fb76316`
- `scripts/CHECKS.md`: what each check runs
- `cells/`: the raw result of each check, the last line of a check counts
- `logs/` and `logs-second-run/`: the end of each log
- `REACHED.tsv`: how many tests and random programs reach the marked place of a bug

## Try one bug

You need Linux, GCC 13.3, Rust, cargo-nextest 0.9.154, ccache, clang, clippy, rustfmt, pkg-config, OpenBLAS and a Python with torch, z3-solver and safetensors. R18 also needs a processor with AVX-512.

    git clone https://github.com/ambujone/frugl clone
    python3 scripts/run.py setup clone work
    VENV=/path/to/python-env LOGS=out python3 scripts/run.py cell work R15 j

`R15` is the bug and `j` is the check. The result is in `out/cells/R15.tsv`.

## Good to know

The small programs for R31 and R36 say "not shown" in the second run. The script now skips tests that `scripts/reach.tsv` does not list for a bug, and it does not list these two. Both bugs were shown in the first run. R06 has no small program, check i shows it.

## What was corrected

- The first round skipped one test of check g and one of check h. Both ran again.
- Test cases that came with a fix were not left out for R14 and R16. This is corrected in `scripts/run.py`, and checks d to j ran again for all real bugs.
- 256 of these 259 results are the same as in the first run. R14 and R16 are no longer caught by e.
- Two tests that came with the fix of R13 were not left out. This is corrected in `scripts/left_out.tsv`, and e, i and j ran again for R13. It is no longer caught by j.
- Two first results are kept. R18 shows only with AVX-512, which its second machine did not have. R03 in j ended at `the_kill_test_grader_finds_each_shortcut`, a test that needs PyTorch in the plain `python3` and runs no frugl code.

The code is under the MIT license, like frugl.
