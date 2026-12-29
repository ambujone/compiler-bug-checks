# See which checks catch real compiler bugs

You get 37 real bugs and 40 planted ones, each as a small patch on [frugl](https://github.com/ambujone/frugl), a compiler that trains language models. Put one back and see which check notices.

This is the data of the paper [Loss Zero, Wrong Model: Compiler Bugs That Tests Miss](https://www.alphaxiv.org/abs/2612.loss-zero-wrong-model).

- `TABLE.md`: every bug against every check. The checks have letters here. The paper calls a and b C1a and C1b. It calls d, e, f, g, h, i and j C2 to C8 in that order. In `TABLE.tsv` a column that starts with c is a or b with a small difference allowed.
- `COUNTS.md`: how many bugs each check caught
- `lists/`: what each bug is, which commit fixed it and the rule that chose it
- `bugs/`: one patch for each bug on commit `0fb76316`
- `scripts/CHECKS.md`: what each check runs
- `cells/`: the raw result of each check, the last line of a check counts
- `logs/` and `logs-second-run/`: the end of each log
- `REACHED.tsv`: how many tests and random programs reach the marked place of a bug

## See two missed bugs yourself

    python3 examples/run.py

You need git, Rust and a C compiler. It builds frugl with and without two real bugs that every check missed. In the first one the training ends with a loss of 0.0000 and the model has learned the wrong customer. In the second one a state is never written.

## Give random programs new inputs

- `new-inputs/`: eight input rules for the random program generator (`RULES.md`, `rules.patch`) and the raw results on the 27 missed bugs. The runs use [Modal](https://modal.com).
- `other-compilers/`: 390 small programs and as many controls on `torch.compile`, JAX and tinygrad, with the raw results. `finds/` has a short program for each difference.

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
- Check b was missing for 7 real and 14 planted bugs because of a time limit. It ran for all of them on 29 December.
- Two first results are kept. R18 shows only with AVX-512, which its second machine did not have. R03 in j ended at `the_kill_test_grader_finds_each_shortcut`, a test that needs PyTorch in the plain `python3` and runs no frugl code.

## Cite the paper

```bibtex
@misc{2612.loss-zero-wrong-model,
  title={Loss Zero, Wrong Model: Compiler Bugs That Tests Miss},
  author={Ambuj Anil Agrawal},
  year={2026},
  publisher={alphaXiv},
  url={https://www.alphaxiv.org/abs/2612.loss-zero-wrong-model},
}
```

The code is under the MIT license, like frugl.
