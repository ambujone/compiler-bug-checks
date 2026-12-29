# Rule of the REAL list, written before the commits were judged

Window: commits on main dated 2026-09-28 to 2026-12-28 (the public history starts 2026-12-04).

A commit is IN if all hold:
1. It changes non-test code of autodiff, a rewrite, the scheduler, the planner, the C backend, the
   CUDA backend or the step driver (crates frugl-autodiff, frugl-sched, frugl-plan, frugl-ir,
   frugl-interp, frugl-kernels, frugl-codegen-c, frugl-codegen-cuda, and the parts of frugl-train
   that build, run or feed a step).
2. Before it, a program that frugl accepted could give a wrong number (a loss, gradient, param, state
   or output that differs from what the program means) or touch memory that is not its own. A data race
   is such a touch. An internal error, a refusal, a hang, more memory than planned, lost speed and a wrong
   text are not.
3. The fault was on main before the commit: a commit that adds the feature is not a fix of it.

"What the program means" is the interpreter's documented semantics. If the interpreter itself was wrong
it is PyTorch's result for the same formula.
OUT, though they give other numbers: reading of files, tokenizers, chat templates, samplers of text,
the drawing of batches, export to other formats, Metal, Vulkan and WGSL code, warnings, learning rates.
One commit that fixes two independent faults gives two rows. When in doubt: IN, and the need to show the bug
with a program decides whether it is counted as "back".

How the commits are found: all titles with `fix`, and every other commit whose message or title matches
the words in scripts/candidates.sh. Each is read, message first and then the diff.
