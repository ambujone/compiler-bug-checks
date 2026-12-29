#!/usr/bin/env python3
"""Puts one bug at a time into frugl 0fb76316 and runs the checks of CHECKS.md on it.

    python3 run.py setup <clone> <folder>     clone frugl into <folder>/src and add the harness
    python3 run.py cells <folder> <id>...     every cell of these bugs ("clean" is no bug)
    python3 run.py cell <folder> <id> <check> one of show a b c d e f g h i j (c comes with a and b)
    python3 run.py build <folder> <id>...     only compile
    python3 run.py reach <folder>             writes reach.tsv: which test and seed reaches which bug

Writes logs/<id>/<check>.log and a line to cells/<id>.tsv: check, result, what decided it.
Environment: JOBS (threads, default 2), VENV (a Python with torch, z3-solver and safetensors), LOGS
(where to write), FULL (a folder for the whole logs).
"""
import concurrent.futures, fcntl, hashlib, os, re, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.environ.get("LOGS", ROOT)
JOBS = os.environ.get("JOBS", "2")
VENV = os.environ.get("VENV", "")
COUNT_B = 6000 if not os.path.exists(f"{HERE}/count_b") else int(open(f"{HERE}/count_b").read())
FROM_B = 1_000_000

CORE = ["autodiff", "interp", "ir", "sched", "plan", "codegen-c", "codegen-cuda", "kernels"]
RANDOM = "(binary(differential) & test(/random_programs|touches/))"
TORCH_CORE = "(package(frugl-autodiff) & binary(/^(torch|conv2d|hvp)$/))"
CUDA = "package(frugl-codegen-cuda)"
TORCH_TRAIN = ("(binary(/^(adapter|autoresearch|cifar|clip|designs|dory2|families|finetune|from_torch|"
               "gemma3_multimodal|gemma4|groups|inkling2|llmc|muse_glimmer|nanogpt|nemotron|qwen3_5|"
               "qwen3_5_images|qwen3_moe|qwen4_moe|to_torch|wine|zaya)$/) | test(/trains?_as_in_trl/))")
CUDA_TRAIN = "(binary(/^cuda$/) | test(/cuda|two_devices|several_devices/))"
FAILED = r"^ +(?:FAIL|SIGABRT|SIGSEGV|SIGKILL|TIMEOUT|ABORT|LEAK-FAIL)[^\n]*?\] +(?:\([^)]*\) +)?"
PLAN = "test(=every_example_has_a_plan_that_verifies)"
TOUCHES = "binary(differential) & test(every_graph_touches)"
UNMAPPED = (PLAN, TOUCHES, "all()")  # `reach` does not run these (all() is frugl-cli), so they always run


def table(name):
    rows = {}
    for line in open(f"{HERE}/{name}"):
        if line.strip() and not line.startswith("#"):
            key, *rest = line.rstrip("\n").split("\t")
            rows[key] = rest
    return rows


LEFT = table("left_out.tsv")      # id: tests left out (names, |), torch kinds left out (|), why
SLOW = [t for t in open(f"{HERE}/slow_tests.txt").read().split() if t]


REACH = {}                        # id: the tests (binary, name) and the seeds of b that reach its changed code
if os.path.exists(f"{HERE}/reach.tsv"):
    for line in open(f"{HERE}/reach.tsv"):
        binary, name, ids = line.rstrip("\n").split("\t")
        for id_ in ids.split():
            REACH.setdefault(id_, set()).add((binary, name))
    REACH.setdefault("*", set())


class Bug:
    def __init__(self, folder, name):
        self.folder, self.name = os.path.abspath(folder), name
        self.id = name.split("-")[0]  # "S7-old" is S7 without the tests of 24 December
        self.old = name.endswith("-old")
        self.src = f"{self.folder}/src"
        self.patch = f"{ROOT}/bugs/{self.id}.patch"
        text = open(self.patch).read() if self.id != "clean" else ""
        self.files = re.findall(r"^\+\+\+ b/(\S+)", text, re.M)
        self.crates = {f.split("/")[1].removeprefix("frugl-") for f in self.files}
        left = LEFT.get(self.name, LEFT.get(self.id, ["", "", ""])) + ["", ""]
        self.left = [t for t in left[0].split("|") if t]
        self.kinds = [t for t in left[1].split("|") if t]

    def env(self, **more):
        env = dict(os.environ, CARGO_TARGET_DIR=f"{self.folder}/target", CARGO_PROFILE_DEV_DEBUG="0",
                   CARGO_PROFILE_TEST_DEBUG="0", CARGO_PROFILE_RELEASE_INCREMENTAL="true",
                   CARGO_TERM_COLOR="never", CARGO_BUILD_JOBS=JOBS, FRUGL_REQUIRE_TOOLS="1", **more)
        env["PATH"] = "/usr/lib/ccache:" + env["PATH"]
        if VENV:
            env["FRUGL_PYTHON"] = f"{VENV}/bin/python3"
            env["FRUGL_REQUIRE_TORCH"] = "1"
        return env

    def sh(self, args, limit=1500, cwd=None, **more):
        """The exit code and the output. A run past `limit` seconds is stopped."""
        p = subprocess.Popen(args, cwd=cwd or self.src, env=self.env(**more), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, errors="replace", start_new_session=True)
        try:
            out, _ = p.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, 9)
            out = p.communicate()[0] + f"\nstopped after {limit} s"
        return p.returncode, out

    def plant(self, extra=True):
        git = lambda *a: subprocess.run(["git", "-C", self.src, *a], check=True)
        git("checkout", "-q", "-f", "HEAD")
        if self.id != "clean":
            git("apply", self.patch)
        without = f"{ROOT}/without/{self.id}.patch"
        if extra and (self.old or self.id == "R05") and os.path.exists(without):
            git("apply", without)

    def harness_exe(self):
        code, out = self.sh(["cargo", "test", "--release", "-p", "frugl-codegen-c", "--test", "differential", "--no-run"])
        exe = re.search(r"\((/\S+/differential-\w+)\)", out)
        if code or not exe:
            raise RuntimeError("the harness does not build\n" + out[-3000:])
        return exe[1]

    def seeds(self, seeds, stop):
        """The values of single seeds, a process for each. Ends early like the harness."""
        exe, lines, logs, ended = self.harness_exe(), [], [], []
        old = {"MEASURE_OLD": {"C1": "flags", "M2": "narrow"}.get(self.id, "")} if self.old else {}

        def one(seed):
            if ended:
                return
            code, out = self.sh([exe, "--ignored", "--exact", "measure", "--nocapture"], limit=600, MEASURE="values",
                                cwd=f"{self.src}/crates/frugl-codegen-c", MEASURE_FROM=str(seed), MEASURE_COUNT="1",
                                MEASURE_THREADS="1", MEASURE_STOP=str(int(stop)), **old)
            got = [m.groupdict() for m in re.finditer(LINE, out, re.M)]
            if not re.search(r"^measured ", out, re.M):
                got.append(dict(seed=str(seed), kind="harness", how="stopped", far="0", rel="0", text="the harness did not end"))
            lines.extend(got)
            logs.extend(l for l in out.splitlines() if re.match(LINE, l))
            if stop and any(l["how"] == "wrong" and not float(l["far"]) <= 1e-3 for l in got):
                ended.append(seed)

        with concurrent.futures.ThreadPoolExecutor(int(JOBS)) as pool:
            list(pool.map(one, seeds))
        return lines, "\n".join(logs) + f"\n{len(seeds)} of {COUNT_B} seeds reach the changed code (reach.tsv)\n"

    def harness(self, what, first, count, stop):
        """Runs the random programs. Returns their lines and the text of the log."""
        exe = self.harness_exe()
        old = {"MEASURE_OLD": {"C1": "flags", "M2": "narrow"}.get(self.id, "")} if self.old else {}
        digest = hashlib.sha256(open(exe, "rb").read()).hexdigest()
        clean = f"{self.folder}/clean-harness"
        if self.id == "clean":
            open(clean, "w").write(digest)
        elif os.path.exists(clean) and open(clean).read() == digest:
            return [], f"The test binary {digest[:16]} is the one of the clean main, which shows no difference.\n"
        code, out = self.sh([exe, "--ignored", "--exact", "measure", "--nocapture"], limit=7200, MEASURE=what,
                            cwd=f"{self.src}/crates/frugl-codegen-c",
                            MEASURE_FROM=str(first), MEASURE_COUNT=str(count), MEASURE_THREADS=JOBS,
                            MEASURE_STOP=str(int(stop)), TMPDIR=os.environ.get("TMPDIR", "/tmp"), **old)
        if re.search(r"^stopped after \d+ s$", out, re.M):
            raise RuntimeError("the time limit of run.py ended the harness, which says nothing about the bug")
        lines = [m.groupdict() for m in re.finditer(LINE, out, re.M)]
        if not re.search(r"^measured ", out, re.M):
            lines.append(dict(seed="?", kind="harness", how="stopped", far="0", rel="0", text="the harness did not end"))
        return lines, out

    def tests(self, packages, pick, extra=(), fail=6, early=False):
        """Runs tests with nextest. Returns the failures as (name, "caught" or "error", text) and the log."""
        drop = "|".join(sorted({*self.left, *SLOW}))
        filt = f"({pick})" + (f" - test(/(^|::)({drop})$/)" if drop else "")
        only = []
        if self.id in REACH and pick not in UNMAPPED:  # The other tests do not run the changed code, so they pass as on the clean main.
            mine = sorted((b, n) for b, n in REACH["*"] | REACH[self.id] if b.split("::")[0] in {"frugl-" + p for p in packages})
            if not mine:
                return [], "No test of this stage reaches the changed code (reach.tsv): as on the clean main.\n"
            if len(mine) <= 600:
                filt = f"({filt}) & (" + " | ".join(f"(binary_id(={b}) & test(={n}))" for b, n in mine) + ")"
                kinds = {b.partition("::")[2] for b, _ in mine}
                if not any("/" in k for k in kinds):
                    only = ["--lib"] * ("" in kinds) + sum((["--test", k] for k in sorted(kinds - {""})), [])
        args = ["cargo", "nextest", "run", "--profile", "ci", *sum((["-p", "frugl-" + p] for p in packages), []), *only,
                "-E", filt, "--max-fail", f"{fail}", "-j", JOBS, "--no-tests", "pass", "--hide-progress-bar",
                "--success-output", "never", "--failure-output", "immediate", "--status-level", "pass",
                "--final-status-level", "none", *extra]
        out = self.until_wrong(args, limit=2400) if early else self.sh(args, limit=2400)[1]
        fails = []
        if "ended at the first wrong number" not in out and "Summary [" not in out and "no tests to run" not in out and "0 tests run" not in out:
            raise RuntimeError("the tests do not build\n" + out[-3000:])
        parts = re.split(FAILED, out, flags=re.M)
        for part in parts[1:]:
            name = " ".join(part.split("\n", 1)[0].split())
            if len(name.split()) >= 2:
                fails.append((name, self.judge(name, part), part[:1500]))
        return fails, out

    def until_wrong(self, args, limit):
        """Runs nextest and ends it at the first wrong number, which decides the cell."""
        p = subprocess.Popen(args, cwd=self.src, env=self.env(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, errors="replace", start_new_session=True)
        clock = threading.Timer(limit, p.terminate)
        clock.start()
        out, part = [], None
        for line in p.stdout:
            out.append(line)
            if part is not None and re.match(r"^ +(PASS|SLOW|Summary|Canceling|FAIL|SIG\w+|TIMEOUT|ABORT|LEAK\S*) *\[", line):
                name = " ".join(part.split("\n", 1)[0].split())
                if len(name.split()) >= 2 and self.judge(name, part) == "caught":
                    p.terminate()
                    out.append("ended at the first wrong number\n")
                    break
                part = None
            start = re.match(FAILED, line)
            if start:
                part = line[start.end():]
            elif part is not None:
                part += line
        out.append(p.stdout.read())
        p.wait()
        clock.cancel()
        return "".join(out)

    def judge(self, name, text):
        """"error" if the compiler itself stopped, "caught" if a test saw a wrong result."""
        place = re.search(r"panicked at (\S+?):\d+:\d+:\n(.*)", text)
        if place:
            file, message = place.groups()
            unit = name.split()[1].split("::")
            own = "/tests/" in file or "/examples/" in file or (
                "tests" in unit and file.endswith((f"/{unit[0]}.rs", f"/{'/'.join(unit[:unit.index('tests')])}.rs", "/tests.rs")))
            if not own and "crates/" in file:
                return "error"
            if re.search(r"on an `Err` value|internal error|error: |overlap|is not planned", message) and not message.startswith("assertion"):
                return "error"
        return "caught"


def decide(lines, key, tol):
    """The result of a check on random programs with a tolerance."""
    wrong = [l for l in lines if l["how"] == "wrong" and (tol is None or not float(l[key]) <= tol)]
    stops = [l for l in lines if l["how"] == "stopped"]
    for name, some in (("caught", wrong), ("error", stops)):
        if some:
            seeds = {l["seed"] for l in some}
            kinds = "+".join(sorted({l["kind"] for l in some}))
            return name, f"{len(seeds)} programs, {kinds}, first seed {min(seeds, key=lambda s: int(s) if s.isdigit() else 0)}"
    return "missed", ""


def of(fails):
    for kind in ("caught", "error"):
        names = [n for n, k, _ in fails if k == kind]
        if names:
            return kind, f"{len(names)} tests: " + ", ".join(n.split("::", 1)[-1].replace("frugl-", "") for n in names[:3])
    return "missed", ""


LINE = r"^(?P<seed>\d+) (?P<kind>\w+) (?P<how>wrong|stopped) (?P<far>\S+) (?P<rel>\S+) (?P<text>.*)$"
SAME = "The code of this check is the same as on the clean main."


def random_check(bug, check):
    first, count = (0, 60) if check == "a" else (FROM_B, COUNT_B)
    if check == "b" and bug.id in REACH:
        lines, log = bug.seeds(sorted(int(n) for b, n in REACH[bug.id] if b == "b"), True)
    else:
        lines, log = bug.harness("values", first, count, check == "b")
    rows = [(check, *decide(lines, "far", None))]
    for tol in ("1e-5", "1e-3"):
        rows += [(f"c-{check}-{tol}", *decide(lines, "far", float(tol))),
                 (f"r-{check}-{tol}", *decide(lines, "rel", float(tol)))]
    return rows, log


def gradients(bug, _):
    rows, logs = [], ""
    for name, first, count in (("d-a", 0, 60), ("d-b", FROM_B, COUNT_B)):
        lines, log = bug.harness("gradients", first, count, False)
        rows.append((name, *decide(lines, "far", None)))
        logs += log
    best = min(rows, key=lambda r: ("caught", "error", "missed").index(r[1]))
    return rows + [("d", best[1], best[2])], logs


def plans(bug, _):
    lines, log = bug.harness("plans", 0, 60, False)
    more, log2 = bug.harness("plans", FROM_B, COUNT_B, False)
    refused = [dict(l, how="wrong") if l["kind"] in ("plan", "verify", "budget", "schedule") else l for l in lines + more]
    result = decide(refused, "far", None)
    log += log2
    if bug.crates & {"train", "cli", "codegen-c", "codegen-cuda"} != bug.crates or bug.id == "clean":
        fails, log3 = bug.tests(["plan"], PLAN)
        log += log3
        if fails and result[0] != "caught":
            result = "caught", "every_example_has_a_plan_that_verifies"
    return [("g", *result)], log


def touches(bug, _):
    lines, log = bug.harness("touches", 0, 60, False)
    result = decide(lines, "far", None)
    if bug.crates - {"train", "cli", "codegen-cuda"} or bug.id == "clean":
        fails, log2 = bug.tests(["codegen-c"], TOUCHES)
        log += log2
        if result[0] != "caught" and fails:
            result = of(fails)
    return [("h", *result)], log


def stages(bug, check, steps):
    log, seen = "", []
    for packages, pick in steps:
        if bug.id != "clean":
            if bug.crates <= {"train", "cli"}:
                packages = [p for p in packages if p in ("train", "cli")]
            elif bug.crates <= {"codegen-cuda", "train"}:
                packages = [p for p in packages if p in ("train", "codegen-cuda", "cli")]
        if not packages:
            log += SAME + "\n"
            continue
        fails, out = bug.tests(packages, pick, early=bug.id != "clean" and pick != TORCH_CORE)
        log += out
        if pick == TORCH_CORE and bug.kinds:
            fails = [f for f in fails if not only_kinds(f, bug.kinds, out)]
        seen += fails
        if of(seen)[0] == "caught" and bug.id != "clean":
            break
    return [(check, *of(seen))], log


def only_kinds(fail, kinds, out):
    """Whether against_stored_values differs only in cases that came with the fix."""
    if not fail[0].endswith("against_stored_values"):
        return False
    cases = {m.strip() for m in re.findall(r"^\s*DIFFERS (.+?) \d+$", out, re.M)}
    return bool(cases) and cases <= set(kinds)


def torch(bug, check):
    return stages(bug, check, [(["autodiff"], TORCH_CORE), (["train"], TORCH_TRAIN)])


def cuda(bug, check):
    return stages(bug, check, [(["codegen-cuda"], CUDA), (["train"], CUDA_TRAIN)])


def hand(bug, check):
    rest = f"all() - {RANDOM} - {TORCH_CORE} - {CUDA} - {PLAN}"
    train = f"all() - {TORCH_TRAIN} - {CUDA_TRAIN}"
    own = [c for c in bug.crates if c in CORE and c != "codegen-cuda"]
    steps = [(own, rest)] if own else []
    steps.append(([c for c in CORE if c not in own + ["codegen-cuda"]], rest))
    if "cli" in bug.crates:
        steps.append((["cli"], "all()"))
    return stages(bug, check, steps + [(["train"], train)])


ONE_F32 = {"bf16": "frugl_bf16_load(frugl_bf16_store(x))", "f16": "frugl_f16_load(frugl_f16_store(x))",
           "i8": "(float)frugl_i8_store(x)", "i32": "(float)frugl_f2i(x)", "exp": "frugl_expf(x)", "tanh": "frugl_tanhf(x)"}


def functions_of_one_f32(bug, rev=None):
    """The machine code of what every_input checks, of the bug or of the clean main."""
    def read(path):
        if not rev:
            return open(f"{bug.src}/{path}").read()
        return subprocess.run(["git", "-C", bug.src, "show", f"{rev}:{path}"], check=True, capture_output=True, text=True).stdout
    flags = re.search(r"LOOP_FLAGS[^=]*= *&?\[(.*?)\];", read("crates/frugl-codegen-c/src/lib.rs"), re.S)[1]
    code = read("crates/frugl-codegen-c/src/frugl_rt.h") + "\n"
    for name, c in ONE_F32.items():
        code += (f"void same_{name}(uint32_t from, float *restrict y) {{\nfor (uint32_t i = 0; i < 65536u; i++) {{\n"
                 f"float x = frugl_float(from + i);\ny[i] = {c};\n}}\n}}\n")
    out = subprocess.run(["cc", "-std=c99", "-O3", "-w", "-fPIC", "-ffp-contract=off", *re.findall(r'"([^"]+)"', flags),
                          "-DFRUGL_GEMM_PORTABLE", "-S", "-x", "c", "-", "-o", "-"], input=code, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    return hashlib.sha256(out.stdout.encode()).hexdigest()


def proofs(bug, _):
    log, result = "", ("missed", "")
    if bug.crates & {"autodiff", "ir", "front", "cli"} or bug.id == "clean":
        code, out = bug.sh(["cargo", "build", "--release"])
        assert code == 0, out[-3000:]
        code, out = bug.sh([f"{VENV}/bin/python3", "proofs/prove.py"], limit=900, FRUGL=f"{bug.folder}/target/release/frugl")
        log += out
        if code:
            wrong = [l for l in out.splitlines() if re.search(r"refuted|not proved|WRONG|FAIL|counter|^error", l)]
            result = "caught", "prove.py: " + "; ".join(wrong[:2])[:200]
    else:
        log += "prove.py reads only what `frugl grad` prints, " + SAME.lower() + "\n"
    if bug.id == "clean" or any(f.endswith(("interp/src/float.rs", "ir/src/round.rs")) for f in bug.files) or functions_of_one_f32(bug) != functions_of_one_f32(bug, "HEAD"):
        code, out = bug.sh(["cargo", "test", "--release", "-p", "frugl-codegen-c", "--test", "every_input", "--", "--ignored"])
        log += out
        if code:
            result = "caught", "every_f32_has_the_interpreters_bits"
    else:
        log += "every_input checks six functions of frugl_rt.h against the interpreter. Their machine code is the one of the clean main.\n"
    code, out = bug.sh(["cargo", "test", "-p", "frugl-ir", "--test", "proofs", "--", "--ignored"])
    log += out
    return [("f", *result), ("f-guard", "changed" if code else "missed", "only says that proved code changed")], log


def show(bug, _):
    """The small program that shows the bug: a left-out test, if scripts/show.tsv names one."""
    how = table("show.tsv").get(bug.id)
    if not how:
        return [("show", "none", "")], ""
    package, names = how[:2]
    left, bug.left = bug.left, []
    bug.plant(extra=False)
    if package == "script":
        code, out = bug.sh(["bash", f"{HERE}/{names}"], SRC=bug.src)
        bug.left = left
        bug.plant()
        return [("show", "shown" if code == 1 else "not shown", names)], out
    slow, SLOW[:] = SLOW[:], []
    fails, out = bug.tests(package.split(","), f"test(/(^|::)({names})$/)")
    SLOW[:] = slow
    bug.left = left
    bug.plant()
    return [("show", "shown" if fails else "not shown", names + ": " + "; ".join(f[1] for f in fails))], out


CHECKS = {"show": show, "a": random_check, "d": gradients, "g": plans, "h": touches, "f": proofs, "e": torch,
          "i": cuda, "j": hand, "b": random_check}


def reach(folder):
    """Runs the clean main with a probe at each changed place (probes.patch)."""
    bug = Bug(folder, "clean")
    bug.plant()
    subprocess.run(["git", "-C", bug.src, "apply", f"{HERE}/probes.patch"], check=True)
    marks = tempfile.mkdtemp()
    os.environ["PROBE_DIR"] = marks
    exe = bug.harness_exe()

    def one(seed):
        bug.sh([exe, "--ignored", "--exact", "measure", "--nocapture"], MEASURE="values", cwd=f"{bug.src}/crates/frugl-codegen-c",
               MEASURE_FROM=str(seed), MEASURE_COUNT="1", MEASURE_THREADS="1", MEASURE_STOP="0",
               NEXTEST_BINARY_ID="b", NEXTEST_TEST_NAME=str(seed))

    with concurrent.futures.ThreadPoolExecutor(int(JOBS)) as pool:
        list(pool.map(one, range(FROM_B, FROM_B + COUNT_B)))
    print("seeds done", flush=True)
    rows, fails = set(), []
    for packages in (CORE, ["train"]):
        code, out = bug.sh(["cargo", "nextest", "run", "--profile", "ci", *sum((["-p", "frugl-" + p] for p in packages), []), "-j", JOBS,
                            "-E", f"all() - {RANDOM} - {PLAN} - test(/(^|::)({'|'.join(SLOW)})$/)", "--no-fail-fast", "--hide-progress-bar",
                            "--status-level", "fail", "--final-status-level", "none"], limit=2400)
        print(re.findall(r"Summary.*", out), flush=True)
        for part in re.split(FAILED, out, flags=re.M)[1:]:
            name = part.split("\n", 1)[0].split()
            if len(name) == 2:
                rows.add(("*", *name))
    for f in os.listdir(marks):
        id_, binary, name = f.split("@")
        rows.add((id_, binary.replace("+", "/"), name))
    for id_ in set(re.findall(r'probe\("(\w+)"\)|FRUGL_PROBE\("(\w+)"\)', open(f"{HERE}/probes.patch").read())):
        rows.add((id_[0] or id_[1], "-", "-"))
    with open(f"{HERE}/reach.tsv", "w") as f:
        for test in sorted({r[1:] for r in rows}):
            f.write("\t".join(test) + "\t" + " ".join(sorted(r[0] for r in rows if r[1:] == test)) + "\n")


def tail(log):
    keep = [l[:400] for l in log.splitlines() if l.strip()]
    return "\n".join(keep[-20:]) + "\n"


def run(folder, name, checks):
    bug = Bug(folder, name)
    os.makedirs(f"{OUT}/logs/{name}", exist_ok=True)
    os.makedirs(f"{OUT}/cells", exist_ok=True)
    bug.plant()
    for check in checks:
        start = time.time()
        try:
            rows, log = CHECKS[check](bug, check)
        except (RuntimeError, AssertionError) as e:
            rows, log = [(check, "FAILED", "see the log")], str(e)
        with open(f"{OUT}/logs/{name}/{check}.log", "w") as f:
            f.write(tail(log))
        if os.environ.get("FULL"):
            open(f"{os.environ['FULL']}/{name}.{check}.log", "w").write(log)
        with open(f"{OUT}/cells/{name}.tsv", "a") as f:
            for row in rows:
                f.write("\t".join(row) + "\n")
        print(name, *(f"{r[0]}={r[1]}" for r in rows if r[0][:2] != "r-"), f"{time.time() - start:.0f} s", rows[0][2][:140], flush=True)


def main():
    what, folder, *rest = sys.argv[1:]
    if what == "setup":
        os.makedirs(rest[0], exist_ok=True)
        git = lambda *a: subprocess.run(["git", *a], check=True)
        src = f"{rest[0]}/src"
        git("clone", "-q", folder, src)
        git("-C", src, "checkout", "-q", "0fb76316")
        git("-C", src, "apply", f"{HERE}/harness.patch")
        f = f"{src}/crates/frugl-autodiff/tests/torch.rs"
        s = open(f).read()
        at = "fn report(failed: &[String]) {\n"
        assert at in s, "torch.rs has no report()"
        open(f, "w").write(s.replace(at, at + '    for d in failed { for l in d.lines() { if let Some(n) = l.trim().strip_prefix("case ") { println!("DIFFERS {n}"); } } }\n'))
        git("-C", src, "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qam", "harness")
        return
    lock = open(f"{folder}/lock", "w")  # One bug at a time in a folder.
    fcntl.flock(lock, fcntl.LOCK_EX)
    if what == "build":
        for name in rest:
            bug = Bug(folder, name)
            bug.plant()
            packages = sum((["-p", "frugl-" + c] for c in sorted(bug.crates)), [])
            code, out = bug.sh(["cargo", "check", *packages])
            warn = len(re.findall(r"^warning: (?!`)", out, re.M))
            print(name, "builds" if code == 0 else "FAILS\n" + out[-2500:], f"{warn} warnings" if warn else "", flush=True)
    elif what == "reach":
        reach(folder)
    elif what == "cell":
        run(folder, rest[0], rest[1:])
    else:
        for name in rest:
            run(folder, name, list(CHECKS))


main()
