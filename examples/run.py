"""Shows two real bugs that every check missed. Needs git, Rust and a C compiler.

    python3 examples/run.py [folder]

Builds frugl 0fb76316 without a bug, with R35 and with R39 in the folder (default: work-examples).
Then it trains customer.frugl and runs two.fgir with and without the bug.
"""
import json, os, re, shutil, struct, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "work-examples")
SRC = f"{WORK}/frugl"


def sh(*args, cwd=WORK):
    p = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"{' '.join(args)}\n{p.stdout}{p.stderr}")
    return p.stdout + p.stderr


def build(bug):
    exe = f"{WORK}/frugl-{bug or 'fixed'}"
    if not os.path.exists(exe):
        sh("git", "checkout", "-q", "-f", "0fb76316", cwd=SRC)
        if bug:
            sh("git", "apply", f"{HERE}/../bugs/{bug}.patch", cwd=SRC)
        print("building", os.path.basename(exe), flush=True)
        sh("cargo", "build", "--release", "-p", "frugl-cli", cwd=SRC)
        shutil.copy(f"{SRC}/target/release/frugl", exe)
    return exe


def columns(path, n, first):
    """Customer 16777216 has y = -1 and customer 16777217 has y = 1."""
    who = [16777216 + (i + first) % 2 for i in range(n)]
    a = struct.pack(f"<{n}q", *who)
    b = struct.pack(f"<{n}f", *(1.0 if w == 16777217 else -1.0 for w in who))
    head = json.dumps({"customer": {"dtype": "I64", "shape": [n], "data_offsets": [0, len(a)]},
                       "y": {"dtype": "F32", "shape": [n], "data_offsets": [len(a), len(a) + len(b)]}}).encode()
    open(path, "wb").write(struct.pack("<Q", len(head)) + head + a + b)


def customer(exe):
    d = f"{WORK}/customer"
    os.makedirs(d, exist_ok=True)
    shutil.copy(f"{HERE}/customer.frugl", d)
    columns(f"{d}/train.safetensors", 64, 0)
    columns(f"{d}/val.safetensors", 16, 1)
    log = sh(exe, "train", "customer.frugl", "--save", "w.bin", cwd=d)
    sh(exe, "export", "customer.frugl", "--load", "w.bin", "-o", "w.safetensors", cwd=d)
    data = open(f"{d}/w.safetensors", "rb").read()
    n = struct.unpack("<Q", data[:8])[0]
    at = json.loads(data[8:8 + n])["w"]["data_offsets"][0]
    loss = re.findall(r"^ *1000 +(\d\S*)", log, re.M)[-1]
    return f"loss {loss}   w = {struct.unpack('<f', data[8 + n + at:12 + n + at])[0]:.3f}"


def two(exe, name):
    d = f"{WORK}/two-{name}"
    out = sh(exe, "build", f"{HERE}/two.fgir", "-o", d, "--emit-main")
    line = re.search(r"build: (cc .*)", out)[1]
    sh(*line.split(), cwd=d)
    open(f"{d}/feed", "wb").write(struct.pack("<2i2f", 1, 2, 5, 7))
    sh("./two", "--feed", "feed", "--dump", "dump", cwd=d)
    v = struct.unpack("<24f", open(f"{d}/dump", "rb").read())[12:]
    show = lambda x: " ".join(f"{k:g}" for k in x)
    return f"a = {show(v[:6])}   b = {show(v[6:])}"


os.makedirs(WORK, exist_ok=True)
if not os.path.exists(SRC):
    sh("git", "clone", "-q", os.environ.get("FRUGL", "https://github.com/ambujone/frugl"), SRC)
fixed, r35, r39 = build(""), build("R35"), build("R39")
print("\ncustomer.frugl, the right answer is w = 1")
print("  without the bug:", customer(fixed))
print("  with bug R35:   ", customer(r35))
print("\ntwo.fgir, a and b should be the same")
print("  without the bug:", two(fixed, "fixed"))
print("  with bug R39:   ", two(r39, "R39"))
