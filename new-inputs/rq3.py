"""Runs the random programs with the input rules of RULES.md on Modal. CPU only.

  modal run rq3.py --stage clean              the clean compiler, and a compiler cache for the other runs
  modal run rq3.py --stage bugs --groups 3    the bugs, results in got/<name>/
"""
import io, os, pathlib, tarfile
import modal
HERE = pathlib.Path(__file__).parent
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("git", "curl", "build-essential", "pkg-config", "libopenblas-dev", "ccache", "ca-certificates")
    .run_commands("curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal", "git clone -q https://github.com/ambujone/frugl /clone")
    .env({"PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
)
if modal.is_local():
    image = (image.add_local_dir(HERE.parent / "bugs", "/bugs").add_local_file(HERE / "rules.patch", "/rules.patch").add_local_file(HERE / "digest.patch", "/digest.patch")
             .add_local_file(HERE.parent / "scripts/harness.patch", "/harness.patch"))
vol = modal.Volume.from_name("frugl-rq3", create_if_missing=True)
app = modal.App("frugl-rq3", image=image)
SRC = "/w/src"
CRATE = {"c": "frugl-codegen-c", "cuda": "frugl-codegen-cuda"}


def tools(end):
    import re, subprocess, time
    env = dict(os.environ, CARGO_TARGET_DIR="/w/target", CARGO_PROFILE_RELEASE_INCREMENTAL="true", CARGO_TERM_COLOR="never",
               CCACHE_DIR="/w/ccache", CCACHE_MAXSIZE="8G", CCACHE_SLOPPINESS="include_file_mtime,include_file_ctime", FRUGL_REQUIRE_TOOLS="1")
    env["PATH"] = "/usr/lib/ccache:" + env["PATH"]

    def sh(args, cwd=SRC, limit=3000, **more):
        left = max(10, min(limit, end - time.time()))
        try:
            p = subprocess.run(args, cwd=cwd, env=dict(env, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=left)
            return p.returncode, p.stdout.decode(errors="replace")
        except subprocess.TimeoutExpired as e:
            return 124, (e.stdout or b"").decode(errors="replace") + f"\nSTOPPED after {left:.0f} s"

    def build(to):
        """The two harnesses, copied to `to`-c and `to`-cuda, and their hashes."""
        import hashlib, shutil
        code, out = sh(["cargo", "test", "--release", "-p", "frugl-codegen-c", "-p", "frugl-codegen-cuda", "--test", "differential", "--no-run"])
        exes = re.findall(r"\((/\S+/differential-\w+)\)", out)
        if code or len(exes) != 2:
            raise RuntimeError(out[-3000:])
        got = {}
        for exe in exes:
            kind = "cuda" if "codegen-cuda" in exe else "c"
            shutil.copy(exe, f"{to}-{kind}")
            got[kind] = hashlib.sha256(open(exe, "rb").read()).hexdigest()
        return got

    def test(exe, kind, name, rules, **more):
        return sh([exe, "--ignored", "--exact", name, "--nocapture"], cwd=f"{SRC}/crates/{CRATE[kind]}", FRUGL_RULES=rules, **more)[1]

    def measure(exe, kind, rules, first=1_000_000, count=2000):
        t = time.time()
        out = test(exe, kind, "measure", rules, MEASURE="values", MEASURE_FROM=str(first), MEASURE_COUNT=str(count), MEASURE_THREADS="8", MEASURE_STOP="0")
        return out + f"\ntook {time.time() - t:.0f} s\n"

    return sh, build, test, measure


def setup(sh, commit="0fb76316"):
    for a in (["git", "clone", "-q", "file:///clone", SRC],):
        assert sh(a, cwd="/")[0] == 0
    sh(["git", "checkout", "-q", commit])
    for p in ("/harness.patch", "/rules.patch"):
        code, out = sh(["git", "apply", p])
        assert code == 0, out
    sh(["git", "-c", "user.name=x", "-c", "user.email=x@x", "commit", "-qam", "harness and rules"])


def cpu():
    import hashlib, subprocess
    out = subprocess.run(["gcc", "-march=native", "-Q", "--help=target"], capture_output=True, text=True).stdout
    return ("avx512f" in open("/proc/cpuinfo").read()), hashlib.sha256(out.encode()).hexdigest()[:12]


LINE = r"^(\d+) (\w+) (wrong|stopped) (\S+) (\S+) (.*)$"


@app.function(cpu=8, memory=8192, timeout=75 * 60, retries=0, single_use_containers=True, volumes={"/vol": vol})
def clean(only=""):
    import json, shutil, subprocess, time
    wide, kind_of_cpu = cpu()
    os.makedirs("/w", exist_ok=True)
    sh, build, test, measure = tools(time.time() + 70 * 60)
    setup(sh)
    got = {"cpu": kind_of_cpu, "avx512": wide, "gcc": sh(["gcc", "--version"])[1].splitlines()[0], "rustc": sh(["rustc", "--version"])[1].strip(), "hash": build("/w/clean")}
    for kind, rules in (("c", "1"), ("cuda", "1"), ("cuda", "0")):
        got[f"{kind}-{rules}"] = measure(f"/w/clean-{kind}", kind, rules)
        print(kind, rules, got[f"{kind}-{rules}"][-3000:], flush=True)
        json.dump(got, open("/vol/clean.json", "w"))
        vol.commit()
    subprocess.run("tar -C /w -cf /vol/w.tar src target ccache clean-c clean-cuda", shell=True, check=True)
    got["ready"] = True
    json.dump(got, open("/vol/clean.json", "w"))
    vol.commit()


@app.function(cpu=8, memory=8192, timeout=65 * 60, retries=0, single_use_containers=True, volumes={"/vol": vol})
def bugs(names, checks, cut, tag="bugs", tries=0):
    import json, re, subprocess, time
    clean = json.load(open("/vol/clean.json"))
    wide, kind_of_cpu = cpu()
    if kind_of_cpu != clean["cpu"]:
        if tries < 15:
            bugs.spawn(names, checks, cut, tag, tries + 1)
        print("another processor", tries, names, flush=True)
        return
    end = time.time() + 60 * 60
    sh, build, test, measure = tools(end)
    os.makedirs("/w", exist_ok=True)
    subprocess.run("tar -C /w -xf /vol/w.tar", shell=True, check=True)
    results = {}

    def save():
        os.makedirs("/vol/got", exist_ok=True)
        for k, v in results.items():
            json.dump(v, open(f"/vol/got/{tag}-{k}.json", "w"), indent=1)
        vol.commit()

    for name in names:
        save()
        if end - time.time() < 420:
            results[name] = {"no time": True}
            continue
        r = results[name] = {}
        sh(["git", "checkout", "-q", "-f", "HEAD"])
        code, out = sh(["git", "apply", f"/bugs/{name}.patch"])
        if code:
            r["error"] = out
            continue
        try:
            r["hash"] = build("/w/bug")
        except RuntimeError as e:
            r["error"] = str(e)
            continue
        for kind, rules in checks:
            key = f"{kind}-{rules}"
            if r["hash"][kind] == clean["hash"][kind]:
                r[key] = "same binary as clean"
                continue
            out = r[key] = measure(f"/w/bug-{kind}", kind, rules)
            left_out = {m[0] for m in re.findall(LINE, clean.get(key, ""), re.M)}
            rows = [m for m in re.findall(LINE, out, re.M) if m[0] not in left_out]
            wrong, stopped = [sorted({int(m[0]) for m in rows if m[2] == how}) for how in ("wrong", "stopped")]
            print(name, key, len(wrong), "wrong", len(stopped), "stopped", out[-160:].strip(), flush=True)
            for seed in (wrong[:cut] or stopped[:1]) if cut else []:
                r[f"{key}-cut-{seed}"] = test(f"/w/bug-{kind}", kind, "random_programs_for_a_time", rules, FRUGL_FUZZ_SEED=str(seed), FRUGL_FUZZ_COUNT="1", FRUGL_FUZZ_SECONDS="60")[:20000]
    save()


@app.function(cpu=8, memory=8192, timeout=50 * 60, retries=0, single_use_containers=True, volumes={"/vol": vol})
def recent(commit):
    """The new rules on a later commit of frugl. Failing programs are cut down."""
    import json, re, time
    os.makedirs("/w", exist_ok=True)
    sh, build, test, measure = tools(time.time() + 47 * 60)
    setup(sh, commit)
    got = {"commit": sh(["git", "log", "-2", "--format=%h %cd %s"])[1], "hash": build("/w/main")}
    for kind in ("c", "cuda"):
        out = got[f"{kind}-1"] = measure(f"/w/main-{kind}", kind, "1")
        print(kind, out[-2500:], flush=True)
        for seed in list(dict.fromkeys(m[0] for m in re.findall(LINE, out, re.M)))[:6]:
            got[f"{kind}-1-cut-{seed}"] = test(f"/w/main-{kind}", kind, "random_programs_for_a_time", "1", FRUGL_FUZZ_SEED=seed, FRUGL_FUZZ_COUNT="1", FRUGL_FUZZ_SECONDS="60")[:20000]
        json.dump(got, open(f"/vol/recent-{commit}.json", "w"), indent=1)
        vol.commit()


@app.function(cpu=8, memory=8192, timeout=55 * 60, retries=0, single_use_containers=True, volumes={"/vol": vol})
def digests(jobs, tries=0):
    """Each job is a bug and its runs, such as [["c", "1"], ["cuda", "0"]]. A program whose generated files, inputs and
    reference values are those of the clean compiler gives the result of the clean compiler. Only the others run."""
    import concurrent.futures, json, re, subprocess, time
    clean = json.load(open("/vol/clean.json"))
    if cpu()[1] != clean["cpu"]:
        if tries < 15: digests.spawn(jobs, tries + 1)
        return
    end = time.time() + 50 * 60
    sh, build, test, measure = tools(end)
    os.makedirs("/w", exist_ok=True)
    subprocess.run("tar -C /w -xf /vol/w.tar", shell=True, check=True)
    os.makedirs("/vol/got", exist_ok=True)

    def plant(name):
        sh(["git", "checkout", "-q", "-f", "HEAD"])
        for p in ["/digest.patch"] + ([] if name == "clean" else [f"/bugs/{name}.patch"]):
            code, out = sh(["git", "apply", p])
            assert code == 0, out
        return build(f"/w/{name}")

    def digest(name, kind, rules):
        out = test(f"/w/{name}-{kind}", kind, "measure", rules, DIGEST="1", MEASURE="values", MEASURE_FROM="1000000", MEASURE_COUNT="2000", MEASURE_THREADS="8", MEASURE_STOP="0")
        got = {m[0]: m[1] for m in re.findall(r"digest (\d+) (\w+)", out)}
        got.update({m[0]: m[1] + m[2] + m[5] for m in re.findall(LINE, out, re.M)})
        assert "measured 2000" in out, out[-500:]
        return got

    base_hash = plant("clean")
    base = {}
    for name, runs in jobs:
        r = {}
        if end - time.time() > 150:
            try:
                r["hash"] = plant(name)
                for kind, rules in runs:
                    key = f"{kind}-{rules}"
                    if r["hash"][kind] == base_hash[kind]:
                        r[key] = "same binary as clean"
                        continue
                    if key not in base: base[key] = digest("clean", kind, rules)
                    mine = digest(name, kind, rules)
                    seeds = sorted(s for s in {str(k) for k in range(1000000, 1002000)} if mine.get(s) != base[key].get(s))
                    def one(seed):
                        return test(f"/w/{name}-{kind}", kind, "measure", rules, MEASURE="values", MEASURE_FROM=seed, MEASURE_COUNT="1", MEASURE_THREADS="1", MEASURE_STOP="0")
                    with concurrent.futures.ThreadPoolExecutor(8) as pool: outs = list(pool.map(one, seeds))
                    left_out = {m[0] for m in re.findall(LINE, clean.get(key, ""), re.M)}
                    rows = [m for o in outs for m in re.findall(LINE, o, re.M)]
                    r[key] = {"differ": len(seeds), "ran": sum("measured 1 of 1" in o for o in outs), "left out": sorted({m[0] for m in rows if m[0] in left_out}),
                              "rows": [" ".join(m)[:600] for m in rows if m[0] not in left_out]}
                    print(name, key, len(seeds), "differ", len(r[key]["rows"]), "rows", flush=True)
            except Exception as e:
                r["error"] = repr(e)[-1500:]
        else:
            r["no time"] = True
        json.dump(r, open(f"/vol/got/digest-{name}.json", "w"), indent=1)
        vol.commit()


@app.function(cpu=2, memory=4096, timeout=15 * 60, retries=0, single_use_containers=True, volumes={"/vol": vol})
def small(jobs):
    """Checks each small program on the clean compiler: [name, kind, seed, text]."""
    import json, subprocess, time
    sh, build, test, measure = tools(time.time() + 13 * 60)
    os.makedirs("/w", exist_ok=True)
    subprocess.run("tar -C /w -xf /vol/w.tar src clean-c clean-cuda", shell=True, check=True)
    got = {}
    for name, kind, seed, text in jobs:
        open("/w/t.fgir", "w").write(text)
        out = test(f"/w/clean-{kind}", kind, "one_text", "1", MEASURE_TEXT="/w/t.fgir", MEASURE_FROM=seed)
        whole = test(f"/w/clean-{kind}", kind, "measure", "1", MEASURE="values", MEASURE_FROM=seed, MEASURE_COUNT="1", MEASURE_THREADS="1", MEASURE_STOP="0")
        got[f"{name}-{kind}-{seed}"] = [[l for l in out.splitlines() if "one text" in l or "panick" in l], [l for l in whole.splitlines() if "measured" in l]]
    json.dump(got, open("/vol/small.json", "w"), indent=1)
    vol.commit()


# Use: modal deploy rq3.py, then python go.py. The jobs write to the volume, so your computer may go offline.
