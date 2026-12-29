#!/usr/bin/env python3
"""All mistakes as patches on frugl 0fb76316.

    python3 faults.py <clean clone with full history> <folder for the patches>

FAULTS: the 40 planted ones as text replacements. Chosen by an AI agent: the names are from
the first list of names, the code places are new. REVERT: real bugs whose fix comes off
today's main, the files of crates/*/src alone, with `git apply -R --3way`. HAND: real bugs
whose fix no longer comes off as a patch, undone by hand in today's code. Each replacement
must match exactly once.
"""
import difflib, os, subprocess, sys

RULES = "crates/frugl-autodiff/src/rules.rs"
SWEEP = "crates/frugl-autodiff/src/sweep.rs"
OPTIM = "crates/frugl-autodiff/src/optim.rs"
GATHER = "crates/frugl-autodiff/src/gather.rs"
INPLACE = "crates/frugl-plan/src/inplace.rs"
LIVE = "crates/frugl-plan/src/live.rs"
REMAT = "crates/frugl-plan/src/remat.rs"
PIECES = "crates/frugl-plan/src/pieces.rs"
PACK = "crates/frugl-plan/src/pack.rs"
LOWER = "crates/frugl-plan/src/lower.rs"
QUANT = "crates/frugl-plan/src/quant.rs"
SCHED = "crates/frugl-sched/src/schedule.rs"
EMIT = "crates/frugl-codegen-c/src/emit.rs"
EXPR = "crates/frugl-codegen-c/src/expr.rs"
RT = "crates/frugl-codegen-c/src/frugl_rt.h"

FAULTS = {
    "A1": [(RULES, "            let s = e.sub(one, y2);\n", "            let s = e.add(one, y2);\n")],
    "A2": [(RULES, "e.op(Op::Permute(inv), &[dy])", "e.op(Op::Permute(perm.clone()), &[dy])")],
    "A3": [(RULES, "batch > 0 && !ta {", "batch > 0 {"),
           (RULES, "e.op(mm(true, ta), &[dc, a])", "e.op(mm(true, false), &[dc, a])"),
           (RULES, "e.op(mm(!ta, false), &[a, dc])", "e.op(mm(true, false), &[a, dc])")],
    "A4": [(RULES, "out[0] = Some(e.select(tie, half, d));", "let _ = half;\n                out[0] = Some(e.select(tie, dy, d));"),
           (RULES, "out[1] = Some(e.select(tie, half, d));", "out[1] = Some(e.select(tie, zero, d));")],
    "A5": [(SWEEP, "        Some(p) => Emit { g, origin }.add(p, d),\n",
            "        Some(p) => {\n            let _ = (g, origin, d);\n            p\n        }\n")],
    "A6": [(RULES, "            let own = e.sub(read, wrote);\n            out[3] = Some(sum_from(e, own, reverse));\n        }\n    }\n}\n",
            "            let own = e.sub(read, wrote);\n            let own = sum_from(e, own, reverse);\n            out[3] = Some(e.add(own, wrote));\n        }\n    }\n}\n")],
    "A7": [(RULES, "e.op(n.op.clone(), &[dy, a[1], a[2]])", "e.op(n.op.clone(), &[dy, a[2], a[1]])")],
    "A8": [(RULES, "        Op::CausalMask { window, .. } => {", "        Op::CausalMask { .. } => {"),
           (RULES, "                window: *window,\n", "                window: None,\n")],
    "O1": [(OPTIM, "lerp(&mut e, beta2, vv, d2)", "lerp(&mut e, beta1, vv, d2)")],
    "O2": [(OPTIM, "                let sq = e.un(UnaryOp::Sqrt, vh);\n                let eps = e.konst(eps, &ty);\n                let den = e.add(sq, eps);\n",
            "                let eps = e.konst(eps, &ty);\n                let sum = e.add(vh, eps);\n                let den = e.un(UnaryOp::Sqrt, sum);\n")],
    "O3": [(OPTIM, "                    e.add(s, decay)\n", "                    e.sub(s, decay)\n")],
    "O4": [(GATHER, "e.bin(BinaryOp::Min, coef, one)", "e.bin(BinaryOp::Max, coef, one)")],
    "O5": [(GATHER, "            let kept = e.select(later, old, zero);\n",
            "            let _ = (later, zero);\n            let kept = old;\n")],
    "O6": [(GATHER, "                None => e.konst(o.accumulate as f64, &wide),\n",
            "                None => e.konst(1.0, &wide),\n")],
    "O7": [(GATHER, "        if let Some(t) = divisor(e.g, e.g.outputs[out].node)? {",
            "        if let Some(t) = divisor(e.g, e.g.outputs[out].node)?.filter(|_| false) {")],
    "P1": [(INPLACE, "let later = |k: usize| k > w && k != c", "let later = |k: usize| k > w + 1 && k != c")],
    "P2": [(LIVE, "        k.each_read(|b| touch(b, i + 1));\n", "        k.each_read(|b| touch(b, i));\n")],
    "P3": [(INPLACE, "if stored || !pass.stores.iter()", "if !stored && !pass.stores.iter()")],
    "P4": [(REMAT, "            args[k] = self.value(n.args[k].index(), own);\n        }\n",
            "            args[k] = self.value(n.args[k].index(), own);\n        }\n        if let frugl_ir::Op::Binary(_) = n.op {\n            args.sort();\n        }\n")],
    "P5": [(INPLACE, "                    && a.strides == s.access.strides\n", "")],
    "P6": [(PIECES, "                Part::Sum => joined[i].last().copied(),", "                Part::Sum => joined[i].first().copied(),")],
    "P7": [(PACK, "        if off >= prev + size && off - prev < best_gap {",
            "        if off + 64 >= prev + size && off > prev && off - prev < best_gap {")],
    "S1": [(SCHED, "at.iter().zip(start).map(|(a, s)| a - s).collect();",
            "at.iter().zip(start).map(|(a, s)| a - s + (*s > 0) as usize).collect();")],
    "S2": [(SCHED, "                    offset: w.offset\n                        + start\n                            .iter()\n                            .zip(&w.strides)\n                            .map(|(&s, &st)| s as isize * st)\n                            .sum::<isize>(),\n",
            "                    offset: match g.node(n.args[0]).op {\n                        Op::Slice { .. } => 0,\n                        _ => w.offset,\n                    } + start\n                        .iter()\n                        .zip(&w.strides)\n                        .map(|(&s, &st)| s as isize * st)\n                        .sum::<isize>(),\n")],
    "S3": [(SCHED, "let near = self.bin(BinaryOp::Lt, d, w);", "let near = self.bin(BinaryOp::Le, d, w);")],
    "S4": [(SCHED, "            ..access(out.buf, out.offset, strides)\n        };\n        lb.store(store, v, false);\n        let nest = lb.finish(vty.shape.clone(), true);",
            "            ..access(out.buf, out.offset - out.strides[axis], strides)\n        };\n        lb.store(store, v, false);\n        let nest = lb.finish(vty.shape.clone(), true);")],
    "S5": [(SCHED, "(self.in_place[id.index()], self.dying_temp(n.args[0], &arr))",
            "(self.in_place[id.index()], self.whole_temp(&arr, ty.dtype))")],
    "S6": [(SCHED, "        Pick {\n            buf,\n            offset,\n            stride,\n",
            "        let _ = stride;\n        Pick {\n            buf,\n            offset,\n            stride: 0,\n")],
    "S7": [(SCHED, "    if g.batch > 1\n        && !g.ta\n        && g.pick.is_none()", "    if g.batch > 1\n        && g.pick.is_none()")],
    "C1": [(EMIT, "ptrdiff_t n{k} = {n} - c{k} < FRUGL_CHUNK ? {n} - c{k} : FRUGL_CHUNK;", "ptrdiff_t n{k} = FRUGL_CHUNK;")],
    "C2": [(EMIT, "        a.strides.drain(at..at + n - 1);", "        a.strides.drain(at + 1..at + n);")],
    "C3": [(EMIT, "let Some(start) = group(b) else {", "let Some(start) = group(b).filter(|_| false) else {")],
    "C4": [(RT, "frugl_gemm_block(g, g->k0 == 0, g->kc,", "frugl_gemm_block(g, g->k0 == 0 || g->k0 + g->kc == g->k, g->kc,")],
    "C5": [(EMIT, 'format!("w{a} = w{a} + (double){value};")', 'format!("w{a} = (float)w{a} + {value};")')],
    "C6": [(RT, "    frugl_conv_run(pool, frugl_conv_y, &g, n * g.parts);\n#endif\n",
            "    frugl_conv_run(pool, frugl_conv_y, &g, n * g.parts);\n#endif\n    if (stride > 1)\n        for (ptrdiff_t i = 0; i < (ptrdiff_t)n * o * g.oh; i++)\n            y[(i + 1) * g.ow - 1] = 0.0f;\n")],
    "M1": [(EXPR, 'DType::BF16 => format!("frugl_bf16_store(r{})", r.0),', 'DType::BF16 => format!("(uint16_t)(frugl_bits(r{}) >> 16)", r.0),'),
           (EXPR, 'DType::F16 => format!("frugl_f16_store(r{})", r.0),', 'DType::F16 => format!("frugl_f16_store(frugl_float(frugl_bits(r{}) & 0xFFFFE000))", r.0),')],
    "M2": [(LOWER, "                Some(nb) if !fwd[i] => {", "                Some(nb) => {")],
    "M3": [(RT, "return (uint16_t)((u + 0x7FFF + ((u >> 16) & 1)) >> 16);", "return (uint16_t)((u + 0x8000) >> 16);")],
    "M4": [(QUANT, "            let half = self.konst(0.5, &f, &o);\n            let k = self.bin(BinaryOp::Add, k, half);\n            let one", "            let one")],
    "M5": [(RT, "FRUGL_QBLOCK / 2 ? b & 15 : b >> 4) - 8;\n    return (float)q * frugl_bf16_load(s", "FRUGL_QBLOCK / 2 ? b >> 4 : b & 15) - 8;\n    return (float)q * frugl_bf16_load(s")],
}


KV = "crates/frugl-train/src/kv.rs"
NATIVE = "crates/frugl-train/src/native.rs"
GRPO = "crates/frugl-train/src/grpo.rs"
FLOAT = "crates/frugl-interp/src/float.rs"
OPS = "crates/frugl-interp/src/ops.rs"
INTERP = "crates/frugl-interp/src/lib.rs"
ROUND = "crates/frugl-ir/src/round.rs"
VALID = "crates/frugl-ir/src/validate.rs"
LAYOUT = "crates/frugl-sched/src/layout.rs"
BUILD = "crates/frugl-cli/src/build.rs"

REVERT = {
    "R05": "fd0915e3", "R11": "66347d32", "R12": "5fd97a6d", "R13": "c5ba9aec", "R14": "e245a7ce",
    "R15": "abcc94f9", "R18": "8fed8a30", "R20": "e7805ee1", "R22": "d3e5bc99", "R24": "24c09c2c",
    "R26": "d4ba5487", "R27": "57fd5f1f", "R29": "609118b2", "R30": "1843b64a", "R31": "07285790",
    "R32": "bb51b1e4", "R37": "52b29a34", "R38": "b50b0207", "R39": "64fd1dd3", "R40": "0e70491c",
}

FIRST_MAX = """/// A bool mask over `x` that is true at the first index (in row-major order
/// over `axes`) where `x` equals the reduced maximum `yk`.
fn first_max_mask(e: &mut Emit, x: NodeId, yk: NodeId, axes: &[usize]) -> NodeId {
    let xt = e.ty(x);
    let yb = e.broadcast(yk, &xt);
    let hit = e.bin(BinaryOp::Eq, x, yb);
    let pt = TensorType::new(DType::F32, xt.shape.clone());
    let mut pos = None;
    let mut stride = 1usize;
    for &k in axes.iter().rev() {
        let io = e.typed(Op::Iota { axis: k }, &[], &pt);
        let term = if stride == 1 {
            io
        } else {
            let s = e.konst(stride as f64, &pt);
            e.mul(io, s)
        };
        pos = Some(match pos {
            None => term,
            Some(p) => e.add(p, term),
        });
        stride *= xt.shape[k];
    }
    let npos = e.neg(pos.unwrap());
    let none = e.konst(-(stride as f64), &pt);
    let cand = e.select(hit, npos, none);
    let first = e.op(
        Op::Reduce {
            op: ReduceOp::Max,
            axes: axes.to_vec(),
            keep: true,
        },
        &[cand],
    );
    let firstb = e.broadcast(first, &pt);
    e.bin(BinaryOp::Eq, npos, firstb)
}

"""

IS_SUM = """/// Whether `x` is a sum, also where a constant is added to it, or a mean.
fn adds_up(g: &Graph, x: NodeId) -> bool {
    let node = g.node(x);
    let is_const = |x: NodeId| matches!(g.node(x).op, Op::Const(_));
    match (&node.op, &node.args[..]) {
        (
            Op::Reduce {
                op: ReduceOp::Sum, ..
            },
            _,
        ) => true,
        (Op::Reshape | Op::Broadcast | Op::Cast, &[a]) => adds_up(g, a),
        (Op::Binary(BinaryOp::Div | BinaryOp::Mul | BinaryOp::Add | BinaryOp::Max), &[a, b]) => {
            is_const(b) && adds_up(g, a) || is_const(a) && adds_up(g, b)
        }
        _ => false,
    }
}

"""

HAND = {
    "R01": [(SCHED, "        self.reduction(ReduceOp::Sum, value, true)\n", "        self.reduction(ReduceOp::Sum, value, false)\n"),
            (OPS, "    F::from_f64(row.iter().fold(0.0, |s, &v| s + (v - m).exp().to_f64()))\n",
             "    row.iter().fold(F::ZERO, |s, &v| s + (v - m).exp())\n")],
    "R02": [(EMIT, 'step_[i].run(A_, at_ + step_[i].at);\\n        if (*(int *)A_ != FRUGL_OK)\\n            return NAN;\\n    }}', 'step_[i].run(A_, at_ + step_[i].at);\\n    }}'),
            (EMIT, '''            if matches!(&self.p.kernels[i].body, KernelBody::Loop(l) if indexed(l)) {
                writeln!(w, "    if (*(int *)A_ != FRUGL_OK)\n        return NAN;").unwrap();
            }
'''.replace("OK)\n  ", "OK)\\n  "), "")],
    "R03": [(BUILD, "    let scalars = [step, seed].into_iter().chain(values).collect();\n",
             "    let _ = [step, seed].into_iter().chain(values);\n    let scalars = Vec::new();\n")],
    "R04": [(EXPR, 'format!("frugl_maxf({x}, {y})")', 'format!("fmaxf({x}, {y})")'),
            (EXPR, 'format!("frugl_minf({x}, {y})")', 'format!("fminf({x}, {y})")'),
            (EMIT, "= frugl_maxf(m{a}", "= fmaxf(m{a}"),
            (EMIT, "= frugl_topf(r{a}", "= fmaxf(r{a}"),
            (FLOAT, "                match self == o {\n                    true if self.is_sign_negative() => o,\n                    true => self,\n                    false => <$t>::max(self, o),\n                }\n",
             "                <$t>::max(self, o)\n"),
            (FLOAT, "                match self == o {\n                    true if self.is_sign_negative() => self,\n                    true => o,\n                    false => <$t>::min(self, o),\n                }\n",
             "                <$t>::min(self, o)\n")],
    "R06": [(RT, "#define FRUGL_APART __attribute__((noipa))", "#define FRUGL_APART __attribute__((noinline))")],
    "R08": [(NATIVE, "Input::F32(v) if dtype == DType::F32 && v.len() >= n =>", "Input::F32(v) if dtype == DType::F32 =>"),
            (NATIVE, "Input::I32(v) if dtype == DType::I32 && v.len() >= n =>", "Input::I32(v) if dtype == DType::I32 =>"),
            (NATIVE, "    fn start(self, dtype: DType, n: usize) -> Option<*const c_void> {\n",
             "    fn start(self, dtype: DType, _: usize) -> Option<*const c_void> {\n")],
    "R09": [(VALID, "                && (0..x.rank()).all(|k| {\n                    start[k]\n                        .checked_add(x.shape[k])\n                        .is_some_and(|end| end <= t.shape[k])\n                });\n",
             "                && (0..x.rank()).all(|k| start[k] + x.shape[k] <= t.shape[k]);\n")],
    "R10": [(LAYOUT, "        sum_bytes(self.buffers.iter().map(|b| align(b.bytes()))).map(|_| ())\n",
             "        let _ = sum_bytes([]);\n        Ok(())\n"),
            (LAYOUT, '                *end = align(b.bytes())\n                    .checked_add(off)\n                    .expect("the sizes of a scheduled program add up");\n',
             "                *end = align(off + b.bytes());\n")],
    "R16": [(RULES, "                    share_of_max(e, a[0], yk, dyk, axes)\n",
             "                    let _ = share_of_max;\n                    let mask = first_max_mask(e, a[0], yk, axes);\n                    let zero = e.konst(0.0, &xt);\n                    let dyb = e.broadcast(dyk, &xt);\n                    e.select(mask, dyb, zero)\n"),
            (RULES, "/// `y = M x` with the matrix `M` of `Op::DecayMul`.", FIRST_MAX + "/// `y = M x` with the matrix `M` of `Op::DecayMul`.")],
    "R17": [(ROUND, "    let y = x as f32;\n    if y as f64 == x || ", "    let y = x as f32;\n    if y as f64 == y as f64 || ")],
    "R19": [(RT, "    if (y == 2.0f)\n        return x * x;\n    if (y == 1.0f)\n        return x;\n    if (y == -1.0f)\n        return 1.0f / x;\n", ""),
            (FLOAT, "                match e {\n                    2.0 => self * self,\n                    1.0 => self,\n                    -1.0 => 1.0 / self,\n                    _ => <$t>::powf(self, e),\n                }\n",
             "                <$t>::powf(self, e)\n"),
            ("crates/frugl-codegen-c/src/lib.rs", 'LOOP_FLAGS: [&str; 3] = ["-fno-math-errno", "-fno-trapping-math", "-fno-builtin-powf"];',
             'LOOP_FLAGS: [&str; 2] = ["-fno-math-errno", "-fno-trapping-math"];')],
    "R21": [(GATHER, "                    None if columns => {\n                        return Err(",
             "                    None if reads[d.index()].0 => found.push(Targets {\n                        count: d,\n                        least: 0.0,\n                        plus: 0.0,\n                        over: 1.0,\n                    }),\n                    None if columns => {\n                        return Err("),
            (GATHER, "                    None if factor && !columns => todo.push((a, true)),\n", "")],
    "R23": [(GATHER, "None if factor && !columns => todo.push((a, true)),", "None if factor && !(columns && adds_up(g, d)) => todo.push((a, true)),"),
            (GATHER, "/// Whether `x` is one number for the whole batch, also where", IS_SUM + "/// Whether `x` is one number for the whole batch, also where")],
    "R25": [(KV, "                        Ax::Key(Key::Masked(_)) => raw(x),\n                        Ax::Key(Key::Zero(_)) => Ax::Key(Key::Zero(None)),\n",
             "                        Ax::Key(Key::Zero(_)) => Ax::Key(Key::Zero(None)),\n")],
    "R35": [(EXPR, "DType::I32 => match v as i32 {", "DType::I32 => match f as i32 {"),
            (INTERP, "            && g.nodes.iter().enumerate().any(read)\n", "            && g.nodes.iter().enumerate().any(read)\n            && vals.is_empty()\n")],
    "R36": [(GRPO, "            let start = Instant::now();\n            let mut tokens = 0;\n            let loss = self.step_on(batches.len(), |j, micro| {\n",
             "            let skip = self.ties_teach_nothing() && grpo.tied.len() == self.accumulate;\n            let start = Instant::now();\n            let mut tokens = 0;\n            let loss = if skip {\n                0.0\n            } else {\n                self.step_on(batches.len(), |j, micro| {\n"),
            (GRPO, "                engine.step(k, j, micro, batch)\n            })?;\n            let time = start.elapsed();\n            times.push(time);\n",
             "                engine.step(k, j, micro, batch)\n            })?\n            };\n            let time = start.elapsed();\n            times.push(time);\n")],
    "R41": [(NATIVE, "            Device::Cpu if t.grams()?.is_none() => kv.caches(),", "            Device::Cpu => kv.caches(),")],
}
# No patch: R07 (Windows), R28 (streams of real GPUs), R33 (arm64 with 64 KiB pages), R34 (Android).


def replaced(clean, name, edits):
    """The unified diff of `edits`, or None if one does not match once."""
    files, good = {}, True
    for path, old, new in edits:
        text = files.setdefault(path, [open(os.path.join(clean, path)).read()] * 2)
        if text[1].count(old) != 1:
            print(f"{name}: {text[1].count(old)} matches in {path}: {old!r}")
            good = False
            continue
        files[path] = [text[0], text[1].replace(old, new)]
    diff = []
    for path, (a, b) in files.items():
        diff += difflib.unified_diff(a.splitlines(True), b.splitlines(True), "a/" + path, "b/" + path)
    return "".join(diff) if good else None


def reverted(clean, commit):
    """The change that takes the source part of `commit` off a clean HEAD."""
    git = lambda *a, **k: subprocess.run(["git", "-C", clean, *a], check=True, capture_output=True, text=True, **k).stdout
    names = [f for f in git("diff", "--name-only", commit + "~1", commit).split() if f.startswith("crates/") and "/src/" in f]
    fix = git("diff", "--binary", commit + "~1", commit, "--", *names)
    git("apply", "-R", "--3way", input=fix)
    diff = git("diff", "HEAD")
    git("checkout", "-q", "-f", "HEAD")
    if commit == REVERT["R22"]:  # Another function has the name `is_sum` now.
        diff = diff.replace("is_sum(g", "adds_up(g")
    return diff


def main():
    clean, out = sys.argv[1:3]
    patches = {n: replaced(clean, n, e) for n, e in {**FAULTS, **HAND}.items()}
    patches |= {n: reverted(clean, c) for n, c in REVERT.items()}
    for name, diff in patches.items():
        if diff:
            open(os.path.join(out, name + ".patch"), "w").write(diff)
    print(len([d for d in patches.values() if d]), "patches")
    sys.exit(None in patches.values())


main()
