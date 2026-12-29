#!/bin/bash
# R41: two conversations with a model that reads n-grams take turns. Exits with 1 if one gets other
# numbers than it gets alone. SRC is the clone. The next check puts the file back.
set -euo pipefail
cd "$SRC"
sed -i "s/t.set_kv(&m, 3, DType::F32)/t.set_kv(\&m, 64, DType::F32)/" crates/frugl-train/tests/grams.rs
cat >>crates/frugl-train/tests/grams.rs <<'R'

#[test]
fn conversations_take_turns() {
    use frugl_train::{Draw, Rng};
    let dir = dir("turns");
    let src = SRC
        .replace("const B = 2;  const T = 8;", "const B = 1;  const T = 256;")
        .replace(
            "  return (m.w[idx] + grams + shift(grams, 1, axis = 1)) @ m.w.T;",
            "  let x = m.w[idx] + grams;
  return (x + softmax(causal_mask((x @ m.q) @ (x @ m.k).T), -1) @ (x @ m.k)) @ m.w.T;",
        )
        .replace(
            "from \"w\";",
            "from \"w\";\n  param q: f32[P, P] = normal(0.1) from \"q\";\n  param k: f32[P, P] = normal(0.1) from \"k\";",
        );
    let mut all = tensors();
    all.push(f32s("q", &[4, 4], (0..16).map(|i| w(i + 5))));
    all.push(f32s("k", &[4, 4], (0..16).map(|i| w(i * 3 + 1))));
    let (t, params) = model(&src, &dir, &all);
    let opts = COptions { portable_gemm: true, ..COptions::default() };
    let sampler = t.build_sampler(&opts, Device::Cpu, Weights::F32, || {}).unwrap();
    let text = |n: usize, seed: usize| -> Vec<u32> {
        (0..n).map(|i| ((i * i * 7 + i * seed + seed) % 15 + 1) as u32).collect()
    };
    let run = |order: &[usize], room: usize| {
        let mut got = vec![Vec::new(); 2];
        t.with_sampler(&sampler, params.clone(), 0, |m, _| {
            println!("bytes of a copy: {}", m.parks(100, 100));
            let mut ctx = t.context(Device::Cpu).with_room(room);
            let mut talks = [text(100, 1), text(90, 2)];
            for turn in 0..3 {
                for &k in order {
                    ctx.turn(m, &talks[k], 0, Vec::new())?;
                    let draw = Draw { logits: true, ..Draw::new(0.0, 1) };
                    let mut bits = Vec::new();
                    ctx.generate(m, true, &draw, &[], &mut Rng(0), &mut |_, row| {
                        bits.extend(row.unwrap().iter().map(|v| v.to_bits()));
                        true
                    })?;
                    got[k].push(bits);
                    // The next prompt leaves out the reply and adds one or two words of the user.
                    talks[k].push(if turn == 0 { 3 + k as u32 } else { 11 });
                }
            }
            Ok(())
        })
        .unwrap();
        got
    };
    let turns = run(&[0, 1], 1 << 24);
    for (k, turn) in turns.iter().enumerate() {
        assert_eq!(*turn, run(&[k], 0)[k], "conversation {k} gets other numbers than alone");
    }
}
R
cargo test -p frugl-train --test grams conversations_take_turns -- --nocapture 2>&1 | tail -25 | cut -c1-400 || exit 1
