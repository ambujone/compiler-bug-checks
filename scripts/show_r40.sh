#!/bin/bash
# R40: a build with both -DFRUGL_GEMM_PORTABLE and -DFRUGL_GEMM_CBLAS has to give the bits of the
# build with the portable GEMM alone. Exits with 1 if it does not. SRC is the clone.
set -euo pipefail
dir=$(mktemp -d)
cat >"$dir/mm.fgir" <<'G'
param a: f32[64,300] = normal(1.0)
param b: f32[300,48] = normal(1.0)
%a = param(a) : f32[64,300]
%b = param(b) : f32[300,48]
%c = matmul(%a, %b) : f32[64,48]
output c = %c
G
cd "$SRC"
cargo build -q -p frugl-cli
"$CARGO_TARGET_DIR/debug/frugl" build "$dir/mm.fgir" -o "$dir/out" --emit-main
cd "$dir/out"
flags="-std=c99 -O2 -march=native -ffp-contract=off -DFRUGL_GEMM_PORTABLE"
cc $flags mm.c mm_main.c -o one -lm -pthread
cc $flags -DFRUGL_GEMM_CBLAS mm.c mm_main.c -o two -lopenblas -lm -pthread
./one -q -n 1 --seed 1 --dump one.bin
./two -q -n 1 --seed 1 --dump two.bin
if cmp one.bin two.bin; then echo "same bits"; else echo "other bits: $(cmp -l one.bin two.bin | wc -l) bytes differ"; exit 1; fi
