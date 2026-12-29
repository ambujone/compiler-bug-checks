#!/bin/sh
# Commits that touch non-test code in scope and whose message speaks of a fault. Usage: candidates.sh REPO
cd "$1" && git log 0fb76316 --since=2026-09-28 -i -E \
 --grep='^fix' --grep='wrong (number|value|result|loss|grad|bit|row|answer|sum)' --grep='was wrong|were wrong' \
 --grep='overwr(ote|itten|ites)' --grep='wrote over' --grep='past the end' --grep='data race|raced' --grep='undefined behavio' \
 --grep='(silently|no longer|did not match|not the same bits|differ from the interpreter|stale|garbage|uninitiali)' \
 --format='%h %s' -- crates/frugl-autodiff/src crates/frugl-sched/src crates/frugl-plan/src crates/frugl-ir/src \
 crates/frugl-interp/src crates/frugl-kernels/src crates/frugl-codegen-c/src crates/frugl-codegen-cuda/src crates/frugl-train/src/native* crates/frugl-train/src/lib.rs crates/frugl-train/src/cuda* crates/frugl-train/src/schema.rs
