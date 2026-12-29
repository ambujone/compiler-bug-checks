#!/bin/bash
# R37: eight equal rewards of -0.1 are a tied group and have to teach nothing. Exits with 1 if they
# give advantages. SRC is the clone. The next check puts the file back.
set -euo pipefail
cd "$SRC"
cat >>crates/frugl-train/src/grpo.rs <<'R'
#[cfg(test)]
mod shown {
    #[test]
    fn a_tied_group_teaches_nothing() {
        println!("advantages of eight rewards of -0.1: {:?}", super::advantages(&[-0.1; 8]));
        assert_eq!(super::advantages(&[-0.1; 8]), None);
    }
}
R
cargo test -p frugl-train --lib shown::a_tied_group -- --nocapture 2>&1 | tail -15 || exit 1
