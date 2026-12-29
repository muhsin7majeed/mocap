#!/bin/sh
# Rebuilds src/solver.wasm. Needs: rustup target add wasm32-unknown-unknown
cd "$(dirname "$0")" && RUSTFLAGS="-C target-feature=+simd128,+bulk-memory" cargo build --release --target wasm32-unknown-unknown && cp target/wasm32-unknown-unknown/release/mocap_solver.wasm ../src/solver.wasm
