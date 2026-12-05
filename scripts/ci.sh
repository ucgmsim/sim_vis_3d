#!/usr/bin/env bash
# CI for the Rust workspace (DESIGN.md §11.2): run as
#   nix develop '.#ci' --command scripts/ci.sh
# schema check, golden check, fmt --check, clippy -D warnings, tests, check-wasm-safe.
set -euo pipefail
cd "$(dirname "$0")/.."

export RUST_TEST_THREADS=2          # §19: shared 8-core machine
step() { printf '\n==> %s\n' "$*"; }

step "schema/svs-format.json is up to date (sim_vis_3d.store.schema.check)"
uv run python -c '
import sys
from sim_vis_3d.store import schema
msg = schema.check()
if msg:
    sys.exit(msg)
'

step "golden vectors are up to date (python -m sim_vis_3d.golden --check)"
uv run python -m sim_vis_3d.golden --check --out testdata/golden

# §18.1: the format-2 fixture store (testdata/stores/fake_v2.svs.h5) is checked in; its
# sidecar of expected codes and chunk-table rows must match a fresh generation.
step "fixture store sidecar is up to date (scripts/make_fixture_store.py --check)"
uv run python scripts/make_fixture_store.py --check

step "cargo fmt --check"
cargo fmt --all --check
step "cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings
step "cargo test --workspace"
cargo test --workspace
step "scripts/check-wasm-safe.sh"
scripts/check-wasm-safe.sh
step "ok"
