#!/usr/bin/env bash
# CI for the repository: run as
#   nix develop '.#ci' --command scripts/ci.sh
# schema check, golden check, fixture sidecars, fmt --check, clippy -D warnings, tests.
set -euo pipefail
cd "$(dirname "$0")/.."

export RUST_TEST_THREADS=2          # shared 8-core machine
step() { printf '\n==> %s\n' "$*"; }

step "schema/svs-format.json is up to date (sim-vis-3d schema --check)"
uv run sim-vis-3d schema --check

step "golden vectors are up to date (sim-vis-3d golden --check)"
uv run sim-vis-3d golden --check

# The two fixture stores (testdata/stores) are checked in; their sidecars of
# expected codes and chunk-table rows must match a fresh generation.
step "fixture store sidecars are up to date (scripts/make_fixture_store.py --check)"
uv run python scripts/make_fixture_store.py --check

step "cargo fmt --check"
cargo fmt --all --check
step "cargo clippy --workspace --all-targets -- -D warnings"
cargo clippy --workspace --all-targets -- -D warnings
step "cargo test --workspace"
cargo test --workspace
step "ok"
