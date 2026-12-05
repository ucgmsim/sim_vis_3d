#!/usr/bin/env bash
# Keeps the wasm door open cheaply (DESIGN.md §10.3): the normal (non-build, non-dev)
# dependency trees of the wasm-safe crates must contain none of hdf5*, zfp*, tokio, rayon,
# memmap2, ureq. svs-store is checked without its default `hdf5` feature.
# A real wasm32 build check waits until a web client is wanted.
set -euo pipefail
cd "$(dirname "$0")/.."

forbidden='^(hdf5|hdf5-[a-z-]+|zfp[a-z-]*|tokio|tokio-[a-z-]+|rayon|rayon-core|memmap2|ureq|ureq-[a-z-]+)$'
crates=(svs-schema svs-core svs-session svs-render svs-gui "svs-store --no-default-features")

status=0
for spec in "${crates[@]}"; do
  read -r -a args <<<"$spec"
  # --offline: Cargo.lock and the registry cache are already there; fails loudly otherwise.
  names=$(cargo tree --offline -e normal --prefix none --format '{p}' -p "${args[@]}" | awk '{print $1}' | sort -u)
  bad=$(grep -E "$forbidden" <<<"$names" || true)
  if [[ -n "$bad" ]]; then
    echo "check-wasm-safe: ${spec} depends on forbidden crates:" >&2
    for b in $bad; do
      echo "  $b, via:" >&2
      cargo tree --offline -e normal -p "${args[@]}" -i "$b" 2>/dev/null | sed 's/^/    /' >&2 || true
    done
    status=1
  else
    echo "check-wasm-safe: ${spec}: ok ($(wc -l <<<"$names") crates)"
  fi
done
exit "$status"
