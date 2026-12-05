#!/bin/sh
# ref_shots.sh LOCAL RCH OUTDIR: the restructure's eight reference shots (four states per
# store, 800x500) with `svs render`, from the repo root inside `nix develop`.
# Compare:  uv run --with numpy --with pillow python .scratch/restructure/compare.py OUTDIR
#           (references in .scratch/restructure/ref; every line must say diff1=0 diff>1=0)
set -e
local_store=$1; rch_store=$2; out=$3
[ -n "$out" ] || { echo "usage: $0 LOCAL RCH OUTDIR" >&2; exit 2; }
svs=${SVS:-target/release/svs}
mkdir -p "$out"
shot() { # STORE NAME STATE
    nix/with-runtime "$svs" render "$1" --size 800x500 --state "$3" -o "$out/$2.png"
}
for pair in "local:$local_store" "rch_parent:$rch_store"; do
    name=${pair%%:*}; store=${pair#*:}
    shot "$store" "$name.default" '{"time_s":15}'
    shot "$store" "$name.cut" '{"time_s":15,"cuts":{"depth_km":[null,4],"north_km":[20,null]}}'
    shot "$store" "$name.map" '{"time_s":15,"view":"map"}'
    shot "$store" "$name.vs_rivers" '{"time_s":15,"display":{"face_layer":"vs"},"layers":{"rivers":true}}'
done
echo "compare: uv run --with numpy --with pillow python .scratch/restructure/compare.py $out"
