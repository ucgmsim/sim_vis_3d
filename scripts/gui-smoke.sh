#!/usr/bin/env bash
# GUI smoke test: `svs view testdata/stores/fake_multigrid.svs.h5` in a real window under Xvfb
# on Mesa lavapipe. Finds the window with xdotool, captures it with ImageMagick, drags the
# block's west face, captures again, and checks the window still runs and the capture
# changed; then sends SIGTERM and checks the process is gone. Needs a release build
# (`cargo build --release -p svs`).
#
#   scripts/gui-smoke.sh            (re-enters itself in `nix develop .#lavapipe` if needed)
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v Xvfb >/dev/null || ! command -v xdotool >/dev/null || ! command -v import >/dev/null; then
  exec nix develop '.#lavapipe' --command "$0" "$@"
fi

work=$(mktemp -d)
xvfb_pid=""
svs_pid=""
cleanup() {
  [[ -n "$svs_pid" ]] && kill "$svs_pid" 2>/dev/null || true
  [[ -n "$xvfb_pid" ]] && kill "$xvfb_pid" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT
say() { echo "gui-smoke: $*" >&2; }
fail() { say "FAIL: $*"; say "svs stderr:"; sed 's/^/  /' "$work/svs.err" >&2 || true; exit 1; }
alive() { kill -0 "$svs_pid" 2>/dev/null; }
capture() { import -window "$wid" "$work/$1.png" || fail "capture $1"; }
# Number of differing pixels (ImageMagick prints it on stderr; exit 1 means "different").
differ() { compare -metric AE "$work/$1.png" "$work/$2.png" null: 2>&1 >/dev/null | cut -d' ' -f1 | cut -d. -f1 || true; }

# A free display number.
d=90
while [[ -e /tmp/.X11-unix/X$d || -e /tmp/.X$d-lock ]]; do d=$((d + 1)); done
Xvfb ":$d" -screen 0 1600x1000x24 -nolisten tcp >"$work/xvfb.log" 2>&1 &
xvfb_pid=$!
export DISPLAY=":$d"
unset WAYLAND_DISPLAY
export WINIT_UNIX_BACKEND=x11
for _ in $(seq 50); do [[ -e /tmp/.X11-unix/X$d ]] && break; sleep 0.1; done
[[ -e /tmp/.X11-unix/X$d ]] || fail "Xvfb :$d did not start"
say "Xvfb on $DISPLAY"

# A camera looking at the west face (normal −X) from the south-west, nearly horizontal:
# dragging right from the view centre then moves that face east (inwards).
state='{"camera":{"yaw_deg":230,"pitch_deg":8}}'
svs view testdata/stores/fake_multigrid.svs.h5 --size 1280x800 --state "$state" \
  >"$work/svs.out" 2>"$work/svs.err" &
svs_pid=$!

wid=""
for _ in $(seq 120); do
  wid=$(xdotool search --name '^svs: fake_multigrid.svs.h5$' 2>/dev/null | head -1) && [[ -n "$wid" ]] && break
  alive || fail "svs view exited early"
  sleep 0.5
done
[[ -n "$wid" ]] || fail "window not found in 60 s"
# Let the engine load and draw the first frame.
sleep 4
alive || fail "svs view exited after opening its window"
eval "$(xdotool getwindowgeometry --shell "$wid")"
say "window $wid, $WIDTH by $HEIGHT"
capture before
capture idle
say "idle repaint changed $(differ before idle) pixels (expected 0)"

# The 3D view is the central panel: right of the 280-point side panel, between the top bar
# and the time bar and moment-rate plot at the bottom.
cx=$(((280 + WIDTH) / 2))
cy=$(((30 + HEIGHT - 190) / 2))
say "dragging from ($cx, $cy)"
xdotool mousemove --window "$wid" "$cx" "$cy"
sleep 0.3
xdotool mousedown 1
for i in $(seq 1 10); do
  xdotool mousemove --window "$wid" $((cx + 8 * i)) "$cy"
  sleep 0.05
done
sleep 0.2
xdotool mouseup 1
sleep 1.5
alive || fail "svs view exited during the drag"
capture after
n=$(differ before after)
say "the drag changed $n pixels"
[[ "$n" =~ ^[0-9]+$ && "$n" -gt 0 ]] || fail "the capture did not change after the drag ($n)"

# SIGTERM ends the process (no window manager here to close the window).
kill -TERM "$svs_pid"
for _ in $(seq 100); do alive || break; sleep 0.1; done
alive && fail "svs view did not exit within 10 s of SIGTERM"
code=0
wait "$svs_pid" || code=$?
svs_pid=""
[[ $code -eq 0 || $code -eq 143 ]] || fail "svs view exited with $code after SIGTERM"
say "exited with $code after SIGTERM"
mkdir -p .scratch/gui-smoke
cp "$work/before.png" "$work/after.png" .scratch/gui-smoke/
say "PASS (captures in .scratch/gui-smoke/)"
rm -rf "$work"
