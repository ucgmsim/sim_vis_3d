#!/usr/bin/env bash
# GUI smoke test: `svs view testdata/stores/fake_multigrid.svs.h5` in a real window under Xvfb
# on Mesa lavapipe. Waits for the discovery file, takes a screenshot through the API,
# drags the block's west face with xdotool, checks through `svs ctl state` that a cut
# changed, then closes the window and checks the process exits cleanly and removes its
# discovery file. Needs a release build (`cargo build --release -p svs`).
#
#   scripts/gui-smoke.sh            (re-enters itself in `nix develop .#lavapipe` if needed)
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v Xvfb >/dev/null || ! command -v xdotool >/dev/null; then
  exec nix develop '.#lavapipe' --command "$0" "$@"
fi

work=$(mktemp -d)
export XDG_RUNTIME_DIR="$work/rt"
mkdir -m 700 "$XDG_RUNTIME_DIR"
disc_dir="$XDG_RUNTIME_DIR/sim-vis-3d"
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

svs view testdata/stores/fake_multigrid.svs.h5 --size 1280x800 >"$work/svs.out" 2>"$work/svs.err" &
svs_pid=$!

# The discovery file appears once the window, engine and server are up.
for _ in $(seq 120); do
  ls "$disc_dir"/session-*.json >/dev/null 2>&1 && break
  kill -0 "$svs_pid" 2>/dev/null || fail "svs view exited early"
  sleep 0.5
done
disc=$(ls "$disc_dir"/session-*.json 2>/dev/null | head -1)
[[ -n "$disc" ]] || fail "no discovery file in 60 s"
say "discovery file $disc; $(head -1 "$work/svs.out")"

svs ctl screenshot -o "$work/smoke.png" >/dev/null || fail "screenshot through the API"
[[ $(head -c 8 "$work/smoke.png" | od -An -tx1 | tr -d ' \n') == 89504e470d0a1a0a ]] || fail "not a PNG"
say "screenshot $(stat -c %s "$work/smoke.png") bytes"

# A camera whose view centre is on the west face (normal −X): from the south-west, nearly
# horizontal, framed. Dragging right then moves that face east (inwards).
svs ctl cmd '[{"op":"set_camera","camera":{"yaw_deg":230,"pitch_deg":8}},{"op":"frame_all"}]' >/dev/null
sleep 1
cuts() { svs ctl state | tr -d ' \n' | grep -o '"cuts":\[\[[0-9,]*\],\[[0-9,]*\],\[[0-9,]*\]\]'; }
before=$(cuts) || fail "no cuts in state"
rect=$(svs ctl status | tr -d ' \n' | grep -o '"gui_view_rect":\[[-0-9.,e]*\]' | grep -o '\[.*\]' | tr -d '[]') ||
  fail "the GUI did not report its view rectangle"
IFS=, read -r rx ry rw rh <<<"$rect"
cx=$(awk -v x="$rx" -v w="$rw" 'BEGIN { printf "%.0f", x + w / 2 }')
cy=$(awk -v y="$ry" -v h="$rh" 'BEGIN { printf "%.0f", y + h / 2 }')
wid=$(xdotool search --sync --name '^svs: fake_multigrid.svs.h5$' | head -1) || fail "window not found"
say "window $wid, view rect [$rect], dragging from ($cx, $cy)"
xdotool mousemove --window "$wid" "$cx" "$cy"
sleep 0.3
xdotool mousedown 1
for i in $(seq 1 10); do
  xdotool mousemove --window "$wid" $((cx + 8 * i)) "$cy"
  sleep 0.05
done
sleep 0.2
xdotool mouseup 1
sleep 1
after=$(cuts) || fail "no cuts in state after the drag"
say "cuts before $before"
say "cuts after  $after"
[[ "$before" != "$after" ]] || fail "the drag did not change a cut"
svs ctl screenshot -o "$work/smoke-cut.png" >/dev/null || fail "second screenshot"

# Close the window (WM_DELETE_WINDOW has no window manager here: SIGTERM takes the same
# path, a viewport close) and expect a clean exit with the discovery file removed.
kill -TERM "$svs_pid"
for _ in $(seq 100); do kill -0 "$svs_pid" 2>/dev/null || break; sleep 0.1; done
if kill -0 "$svs_pid" 2>/dev/null; then fail "svs view did not exit within 10 s"; fi
code=0
wait "$svs_pid" || code=$?
svs_pid=""
[[ $code -eq 0 ]] || fail "svs view exited with $code"
[[ ! -e "$disc" ]] || fail "discovery file $disc left behind"
mkdir -p .scratch/gui-smoke
cp "$work/smoke.png" "$work/smoke-cut.png" .scratch/gui-smoke/
say "PASS (screenshots in .scratch/gui-smoke/)"
rm -rf "$work"
