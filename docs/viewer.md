# The viewer: controls and the agent API

`svs view STORE` opens a window; `svs serve STORE` runs the same session with no window
(offscreen GPU viewport). Both serve the same HTTP API. Controls below are taken from
`crates/svs-gui/src/lib.rs` and `panels.rs`; the window itself has not yet been tried on a
real desktop session, so treat this as the intended behaviour.

```
svs view  STORE [--size 1600x1000] [--no-api] [--port 0] [--bind 127.0.0.1] [--token T] [--state FILE]
svs serve STORE [--size 1600x1000]            [--port 7878] [--bind 127.0.0.1] [--token T] [--state FILE]
```

`--size` is also the default screenshot size. `--state` takes a `ViewState` JSON, the body
of `GET /state`. `svs view` picks a free port by default, `svs serve` uses 7878.

## What you see

The volume is drawn as a solid block: only the faces turned towards the camera are read
and drawn, the top face is the free surface. A **cut** moves a face inwards and exposes
the interior; **slices** are extra planes inside the block. Each face is read at the
coarsest level that still gives one texel per screen pixel; while a finer piece loads, the
coarse volume stands in. On curvilinear stores the surface and faces follow the relief.

## Mouse

| Action | Effect |
|---|---|
| Left-drag on empty space | orbit (yaw, pitch shown next to the pointer) |
| Left-drag on a block face | move that face: a cut (position shown next to the pointer) |
| Left-drag on a slice | move the slice along its normal (and select it) |
| Shift + drag, or drag with another button | pan |
| Wheel or pinch | zoom towards the pointer |
| Left-click on a town or station marker | show its name |
| Shift + left-click on a face | add a slice through that point, parallel to the face |
| Double-click on a face | reset that face's cut |
| Click or drag in the moment-rate plot | go to that time |

Hovering shows a read-out next to the pointer (face and position, or a place name).

## Keyboard

| Key | Effect |
|---|---|
| Space | play / pause |
| Left / Right | step one frame (Shift: ten frames) |
| Home / End | first / last frame |
| `m` | map view (orthographic, straight down, map north up) |
| `1` / `2` / `3` | horizontal view along grid north / along grid east / straight down |
| `f` | frame all |
| `r` | reset cuts |
| Delete | remove the selected slice |
| Escape | clear the selection |

Keys are ignored while a text field has focus.

## Panels

- **Top bar:** store title, an amber "envelope (max over 0.50 s)" badge on `small` stores,
  the session revision, "agent: <client>" when the last change came through the API, and
  the last message (for example a clicked place name).
- **Layers:** wavefield, Vs overlay (both ticked: wave over Vs with a wave-opacity slider;
  neither on a curvilinear store: bare relief), relief shading, and toggles for rupture,
  hypocentre, isochrones, surface, box, compass, colour bar, labels.
- **Context** (stores with context): towns, stations, lakes, coast, rivers, roads, basins,
  grid outlines, label density.
- **Display:** vmax (m/s, log slider), decades shown below vmax (0.5–6), "surface own
  range", reset display.
- **Cuts:** the position of each of the six faces in km (drag the number), reset cuts.
- **Slices:** visibility, name, position in km, remove.
- **Camera:** default, map, along N, along E, down, frame all, vertical exaggeration (0.5–20).
- **Status:** the resolution note ("volume 400 m, surface 200 m"), the level per plane
  (`L1` shown; `L2→L1` coarser shown while L1 loads), decode/upload/render milliseconds,
  frames per second, shown frame and "data-limited" when decoding cannot keep up, RAM and
  VRAM use against their budgets, pending decodes, and the GPU adapter.
- **Time bar:** first, step back, play/pause, step forward, last, direction, speed
  (×0.05–×8), loop, the time `t = 12.00 s (119/249)` and a frame slider.
- **Plot:** the rupture moment rate with the time cursor (or "no rupture in this store").

## Headless rendering

```
svs render STORE [--state FILE|JSON|-] [--time S] [--view NAME] [--set dotted.path=JSON]...
                 [--size WxH=1600x1000] [--timeout-s 60] [--print-state] -o OUT.png
```

One PNG per call, no window and no server (about 0.25 s on the real stores). `--state`
takes a path, inline JSON (starting with `{`), or `-` for stdin. Partial states are fine:
missing fields keep their defaults. The overrides apply in this order: `--state`, `--view`,
`--time`, then each `--set` (`--set display.vmax=0.3 --set 'slices=[{"depth_km":1}]'`).
After that the state is clamped. Clamp notes go to stderr, and `--print-state` writes the
clamped state to stdout (without `-o` it renders nothing). Exit 1 on a bad state, store,
GPU or timeout error. Example: `svs render S --state '{"time_s":38,"view":"map","layers":{"rivers":true}}' -o a.png`.

**State reference.** Units are the store's, so numbers read with Python go straight in.
Unknown fields are an error. Clamping snaps every km value to its node's km, so an
exported state reproduces exactly.

| Field | Meaning | Default |
|---|---|---|
| `view` (input only) | `default`, `map`, `x`, `y` or `z`, applied to the default camera before `camera` is merged | — |
| `time_s` | seconds on the `/time/frame_s` clock, snapped to the nearest frame | first frame |
| `camera.target_km` | orbit centre `[X, Y, Z]`, world km (X = grid east, Y = grid north, Z up) | domain centre |
| `camera.yaw_deg`, `pitch_deg` | eye azimuth clockwise from +Y, elevation (±90) | 225, 35 |
| `camera.distance_km` | eye distance | frames the domain |
| `camera.projection` | `{"perspective":{"fov_y_deg":F}}` or `{"orthographic":{"height_km":H}}` | perspective 30° |
| `camera.vertical_exaggeration` | view-only | 1 |
| `cuts.depth_km`, `north_km`, `east_km` | block faces `[lo, hi]`, km; `null` = that end of the block. Depth is positive down; north is world Y; east is world X | all `null` |
| `slices[]` | exactly one of `depth_km`, `north_km`, `east_km`; `layer` (`wave`, `vs`, `relief`, `{"wave_over_vs":{"wave_opacity":0.5}}`), `visible`, `label` | none; `wave`, true |
| `layers.*` | `surface rupture hypocentre domain_box compass colour_bar labels time_label towns stations lakes coast basins grid_outlines` on; `isochrones rivers roads` off (rupture layers forced off without a rupture) | as listed |
| `display.kind` | `mag` or `peak_mag` | `mag` |
| `display.scale`, `vmax`, `decades` | colour scale, top (m/s), log decades; `null` = store default | `null` |
| `display.surface_own_range`, `vs_range_m_s`, `slip_max_m` | surface uses its own range; Vs range `[lo, hi]`; slip top (m) | true, `null`, `null` |
| `display.face_layer` | what the block faces show: `wave`, `vs`, `relief`, `wave_over_vs` | `wave` |
| `display.relief_shading`, `label_density` | hill-shading 0–1, label count 0–2 | 0.6, 1 |

**Hunting with Python.** Find when and where the motion is strong, then put the numbers in
a state. Node (i, j) of grid 0 is at `north_km = (origin_m[0] + i·h)/1000` and
`east_km = (origin_m[1] + j·h)/1000`. For depth, use `/grids/{n}/peak/mag` with the grid's
`layer_depth_m` (`ViewStore.peak_plane`, `layer_depths`). Towns are in
`/context/places/xy_km` (world X, Y), and the hypocentre is the `/rupture` attribute
`hypocentre_world_km` (`depth_km = −Z`).

```python
import json; from pathlib import Path; import numpy as np
from sim_vis_3d.store.viewstore import ViewStore
vs = ViewStore(Path("run.svs.h5"))
t = np.asarray(vs.meta.frame_times_s)                              # /time/frame_s
peak = vs.read("/peak/surface_mag", (slice(None), slice(None)))   # (ni, nj) m/s
i, j = np.unravel_index(np.argmax(peak), peak.shape)              # where: strongest node
g = vs.meta.grid
north_km, east_km = (g.origin_m[0] + i * g.h_m) / 1e3, (g.origin_m[1] + j * g.h_m) / 1e3
state = {"time_s": float(t[np.argmax(vs.frame_max())]),          # when: /stats/frame_max
         "camera": {"target_km": [east_km, north_km, 0.0]},
         "slices": [{"north_km": north_km, "label": "peak PGV"}]}
print(json.dumps(state))   # svs render run.svs.h5 --state "$(python hunt.py)" -o peak.png
```

## The agent API

- Base URL `http://127.0.0.1:<port>/api/v1`. Bound to loopback unless `--bind` says otherwise.
- Every route except `/health` needs `Authorization: Bearer <token>`. The token is random per
  session unless `--token` is given.
- Discovery: each session writes `$XDG_RUNTIME_DIR/sim-vis-3d/session-<pid>.json` (or
  `/tmp/sim-vis-3d-<uid>/` without `XDG_RUNTIME_DIR`) holding URL and token, and removes it on
  exit. `svs serve` also prints it as one JSON line:
  `{"adapter":"NVIDIA GeForce RTX 2060","discovery":"/run/user/1000/sim-vis-3d/session-….json","token":"…","url":"http://127.0.0.1:32867/api/v1"}`.
- Routes: `GET /health`, `/info` (store summary), `/state` (view, revision), `/status`
  (residency, frame statistics), `/wait` (until the current revision is ready),
  `/moment-rate`; `POST /commands`, `/screenshot`.

`svs ctl` uses the newest live discovery file unless `--url`/`--token` or `--discovery FILE`
are given. Add `--wait` to a command verb to return only once the new state is drawn, and
`--full` to print the whole response. Examples (all run against `svs serve` on the local store):

```sh
svs ctl health                       # no token needed
svs ctl info                         # grid, frames, levels, display defaults, context
svs ctl time 12 --wait               # nearest frame to t = 12 s; `frame 119`, `play`, `pause`
svs ctl cut depth hi 4 --wait        # bottom face up to 4 km depth
svs ctl cut ew lo 20 --wait          # axes: depth | east_west (ew, world Y) | north_south (ns, world X); --index N for a node
svs ctl reset-cuts --wait
svs ctl view map --wait              # map | default | x | y | z
svs ctl camera --yaw 30 --pitch 40 --wait   # also --distance KM, --target X,Y,Z
svs ctl layer rupture off --wait     # surface, rupture, hypocentre, isochrones, towns, stations, lakes,
                                     # coast, rivers, roads, basins, grid_outlines, ...
svs ctl display --vmax 0.5 --decades 3 --wait   # also --face-layer wave|vs|relief|wave_over_vs:0.6,
                                                #      --relief-shading 0..1, --label-density 0..2
svs ctl screenshot -o a.png --size 800x500      # --no-overlays drops colour bar, compass, time, labels
svs ctl cmd '{"op":"add_slice","spec":{"depth":{"depth_km":5}}}' --wait
svs ctl status                       # levels shown, decode ms, memory
svs ctl wait-ready
```

`svs ctl cmd` takes one command, a list, or a full request body; the command set is the
`Command` enum of `crates/svs-session/src/command.rs` (DESIGN.md §6.3).
