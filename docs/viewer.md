# The viewer: controls and the agent API

`svs view STORE` opens a window; `svs serve STORE` runs the same session with no window
(offscreen GPU viewport). Both serve the same HTTP API. Controls below are taken from
`crates/svs-gui/src/lib.rs` and `panels.rs`; the window itself has not yet been tried on a
real desktop session, so treat this as the intended behaviour.

```
svs view  [STORE] [--synthetic] [--size 1600x1000] [--no-api] [--port 0] [--bind 127.0.0.1] [--token T] [--state FILE]
svs serve [STORE] [--synthetic] [--size 1600x1000]            [--port 7878] [--bind 127.0.0.1] [--token T] [--state FILE]
```

`--size` is also the default screenshot size. `--state` takes a saved view or a `GET /state`
body. `svs view` picks a free port by default, `svs serve` uses 7878.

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
| Left-click on a face or slice | drop a pick marker (position label); a town or station marker shows its name |
| Shift + left-click on a face | add a slice through that point, parallel to the face |
| Double-click on a face | reset that face's cut; double-click a fresh pick to remove it |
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
| Delete | remove the selected slice or pick |
| Escape | clear the selection |

Keys are ignored while a text field has focus.

## Panels

- **Top bar:** store title, an amber "envelope (max over 0.50 s)" badge on `small` stores,
  the session revision, "agent: <client>" when the last change came through the API, and
  the last message (for example a clicked place name).
- **Layers:** wavefield, Vs overlay (both ticked: wave over Vs with a wave-opacity slider;
  neither on a curvilinear store: bare relief), relief shading, and toggles for rupture,
  hypocentre, isochrones, surface, box, picks, compass, colour bar, labels.
- **Context** (stores with context): towns, stations, lakes, coast, rivers, roads, basins,
  grid outlines, label density.
- **Display:** vmax (m/s, log slider), decades shown below vmax (0.5–6), "surface own
  range", reset display.
- **Cuts:** the position of each of the six faces in km (drag the number), reset cuts.
- **Slices:** visibility, name, position in km, remove. **Picks:** list, remove, clear.
- **Camera:** default, map, along N, along E, down, frame all, vertical exaggeration (0.5–20).
- **Status:** the resolution note ("volume 400 m, surface 200 m"), the level per plane
  (`L1` shown; `L2→L1` coarser shown while L1 loads), decode/upload/render milliseconds,
  frames per second, shown frame and "data-limited" when decoding cannot keep up, RAM and
  VRAM use against their budgets, pending decodes, and the GPU adapter.
- **Time bar:** first, step back, play/pause, step forward, last, direction, speed
  (×0.05–×8), loop, the time `t = 12.00 s (119/249)` and a frame slider.
- **Plot:** the rupture moment rate with the time cursor (or "no rupture in this store").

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
  `/moment-rate`, `/events`, `/api-schema`; `POST /commands`, `/screenshot`.
  `svs api-schema` prints the JSON Schema of every type.
- `svs mcp [--url URL | --spawn STORE]` wraps the API as an MCP stdio server (not tested here).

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

`svs ctl cmd` takes one command, a list, or a full request body; the command set is in
`svs api-schema` (DESIGN.md §12.2 and §13.2 describe it, with Part IV changes).
