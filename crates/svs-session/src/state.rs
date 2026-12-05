//! [`ViewState`] and its parts (DESIGN.md §12.1). All quantities in API units (§13.1).
//!
//! Every struct here refuses unknown fields and takes `Default` for missing ones (§12.5).

use crate::command::Origin;
use serde::{Deserialize, Serialize};
use svs_core::{Camera, DisplayKind, Scale, SceneInfo};

/// The authoritative view of a session. Changed only by [`crate::reduce`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct ViewState {
    /// Time and playback.
    pub time: TimeState,
    /// Slices; list order = GUI order; ids stable for the session.
    pub slices: Vec<Slice>,
    /// Layer visibility.
    pub layers: Layers,
    /// Display kind and colour range.
    pub display: DisplayState,
    /// The shared camera.
    pub camera: Camera,
    /// Level-of-detail policy.
    pub lod: LodPolicy,
    /// The block view's cut extents (§27.8).
    pub block: BlockState,
    /// Id the next added slice gets.
    pub next_slice_id: u32,
}

/// The first slice id.
pub(crate) const FIRST_ID: u32 = 1;
/// Default playback speed (§12.1 "speed 1").
pub(crate) const DEFAULT_SPEED: f64 = 1.0;
/// Playback stops at the last frame by default.
pub(crate) const DEFAULT_LOOPING: bool = false;
/// Default playback direction (forward).
pub(crate) const DEFAULT_DIRECTION: i8 = 1;

impl Default for ViewState {
    /// A state with no scene: no slices, frame 0, paused, default camera, ids from
    /// [`FIRST_ID`]. Slices are added by [`ViewState::initial`], which needs the scene.
    fn default() -> Self {
        ViewState {
            time: TimeState::default(),
            slices: Vec::new(),
            layers: Layers::default(),
            display: DisplayState::default(),
            camera: Camera::default(),
            lod: LodPolicy::default(),
            block: BlockState::default(),
            next_slice_id: FIRST_ID,
        }
    }
}

impl ViewState {
    /// The §27.8 initial state for a scene: the uncut block ([`BlockState::full`]) and no
    /// free slices, frame 0, paused, speed 1, camera framing the domain from the south-west
    /// at pitch 35°. On a store without a rupture the rupture layers start off.
    pub fn initial(scene: &SceneInfo) -> ViewState {
        let mut s = ViewState::with_sections(scene);
        s.slices.clear();
        s.next_slice_id = FIRST_ID;
        s
    }

    /// [`ViewState::initial`] plus a depth slice at 2 km, E–W and N–S sections through the
    /// hypocentre (or the domain centre). Positions clamp to the grid; ids are 1 (depth),
    /// 2 (E–W), 3 (N–S).
    pub fn with_sections(scene: &SceneInfo) -> ViewState {
        use crate::geom::{self, AxisKind};
        let through = scene
            .rupture
            .as_ref()
            .map(|r| r.hypocentre_km)
            .filter(|p| p.iter().all(|x| x.is_finite()))
            .unwrap_or_else(|| geom::domain_centre_km(scene));
        let place = |kind: AxisKind, km: f64| {
            kind.orientation(geom::index_from_user(scene, kind, km).map_or(0, |s| s.index))
        };
        let orientations = [
            place(AxisKind::Depth, INITIAL_DEPTH_KM),
            place(AxisKind::EastWest, through[1]),
            place(AxisKind::NorthSouth, through[0]),
        ];
        let mut s = ViewState::default();
        for o in orientations {
            s.slices.push(Slice {
                id: s.next_slice_id,
                orientation: o,
                visible: true,
                layer: SliceLayer::Wave,
                label: None,
            });
            s.next_slice_id += 1;
        }
        if scene.rupture.is_none() {
            s.layers.rupture = false;
            s.layers.hypocentre = false;
            s.layers.isochrones = false;
        }
        s.camera = crate::reduce::initial_camera(scene);
        s.block = BlockState::full(scene);
        s.time.time_s = geom::frame_time(scene, 0);
        s
    }
}

/// Depth of the initial depth slice (§12.1), km.
pub const INITIAL_DEPTH_KM: f64 = 2.0;
/// Slowest playback speed (§12.1), simulated s per wall s.
pub const MIN_SPEED: f64 = 0.05;
/// Fastest playback speed (§12.1).
pub const MAX_SPEED: f64 = 8.0;
/// The snapshot a session publishes after each accepted batch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    /// Incremented by 1 per accepted batch; 0 for the initial state.
    pub revision: u64,
    /// The state at this revision.
    pub state: ViewState,
    /// Who submitted the batch that made this revision.
    pub last_origin: Origin,
}

/// Time and playback (§12.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TimeState {
    /// Frame index into `/time/frame_s`.
    pub frame: u32,
    /// Whether playback runs.
    pub playing: bool,
    /// Simulated seconds per wall second, 0.05..=8.
    pub speed: f64,
    /// Whether playback wraps at the end.
    pub looping: bool,
    /// Playback direction, +1 or −1.
    pub direction: i8,
    /// Derived: `frame_times[frame]` (s). Read-only: the reducer keeps it equal to the
    /// frame's time and ignores it on input.
    ///
    /// Stored so that serialising needs no scene; `ViewState::default()` has 0.0.
    pub time_s: f64,
}

impl Default for TimeState {
    /// Frame 0, paused, [`DEFAULT_SPEED`], [`DEFAULT_LOOPING`], [`DEFAULT_DIRECTION`].
    fn default() -> Self {
        TimeState {
            frame: 0,
            playing: false,
            speed: DEFAULT_SPEED,
            looping: DEFAULT_LOOPING,
            direction: DEFAULT_DIRECTION,
            time_s: 0.0,
        }
    }
}

/// One slice (§12.1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Slice {
    /// Session-stable id.
    pub id: u32,
    /// Where the slice is.
    pub orientation: Orientation,
    /// Whether it is drawn.
    pub visible: bool,
    /// What it shows.
    pub layer: SliceLayer,
    /// User label; `None` = generated ("E–W section 2").
    #[serde(default)]
    pub label: Option<String>,
}

/// Slice placement. Axis slices store the exact level-0 node index.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Orientation {
    /// Depth slice at node layer k.
    Depth {
        /// Level-0 k.
        k: u32,
    },
    /// East–west section at node i.
    EastWest {
        /// Level-0 i.
        i: u32,
    },
    /// North–south section at node j.
    NorthSouth {
        /// Level-0 j.
        j: u32,
    },
}

/// What a slice shows. Blending happens inside one shader (no coplanar quads).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SliceLayer {
    /// The wavefield display kind.
    #[default]
    Wave,
    /// Vs.
    Vs,
    /// The wave over Vs with weight `wave_opacity · s`.
    WaveOverVs {
        /// Wave opacity, 0..=1.
        wave_opacity: f32,
    },
    /// No data, a neutral grey (hill-shaded on a curvilinear store), to show the
    /// bare relief.
    Relief,
}

impl SliceLayer {
    /// Whether this is [`SliceLayer::Wave`].
    pub fn is_wave(&self) -> bool {
        matches!(self, SliceLayer::Wave)
    }
}

/// Layer visibility (§12.1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct Layers {
    /// Free surface.
    pub surface: bool,
    /// Rupture mesh.
    pub rupture: bool,
    /// Hypocentre star.
    pub hypocentre: bool,
    /// Rupture isochrones.
    pub isochrones: bool,
    /// Domain box.
    pub domain_box: bool,
    /// Compass overlay.
    pub compass: bool,
    /// Colour bar overlay.
    pub colour_bar: bool,
    /// Slice labels.
    pub labels: bool,
    /// town markers and labels.
    pub towns: bool,
    /// seismic station markers and labels.
    pub stations: bool,
    /// lake outlines.
    pub lakes: bool,
    /// coastline.
    pub coast: bool,
    /// rivers.
    pub rivers: bool,
    /// roads.
    pub roads: bool,
    /// named basin outlines.
    pub basins: bool,
    /// light outlines of each grid's depth range (multi-grid stores only).
    /// Omitted from JSON when on (the default).
    #[serde(skip_serializing_if = "is_true")]
    pub grid_outlines: bool,
}

fn is_true(v: &bool) -> bool {
    *v
}

impl Default for Layers {
    /// Surface, rupture, hypocentre, domain box, compass, colour bar, labels and most
    /// context layers on; isochrones, rivers and roads off.
    fn default() -> Self {
        Layers {
            surface: true,
            rupture: true,
            hypocentre: true,
            isochrones: false,
            domain_box: true,
            compass: true,
            colour_bar: true,
            labels: true,
            towns: true,
            stations: true,
            lakes: true,
            coast: true,
            rivers: false,
            roads: false,
            basins: true,
            grid_outlines: true,
        }
    }
}

impl Layers {
    /// Whether any geographic context layer is on (the attribution is shown then).
    pub fn any_context(&self) -> bool {
        self.towns
            || self.stations
            || self.lakes
            || self.coast
            || self.rivers
            || self.roads
            || self.basins
    }
}

/// Display kind and colour range (§12.1). `None` fields mean "the store/kind default".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct DisplayState {
    /// Display kind (§26.3: `mag` or `peak_mag`).
    pub kind: DisplayKind,
    /// Scale; `None` = the kind's default (§7).
    pub scale: Option<Scale>,
    /// Colour range top (m/s); `None` = `/display {kind}_vmax`.
    pub vmax: Option<f64>,
    /// Decades for log/asinh; `None` = 2.
    pub decades: Option<f64>,
    /// Whether the free surface uses `surface_{kind}_vmax` (default true).
    pub surface_own_range: bool,
    /// Vs colour range (m/s); `None` = `/material/vs` [p1, p99].
    pub vs_range_m_s: Option<[f64; 2]>,
    /// Slip colour range top (m); `None` = `/rupture` `slip_max_m`.
    pub slip_max_m: Option<f64>,
    /// What the block's faces show (§27.8): the wavefield (default), Vs, or the wave over
    /// Vs. Faces that are not `wave` are drawn from the volume, not the surface dataset.
    /// Omitted from JSON while `wave`.
    #[serde(skip_serializing_if = "SliceLayer::is_wave")]
    pub face_layer: SliceLayer,
    /// hill-shading strength of the relief, 0..=1 (0 off; default
    /// [`DEFAULT_RELIEF_SHADING`]). Only curvilinear stores have relief to shade. Omitted
    /// from JSON while at the default.
    #[serde(skip_serializing_if = "is_default_relief_shading")]
    pub relief_shading: f32,
    /// how many context labels to place, 0..=2 (default 1 = up to
    /// [`CONTEXT_LABEL_CAP`] labels; the cap scales with it). Omitted from JSON while 1.
    #[serde(skip_serializing_if = "is_default_label_density")]
    pub label_density: f32,
}

/// default [`DisplayState::relief_shading`].
pub const DEFAULT_RELIEF_SHADING: f32 = 0.6;

fn is_default_relief_shading(v: &f32) -> bool {
    *v == DEFAULT_RELIEF_SHADING
}

/// default [`DisplayState::label_density`].
pub const DEFAULT_LABEL_DENSITY: f32 = 1.0;
/// most context labels shown at label density 1.
pub const CONTEXT_LABEL_CAP: usize = 40;

fn is_default_label_density(v: &f32) -> bool {
    *v == DEFAULT_LABEL_DENSITY
}

impl Default for DisplayState {
    /// `mag`, store defaults, surface own range on.
    fn default() -> Self {
        DisplayState {
            kind: DisplayKind::Mag,
            scale: None,
            vmax: None,
            decades: None,
            surface_own_range: true,
            vs_range_m_s: None,
            slip_max_m: None,
            face_layer: SliceLayer::Wave,
            relief_shading: DEFAULT_RELIEF_SHADING,
            label_density: DEFAULT_LABEL_DENSITY,
        }
    }
}

/// Level-of-detail policy (§12.1, §16).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LodPolicy {
    /// Level while playing.
    pub play_level: LevelChoice,
    /// Whether paused axis slices get level-0 planes.
    pub pause_full_resolution: bool,
}

impl Default for LodPolicy {
    /// Automatic play level; full resolution on pause.
    fn default() -> Self {
        LodPolicy { play_level: LevelChoice::Auto, pause_full_resolution: true }
    }
}

/// A level choice: automatic (§16.2) or fixed. JSON `"auto"` or `{"level": 2}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LevelChoice {
    /// Chosen from the decode cost.
    #[default]
    Auto,
    /// A fixed level.
    Level(u8),
}

/// The block view (§27.8): the volume drawn as a solid block whose outer faces sit at the
/// cut extents. `cuts[a] = [lo, hi]` are level-0 node indices along `[i, j, k]`
/// (inclusive, `lo ≤ hi`); the uncut block is `[0, n − 1]` on every axis.
///
/// `Default` (a state without a scene) is
/// `[0, u32::MAX]`, which every consumer clamps to `n − 1`; the reducer stores clamped
/// values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BlockState {
    /// `[lo, hi]` per axis `[i, j, k]` (level-0 node indices).
    pub cuts: [[u32; 2]; 3],
}

impl Default for BlockState {
    fn default() -> Self {
        BlockState { cuts: [[0, u32::MAX]; 3] }
    }
}

impl BlockState {
    /// The uncut block of a scene.
    pub fn full(scene: &SceneInfo) -> BlockState {
        let n = scene.grid.shape;
        BlockState { cuts: [0, 1, 2].map(|a| [0, n[a].saturating_sub(1) as u32]) }
    }

    /// The cuts clamped to a grid of `shape` (`lo ≤ hi ≤ n − 1`).
    pub fn clamped(&self, shape: [usize; 3]) -> [[u32; 2]; 3] {
        [0, 1, 2].map(|a| {
            let last = shape[a].saturating_sub(1) as u32;
            let hi = self.cuts[a][1].min(last);
            [self.cuts[a][0].min(hi), hi]
        })
    }
}

/// Which family of block faces a cut moves, in the slice kinds' terms (§13.1): `depth`
/// moves the top/bottom faces (k), `east_west` the faces at fixed i (positions are world
/// Y, as for E–W sections), `north_south` the faces at fixed j (world X).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutAxis {
    /// k: top (lo) and bottom (hi) faces.
    Depth,
    /// i: the faces at fixed i.
    EastWest,
    /// j: the faces at fixed j.
    NorthSouth,
}

impl CutAxis {
    /// Index of the axis in `[i, j, k]`.
    pub fn ijk(self) -> usize {
        match self {
            CutAxis::EastWest => 0,
            CutAxis::NorthSouth => 1,
            CutAxis::Depth => 2,
        }
    }
}

/// Which end of an axis a cut moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CutSide {
    /// The low-index face (the top face for `depth`).
    Lo,
    /// The high-index face.
    Hi,
}
