//! Scene rendering on wgpu (DESIGN.md §15): pipelines and WGSL (`src/shaders/`), texture
//! types and uploads, offscreen targets with readback, overlays, and CPU picking.
//!
//! wasm-safe: no threads, no file I/O; data arrives as [`ResidentView`] textures uploaded
//! by the engine. The same [`Renderer`] draws the window's 3D view and headless
//! screenshots.
//!
//! Owner: WP-R4.
//!
//! What a draw does (§15.1, passes 1–7; overlays are the caller's, through [`overlay`]):
//! clear; one quad per visible slice (axis slices sample their plane texture when one is
//! resident at any level, the finest first, else the volume; oblique slices sample the
//! volume and are clipped to the box in the fragment shader); the free surface unless a visible depth slice sits at k = 0; the
//! rupture mesh, depth-biased away from the camera; isochrones; domain box and slice
//! outlines; markers depth-tested, with an occluded style where hidden (WP-TOPO2). Everything is opaque; the result depends only on
//! the inputs (no hover, no animation, no MSAA).
//!
//! Per-draw resources (uniform buffers, bind groups, line and marker buffers) are created
//! inside [`Renderer::draw`], which takes `&self`: the GUI and the screenshot worker may
//! draw with one renderer from two threads. They are a few hundred bytes per slice.

pub mod context;
pub mod geom;
pub mod gpu;
pub mod overlay;
pub mod pick;
pub mod topo;
pub mod upload;

pub use gpu::{GpuContext, GpuError, GpuOptions};
pub use pick::pick;
pub use upload::UploadError;

use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use std::borrow::Cow;
use std::sync::Arc;
use svs_core::colour::{Luts, display_spec, normaliser_for, slip_normaliser};
use svs_core::{
    Axis, Camera, Companding, DisplayKind, LutName, NodeGrid, RuptureData, Scale, SceneInfo,
};
use svs_session::{SliceLayer, ViewState};
use wgpu::util::DeviceExt;

/// Colour target format: `Rgba8Unorm` holding sRGB-encoded bytes (§15.1; PROVISIONAL R3).
pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Depth target format (§15.1).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Texture format of f16 static fields (Vs, mask).
pub const WAVE_FORMAT_F16: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// Texture format of the companded wavefield codes (§24.1).
pub const WAVE_FORMAT_U8: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// Rupture depth bias (§15.1 step 4).
pub const RUPTURE_DEPTH_BIAS: wgpu::DepthBiasState =
    wgpu::DepthBiasState { constant: 2, slope_scale: 1.0, clamp: 0.0 };

/// R4: background (design silent): a dark neutral grey, distinct from `MASKED_RGB` (90)
/// and "not yet ruptured" (60).
pub const BACKGROUND_RGB: [u8; 3] = [24, 24, 28];
/// WP-MG2: colour of the grid interface outlines (fainter than the box).
pub const GRID_OUTLINE_RGB: [u8; 3] = [110, 110, 110];
/// R4: domain box colour (design silent).
pub const BOX_RGB: [u8; 3] = [170, 170, 170];
/// R4: slice outline colour (design silent).
pub const OUTLINE_RGB: [u8; 3] = [20, 20, 20];
/// R4: isochrone colour (design silent): a blue that the `slip` (hot) LUT never shows.
pub const ISOCHRONE_RGB: [u8; 3] = [60, 140, 255];
/// R4: hypocentre star fill (design silent; black outline).
pub const HYPOCENTRE_RGB: [u8; 3] = [255, 255, 255];
/// Hypocentre star size (§15.1 step 7).
pub const HYPOCENTRE_PX: f32 = 14.0;
/// Pick marker size (§15.1 step 7).
pub const PICK_PX: f32 = 10.0;
/// R4: NDC depth by which lines are pulled towards the camera (≈ 4 m at the default
/// orthographic range, mm in perspective near the target), so outlines on a slice edge
/// win the depth test.
pub const LINE_DEPTH_PULL: f32 = 1e-6;

/// LUT texture row of each table (§15.1 without `diverging`, §26.3: magnitude, vs, slip);
/// `None` for `diverging`, which the viewer does not upload.
pub const fn lut_row(name: LutName) -> Option<u32> {
    match name {
        LutName::Diverging => None,
        LutName::Magnitude => Some(0),
        LutName::Vs => Some(1),
        LutName::Slip => Some(2),
    }
}

/// The LUT rows uploaded, in row order.
const LUT_ROWS: [LutName; 3] = [LutName::Magnitude, LutName::Vs, LutName::Slip];

const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const SLICES_WGSL: &str = include_str!("shaders/slices.wgsl");
const RUPTURE_WGSL: &str = include_str!("shaders/rupture.wgsl");
const LINES_WGSL: &str = include_str!("shaders/lines.wgsl");
const MARKERS_WGSL: &str = include_str!("shaders/markers.wgsl");
const WIDE_LINES_WGSL: &str = include_str!("shaders/wide_lines.wgsl");

// ---------------------------------------------------------------------------------------
// uniforms (layouts mirror the WGSL structs; every member a 16-byte vec4 or mat4)
// ---------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameU {
    view_proj: [[f32; 4]; 4],
    eye_km: [f32; 4],
    viewport: [f32; 4],
    params: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct DisplayU {
    mode: [u32; 4],
    flags: [u32; 4],
    norm: [f32; 4],
    surface_norm: [f32; 4],
    vsn: [f32; 4],
    peak: [[f32; 4]; 3],
    peak_q: [f32; 4],
    vs: [[f32; 4]; 3],
    vs_q: [f32; 4],
    mask: [[f32; 4]; 3],
    mask_q: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SliceU {
    origin_km: [f32; 4],
    axis_x_km: [f32; 4],
    axis_y_km: [f32; 4],
    clip_lo: [f32; 4],
    clip_hi: [f32; 4],
    src: [[f32; 4]; 3],
    q: [f32; 4],
    flags: [u32; 4],
    extra: [f32; 4],
    // WP-TOPO (zero for a flat store; see slices.wgsl).
    mesh: [u32; 4],
    lat_axes: [u32; 4],
    lat_ab: [f32; 4],
    lat_fixed: [f32; 4],
    topo: [[f32; 4]; 4],
    /// WP-MG3: the slab blend (slices.wgsl `blend_*`): affine rows and decode vector of
    /// the other piece.s texture, then (flat z of the last slab layer, one coarse cell
    /// lower, on, 1 if this piece samples level 0). All zero: no blend.
    blend: [[f32; 4]; 5],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct RuptureU {
    params: [f32; 4],
    counts: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    colour: [u8; 4],
}

/// WP-CTX2: one wide line segment (instance of `wide_lines.wgsl`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct WideSegment {
    a: [f32; 3],
    b: [f32; 3],
    colour: [u8; 4],
    width_px: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct MarkerInstance {
    pos: [f32; 3],
    colour: [u8; 4],
    size_px: f32,
    shape: u32,
}

fn v4(v: DVec3) -> [f32; 4] {
    [v.x as f32, v.y as f32, v.z as f32, 0.0]
}

fn rows_f32(m: [[f64; 4]; 3]) -> [[f32; 4]; 3] {
    m.map(|r| r.map(|x| x as f32))
}

fn rgba(c: [u8; 3]) -> [u8; 4] {
    [c[0], c[1], c[2], 255]
}

/// Precomputed f32 normaliser parameters: 1/vmax, 1/v0, 1/asinh(vmax/v0),
/// log10(2)/decades (the shader multiplies log2 by the last).
fn norm_params(vmax: f64, decades: f64) -> [f32; 4] {
    let v0 = vmax * 10f64.powf(-decades);
    [
        (1.0 / vmax) as f32,
        (1.0 / v0) as f32,
        (1.0 / (vmax / v0).asinh()) as f32,
        (std::f64::consts::LOG10_2 / decades) as f32,
    ]
}

const fn kind_id(kind: DisplayKind) -> u32 {
    match kind {
        DisplayKind::Mag => 0,
        DisplayKind::PeakMag => 1,
    }
}

const fn scale_id(scale: Scale) -> u32 {
    match scale {
        Scale::Linear => 0,
        Scale::Log => 1,
        Scale::Asinh => 2,
    }
}

/// The wave normaliser actually used for `state` (kind default scale, store vmax, 2
/// decades unless overridden), and the surface's. Falls back to the kind's defaults if an
/// override is invalid (the reducer rejects those, so this is defensive).
pub fn wave_normalisers(
    scene: &SceneInfo,
    state: &ViewState,
) -> (svs_core::Normaliser, svs_core::Normaliser) {
    let d = &state.display;
    let store_vmax = scene.display.vmax.get(&d.kind).copied().unwrap_or(1.0);
    let vmax = d.vmax.unwrap_or(store_vmax);
    let make = |vmax: f64| {
        normaliser_for(d.kind, vmax, d.scale, d.decades)
            .or_else(|_| normaliser_for(d.kind, vmax, None, None))
            .or_else(|_| normaliser_for(d.kind, 1.0, None, None))
            .expect("kind defaults are valid")
    };
    let wave = make(vmax);
    let surface = if d.surface_own_range {
        make(scene.display.surface_vmax.get(&d.kind).copied().unwrap_or(vmax))
    } else {
        wave
    };
    (wave, surface)
}

// ---------------------------------------------------------------------------------------
// public types
// ---------------------------------------------------------------------------------------

/// Per-draw inputs (§10.4).
pub struct ViewInputs<'a> {
    /// The session state (slices, layers, display, time).
    pub state: &'a ViewState,
    /// The camera to draw with: the session's, or a screenshot override merged onto it.
    pub camera: &'a Camera,
    /// Target size, physical pixels.
    pub size: [u32; 2],
}

/// Static scene content for drawing and picking.
///
/// R0: §10.4 names `StaticScene` without fields.
#[derive(Debug, Clone)]
pub struct StaticScene {
    /// The store's LUTs.
    pub luts: Luts,
    /// Rupture products, if any.
    pub rupture: Option<Arc<RuptureData>>,
}

/// Boxes (world km, `[lo, hi]`) that axis slices and the surface are shrunk to
/// ([`Renderer::draw_clipped`]). R5: added for the block view's cut faces (§27.8).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DrawClips {
    /// (slice id, box) per clipped axis slice.
    pub slices: Vec<(u32, [[f64; 3]; 2])>,
    /// Box of the surface quad.
    pub surface: Option<[[f64; 3]; 2]>,
}

/// An axis-aligned quad shrunk to an axis-aligned box (componentwise clamp of its ends).
fn clip_quad(q: &geom::Quad, b: [[f64; 3]; 2]) -> geom::Quad {
    let (lo, hi) = (DVec3::from_array(b[0]), DVec3::from_array(b[1]));
    let c = |p: DVec3| p.clamp(lo, hi);
    let corner = c(q.corner);
    geom::Quad {
        corner,
        edge_x: c(q.corner + q.edge_x) - corner,
        edge_y: c(q.corner + q.edge_y) - corner,
    }
}

/// WP-L2: `lg` with its first node moved to level (i, j) = `offset` (a cropped texture).
fn shifted(lg: &NodeGrid, offset: [u32; 2]) -> NodeGrid {
    let mut g = *lg;
    for (a, &o) in offset.iter().enumerate() {
        g.origin_m[a] += f64::from(o) * g.h_m[a];
        g.shape[a] = g.shape[a].saturating_sub(o as usize);
    }
    g
}

/// WP-L2: the world (x, y) box (km) between the first and last node centres of a texture
/// of `dims` starting at level (i, j) = `offset` of `lg`, on a plane normal to `axis`;
/// `None` for a whole plane (nothing cropped).
fn crop_xy(lg: &NodeGrid, offset: [u32; 2], dims: [usize; 3], axis: Axis) -> Option<[[f64; 2]; 2]> {
    let lateral = |a: usize| a != axis.index();
    let whole = (0..2).all(|a| !lateral(a) || (offset[a] == 0 && dims[a] >= lg.shape[a]));
    if whole {
        return None;
    }
    // World Y ↔ i, world X ↔ j (`upload::tex_from_world`).
    let range = |a: usize| {
        if !lateral(a) {
            return [f64::NEG_INFINITY, f64::INFINITY];
        }
        let n0 = f64::from(offset[a]);
        let n1 = n0 + dims[a].saturating_sub(1) as f64;
        [(lg.origin_m[a] + n0 * lg.h_m[a]) / 1000.0, (lg.origin_m[a] + n1 * lg.h_m[a]) / 1000.0]
    };
    Some([range(1), range(0)])
}

/// WP-L2: the intersection of two crop boxes (`None` = uncropped).
fn intersect_xy(a: Option<[[f64; 2]; 2]>, b: Option<[[f64; 2]; 2]>) -> Option<[[f64; 2]; 2]> {
    match (a, b) {
        (Some(a), Some(b)) => Some(std::array::from_fn(|n| {
            [a[n][0].max(b[n][0]), a[n][1].min(b[n][1]).max(a[n][0].max(b[n][0]))]
        })),
        (x, None) | (None, x) => x,
    }
}

/// WP-L2: a quad split at a crop box: the part inside (drawn from the cropped texture,
/// `true`) and up to four strips around it (drawn from the coarse volume, `false`); the
/// whole quad, `true`, without a crop. Empty parts are dropped.
fn split_quad(q: &geom::Quad, crop: Option<[[f64; 2]; 2]>) -> Vec<(geom::Quad, bool)> {
    let Some([[x0, x1], [y0, y1]]) = crop else { return vec![(*q, true)] };
    const BIG: f64 = f64::INFINITY;
    let boxes = [
        ([x0, x1], [y0, y1], true),
        ([-BIG, x0], [-BIG, BIG], false),
        ([x1, BIG], [-BIG, BIG], false),
        ([x0, x1], [-BIG, y0], false),
        ([x0, x1], [y1, BIG], false),
    ];
    boxes
        .iter()
        .map(|&([a, b], [c, d], fine)| (clip_quad(q, [[a, c, -BIG], [b, d, BIG]]), fine))
        .filter(|(p, _)| p.edge_x.cross(p.edge_y).length() > 1e-12)
        .collect()
}

/// WP-CTX2: what a view draws of the geographic context ([`Renderer::context_draw_lists`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContextDrawLists {
    /// Per visible line kind, in draw order: draped polylines (world km, true scale).
    pub lines: Vec<(svs_core::LineKind, Vec<Vec<DVec3>>)>,
    /// Visible places: kind and marker position (world km).
    pub places: Vec<(svs_core::PlaceKind, [f64; 3])>,
}

/// A colour + depth target (window view or offscreen), sized in physical pixels.
pub struct RenderTarget {
    /// [`COLOR_FORMAT`] colour texture (RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC).
    pub color: wgpu::Texture,
    /// [`DEPTH_FORMAT`] depth texture.
    pub depth: wgpu::Texture,
    /// Size (px).
    pub size: [u32; 2],
}

impl RenderTarget {
    /// Creates a target.
    pub fn new(gpu: &GpuContext, size: [u32; 2]) -> Self {
        let extent = wgpu::Extent3d {
            width: size[0].max(1),
            height: size[1].max(1),
            depth_or_array_layers: 1,
        };
        let make = |label, format, usage| {
            gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        use wgpu::TextureUsages as U;
        RenderTarget {
            color: make(
                "svs colour",
                COLOR_FORMAT,
                U::RENDER_ATTACHMENT | U::TEXTURE_BINDING | U::COPY_SRC,
            ),
            depth: make("svs depth", DEPTH_FORMAT, U::RENDER_ATTACHMENT),
            size: [extent.width, extent.height],
        }
    }

    /// Reads the colour target back as tightly packed RGBA8 rows (256-byte row alignment
    /// handled internally). Blocks on the device; never call on the GUI thread.
    pub fn read_rgba(&self, gpu: &GpuContext) -> Vec<u8> {
        let [w, h] = self.size;
        let row = w as usize * 4;
        let padded = row.div_ceil(256) * 256;
        let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("svs readback"),
            size: (padded * h as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            self.color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded as u32),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        gpu.queue.submit([enc.finish()]);
        let slice = buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.expect("map readback buffer"));
        gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("device poll");
        let data = slice.get_mapped_range().expect("mapped readback");
        let mut out = Vec::with_capacity(row * h as usize);
        for y in 0..h as usize {
            out.extend_from_slice(&data[y * padded..y * padded + row]);
        }
        drop(data);
        buf.unmap();
        out
    }
}

/// What the engine has on the GPU for a draw (§16, §27). Textures are cheap clones of wgpu
/// handles. Build the members with their `upload` constructors ([`upload`]).
///
/// R0: §10.4 names `ResidentView` without fields.
#[derive(Debug, Clone, Default)]
pub struct ResidentView {
    /// The wavefield volume at the shown level for the shown frame (§27.3: the coarsest
    /// level is always resident).
    pub volume: Option<ResidentVolume>,
    /// Plane textures of axis slices, at any level. An axis slice uses the finest resident
    /// plane whose `slice_id` matches and whose `index` is the slice's level-0 index mapped
    /// to the plane's level ([`upload::plane_index_at_level`]), else the volume.
    pub planes: Vec<ResidentPlane>,
    /// The free surface frame from the surface pyramid (dims `[ni_L, nj_L, 1]`, factors
    /// `[fi, fj, 1]` of level `L`); else the surface samples the volume's top layer.
    pub surface: Option<ResidentVolume>,
    /// Static peak texture (`peak_mag` kind; codes).
    pub peak: Option<ResidentStatic>,
    /// Static Vs texture (f16).
    pub vs: Option<ResidentStatic>,
    /// Topography mask (value > 0.5 = above the free surface, drawn `MASKED_RGB`).
    pub mask: Option<ResidentStatic>,
    /// WP-L1: the stored full-resolution surface Vs (f16 `[ni, nj, 1]`, level 0); the top
    /// face samples it instead of the volume's Vs when present.
    pub surface_vs: Option<ResidentStatic>,
    /// WP-MG2: the grids below the top (multi-grid stores): their coarsest volume and
    /// statics. The fields above are grid 0's.
    pub grids: Vec<ResidentGrid>,
}

/// WP-MG2: what is resident of one grid below the top.
#[derive(Debug, Clone)]
pub struct ResidentGrid {
    /// Grid number (≥ 1).
    pub grid: u8,
    /// Its coarsest volume for the shown frame.
    pub volume: Option<ResidentVolume>,
    /// Its static peak (codes).
    pub peak: Option<ResidentStatic>,
    /// Its static Vs (f16).
    pub vs: Option<ResidentStatic>,
}

/// A resident wavefield volume (or surface frame): one `R8Unorm` 3D texture of codes
/// (width nk_L, height nj_L, depth ni_L) and its companding.
#[derive(Debug, Clone)]
pub struct ResidentVolume {
    /// Level.
    pub level: u8,
    /// Frame.
    pub frame: u32,
    /// The codes.
    pub texture: wgpu::Texture,
    /// The dataset's companding (shader uniforms).
    pub companding: Companding,
    /// WP-L2: the level (i, j) of the texture's first texel: a cropped surface frame
    /// (`[0, 0]` for a whole one). The part outside is drawn from the volume.
    pub offset: [u32; 2],
}

/// A resident plane of an axis slice at some level (codes in store order).
///
/// R4: 3D textures with extent 1 along the normal (see [`upload`]), not 2D.
#[derive(Debug, Clone)]
pub struct ResidentPlane {
    /// Slice id.
    pub slice_id: u32,
    /// Pyramid level of the plane.
    pub level: u8,
    /// Node index of the plane at that level.
    pub index: u32,
    /// Frame.
    pub frame: u32,
    /// The codes.
    pub texture: wgpu::Texture,
    /// The dataset's companding.
    pub companding: Companding,
    /// WP-MG2: the grid the plane belongs to (`index` is a node index of that grid's level).
    pub grid: u8,
    /// WP-L2: the level (i, j) of the texture's first texel: a cropped plane (`[0, 0]` for a
    /// whole one; the normal's entry is 0). The part outside is drawn from the volume.
    pub offset: [u32; 2],
}

/// A resident single-component static volume.
#[derive(Debug, Clone)]
pub struct ResidentStatic {
    /// Level.
    pub level: u8,
    /// The 3D texture.
    pub texture: wgpu::Texture,
    /// Shader decode vector ([`upload::decode_params`]): identity for f16, the inverse
    /// companding for codes.
    pub decode: [f32; 4],
}

// ---------------------------------------------------------------------------------------
// renderer
// ---------------------------------------------------------------------------------------

struct SegmentGpu {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    n_indices: u32,
    slip: wgpu::Buffer,
    onset: wgpu::Buffer,
    nr: u32,
    nc: u32,
}

/// Pipelines, LUT texture, rupture buffers: everything that does not change per frame.
pub struct Renderer {
    scene: SceneInfo,
    group0_layout: wgpu::BindGroupLayout,
    slice_layout: wgpu::BindGroupLayout,
    rupture_layout: wgpu::BindGroupLayout,
    slice_pipeline: wgpu::RenderPipeline,
    rupture_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    marker_pipeline: wgpu::RenderPipeline,
    /// WP-TOPO2: the occluded style of markers (depth Greater).
    marker_behind_pipeline: wgpu::RenderPipeline,
    /// WP-CTX2: wide anti-aliased context lines.
    wide_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    lut_view: wgpu::TextureView,
    dummy_view: wgpu::TextureView,
    segments: Vec<SegmentGpu>,
    /// First slip time and frame interval (s).
    slip_t0_dt: (f64, f64),
    slip_max_m: f64,
    hypocentre_km: Option<[f64; 3]>,
    isochrones: Option<(wgpu::Buffer, u32)>,
    /// WP-TOPO: the relief of a curvilinear store; `None` draws exactly as before.
    topo: Option<topo::TopoGpu>,
    dummy_r32: wgpu::TextureView,
    /// WP-L2: how long [`Renderer::new`] spent on each part (engine-start instrumentation).
    pub build_timings: RendererTimings,
}

/// WP-L2: a lap timer for [`RendererTimings`]; always 0 on wasm32, where `Instant` panics.
struct Lap(#[cfg(not(target_arch = "wasm32"))] std::time::Instant);

impl Lap {
    fn new() -> Self {
        Lap(
            #[cfg(not(target_arch = "wasm32"))]
            std::time::Instant::now(),
        )
    }

    /// ms since the last lap.
    fn lap(&mut self) -> f64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let ms = self.0.elapsed().as_secs_f64() * 1e3;
            self.0 = std::time::Instant::now();
            ms
        }
        #[cfg(target_arch = "wasm32")]
        0.0
    }
}

/// WP-L2: [`Renderer::new`] phases (ms).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RendererTimings {
    /// Bind-group layouts and pipelines (shader compilation).
    pub pipelines_ms: f64,
    /// Sampler, LUT and dummy textures.
    pub textures_ms: f64,
    /// Relief mesh textures.
    pub topo_ms: f64,
    /// Rupture buffers and isochrones.
    pub rupture_ms: f64,
}

fn uniform_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn texture_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    dim: wgpu::TextureViewDimension,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

/// WP-TOPO: an R32Float 2D texture read with `textureLoad` (elevation, layer profile).
fn unfilterable_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

struct PipelineSpec<'a> {
    label: &'a str,
    source: &'a str,
    vs: &'a str,
    fs: &'a str,
    layouts: &'a [Option<&'a wgpu::BindGroupLayout>],
    buffers: &'a [Option<wgpu::VertexBufferLayout<'a>>],
    topology: wgpu::PrimitiveTopology,
    depth_write: bool,
    depth_compare: wgpu::CompareFunction,
    bias: wgpu::DepthBiasState,
    /// WP-CTX2: colour blending (None: opaque).
    blend: Option<wgpu::BlendState>,
}

fn pipeline(device: &wgpu::Device, spec: PipelineSpec) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(spec.label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(format!("{COMMON_WGSL}\n{}", spec.source))),
    });
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(spec.label),
        bind_group_layouts: spec.layouts,
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(spec.label),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(spec.vs),
            compilation_options: Default::default(),
            buffers: spec.buffers,
        },
        primitive: wgpu::PrimitiveState {
            topology: spec.topology,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: Some(spec.depth_write),
            depth_compare: Some(spec.depth_compare),
            stencil: Default::default(),
            bias: spec.bias,
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(spec.fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: COLOR_FORMAT,
                blend: spec.blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

/// One slice (or the surface) ready to draw.
struct SliceDraw {
    uniform: SliceU,
    texture: Option<wgpu::Texture>,
    /// WP-MG3: the other piece.s texture at a slab bottom (see `SliceU::blend`).
    blend_texture: Option<wgpu::Texture>,
    /// WP-MG2: the grid whose statics (Vs, peak) the draw samples.
    grid: u8,
    /// WP-L1: a depth plane at the top of grid 0 (k = 0), which samples the stored
    /// full-resolution surface Vs when it is resident.
    top: bool,
    /// Mesh cells (1 × 1 without relief).
    cells: u32,
}

impl Renderer {
    /// Builds pipelines and uploads the static scene (LUTs, rupture, markers).
    pub fn new(gpu: &GpuContext, scene: &SceneInfo, statics: &StaticScene) -> Self {
        let mut t_lap = Lap::new();
        let mut build_timings = RendererTimings::default();
        let device = &gpu.device;
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let vf = S::VERTEX | S::FRAGMENT;
        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("svs group 0"),
            entries: &[
                uniform_entry(0, vf),
                uniform_entry(1, vf),
                texture_entry(2, vf, D::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: vf,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                texture_entry(4, vf, D::D3),
                texture_entry(5, vf, D::D3),
                texture_entry(6, vf, D::D3),
            ],
        });
        let slice_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("svs slice"),
            entries: &[
                uniform_entry(0, vf),
                texture_entry(1, S::FRAGMENT, D::D3),
                unfilterable_entry(2, vf),
                unfilterable_entry(3, vf),
                texture_entry(4, S::FRAGMENT, D::D3),
            ],
        });
        let rupture_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("svs rupture"),
            entries: &[uniform_entry(0, S::VERTEX), storage_entry(1), storage_entry(2)],
        });

        let less = wgpu::CompareFunction::Less;
        let slice_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs slices",
                source: SLICES_WGSL,
                vs: "vs_slice",
                fs: "fs_slice",
                layouts: &[Some(&group0_layout), Some(&slice_layout)],
                buffers: &[],
                topology: wgpu::PrimitiveTopology::TriangleList,
                depth_write: true,
                depth_compare: less,
                bias: Default::default(),
                blend: None,
            },
        );
        let rupture_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs rupture",
                source: RUPTURE_WGSL,
                vs: "vs_rupture",
                fs: "fs_rupture",
                layouts: &[Some(&group0_layout), Some(&rupture_layout)],
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                })],
                topology: wgpu::PrimitiveTopology::TriangleList,
                depth_write: true,
                depth_compare: less,
                bias: RUPTURE_DEPTH_BIAS,
                blend: None,
            },
        );
        let line_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs lines",
                source: LINES_WGSL,
                vs: "vs_line",
                fs: "fs_line",
                layouts: &[Some(&group0_layout)],
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4],
                })],
                topology: wgpu::PrimitiveTopology::LineList,
                depth_write: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                bias: Default::default(),
                blend: None,
            },
        );
        // WP-TOPO2: markers are depth-tested; the occluded style draws where hidden.
        let marker_layout = wgpu::VertexBufferLayout {
            array_stride: size_of::<MarkerInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Unorm8x4, 2 => Float32, 3 => Uint32
            ],
        };
        let marker_pipe = |label: &str, fs: &str, depth_compare| {
            pipeline(
                device,
                PipelineSpec {
                    label,
                    source: MARKERS_WGSL,
                    vs: "vs_marker",
                    fs,
                    layouts: &[Some(&group0_layout)],
                    buffers: &[Some(marker_layout.clone())],
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    depth_write: false,
                    depth_compare,
                    bias: Default::default(),
                    blend: None,
                },
            )
        };
        let marker_pipeline =
            marker_pipe("svs markers", "fs_marker", wgpu::CompareFunction::LessEqual);
        let marker_behind_pipeline =
            marker_pipe("svs markers behind", "fs_marker_behind", wgpu::CompareFunction::Greater);

        // WP-CTX2: context lines (alpha-blended, depth-tested, no depth write).
        let wide_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs wide lines",
                source: WIDE_LINES_WGSL,
                vs: "vs_wide",
                fs: "fs_wide",
                layouts: &[Some(&group0_layout)],
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<WideSegment>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Float32
                    ],
                })],
                topology: wgpu::PrimitiveTopology::TriangleList,
                depth_write: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                bias: Default::default(),
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            },
        );

        build_timings.pipelines_ms = t_lap.lap();
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("svs linear clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        // LUT: 256 × 3 Rgba8Unorm, rows magnitude, vs, slip ([`lut_row`]).
        let mut lut_bytes = Vec::with_capacity(256 * 4 * LUT_ROWS.len());
        for name in LUT_ROWS {
            for c in &statics.luts.get(name).expect("viewer LUT").rgb {
                lut_bytes.extend_from_slice(&rgba(*c));
            }
        }
        let lut = device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some("svs LUTs"),
                size: wgpu::Extent3d {
                    width: 256,
                    height: LUT_ROWS.len() as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            &lut_bytes,
        );
        let dummy = upload::texture_3d(
            gpu,
            "svs dummy",
            [1, 1, 1],
            &svs_core::TexBuf::F16(vec![half::f16::from_f32(0.0)]),
        )
        .expect("1x1x1 texture");

        // Rupture segments.
        let mut segments = Vec::new();
        let mut slip_t0_dt = (0.0, 1.0);
        let mut slip_max_m = 1.0;
        let mut hypocentre_km = None;
        let mut iso: Vec<LineVertex> = Vec::new();
        build_timings.textures_ms = t_lap.lap();
        let topo_gpu = scene.topography.clone().map(|t| topo::TopoGpu::new(gpu, t, &scene.georef));
        build_timings.topo_ms = t_lap.lap();
        // TOPO: the rupture, its isochrones and the hypocentre sit below the local free
        // surface (SW4 source depths are measured from the topography), so they are lifted
        // by the local elevation (`Topography::source_lift_km`).
        let lift = |pts: &[[f32; 3]]| match &topo_gpu {
            Some(t) => topo::lift_points(&t.topo, pts),
            None => pts.to_vec(),
        };
        if let Some(r) = &statics.rupture {
            let nr = r.slip_time_s.len();
            if nr >= 2 {
                slip_t0_dt = (r.slip_time_s[0], r.slip_time_s[1] - r.slip_time_s[0]);
            } else if nr == 1 {
                slip_t0_dt = (r.slip_time_s[0], 1.0);
            }
            slip_max_m = r.slip_max_m;
            hypocentre_km = Some(match &topo_gpu {
                Some(t) => {
                    let h = DVec3::from_array(r.hypocentre_km);
                    [h.x, h.y, h.z + t.topo.source_lift_km(h)]
                }
                None => r.hypocentre_km,
            });
            for seg in &r.segments {
                let nc = seg.n_cells();
                if nc == 0 || nr == 0 || seg.slip_m.len() < nr * nc {
                    continue;
                }
                let init = |label, contents: &[u8], usage| {
                    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some(label),
                        contents,
                        usage,
                    })
                };
                use wgpu::BufferUsages as B;
                segments.push(SegmentGpu {
                    vertices: init(
                        "rupture vertices",
                        bytemuck::cast_slice(&lift(&seg.quad_vertices_km)),
                        B::VERTEX,
                    ),
                    indices: init(
                        "rupture triangles",
                        bytemuck::cast_slice(&seg.triangles),
                        B::INDEX,
                    ),
                    n_indices: (seg.triangles.len() * 3) as u32,
                    slip: init(
                        "rupture slip",
                        bytemuck::cast_slice(&seg.slip_m[..nr * nc]),
                        B::STORAGE,
                    ),
                    onset: init("rupture onset", bytemuck::cast_slice(&seg.onset_s), B::STORAGE),
                    nr: nr as u32,
                    nc: nc as u32,
                });
                let ic = &seg.isochrones;
                for w in ic.offsets.windows(2) {
                    let (a, b) = (w[0] as usize, (w[1] as usize).min(ic.polylines.len()));
                    let line = lift(&ic.polylines[a.min(b)..b]);
                    for pair in line.windows(2) {
                        for p in pair {
                            iso.push(LineVertex { pos: *p, colour: rgba(ISOCHRONE_RGB) });
                        }
                    }
                }
            }
        }
        let isochrones = (!iso.is_empty()).then(|| {
            let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("isochrones"),
                contents: bytemuck::cast_slice(&iso),
                usage: wgpu::BufferUsages::VERTEX,
            });
            (buf, iso.len() as u32)
        });

        Renderer {
            scene: scene.clone(),
            group0_layout,
            slice_layout,
            rupture_layout,
            slice_pipeline,
            rupture_pipeline,
            line_pipeline,
            marker_pipeline,
            marker_behind_pipeline,
            wide_pipeline,
            sampler,
            lut_view: lut.create_view(&Default::default()),
            dummy_view: dummy.create_view(&Default::default()),
            segments,
            slip_t0_dt,
            slip_max_m,
            hypocentre_km,
            isochrones,
            topo: topo_gpu,
            dummy_r32: topo::dummy_r32(gpu),
            build_timings: RendererTimings { rupture_ms: t_lap.lap(), ..build_timings },
        }
    }

    /// The scene this renderer was built for.
    pub fn scene(&self) -> &SceneInfo {
        &self.scene
    }

    /// The node grid of volume level `level` (§27.1 factors from `SceneInfo::levels`;
    /// a level missing there is taken as the 2× pyramid's `[2^L; 3]`).
    pub fn level_grid(&self, level: u8) -> NodeGrid {
        self.scene.grid.level_grid(self.level_factors(level))
    }

    fn level_factors(&self, level: u8) -> [u32; 3] {
        self.scene.levels.get(usize::from(level)).map_or([1u32 << level.min(31); 3], |l| l.factors)
    }

    /// The node grid of surface level `level`: the volume level's factors with fk = 1.
    pub fn surface_level_grid(&self, level: u8) -> NodeGrid {
        let [fi, fj, _] = self.level_factors(level);
        self.scene.grid.level_grid([fi, fj, 1])
    }

    fn display_uniform(&self, state: &ViewState, resident: &ResidentView) -> DisplayU {
        self.display_uniform_of(state, &resident.peak, &resident.vs, &resident.mask, 0)
    }

    /// The display uniform with grid `grid`'s statics (WP-MG2).
    fn display_uniform_of(
        &self,
        state: &ViewState,
        peak: &Option<ResidentStatic>,
        vs: &Option<ResidentStatic>,
        mask: &Option<ResidentStatic>,
        grid: u8,
    ) -> DisplayU {
        let scene = &self.scene;
        let spec = display_spec(state.display.kind);
        let (wave, surface) = wave_normalisers(scene, state);
        let vs_range = state.display.vs_range_m_s.or(scene.vs_range_m_s);
        let (vs_lo, vs_inv_span, has_vs_range) = match vs_range {
            Some([p1, p99]) if p1 > 0.0 && p99 > p1 => (p1.log10(), 1.0 / (p99 / p1).log10(), true),
            _ => (0.0, 1.0, false),
        };
        let stat = |s: &Option<ResidentStatic>| match s {
            Some(st) => (
                rows_f32(upload::layout_affine(
                    &st.texture,
                    upload::level_affine(
                        &self.flat_level_grid(grid, st.level),
                        upload::texture_dims(&st.texture),
                    ),
                )),
                st.decode,
                1u32,
            ),
            None => ([[0.0; 4]; 3], [0.0; 4], 0),
        };
        let (peak, peak_q, has_peak) = stat(peak);
        let (vs, vs_q, has_vs) = stat(vs);
        let (mask, mask_q, has_mask) = stat(mask);
        DisplayU {
            mode: [
                kind_id(state.display.kind),
                scale_id(wave.scale),
                0,
                lut_row(spec.lut).unwrap_or(0),
            ],
            flags: [has_peak, has_vs * u32::from(has_vs_range), has_mask, 0],
            norm: norm_params(wave.vmax, wave.decades),
            surface_norm: norm_params(surface.vmax, surface.decades),
            vsn: [0.0, 0.0, vs_lo as f32, vs_inv_span as f32],
            peak,
            peak_q,
            vs,
            vs_q,
            mask,
            mask_q,
        }
    }

    /// The slices (and surface) to draw, in state order then the surface. WP-MG2: an axis
    /// slice is drawn as one piece per part of the scene it crosses (`svs_core::stack`),
    /// each sampling its own grid's plane or volume; vertical pieces are the slice's quad
    /// cut at the parts' shared boundary depth, so they meet on the same edge; a depth
    /// slice lies in one part; an oblique slice is drawn once per grid, clipped to its
    /// depth range. A single-part scene draws exactly as before.
    fn slice_draws(
        &self,
        state: &ViewState,
        resident: &ResidentView,
        clips: &DrawClips,
    ) -> Vec<(SliceDraw, Vec<DVec3>)> {
        let grid = &self.scene.grid;
        let grids = self.scene.grid_list();
        let parts = self.scene.parts();
        let single = parts.len() == 1;
        let (lo, hi) = geom::cell_box_km(grid);
        let far = [-1e30f32, -1e30, -1e30, 0.0];
        let far_hi = [1e30f32, 1e30, 1e30, 0.0];
        let volume_source = |g: u8| {
            let v = if g == 0 {
                resident.volume.as_ref()
            } else {
                resident.grids.iter().find(|r| r.grid == g).and_then(|r| r.volume.as_ref())
            };
            v.map(|v| {
                let dims = upload::texture_dims(&v.texture);
                let m = upload::level_affine(&self.flat_level_grid(g, v.level), dims);
                (upload::layout_affine(&v.texture, m), v.companding, v.texture.clone())
            })
        };
        let mut out = Vec::new();
        let mut depth_at_top = false;
        for slice in state.slices.iter().filter(|s| s.visible) {
            let (layer, opacity) = match slice.layer {
                SliceLayer::Wave => (0u32, 0.0f32),
                SliceLayer::Vs => (1, 0.0),
                SliceLayer::WaveOverVs { wave_opacity } => (2, wave_opacity),
                SliceLayer::Relief => (3, 0.0),
            };
            if let Some((axis, index)) = geom::axis_of(&slice.orientation) {
                let index = index.min(grid.shape[axis.index()].saturating_sub(1));
                if axis == Axis::Z && index == 0 {
                    depth_at_top = true;
                }
                let mut quad = geom::axis_quad(grid, axis, index);
                if let Some(c) = clips.slices.iter().find(|c| c.0 == slice.id) {
                    quad = clip_quad(&quad, c.1);
                }
                let outline = quad.corners().to_vec();
                let corners = quad.corners();
                let zq = corners
                    .iter()
                    .fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]);
                let mut first = true;
                for part in &parts {
                    let g = &grids[usize::from(part.grid)];
                    let piece = if single {
                        quad
                    } else if axis == Axis::Z {
                        // A depth slice lies in the first part whose range holds it.
                        let k = index as f64;
                        let owner = parts
                            .iter()
                            .find(|p| k > p.k_range[0] - 1e-9 && k <= p.k_range[1] + 1e-9);
                        if owner != Some(part) {
                            continue;
                        }
                        quad
                    } else {
                        let [zb, zt] = part.z_range_km(grid, zq[0], zq[1]);
                        if zt - zb <= 1e-12 {
                            continue;
                        }
                        clip_quad(&quad, [[-1e30, -1e30, zb], [1e30, 1e30, zt]])
                    };
                    // The finest resident plane of this slice in this part whose level
                    // index matches.
                    let plane_of = |part: &svs_core::Part| {
                        resident
                            .planes
                            .iter()
                            .filter(|p| p.slice_id == slice.id && p.grid == part.grid)
                            .filter(|p| part.allows(g, p.level))
                            .filter(|p| {
                                let lg = self.flat_level_grid(part.grid, p.level);
                                p.index as usize
                                    == upload::plane_index_at_level(grid, &lg, axis, index)
                            })
                            .min_by_key(|p| p.level)
                            .map(|p| {
                                let lg = self.flat_level_grid(part.grid, p.level);
                                let dims = upload::texture_dims(&p.texture);
                                // WP-L2: a cropped plane starts at its offset.
                                let cropped = crop_xy(&lg, p.offset, dims, axis);
                                let m = upload::plane_affine_dims(
                                    &shifted(&lg, p.offset),
                                    axis,
                                    p.index as usize,
                                    dims,
                                );
                                let m = upload::layout_affine(&p.texture, m);
                                (m, p.companding, p.texture.clone(), p.level, cropped)
                            })
                    };
                    let plane = plane_of(part);
                    // WP-MG3: across a slab's bottom, both pieces draw
                    // `v1 · (v0 / v1(z_L))^w` (slices.wgsl): the level-1 field's vertical
                    // course with the slab's lateral detail (v0 clamped at its last layer
                    // z_L), faded out over one coarse cell; so the 200 m / 400 m boundary
                    // shows neither a step nor a flat band (vertical slices only).
                    let volume_level = |gn: u8| {
                        if gn == 0 {
                            resident.volume.as_ref().map(|v| v.level)
                        } else {
                            resident
                                .grids
                                .iter()
                                .find(|r| r.grid == gn)
                                .and_then(|r| r.volume.as_ref())
                                .map(|v| v.level)
                        }
                    };
                    let blend = if axis != Axis::Z && g.has_slab() {
                        let slab_part = parts.iter().find(|q| q.grid == part.grid && q.slab);
                        let rest_part = parts.iter().find(|q| q.grid == part.grid && !q.slab);
                        let slab_src = slab_part.and_then(plane_of).filter(|s0| s0.3 == 0);
                        let rest_src = rest_part.and_then(plane_of).or_else(|| {
                            volume_source(part.grid)
                                .zip(volume_level(part.grid))
                                .map(|((m, c, t), l)| (m, c, t, l, None))
                        });
                        match (slab_src, rest_src) {
                            (Some(s0), Some(r1)) if r1.3 > 0 => {
                                let fk =
                                    g.levels.get(usize::from(r1.3)).map_or(2, |l| l.factors[2]);
                                let kl = (g.k_offset + g.level0_nk) as f64 - 1.0;
                                let z = |k: f64| -(grid.origin_m[2] + k * grid.h_m[2]) / 1000.0;
                                let zz = [z(kl), z(kl + f64::from(fk.max(1)))];
                                // The other piece's texture is the secondary one.
                                Some(if part.slab { (r1, zz, true) } else { (s0, zz, false) })
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    // WP-L2: a cropped plane draws only the part its texture covers (with the
                    // blend partner's crop too); the rest of the piece samples the coarse
                    // volume, so nothing is blank while the crop follows the view.
                    let crop = intersect_xy(
                        plane.as_ref().and_then(|p| p.4),
                        blend.as_ref().and_then(|b| (b.0).4),
                    );
                    let source = match &plane {
                        Some((m, c, t, _, _)) => Some((*m, *c, t.clone())),
                        None => volume_source(part.grid),
                    };
                    for (q, fine) in split_quad(&piece, crop) {
                        let src = if fine { source.clone() } else { volume_source(part.grid) };
                        let mut d = self.slice_draw(&q, (far, far_hi), src, [layer, 0], opacity);
                        d.top = axis == Axis::Z && index == 0 && part.grid == 0;
                        if fine && let Some(((m, c, t, _, _), zz, primary_l0)) = &blend {
                            let [a, b, max_code, _] = c.shader_params();
                            let r = rows_f32(*m);
                            d.uniform.blend = [
                                r[0],
                                r[1],
                                r[2],
                                [a, b, max_code, 1.0],
                                [
                                    zz[0] as f32,
                                    zz[1] as f32,
                                    1.0,
                                    if *primary_l0 { 1.0 } else { 0.0 },
                                ],
                            ];
                            d.blend_texture = Some(t.clone());
                        }
                        d.grid = part.grid;
                        self.topo_mesh(&mut d, &q, Some(axis), state.display.relief_shading);
                        out.push((d, if first { outline.clone() } else { Vec::new() }));
                        first = false;
                    }
                }
            } else {
                let Some(plane) = geom::oblique_of(&slice.orientation) else { continue };
                let Some((poly, quad)) = geom::oblique_polygon(grid, &plane) else { continue };
                // A hair of slack so fragments on the box faces survive f32 rounding.
                let eps = DVec3::splat(1e-5);
                let mut first = true;
                for (n, g) in grids.iter().enumerate() {
                    let (mut clip_lo, mut clip_hi) = (lo - eps, hi + eps);
                    if !single {
                        // The grid's depth range (its parts, top to bottom).
                        let mine: Vec<_> = parts.iter().filter(|p| p.grid == g.n).collect();
                        let top = mine.first().map(|p| p.z_range_km(grid, lo.z, hi.z)[1]);
                        let bot = mine.last().map(|p| p.z_range_km(grid, lo.z, hi.z)[0]);
                        let (Some(top), Some(bot)) = (top, bot) else { continue };
                        clip_lo.z = bot;
                        clip_hi.z = top;
                    }
                    let mut d = self.slice_draw(
                        &quad,
                        (v4(clip_lo), v4(clip_hi)),
                        volume_source(n as u8),
                        [layer, 0],
                        opacity,
                    );
                    d.grid = n as u8;
                    self.topo_mesh(&mut d, &quad, None, state.display.relief_shading);
                    out.push((d, if first { poly.clone() } else { Vec::new() }));
                    first = false;
                }
            }
        }
        if state.layers.surface && !depth_at_top {
            let mut quad = geom::axis_quad(grid, Axis::Z, 0);
            if let Some(b) = clips.surface {
                quad = clip_quad(&quad, b);
            }
            let mut crop = None;
            let source = match &resident.surface {
                Some(s) => {
                    let g = self.surface_level_grid(s.level);
                    let dims = upload::texture_dims(&s.texture);
                    crop = crop_xy(&g, s.offset, dims, Axis::Z);
                    let m = upload::plane_affine_dims(&shifted(&g, s.offset), Axis::Z, 0, dims);
                    let m = upload::layout_affine(&s.texture, m);
                    Some((m, s.companding, s.texture.clone()))
                }
                None => volume_source(0),
            };
            // WP-L2: a cropped surface frame covers part of the face; the coarse volume's top
            // layer the rest.
            for (q, fine) in split_quad(&quad, crop) {
                let src = if fine { source.clone() } else { volume_source(0) };
                let mut d = self.slice_draw(&q, (far, far_hi), src, [0, 1], 0.0);
                self.topo_mesh(&mut d, &q, Some(Axis::Z), state.display.relief_shading);
                out.push((d, Vec::new()));
            }
        }
        out
    }

    /// WP-MG2: the level grid of grid `grid` at `level` in the flat scene space (the
    /// renderer's [`Self::level_grid`] for a single-grid scene).
    pub fn flat_level_grid(&self, grid: u8, level: u8) -> NodeGrid {
        if self.scene.grids.len() <= 1 && grid == 0 {
            return self.level_grid(level);
        }
        self.scene.grid_list()[usize::from(grid)].flat_level(&self.scene.grid, level)
    }

    /// WP-TOPO: turn a draw into a displaced height-field mesh (no-op without relief).
    fn topo_mesh(&self, d: &mut SliceDraw, quad: &geom::Quad, normal: Option<Axis>, shade: f32) {
        let Some(t) = &self.topo else { return };
        let m = t.mesh(quad, normal, shade);
        let u = &mut d.uniform;
        u.mesh = [m.segments[0], m.segments[1], m.flags, 0];
        u.lat_axes = m.axes;
        u.lat_ab = m.ab;
        u.lat_fixed = [m.fixed, 0.0, 0.0, 0.0];
        u.topo = t.rows(shade);
        d.cells = m.segments[0] * m.segments[1];
    }

    /// WP-TOPO: a line from `a` to `b` (world km, flat) as drawn: subdivided on the mesh
    /// lattice and displaced by the relief; the two ends without relief.
    fn line_points(&self, a: DVec3, b: DVec3) -> Vec<DVec3> {
        match &self.topo {
            Some(t) => t.displace_segment(a, b),
            None => vec![a, b],
        }
    }

    /// WP-TOPO2: the relief mesh step (level-0 cells per horizontal mesh cell) a view would
    /// draw with, and the base step; `None` without relief.
    pub fn relief_mesh_step(
        &self,
        camera: &svs_core::Camera,
        size: [u32; 2],
    ) -> Option<(u32, u32)> {
        self.topo.as_ref().map(|t| (t.step_for_view(camera, size), t.step))
    }

    /// WP-TOPO: a flat world point as drawn.
    fn shown_point(&self, p: [f64; 3]) -> [f64; 3] {
        match &self.topo {
            Some(t) => t.topo.displace_km_at(t.level, DVec3::from_array(p)).to_array(),
            None => p,
        }
    }

    /// WP-CTX2: the context a view draws: the draped, clipped polylines of each visible
    /// line kind (see [`context::draped_lines`]) and the visible places' marker positions.
    /// On a relief drawn with a mesh coarser than its elevation level the lines follow the
    /// mesh lattice of the top face. Empty without context, or with the block's top cut.
    pub fn context_draw_lists(&self, view: &ViewInputs, clips: &DrawClips) -> ContextDrawLists {
        let scene = &self.scene;
        let state = view.state;
        let (Some(ctx), Some(clip)) = (scene.context.as_deref(), context::clip_rect(scene, state))
        else {
            return ContextDrawLists::default();
        };
        let mut ground = context::Ground::of(scene);
        let mut max_seg = 0.0;
        if let Some(t) = &self.topo {
            ground.level = t.level;
            let size = [view.size[0].max(1), view.size[1].max(1)];
            let step = t.step_for_view(view.camera, size);
            let g = &scene.grid;
            max_seg = g.h_m[0].min(g.h_m[1]) / 1000.0;
            if step > t.step {
                let mut quad = geom::axis_quad(g, Axis::Z, 0);
                if let Some(b) = clips.surface.or(clips.slices.first().map(|c| c.1)) {
                    quad = clip_quad(&quad, b);
                }
                let (a, b) = (quad.corner, quad.corner + quad.edge_x + quad.edge_y);
                let cells = |len_km: f64, h: f64| {
                    ((len_km.abs() * 1000.0 / (h * f64::from(step)) - 1e-6).ceil().max(1.0) as u32)
                        .min(topo::MAX_SEGMENTS)
                };
                ground.lattice = Some(context::Lattice {
                    x: (a.x.min(b.x), a.x.max(b.x), cells(b.x - a.x, g.h_m[1])),
                    y: (a.y.min(b.y), a.y.max(b.y), cells(b.y - a.y, g.h_m[0])),
                });
            }
        }
        let lines = context::draped_lines(ctx, &state.layers, &ground, max_seg, &clip);
        let exact = context::Ground::of(scene);
        let places = context::visible_places(ctx, &state.layers, &exact, &clip)
            .into_iter()
            .map(|(p, pos)| (p.kind, pos.to_array()))
            .collect();
        ContextDrawLists { lines, places }
    }

    fn slice_draw(
        &self,
        quad: &geom::Quad,
        clip: ([f32; 4], [f32; 4]),
        source: Option<([[f64; 4]; 3], Companding, wgpu::Texture)>,
        layer_surface: [u32; 2],
        opacity: f32,
    ) -> SliceDraw {
        let (src, q, texture) = match source {
            Some((m, c, t)) => {
                let [a, b, max_code, _] = c.shader_params();
                (rows_f32(m), [a, b, max_code, 1.0], Some(t))
            }
            None => ([[0.0; 4]; 3], [0.0; 4], None),
        };
        SliceDraw {
            uniform: SliceU {
                origin_km: v4(quad.corner),
                axis_x_km: v4(quad.edge_x),
                axis_y_km: v4(quad.edge_y),
                clip_lo: clip.0,
                clip_hi: clip.1,
                src,
                q,
                flags: [layer_surface[0], layer_surface[1], u32::from(texture.is_some()), 0],
                extra: [opacity, 0.0, 0.0, 0.0],
                mesh: [0; 4],
                lat_axes: [0; 4],
                lat_ab: [0.0; 4],
                lat_fixed: [0.0; 4],
                topo: [[0.0; 4]; 4],
                blend: [[0.0; 4]; 5],
            },
            texture,
            blend_texture: None,
            cells: 1,
            grid: 0,
            top: false,
        }
    }

    /// Draws the scene (§15.1 passes 1–7) into `target`. Overlays (pass 8) are painted by
    /// the caller through [`overlay`].
    pub fn draw(
        &self,
        gpu: &GpuContext,
        target: &RenderTarget,
        view: &ViewInputs,
        resident: &ResidentView,
    ) {
        self.draw_clipped(gpu, target, view, resident, &DrawClips::default());
    }

    /// [`Self::draw`] with axis slices and the surface shrunk to boxes (§27.8 block faces,
    /// WP-R5): an axis slice whose id is in `clips.slices`, and the surface if
    /// `clips.surface` is set, draw only the part of their quad inside the box.
    pub fn draw_clipped(
        &self,
        gpu: &GpuContext,
        target: &RenderTarget,
        view: &ViewInputs,
        resident: &ResidentView,
        clips: &DrawClips,
    ) {
        let device = &gpu.device;
        let state = view.state;
        let size = [view.size[0].max(1), view.size[1].max(1)];
        let m = view.camera.matrices(size);
        let frame_u = FrameU {
            view_proj: m.view_proj.to_cols_array_2d().map(|c| c.map(|x| x as f32)),
            eye_km: v4(m.eye_km),
            viewport: [size[0] as f32, size[1] as f32, 1.0 / size[0] as f32, 1.0 / size[1] as f32],
            params: [
                view.camera.exaggeration() as f32,
                state.time.time_s as f32,
                ((state.time.time_s - self.slip_t0_dt.0) / self.slip_t0_dt.1) as f32,
                LINE_DEPTH_PULL,
            ],
        };
        let uniform = |label, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            })
        };
        let frame_buf = uniform("svs frame", bytemuck::bytes_of(&frame_u));
        let static_view = |s: &Option<ResidentStatic>| {
            s.as_ref().map(|s| s.texture.create_view(&Default::default()))
        };
        // Group 0 of one grid: the frame, its display uniform (its statics' affines) and
        // its static textures (WP-MG2: one per grid drawn; grid 0's for everything else).
        let make_group0 = |display_u: &DisplayU,
                           peak: &Option<ResidentStatic>,
                           vs: &Option<ResidentStatic>,
                           mask: &Option<ResidentStatic>| {
            let display_buf = uniform("svs display", bytemuck::bytes_of(display_u));
            let (peak_v, vs_v, mask_v) = (static_view(peak), static_view(vs), static_view(mask));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("svs group 0"),
                layout: &self.group0_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: frame_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: display_buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.lut_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            peak_v.as_ref().unwrap_or(&self.dummy_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(
                            vs_v.as_ref().unwrap_or(&self.dummy_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            mask_v.as_ref().unwrap_or(&self.dummy_view),
                        ),
                    },
                ],
            })
        };
        let display_u = self.display_uniform(state, resident);
        let group0 = make_group0(&display_u, &resident.peak, &resident.vs, &resident.mask);
        // WP-L1: the top face's statics with the surface Vs (its affine puts the surface at
        // k = 0 of a one-layer block).
        let surface_group = resident.surface_vs.as_ref().map(|_| {
            let u = self.display_uniform_of(
                state,
                &resident.peak,
                &resident.surface_vs,
                &resident.mask,
                0,
            );
            make_group0(&u, &resident.peak, &resident.surface_vs, &resident.mask)
        });
        let lower_groups: Vec<(u8, wgpu::BindGroup)> = resident
            .grids
            .iter()
            .map(|r| {
                let none = None;
                let u = self.display_uniform_of(state, &r.peak, &r.vs, &none, r.grid);
                (r.grid, make_group0(&u, &r.peak, &r.vs, &none))
            })
            .collect();

        // WP-TOPO2: the relief mesh resolution of this frame, from the screen.
        if let Some(t) = &self.topo {
            t.set_frame_step(view.camera, size);
        }
        // Slices.
        let draws = self.slice_draws(state, resident, clips);
        let mut slice_groups = Vec::with_capacity(draws.len());
        let mut lines: Vec<LineVertex> = Vec::new();
        for (d, outline) in &draws {
            let buf = uniform("svs slice", bytemuck::bytes_of(&d.uniform));
            let view = d.texture.as_ref().map(|t| t.create_view(&Default::default()));
            let blend_view = d.blend_texture.as_ref().map(|t| t.create_view(&Default::default()));
            slice_groups.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("svs slice"),
                layout: &self.slice_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(
                            view.as_ref().unwrap_or(&self.dummy_view),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(
                            self.topo.as_ref().map_or(&self.dummy_r32, |t| &t.elevation),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(
                            self.topo.as_ref().map_or(&self.dummy_r32, |t| &t.profile),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            blend_view.as_ref().unwrap_or(&self.dummy_view),
                        ),
                    },
                ],
            }));
            // R4: slice outlines are always drawn (Layers has no switch for them).
            for (k, p) in outline.iter().enumerate() {
                let q = outline[(k + 1) % outline.len()];
                for w in self.line_points(*p, q).windows(2) {
                    for v in w {
                        lines.push(LineVertex {
                            pos: [v.x as f32, v.y as f32, v.z as f32],
                            colour: rgba(OUTLINE_RGB),
                        });
                    }
                }
            }
        }
        if state.layers.domain_box {
            // R6: with block faces (clipped draws) the box is the cut block's box, the
            // faces' clip, so outline and faces agree in extent at any exaggeration and no
            // edge of the uncut domain floats in front of a cut face; otherwise the cell box.
            let (lo, hi) = match clips.slices.first().map(|c| c.1).or(clips.surface) {
                Some([a, b]) => (DVec3::from_array(a), DVec3::from_array(b)),
                None => geom::cell_box_km(&self.scene.grid),
            };
            for e in geom::box_edges(lo, hi) {
                // TOPO: with relief the top edges follow the ground (the bottom stays flat).
                for w in self.line_points(e[0], e[1]).windows(2) {
                    for v in w {
                        lines.push(LineVertex {
                            pos: [v.x as f32, v.y as f32, v.z as f32],
                            colour: rgba(BOX_RGB),
                        });
                    }
                }
            }
        }
        // WP-MG2: light outlines of each grid's depth range, so the stack is visible.
        if state.layers.grid_outlines && self.scene.multi_grid() {
            let (lo, hi) = match clips.slices.first().map(|c| c.1).or(clips.surface) {
                Some([a, b]) => (DVec3::from_array(a), DVec3::from_array(b)),
                None => geom::cell_box_km(&self.scene.grid),
            };
            let grid = &self.scene.grid;
            for part in self.scene.parts().iter().filter(|p| p.k_range[0].is_finite()) {
                // Only grid interfaces (not slab boundaries): the first part of each grid.
                if self
                    .scene
                    .parts()
                    .iter()
                    .any(|q| q.grid == part.grid && q.k_range[0] < part.k_range[0])
                {
                    continue;
                }
                let z = -(grid.origin_m[2] + part.k_range[0] * grid.h_m[2]) / 1000.0;
                if z <= lo.z || z >= hi.z {
                    continue;
                }
                let c = [
                    DVec3::new(lo.x, lo.y, z),
                    DVec3::new(hi.x, lo.y, z),
                    DVec3::new(hi.x, hi.y, z),
                    DVec3::new(lo.x, hi.y, z),
                ];
                for e in 0..4 {
                    for w in self.line_points(c[e], c[(e + 1) % 4]).windows(2) {
                        for v in w {
                            lines.push(LineVertex {
                                pos: [v.x as f32, v.y as f32, v.z as f32],
                                colour: rgba(GRID_OUTLINE_RGB),
                            });
                        }
                    }
                }
            }
        }
        let line_buf = (!lines.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("svs lines"),
                contents: bytemuck::cast_slice(&lines),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });

        // Rupture.
        let slip_max = state.display.slip_max_m.unwrap_or(self.slip_max_m);
        let inv_slip_max = slip_normaliser(slip_max).map_or(1.0, |n| 1.0 / n.vmax) as f32;
        let rupture_groups: Vec<wgpu::BindGroup> = if state.layers.rupture {
            self.segments
                .iter()
                .map(|s| {
                    let u = RuptureU {
                        params: [
                            self.slip_t0_dt.0 as f32,
                            (1.0 / self.slip_t0_dt.1) as f32,
                            inv_slip_max,
                            0.0,
                        ],
                        counts: [s.nr, s.nc, 0, 0],
                    };
                    let buf = uniform("svs rupture", bytemuck::bytes_of(&u));
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("svs rupture"),
                        layout: &self.rupture_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: buf.as_entire_binding() },
                            wgpu::BindGroupEntry {
                                binding: 1,
                                resource: s.slip.as_entire_binding(),
                            },
                            wgpu::BindGroupEntry {
                                binding: 2,
                                resource: s.onset.as_entire_binding(),
                            },
                        ],
                    })
                })
                .collect()
        } else {
            Vec::new()
        };

        // Markers.
        let mut markers: Vec<MarkerInstance> = Vec::new();
        let marker = |p: [f64; 3], c: [u8; 3], size: f32, shape: u32| MarkerInstance {
            pos: p.map(|x| x as f32),
            colour: rgba(c),
            size_px: size,
            shape,
        };
        if state.layers.pick_markers {
            for p in &state.picks {
                markers.push(marker(self.shown_point(p.node_km), p.colour, PICK_PX, 0));
            }
        }
        if state.layers.hypocentre
            && let Some(h) = self.hypocentre_km
        {
            markers.push(marker(h, HYPOCENTRE_RGB, HYPOCENTRE_PX, 1));
        }
        // WP-CTX2: context places (normal style only: hidden ones are not drawn) and lines.
        let n_occludable = markers.len() as u32;
        let ctx_lists = self.context_draw_lists(view, clips);
        for (kind, p) in &ctx_lists.places {
            markers.push(match kind {
                svs_core::PlaceKind::Town => marker(*p, context::TOWN_RGB, context::TOWN_PX, 0),
                svs_core::PlaceKind::Station => {
                    marker(*p, context::STATION_RGB, context::STATION_PX, 3)
                }
            });
        }
        let mut wide: Vec<WideSegment> = Vec::new();
        for (kind, pieces) in &ctx_lists.lines {
            let style = context::line_style(*kind);
            let passes = style.casing.into_iter().chain([(style.rgba, style.width_px)]);
            for (colour, width_px) in passes {
                for piece in pieces {
                    for s in piece.windows(2) {
                        wide.push(WideSegment {
                            a: s[0].as_vec3().to_array(),
                            b: s[1].as_vec3().to_array(),
                            colour,
                            width_px,
                        });
                    }
                }
            }
        }
        let wide_buf = (!wide.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("svs context lines"),
                contents: bytemuck::cast_slice(&wide),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });
        let marker_buf = (!markers.is_empty()).then(|| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("svs markers"),
                contents: bytemuck::cast_slice(&markers),
                usage: wgpu::BufferUsages::VERTEX,
            })
        });

        let color_view = target.color.create_view(&Default::default());
        let depth_view = target.depth.create_view(&Default::default());
        let mut enc = device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("svs draw") });
        {
            let bg = BACKGROUND_RGB.map(|c| f64::from(c) / 255.0);
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("svs scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: bg[0],
                            g: bg[1],
                            b: bg[2],
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            let vw = size[0].min(target.size[0]) as f32;
            let vh = size[1].min(target.size[1]) as f32;
            pass.set_viewport(0.0, 0.0, vw, vh, 0.0, 1.0);
            pass.set_bind_group(0, &group0, &[]);

            pass.set_pipeline(&self.slice_pipeline);
            // 0..: grid 0 / a lower grid's statics; u16::MAX: the top face's (surface Vs).
            const SURFACE: u16 = u16::MAX;
            let mut bound = 0u16;
            for (g, (d, _)) in slice_groups.iter().zip(&draws) {
                // WP-MG2: a piece of a lower grid samples that grid's statics.
                let want = if lower_groups.iter().any(|l| l.0 == d.grid) {
                    u16::from(d.grid)
                } else if surface_group.is_some() && d.grid == 0 && d.top {
                    SURFACE
                } else {
                    0
                };
                if want != bound {
                    let g0 = match &surface_group {
                        Some(sg) if want == SURFACE => sg,
                        _ => lower_groups
                            .iter()
                            .find(|l| u16::from(l.0) == want)
                            .map_or(&group0, |l| &l.1),
                    };
                    pass.set_bind_group(0, g0, &[]);
                    bound = want;
                }
                pass.set_bind_group(1, g, &[]);
                pass.draw(0..6 * d.cells, 0..1);
            }
            if bound != 0 {
                pass.set_bind_group(0, &group0, &[]);
            }

            if !rupture_groups.is_empty() {
                pass.set_pipeline(&self.rupture_pipeline);
                for (s, g) in self.segments.iter().zip(&rupture_groups) {
                    pass.set_bind_group(1, g, &[]);
                    pass.set_vertex_buffer(0, s.vertices.slice(..));
                    pass.set_index_buffer(s.indices.slice(..), wgpu::IndexFormat::Uint32);
                    pass.draw_indexed(0..s.n_indices, 0, 0..1);
                }
            }

            pass.set_pipeline(&self.line_pipeline);
            if state.layers.isochrones
                && let Some((buf, n)) = &self.isochrones
            {
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*n, 0..1);
            }
            if let Some(buf) = &line_buf {
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..lines.len() as u32, 0..1);
            }

            if let Some(buf) = &wide_buf {
                pass.set_pipeline(&self.wide_pipeline);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..6, 0..wide.len() as u32);
            }

            if let Some(buf) = &marker_buf {
                // WP-TOPO2: occluded parts first (depth Greater, no write), then the
                // normal style where the marker is in front.
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.set_pipeline(&self.marker_behind_pipeline);
                pass.draw(0..6, 0..n_occludable);
                pass.set_pipeline(&self.marker_pipeline);
                pass.draw(0..6, 0..markers.len() as u32);
            }
        }
        gpu.queue.submit([enc.finish()]);
    }
}
