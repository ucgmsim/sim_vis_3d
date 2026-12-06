//! Scene rendering on wgpu: pipelines and WGSL (`src/shaders/`), texture
//! types and uploads, offscreen targets with readback, overlays, and CPU hit-testing.
//!
//! No threads and no file I/O here: data arrives as [`GpuTex`] textures uploaded by the
//! engine, keyed by the engine's request keys. The same [`Renderer`] draws the window's
//! 3D view and headless screenshots.
//!
//! What a draw does (passes 1–7; overlays are the caller's, through [`overlay`]):
//! clear; one quad per [`DrawPiece`], in the given order, sampling the texture it names
//! (the engine's plan decides parts, levels, crops and fallbacks; the renderer applies no
//! rules of its own); the rupture mesh, depth-biased away from the camera; isochrones;
//! domain box and plane outlines; markers depth-tested, with an occluded style where
//! hidden. Everything is opaque; the result depends only on the inputs (no hover, no
//! animation, no MSAA).
//!
//! Per-draw resources (uniform buffers, bind groups, line and marker buffers) are created
//! inside [`Renderer::draw`], which takes `&self`: the GUI and the screenshot worker may
//! draw with one renderer from two threads. They are a few hundred bytes per slice.

pub mod context;
pub mod geom;
pub mod gpu;
pub mod overlay;
pub(crate) mod overlay_pass;
pub(crate) mod pick;
pub(crate) mod topo;
pub mod upload;

use gpu::GpuContext;

use crate::colour::Scale;
use crate::colour::{display_spec, normaliser_for, slip_normaliser};
use crate::plan::DataKey;
use crate::state::{SliceLayer, ViewState};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use std::borrow::Cow;

use svs_store::{Axis, Companding, DisplayKind, LutName, NodeGrid, SceneInfo};
use wgpu::util::DeviceExt;

/// Colour target format: `Rgba8Unorm` holding sRGB-encoded bytes.
pub(crate) const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// Depth target format.
pub(crate) const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Texture format of f16 static fields (Vs).
pub(crate) const WAVE_FORMAT_F16: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;
/// Texture format of the companded wavefield codes.
pub(crate) const WAVE_FORMAT_U8: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// Rupture depth bias (step 4).
pub(crate) const RUPTURE_DEPTH_BIAS: wgpu::DepthBiasState =
    wgpu::DepthBiasState { constant: 2, slope_scale: 1.0, clamp: 0.0 };

/// Background: a dark neutral grey, distinct from `MASKED_RGB` (90)
/// and "not yet ruptured" (60).
pub const BACKGROUND_RGB: [u8; 3] = [24, 24, 28];
/// Colour of the grid interface outlines (fainter than the box).
pub(crate) const GRID_OUTLINE_RGB: [u8; 3] = [110, 110, 110];
/// Domain box colour.
pub const BOX_RGB: [u8; 3] = [170, 170, 170];
/// Slice outline colour.
pub(crate) const OUTLINE_RGB: [u8; 3] = [20, 20, 20];
/// Isochrone colour: a blue that the `slip` (hot) LUT never shows.
pub(crate) const ISOCHRONE_RGB: [u8; 3] = [60, 140, 255];
/// Hypocentre star fill (black outline).
pub const HYPOCENTRE_RGB: [u8; 3] = [255, 255, 255];
/// Hypocentre star size (step 7).
pub(crate) const HYPOCENTRE_PX: f32 = 14.0;
/// NDC depth by which lines are pulled towards the camera (≈ 4 m at the default
/// orthographic range, mm in perspective near the target), so outlines on a slice edge
/// win the depth test.
pub(crate) const LINE_DEPTH_PULL: f32 = 1e-6;

/// LUT texture row of each table (magnitude, vs, slip).
pub(crate) const fn lut_row(name: LutName) -> u32 {
    match name {
        LutName::Magnitude => 0,
        LutName::Vs => 1,
        LutName::Slip => 2,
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
    // Relief (zero for a flat store; see slices.wgsl).
    mesh: [u32; 4],
    lat_axes: [u32; 4],
    lat_ab: [f32; 4],
    lat_fixed: [f32; 4],
    topo: [[f32; 4]; 4],
    /// The slab blend (slices.wgsl `blend_*`): affine rows and decode vector of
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

/// One wide line segment (instance of `wide_lines.wgsl`).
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

/// Precomputed f32 normaliser parameters: 1/vmax, two unused slots, and
/// log10(2)/decades (the shader multiplies log2 by the last).
fn norm_params(vmax: f64, decades: f64) -> [f32; 4] {
    [(1.0 / vmax) as f32, 0.0, 0.0, (std::f64::consts::LOG10_2 / decades) as f32]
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
    }
}

/// The wave normaliser actually used for `state` (kind default scale, store vmax, 2
/// decades unless overridden), and the surface's. Falls back to the kind's defaults if an
/// override is invalid (the reducer rejects those, so this is defensive).
pub fn wave_normalisers(
    scene: &SceneInfo,
    state: &ViewState,
) -> (crate::colour::Normaliser, crate::colour::Normaliser) {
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

/// Per-frame inputs besides the pieces: the frame uniforms' sources and the block box.
#[derive(Debug, Clone, Copy)]
pub struct FrameView<'a> {
    /// Camera, layers, display and time (slices and cuts are not read: the pieces are).
    pub state: &'a ViewState,
    /// Target size, physical pixels.
    pub size: [u32; 2],
    /// The cut block's box (`[lo, hi]` km) when a face is drawn: the domain box, the grid
    /// outlines and the context lattice follow it (`None`: the whole cell box).
    pub block: Option<[[f64; 3]; 2]>,
}

/// `lg` with its first node moved to level (i, j) = `offset` (a cropped texture).
fn shifted(lg: &NodeGrid, offset: [u32; 2]) -> NodeGrid {
    let mut g = *lg;
    for (a, &o) in offset.iter().enumerate() {
        g.origin_m[a] += f64::from(o) * g.h_m[a];
        g.shape[a] = g.shape[a].saturating_sub(o as usize);
    }
    g
}

/// What a view draws of the geographic context ([`Renderer::context_draw_lists`]).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContextDrawLists {
    /// Per visible line kind, in draw order: draped polylines (world km, true scale).
    pub lines: Vec<(svs_store::LineKind, Vec<Vec<DVec3>>)>,
    /// Visible places: kind and marker position (world km).
    pub places: Vec<(svs_store::PlaceKind, [f64; 3])>,
}

/// A colour + depth target (window view or offscreen), sized in physical pixels.
pub struct RenderTarget {
    /// [`COLOR_FORMAT`] colour texture (RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC).
    pub(crate) color: wgpu::Texture,
    /// [`DEPTH_FORMAT`] depth texture.
    pub(crate) depth: wgpu::Texture,
    /// Size (px).
    pub(crate) size: [u32; 2],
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
    /// The occluded style of markers (depth Greater).
    marker_behind_pipeline: wgpu::RenderPipeline,
    /// Wide anti-aliased context lines.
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
    /// The relief of a curvilinear store; `None` for a flat store.
    topo: Option<topo::TopoGpu>,
    dummy_r32: wgpu::TextureView,
    /// How long [`Renderer::new`] spent on each part (engine-start instrumentation).
    pub(crate) build_timings: RendererTimings,
}

/// A lap timer for [`RendererTimings`].
struct Lap(std::time::Instant);

impl Lap {
    fn new() -> Self {
        Lap(std::time::Instant::now())
    }

    /// ms since the last lap.
    fn lap(&mut self) -> f64 {
        let ms = self.0.elapsed().as_secs_f64() * 1e3;
        self.0 = std::time::Instant::now();
        ms
    }
}

/// [`Renderer::new`] phases (ms).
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

fn buffer_binding(ty: wgpu::BufferBindingType) -> wgpu::BindingType {
    wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }
}

/// A float texture binding (`filterable: false`: an R32Float 2D texture read with
/// `textureLoad`, the elevation and layer profile).
fn texture_binding(dim: wgpu::TextureViewDimension, filterable: bool) -> wgpu::BindingType {
    wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable },
        view_dimension: dim,
        multisampled: false,
    }
}

/// A bind group layout whose entry n is binding n.
fn bind_layout(
    device: &wgpu::Device,
    label: &str,
    entries: &[(wgpu::ShaderStages, wgpu::BindingType)],
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (entries.iter().enumerate())
        .map(|(n, &(visibility, ty))| wgpu::BindGroupLayoutEntry {
            binding: n as u32,
            visibility,
            ty,
            count: None,
        })
        .collect();
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}

/// A bind group whose resource n is binding n.
fn bind_group<'a>(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    resources: impl IntoIterator<Item = wgpu::BindingResource<'a>>,
) -> wgpu::BindGroup {
    let entries: Vec<_> = (resources.into_iter().enumerate())
        .map(|(n, resource)| wgpu::BindGroupEntry { binding: n as u32, resource })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &entries,
    })
}

fn buffer(
    device: &wgpu::Device,
    label: &str,
    contents: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents,
        usage,
    })
}

/// A vertex buffer of `data` and its length; `None` when empty.
fn vertex_buffer<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
) -> Option<(wgpu::Buffer, u32)> {
    let usage = wgpu::BufferUsages::VERTEX;
    (!data.is_empty())
        .then(|| (buffer(device, label, bytemuck::cast_slice(data), usage), data.len() as u32))
}

fn texture_view(t: &wgpu::Texture) -> wgpu::TextureView {
    t.create_view(&Default::default())
}

#[derive(Clone, Copy)]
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
    /// Colour blending (None: opaque).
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

impl Renderer {
    /// Builds pipelines and uploads the static scene (LUTs, rupture, markers).
    pub fn new(gpu: &GpuContext, scene: &SceneInfo) -> Self {
        let mut t_lap = Lap::new();
        let mut build_timings = RendererTimings::default();
        let device = &gpu.device;
        use wgpu::ShaderStages as S;
        use wgpu::TextureViewDimension as D;
        let vf = S::VERTEX | S::FRAGMENT;
        let uniform = buffer_binding(wgpu::BufferBindingType::Uniform);
        let storage = buffer_binding(wgpu::BufferBindingType::Storage { read_only: true });
        let group0_layout = bind_layout(
            device,
            "svs group 0",
            &[
                (vf, uniform),
                (vf, uniform),
                (vf, texture_binding(D::D2, true)),
                (vf, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                (vf, texture_binding(D::D3, true)),
                (vf, texture_binding(D::D3, true)),
            ],
        );
        let slice_layout = bind_layout(
            device,
            "svs slice",
            &[
                (vf, uniform),
                (S::FRAGMENT, texture_binding(D::D3, true)),
                (vf, texture_binding(D::D2, false)),
                (vf, texture_binding(D::D2, false)),
                (S::FRAGMENT, texture_binding(D::D3, true)),
            ],
        );
        let rupture_layout = bind_layout(
            device,
            "svs rupture",
            &[(S::VERTEX, uniform), (S::VERTEX, storage), (S::VERTEX, storage)],
        );

        let less_equal = wgpu::CompareFunction::LessEqual;
        let group0 = [Some(&group0_layout)];
        let base = PipelineSpec {
            label: "",
            source: "",
            vs: "",
            fs: "",
            layouts: &group0,
            buffers: &[],
            topology: wgpu::PrimitiveTopology::TriangleList,
            depth_write: true,
            depth_compare: wgpu::CompareFunction::Less,
            bias: Default::default(),
            blend: None,
        };
        let slice_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs slices",
                source: SLICES_WGSL,
                vs: "vs_slice",
                fs: "fs_slice",
                layouts: &[Some(&group0_layout), Some(&slice_layout)],
                ..base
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
                bias: RUPTURE_DEPTH_BIAS,
                ..base
            },
        );
        let line_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs lines",
                source: LINES_WGSL,
                vs: "vs_line",
                fs: "fs_line",
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<LineVertex>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Unorm8x4],
                })],
                topology: wgpu::PrimitiveTopology::LineList,
                depth_compare: less_equal,
                ..base
            },
        );
        // Markers are depth-tested; the occluded style draws where hidden.
        let marker_buffers = [Some(wgpu::VertexBufferLayout {
            array_stride: size_of::<MarkerInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &wgpu::vertex_attr_array![
                0 => Float32x3, 1 => Unorm8x4, 2 => Float32, 3 => Uint32
            ],
        })];
        let marker = PipelineSpec {
            label: "svs markers",
            source: MARKERS_WGSL,
            vs: "vs_marker",
            fs: "fs_marker",
            buffers: &marker_buffers,
            depth_write: false,
            depth_compare: less_equal,
            ..base
        };
        let marker_pipeline = pipeline(device, marker);
        let marker_behind_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs markers behind",
                fs: "fs_marker_behind",
                depth_compare: wgpu::CompareFunction::Greater,
                ..marker
            },
        );

        // Context lines (alpha-blended, depth-tested, no depth write).
        let wide_pipeline = pipeline(
            device,
            PipelineSpec {
                label: "svs wide lines",
                source: WIDE_LINES_WGSL,
                vs: "vs_wide",
                fs: "fs_wide",
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: size_of::<WideSegment>() as u64,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes: &wgpu::vertex_attr_array![
                        0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Float32
                    ],
                })],
                depth_write: false,
                depth_compare: less_equal,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                ..base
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
            for c in &scene.luts.get(name).rgb {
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
            &svs_store::TexBuf::F16(vec![half::f16::from_f32(0.0)]),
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
        // The rupture, its isochrones and the hypocentre sit below the local free
        // surface (SW4 source depths are measured from the topography), so they are lifted
        // by the local elevation (`Topography::source_lift_km`).
        let lift = |pts: &[[f32; 3]]| match &topo_gpu {
            Some(t) => topo::lift_points(&t.topo, pts),
            None => pts.to_vec(),
        };
        if let Some(r) = &scene.rupture {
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
                use wgpu::BufferUsages as B;
                let init = |label, contents: &[u8], usage| buffer(device, label, contents, usage);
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
                    for p in line.windows(2).flatten() {
                        iso.push(LineVertex { pos: *p, colour: rgba(ISOCHRONE_RGB) });
                    }
                }
            }
        }
        let isochrones = vertex_buffer(device, "isochrones", &iso);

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
            lut_view: texture_view(&lut),
            dummy_view: texture_view(&dummy),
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

    /// The display uniform with statics `(texture, level, decode)` on grid `grid`.
    fn display_uniform_of(
        &self,
        state: &ViewState,
        peak: Option<(&wgpu::Texture, u8, [f32; 4])>,
        vs: Option<(&wgpu::Texture, u8, [f32; 4])>,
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
        let stat = |s: Option<(&wgpu::Texture, u8, [f32; 4])>| match s {
            Some((texture, level, decode)) => (
                rows_f32(upload::layout_affine(
                    texture,
                    upload::level_affine(
                        &self.flat_level_grid(grid, level),
                        upload::texture_dims(texture),
                    ),
                )),
                decode,
                1u32,
            ),
            None => ([[0.0; 4]; 3], [0.0; 4], 0),
        };
        let (peak, peak_q, has_peak) = stat(peak);
        let (vs, vs_q, has_vs) = stat(vs);
        DisplayU {
            mode: [kind_id(state.display.kind), scale_id(wave.scale), 0, lut_row(spec.lut)],
            flags: [has_peak, has_vs * u32::from(has_vs_range), 0, 0],
            norm: norm_params(wave.vmax, wave.decades),
            surface_norm: norm_params(surface.vmax, surface.decades),
            vsn: [0.0, 0.0, vs_lo as f32, vs_inv_span as f32],
            peak,
            peak_q,
            vs,
            vs_q,
        }
    }

    /// The level grid of grid `grid` at `level` in the flat scene space.
    pub(crate) fn flat_level_grid(&self, grid: u8, level: u8) -> NodeGrid {
        self.scene.grids[usize::from(grid)].flat_level(&self.scene.grid, level)
    }

    /// A line from `a` to `b` (world km, flat) as drawn: subdivided on the mesh
    /// lattice and displaced by the relief; the two ends without relief.
    fn line_points(&self, a: DVec3, b: DVec3) -> Vec<DVec3> {
        match &self.topo {
            Some(t) => t.displace_segment(a, b),
            None => vec![a, b],
        }
    }

    /// The relief mesh step (level-0 cells per horizontal mesh cell) a view would
    /// draw with, and the base step; `None` without relief.
    pub fn relief_mesh_step(
        &self,
        camera: &crate::camera::Camera,
        size: [u32; 2],
    ) -> Option<(u32, u32)> {
        self.topo.as_ref().map(|t| (t.step_for_view(camera, size), t.step))
    }

    /// The context a view draws: the draped, clipped polylines of each visible
    /// line kind (see [`context::draped_lines`]) and the visible places' marker positions.
    /// On a relief drawn with a mesh coarser than its elevation level the lines follow the
    /// mesh lattice of the top face. Empty without context, or with the block's top cut.
    pub fn context_draw_lists(&self, view: &FrameView) -> ContextDrawLists {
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
            let step = t.step_for_view(&state.camera, size);
            let g = &scene.grid;
            max_seg = g.h_m[0].min(g.h_m[1]) / 1000.0;
            if step > t.step {
                // The top quad shrunk to the block (corner and edges clamped).
                let mut q = geom::axis_quad(g, Axis::Z, 0);
                if let Some(b) = view.block {
                    q = q.clipped(b);
                }
                let (a, b) = (q.corner, q.corner + q.edge_x + q.edge_y);
                ground.lattice = Some(context::Lattice {
                    x: (a.x.min(b.x), a.x.max(b.x), t.segments_for(0, b.x - a.x, step)),
                    y: (a.y.min(b.y), a.y.max(b.y), t.segments_for(1, b.y - a.y, step)),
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

    /// The slice-pass bind group of a resolved piece and its vertex count: its texture,
    /// slab blend partner and, with relief, a displaced height-field mesh.
    fn piece_group<'t>(
        &self,
        device: &wgpu::Device,
        p: &DrawPiece,
        shade: f32,
        textures: &dyn Fn(&DataKey) -> Option<&'t GpuTex>,
    ) -> (wgpu::BindGroup, u32) {
        let source = |k: &DataKey| textures(k).and_then(|t| self.wave_source(t));
        let decode = |c: Companding| {
            let [a, b, max_code, _] = c.shader_params();
            [a, b, max_code, 1.0]
        };
        let (layer, opacity) = match (p.surface, p.layer) {
            (true, _) | (false, SliceLayer::Wave) => (0u32, 0.0f32),
            (false, SliceLayer::Vs) => (1, 0.0),
            (false, SliceLayer::WaveOverVs { wave_opacity }) => (2, wave_opacity),
            (false, SliceLayer::Relief) => (3, 0.0),
        };
        let src = p.tex.as_ref().and_then(source);
        let mut u = SliceU {
            origin_km: v4(p.quad.corner),
            axis_x_km: v4(p.quad.edge_x),
            axis_y_km: v4(p.quad.edge_y),
            clip_lo: [-1e30, -1e30, -1e30, 0.0],
            clip_hi: [1e30, 1e30, 1e30, 0.0],
            flags: [layer, u32::from(p.surface), u32::from(src.is_some()), 0],
            extra: [opacity, 0.0, 0.0, 0.0],
            ..Zeroable::zeroed()
        };
        if let Some((m, c, _)) = &src {
            (u.src, u.q) = (rows_f32(*m), decode(*c));
        }
        let mut blend_texture = None;
        // The partner is a wave texture, or (peak map) a peak static of the key's grid.
        let partner = |k: &DataKey| match textures(k) {
            Some(GpuTex::Static { texture, level, decode }) => {
                let lg = self.flat_level_grid(k.grid, *level);
                let m = upload::level_affine(&lg, upload::texture_dims(texture));
                Some((rows_f32(upload::layout_affine(texture, m)), *decode, texture.clone()))
            }
            _ => source(k).map(|(m, c, t)| (rows_f32(m), decode(c), t)),
        };
        if let Some((k, zz, primary_l0)) = &p.blend
            && let Some((r, q, t)) = partner(k)
        {
            let l0 = if *primary_l0 { 1.0 } else { 0.0 };
            u.blend = [r[0], r[1], r[2], q, [zz[0] as f32, zz[1] as f32, 1.0, l0]];
            blend_texture = Some(t);
        }
        let mut cells = 1;
        if let Some(t) = &self.topo {
            let m = t.mesh(&p.quad, p.axis, shade);
            u.mesh = [m.segments[0], m.segments[1], m.flags, 0];
            u.lat_axes = m.axes;
            u.lat_ab = m.ab;
            u.lat_fixed = [m.fixed, 0.0, 0.0, 0.0];
            u.topo = t.rows(shade);
            cells = m.segments[0] * m.segments[1];
        }
        let buf = buffer(device, "svs slice", bytemuck::bytes_of(&u), wgpu::BufferUsages::UNIFORM);
        let tex = src.map(|s| texture_view(&s.2));
        let blend = blend_texture.map(|t| texture_view(&t));
        let (elevation, profile) = self
            .topo
            .as_ref()
            .map_or((&self.dummy_r32, &self.dummy_r32), |t| (&t.elevation, &t.profile));
        use wgpu::BindingResource::TextureView as T;
        let group = bind_group(
            device,
            "svs slice",
            &self.slice_layout,
            [
                buf.as_entire_binding(),
                T(tex.as_ref().unwrap_or(&self.dummy_view)),
                T(elevation),
                T(profile),
                T(blend.as_ref().unwrap_or(&self.dummy_view)),
            ],
        );
        (group, 6 * cells)
    }

    /// Draws the scene (passes 1–7) into `target`: the resolved pieces in order, each
    /// sampling the textures its keys name in `textures` (a missing key draws as absent),
    /// then rupture, lines and markers. Overlays (pass 8) are painted by the caller through
    /// [`overlay`].
    pub fn draw<'t>(
        &self,
        gpu: &GpuContext,
        target: &RenderTarget,
        view: &FrameView,
        list: &DrawList,
        textures: &dyn Fn(&DataKey) -> Option<&'t GpuTex>,
    ) {
        let device = &gpu.device;
        let state = view.state;
        let camera = &state.camera;
        let size = [view.size[0].max(1), view.size[1].max(1)];
        let m = camera.matrices(size);
        let frame_u = FrameU {
            view_proj: m.view_proj.to_cols_array_2d().map(|c| c.map(|x| x as f32)),
            eye_km: v4(m.eye_km),
            viewport: [size[0] as f32, size[1] as f32, 1.0 / size[0] as f32, 1.0 / size[1] as f32],
            params: [
                camera.exaggeration() as f32,
                state.time_s as f32,
                ((state.time_s - self.slip_t0_dt.0) / self.slip_t0_dt.1) as f32,
                LINE_DEPTH_PULL,
            ],
        };
        let uniform =
            |label, bytes: &[u8]| buffer(device, label, bytes, wgpu::BufferUsages::UNIFORM);
        let frame_buf = uniform("svs frame", bytemuck::bytes_of(&frame_u));
        let static_of = |k: Option<DataKey>| match k.and_then(|k| textures(&k)) {
            Some(GpuTex::Static { texture, level, decode }) => Some((texture, *level, *decode)),
            _ => None,
        };
        use wgpu::BindingResource::TextureView as T;
        // Group 0 of one statics choice: the frame, its display uniform (its statics'
        // affines on its grid) and its static textures.
        let make_group0 = |s: &GroupStatics| {
            let (peak, vs) = (static_of(s.peak), static_of(s.vs));
            let display_u = self.display_uniform_of(state, peak, vs, s.grid);
            let display_buf = uniform("svs display", bytemuck::bytes_of(&display_u));
            let (peak_v, vs_v) = (peak.map(|t| texture_view(t.0)), vs.map(|t| texture_view(t.0)));
            bind_group(
                device,
                "svs group 0",
                &self.group0_layout,
                [
                    frame_buf.as_entire_binding(),
                    display_buf.as_entire_binding(),
                    T(&self.lut_view),
                    wgpu::BindingResource::Sampler(&self.sampler),
                    T(peak_v.as_ref().unwrap_or(&self.dummy_view)),
                    T(vs_v.as_ref().unwrap_or(&self.dummy_view)),
                ],
            )
        };
        // One group per distinct statics choice of the pieces, the base's first.
        let mut groups = vec![(list.base, make_group0(&list.base))];
        for p in &list.pieces {
            if !groups.iter().any(|g| g.0 == p.statics) {
                groups.push((p.statics, make_group0(&p.statics)));
            }
        }

        // The relief mesh resolution of this frame, from the screen.
        if let Some(t) = &self.topo {
            t.set_frame_step(camera, size);
        }
        let mut lines: Vec<LineVertex> = Vec::new();
        // A line from `a` to `b` as drawn ([`Self::line_points`]).
        let mut segment = |a: DVec3, b: DVec3, colour: [u8; 3]| {
            for v in self.line_points(a, b).windows(2).flatten() {
                lines.push(LineVertex { pos: v.as_vec3().to_array(), colour: rgba(colour) });
            }
        };
        let shade = state.display.relief_shading;
        let pieces: Vec<_> = (list.pieces.iter())
            .map(|p| {
                // Slice outlines are always drawn (Layers has no switch for them).
                if let Some(o) = p.outline {
                    for k in 0..4 {
                        segment(o[k], o[(k + 1) % 4], OUTLINE_RGB);
                    }
                }
                self.piece_group(device, p, shade, textures)
            })
            .collect();
        // With block faces (clipped draws) the box is the cut block's box, the faces'
        // clip, so outline and faces agree in extent at any exaggeration and no edge of
        // the uncut domain floats in front of a cut face; otherwise the cell box.
        let (lo, hi) = match view.block {
            Some([a, b]) => (DVec3::from_array(a), DVec3::from_array(b)),
            None => geom::cell_box_km(&self.scene.grid),
        };
        if state.layers.domain_box {
            // With relief the top edges follow the ground (the bottom stays flat).
            for e in geom::box_edges(lo, hi) {
                segment(e[0], e[1], BOX_RGB);
            }
        }
        // Light outlines of each grid's depth range, so the stack is visible.
        if state.layers.grid_outlines && self.scene.multi_grid() {
            let grid = &self.scene.grid;
            let parts = self.scene.parts();
            for part in parts.iter().filter(|p| p.k_range[0].is_finite()) {
                // Only grid interfaces (not slab boundaries): the first part of each grid.
                if parts.iter().any(|q| q.grid == part.grid && q.k_range[0] < part.k_range[0]) {
                    continue;
                }
                let z = grid.z_km(part.k_range[0]);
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
                    segment(c[e], c[(e + 1) % 4], GRID_OUTLINE_RGB);
                }
            }
        }
        let line_buf = vertex_buffer(device, "svs lines", &lines);

        // Rupture.
        let slip_max = state.display.slip_max_m.unwrap_or(self.slip_max_m);
        let inv_slip_max = slip_normaliser(slip_max).map_or(1.0, |n| 1.0 / n.vmax) as f32;
        let rupture_groups: Vec<wgpu::BindGroup> = (self.segments.iter())
            .filter(|_| state.layers.rupture)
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
                let resources = [
                    buf.as_entire_binding(),
                    s.slip.as_entire_binding(),
                    s.onset.as_entire_binding(),
                ];
                bind_group(device, "svs rupture", &self.rupture_layout, resources)
            })
            .collect();

        // Markers.
        let mut markers: Vec<MarkerInstance> = Vec::new();
        let marker = |p: [f64; 3], c: [u8; 3], size: f32, shape: u32| MarkerInstance {
            pos: p.map(|x| x as f32),
            colour: rgba(c),
            size_px: size,
            shape,
        };
        if state.layers.hypocentre
            && let Some(h) = self.hypocentre_km
        {
            markers.push(marker(h, HYPOCENTRE_RGB, HYPOCENTRE_PX, 1));
        }
        // Context places (normal style only: hidden ones are not drawn) and lines.
        let n_occludable = markers.len() as u32;
        let ctx_lists = self.context_draw_lists(view);
        for (kind, p) in &ctx_lists.places {
            markers.push(match kind {
                svs_store::PlaceKind::Town => marker(*p, context::TOWN_RGB, context::TOWN_PX, 0),
                svs_store::PlaceKind::Station => {
                    marker(*p, context::STATION_RGB, context::STATION_PX, 3)
                }
            });
        }
        let mut wide: Vec<WideSegment> = Vec::new();
        for (kind, pieces) in &ctx_lists.lines {
            let style = context::line_style(*kind);
            let passes = style.casing.into_iter().chain([(style.rgba, style.width_px)]);
            for (colour, width_px) in passes {
                for s in pieces.iter().flat_map(|p| p.windows(2)) {
                    let (a, b) = (s[0].as_vec3().to_array(), s[1].as_vec3().to_array());
                    wide.push(WideSegment { a, b, colour, width_px });
                }
            }
        }
        let wide_buf = vertex_buffer(device, "svs context lines", &wide);
        let marker_buf = vertex_buffer(device, "svs markers", &markers);

        let color_view = texture_view(&target.color);
        let depth_view = texture_view(&target.depth);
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
            pass.set_bind_group(0, &groups[0].1, &[]);

            pass.set_pipeline(&self.slice_pipeline);
            let mut bound = 0;
            for (p, (g, n)) in list.pieces.iter().zip(&pieces) {
                let want = groups.iter().position(|q| q.0 == p.statics).expect("a group");
                if want != bound {
                    pass.set_bind_group(0, &groups[want].1, &[]);
                    bound = want;
                }
                pass.set_bind_group(1, g, &[]);
                pass.draw(0..*n, 0..1);
            }
            if bound != 0 {
                pass.set_bind_group(0, &groups[0].1, &[]);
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
            let isochrones = self.isochrones.as_ref().filter(|_| state.layers.isochrones);
            for (buf, n) in isochrones.into_iter().chain(&line_buf) {
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..*n, 0..1);
            }

            if let Some((buf, n)) = &wide_buf {
                pass.set_pipeline(&self.wide_pipeline);
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.draw(0..6, 0..*n);
            }

            if let Some((buf, n)) = &marker_buf {
                // Occluded parts first (depth Greater, no write), then the
                // normal style where the marker is in front.
                pass.set_vertex_buffer(0, buf.slice(..));
                pass.set_pipeline(&self.marker_behind_pipeline);
                pass.draw(0..6, 0..n_occludable);
                pass.set_pipeline(&self.marker_pipeline);
                pass.draw(0..6, 0..*n);
            }
        }
        gpu.queue.submit([enc.finish()]);
    }
}

// ---------------------------------------------------------------------------------------
// pieces
// ---------------------------------------------------------------------------------------

/// Where a texture sits in the scene: what its affine is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexPlace {
    /// A grid's whole volume at a level.
    Volume {
        /// Grid.
        grid: u8,
        /// Level.
        level: u8,
    },
    /// An axis plane of a grid at a level, possibly cropped.
    Plane {
        /// Grid.
        grid: u8,
        /// Level.
        level: u8,
        /// Normal axis.
        axis: Axis,
        /// Node index at the level.
        index: u32,
        /// Level (i, j) of the first texel (the normal's entry 0).
        offset: [u32; 2],
    },
    /// A surface frame at a level, possibly cropped.
    Surface {
        /// Level.
        level: u8,
        /// Level (i, j) of the first texel.
        offset: [u32; 2],
    },
}

/// A resident texture (cheap clones of wgpu handles), built by [`GpuTex::wave`] or
/// [`GpuTex::field`].
#[derive(Debug, Clone)]
pub enum GpuTex {
    /// Wavefield codes: a volume, plane or surface frame.
    Wave {
        /// The codes (3D, extent 1 along a plane's normal; see [`upload`]).
        texture: wgpu::Texture,
        /// The dataset's companding.
        companding: Companding,
        /// Where it sits.
        place: TexPlace,
    },
    /// A static field (peak codes, f16 Vs) of one grid.
    Static {
        /// The 3D texture.
        texture: wgpu::Texture,
        /// Its level on its grid.
        level: u8,
        /// Shader decode vector ([`upload::decode_params`]).
        decode: [f32; 4],
    },
}

impl GpuTex {
    /// Uploads a wavefield frame (codes) placed at `place`.
    pub fn wave(
        gpu: &GpuContext,
        place: TexPlace,
        t: &svs_store::TexFrame,
    ) -> Result<Self, String> {
        let companding =
            t.buf.companding().ok_or("wavefield textures take companded codes, not f16")?;
        let texture = upload::texture_3d(gpu, &format!("svs {place:?}"), t.dims, &t.buf)?;
        Ok(GpuTex::Wave { texture, companding, place })
    }

    /// Uploads a static field of `level`.
    pub fn field(gpu: &GpuContext, level: u8, t: &svs_store::TexFrame) -> Result<Self, String> {
        let texture = upload::texture_3d(gpu, &format!("svs static L{level}"), t.dims, &t.buf)?;
        Ok(GpuTex::Static { texture, level, decode: upload::decode_params(&t.buf) })
    }

    /// The texture.
    pub(crate) fn texture(&self) -> &wgpu::Texture {
        match self {
            GpuTex::Wave { texture, .. } | GpuTex::Static { texture, .. } => texture,
        }
    }

    /// Bytes on the GPU.
    pub(crate) fn bytes(&self) -> u64 {
        let t = self.texture();
        let s = t.size();
        let texel = if t.format() == WAVE_FORMAT_F16 { 2 } else { 1 };
        u64::from(s.width) * u64::from(s.height) * u64::from(s.depth_or_array_layers) * texel
    }
}

/// The statics (bind group 0) a piece samples: grid `grid`'s affine for the Vs and peak
/// textures named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupStatics {
    /// The grid the statics' affines are built on.
    pub(crate) grid: u8,
    /// Vs (a grid's coarsest Vs, or the stored surface Vs).
    pub vs: Option<DataKey>,
    /// Peak.
    pub(crate) peak: Option<DataKey>,
}

/// One resolved piece as the renderer draws it; `K` is the engine's texture key.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawPiece {
    /// Normal axis.
    pub(crate) axis: Axis,
    /// The quad (flat km).
    pub quad: geom::Quad,
    /// Layer.
    pub(crate) layer: SliceLayer,
    /// The top face from the surface pyramid.
    pub(crate) surface: bool,
    /// Its statics.
    pub statics: GroupStatics,
    /// The texture sampled (`None`: none).
    pub tex: Option<DataKey>,
    /// Slab blend: partner texture, z (km) and whether this piece samples level 0.
    pub blend: Option<(DataKey, [f64; 2], bool)>,
    /// The plane's outline, on its first piece.
    pub outline: Option<[DVec3; 4]>,
}

/// What a frame draws: the pieces in order and the statics of everything else.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawList {
    /// Pieces, in draw order (coplanar draws: the first wins).
    pub pieces: Vec<DrawPiece>,
    /// Group 0 outside the pieces (grid 0's statics).
    pub base: GroupStatics,
}

impl Renderer {
    /// The affine, companding and texture of a wave texture.
    fn wave_source(&self, t: &GpuTex) -> Option<([[f64; 4]; 3], Companding, wgpu::Texture)> {
        let GpuTex::Wave { texture, companding, place } = t else { return None };
        let dims = upload::texture_dims(texture);
        let m = match *place {
            TexPlace::Volume { grid, level } => {
                upload::level_affine(&self.flat_level_grid(grid, level), dims)
            }
            TexPlace::Plane { grid, level, axis, index, offset } => {
                let lg = self.flat_level_grid(grid, level);
                upload::plane_affine(&shifted(&lg, offset), axis, index as usize, dims)
            }
            TexPlace::Surface { level, offset } => {
                // The surface level's grid: the volume level's factors with fk = 1.
                let [fi, fj, _] = (self.scene.levels.get(usize::from(level)))
                    .map_or([1u32 << level.min(31); 3], |l| l.factors);
                let g = self.scene.grid.level_grid([fi, fj, 1]);
                upload::plane_affine(&shifted(&g, offset), Axis::Z, 0, dims)
            }
        };
        Some((upload::layout_affine(texture, m), *companding, texture.clone()))
    }
}
