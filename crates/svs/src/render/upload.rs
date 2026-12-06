//! Texture uploads and the world-to-texture mapping.
//!
//! Every wavefield, plane, surface and static texture is a 3D texture in the store's
//! `[i][j][k]` order (k fastest): width nk, height nj, depth ni, so a `TexFrame`'s buffer
//! uploads with no transpose. A plane (at any pyramid level) is the same with its normal's
//! extent 1.
//!
//! makes L0 planes 2D textures. They are 3D textures of extent 1 along the
//! normal here, so planes, the surface frame and volumes share one upload path, one
//! affine formula and one shader path (linear filtering across an extent of 1 with
//! clamp-to-edge returns the single texel). Memory and bandwidth are identical.
//!
//! The data arrive as svs-store's [`TexBuf`]. Wavefield textures are `R8Unorm` companded
//! codes ([`TexBuf::Codes`]) with their [`Companding`]; static fields may be f16.

use crate::render::{WAVE_FORMAT_F16, WAVE_FORMAT_U8};
use svs_store::{Axis, NodeGrid, TexBuf};

fn format_of(data: &TexBuf) -> wgpu::TextureFormat {
    match data {
        TexBuf::Codes { .. } => WAVE_FORMAT_U8,
        TexBuf::F16(_) => WAVE_FORMAT_F16,
    }
}

fn bytes_of(data: &TexBuf) -> &[u8] {
    match data {
        TexBuf::Codes { data, .. } => data,
        TexBuf::F16(v) => bytemuck::cast_slice(v),
    }
}

/// The shader's decode vector of a buffer (the WGSL `decode`): `[a, c, max_code, 1]` for
/// codes, so that value = exp(a·u + c) for an `R8Unorm` sample u = q/max_code
/// ([`Companding::shader_params`]); `[0, 0, 0, 0]` (identity) for f16.
pub(crate) fn decode_params(data: &TexBuf) -> [f32; 4] {
    match data {
        TexBuf::Codes { companding, .. } => {
            let [a, c, m, _] = companding.shader_params();
            [a, c, m, 1.0]
        }
        TexBuf::F16(_) => [0.0; 4],
    }
}

/// Whether a block is stored in the "ij" layout: a block one node deep in k (a
/// surface frame, a depth plane, a surface static) with more than one i row is uploaded as
/// width = nj, height = ni, depth 1 instead of width = nk = 1, height = nj, depth = ni. The
/// usual layout put a one-texel-wide image in each of ni slices, which the NVIDIA driver
/// pads per row: a 3261 × 1541 surface took hundreds of MB of VRAM and ran the device out
/// of memory at production scale. Such textures carry `COPY_SRC` as the marker
/// [`texture_dims`] and [`layout_affine`] read.
fn ij_layout(dims: [usize; 3]) -> bool {
    dims[2] == 1 && dims[0] > 1
}

const IJ_MARKER: wgpu::TextureUsages = wgpu::TextureUsages::COPY_SRC;

fn extent(dims: [usize; 3]) -> wgpu::Extent3d {
    if ij_layout(dims) {
        return wgpu::Extent3d {
            width: dims[1] as u32,
            height: dims[0] as u32,
            depth_or_array_layers: 1,
        };
    }
    wgpu::Extent3d {
        width: dims[2] as u32,
        height: dims[1] as u32,
        depth_or_array_layers: dims[0] as u32,
    }
}

fn check(gpu: &crate::render::GpuContext, dims: [usize; 3], data: &TexBuf) -> Result<(), String> {
    let limit = gpu.device.limits().max_texture_dimension_3d;
    if dims.iter().any(|&n| n == 0 || n > limit as usize) {
        return Err(format!("texture dims {dims:?} outside 1..={limit}"));
    }
    let want: usize = dims.iter().product();
    if data.len() != want {
        return Err(format!("texture data has {} values, dims {dims:?} need {want}", data.len()));
    }
    Ok(())
}

/// Creates a 3D texture (`TEXTURE_BINDING | COPY_DST`) and writes `data` into it.
pub fn texture_3d(
    gpu: &crate::render::GpuContext,
    label: &str,
    dims: [usize; 3],
    data: &TexBuf,
) -> Result<wgpu::Texture, String> {
    check(gpu, dims, data)?;
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent(dims),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: format_of(data),
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | if ij_layout(dims) { IJ_MARKER } else { wgpu::TextureUsages::empty() },
        view_formats: &[],
    });
    write(gpu, &tex, dims, data);
    Ok(tex)
}

fn write(gpu: &crate::render::GpuContext, tex: &wgpu::Texture, dims: [usize; 3], data: &TexBuf) {
    let bpp = format_of(data).block_copy_size(None).unwrap_or(1) as usize;
    gpu.queue.write_texture(
        tex.as_image_copy(),
        bytes_of(data),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            // The ij layout is the same bytes ([i][j], k = 1) seen as rows of j.
            bytes_per_row: Some((if ij_layout(dims) { dims[1] } else { dims[2] } * bpp) as u32),
            rows_per_image: Some(if ij_layout(dims) { dims[0] } else { dims[1] } as u32),
        },
        extent(dims),
    );
}

/// `[ni, nj, nk]` of a 3D texture made by this module.
pub(crate) fn texture_dims(t: &wgpu::Texture) -> [usize; 3] {
    let s = t.size();
    if t.usage().contains(IJ_MARKER) {
        return [s.height as usize, s.width as usize, 1];
    }
    [s.depth_or_array_layers as usize, s.height as usize, s.width as usize]
}

/// An affine from [`tex_from_world`] (rows u ↔ k, v ↔ j, w ↔ i) for `t`'s layout:
/// rows (j, i, k) for an ij-layout texture, unchanged otherwise.
pub(crate) fn layout_affine(t: &wgpu::Texture, m: [[f64; 4]; 3]) -> [[f64; 4]; 3] {
    if t.usage().contains(IJ_MARKER) { [m[1], m[2], m[0]] } else { m }
}

/// The affine for a node block with node (0, 0, 0) at SW4 `origin_m`, spacing `h_m`
/// per axis and `dims` nodes: rows (u ↔ k, v ↔ j, w ↔ i), each `[a_X, a_Y, a_Z, b]` with
/// coordinate = a · (X, Y, Z) + b for world km. Evaluated in f64; node centres fall on
/// texel centres.
pub fn tex_from_world(origin_m: [f64; 3], h_m: [f64; 3], dims: [usize; 3]) -> [[f64; 4]; 3] {
    let [x0, y0, z0] = origin_m;
    let [hi, hj, hk] = h_m;
    let [ni, nj, nk] = dims.map(|n| n as f64);
    [
        // u = ((−1000 Z − z0)/h_k + 0.5)/nk
        [0.0, 0.0, -1000.0 / (hk * nk), (0.5 - z0 / hk) / nk],
        // v = ((1000 X − y0)/h_j + 0.5)/nj
        [1000.0 / (hj * nj), 0.0, 0.0, (0.5 - y0 / hj) / nj],
        // w = ((1000 Y − x0)/h_i + 0.5)/ni
        [0.0, 1000.0 / (hi * ni), 0.0, (0.5 - x0 / hi) / ni],
    ]
}

/// The affine of a level's whole volume; `level_grid` is `grid.level_grid(factors)`
/// ( origin + (f − 1)·h/2, spacing f·h per axis).
pub(crate) fn level_affine(level_grid: &NodeGrid, dims: [usize; 3]) -> [[f64; 4]; 3] {
    tex_from_world(level_grid.origin_m, level_grid.h_m, dims)
}

/// The affine of the plane normal to `axis` at level index `index` of `level_grid`, for a
/// texture of `dims` (extent 1 along the normal; a slab's level-0 plane has fewer layers
/// than the level grid, starting at the grid's first).
pub(crate) fn plane_affine(
    level_grid: &NodeGrid,
    axis: Axis,
    index: usize,
    dims: [usize; 3],
) -> [[f64; 4]; 3] {
    let a = axis.index();
    let mut origin = level_grid.origin_m;
    origin[a] += index as f64 * level_grid.h_m[a];
    tex_from_world(origin, level_grid.h_m, dims)
}
