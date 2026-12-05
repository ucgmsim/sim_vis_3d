//! Texture uploads and the world-to-texture mapping (DESIGN.md §15.2, revised by §24, §27).
//!
//! Every wavefield, plane, surface and static texture is a 3D texture in the store's
//! `[i][j][k]` order (k fastest): width nk, height nj, depth ni, so a `TexFrame`'s buffer
//! uploads with no transpose. A plane (at any pyramid level) is the same with its normal's
//! extent 1.
//!
//! R4: §15.2 makes L0 planes 2D textures. They are 3D textures of extent 1 along the
//! normal here, so planes, the surface frame and volumes share one upload path, one
//! affine formula and one shader path (linear filtering across an extent of 1 with
//! clamp-to-edge returns the single texel). Memory and bandwidth are identical.
//!
//! R9: the data arrive as svs-core's [`TexBuf`] (moved there from svs-store, §24.1), so
//! WP-R4's borrowed `TexData` adapter is gone. Wavefield textures are `R8Unorm` companded
//! codes ([`TexBuf::Codes`]) with their [`Companding`]; static fields may be f16.

use crate::{ResidentPlane, ResidentStatic, ResidentVolume, WAVE_FORMAT_F16, WAVE_FORMAT_U8};
use svs_core::{Axis, Companding, NodeGrid, TexBuf, TexFrame};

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
pub fn decode_params(data: &TexBuf) -> [f32; 4] {
    match data {
        TexBuf::Codes { companding, .. } => {
            let [a, c, m, _] = companding.shader_params();
            [a, c, m, 1.0]
        }
        TexBuf::F16(_) => [0.0; 4],
    }
}

/// Upload errors (all caught before wgpu sees the data).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum UploadError {
    /// Buffer length differs from the product of the dimensions.
    #[error("texture data has {got} values, dims {dims:?} need {want}")]
    Length {
        /// Dimensions `[ni, nj, nk]`.
        dims: [usize; 3],
        /// Values needed.
        want: usize,
        /// Values given.
        got: usize,
    },
    /// An extent is zero or above the device's 3D texture limit.
    #[error("texture dims {dims:?} outside 1..={limit}")]
    Dims {
        /// Dimensions `[ni, nj, nk]`.
        dims: [usize; 3],
        /// `max_texture_dimension_3d`.
        limit: u32,
    },
    /// A wavefield texture (volume, plane, surface) given f16 instead of codes.
    #[error("wavefield textures take companded codes, not f16")]
    NotCodes,
    /// Writing into an existing texture of another size or format.
    #[error("existing texture is {have:?}, data needs {want:?}")]
    Mismatch {
        /// The texture's (size, format).
        have: (wgpu::Extent3d, wgpu::TextureFormat),
        /// The data's.
        want: (wgpu::Extent3d, wgpu::TextureFormat),
    },
}

/// WP-L1: whether a block is stored in the "ij" layout: a block one node deep in k (a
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

fn check(gpu: &crate::GpuContext, dims: [usize; 3], data: &TexBuf) -> Result<(), UploadError> {
    let limit = gpu.device.limits().max_texture_dimension_3d;
    if dims.iter().any(|&n| n == 0 || n > limit as usize) {
        return Err(UploadError::Dims { dims, limit });
    }
    let want: usize = dims.iter().product();
    if data.len() != want {
        return Err(UploadError::Length { dims, want, got: data.len() });
    }
    Ok(())
}

/// Creates a 3D texture (`TEXTURE_BINDING | COPY_DST`) and writes `data` into it.
pub fn texture_3d(
    gpu: &crate::GpuContext,
    label: &str,
    dims: [usize; 3],
    data: &TexBuf,
) -> Result<wgpu::Texture, UploadError> {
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

/// Writes `data` into an existing 3D texture of the same size and format (reuse across
/// frames without reallocating).
pub fn write_texture_3d(
    gpu: &crate::GpuContext,
    texture: &wgpu::Texture,
    dims: [usize; 3],
    data: &TexBuf,
) -> Result<(), UploadError> {
    check(gpu, dims, data)?;
    let want = (extent(dims), format_of(data));
    let have = (texture.size(), texture.format());
    if texture.usage().contains(IJ_MARKER) != ij_layout(dims) {
        return Err(UploadError::Mismatch { have, want });
    }
    if have != want {
        return Err(UploadError::Mismatch { have, want });
    }
    write(gpu, texture, dims, data);
    Ok(())
}

fn write(gpu: &crate::GpuContext, tex: &wgpu::Texture, dims: [usize; 3], data: &TexBuf) {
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

/// A wavefield frame's companding, or [`UploadError::NotCodes`].
fn codes_of(t: &TexFrame) -> Result<Companding, UploadError> {
    t.buf.companding().ok_or(UploadError::NotCodes)
}

impl ResidentVolume {
    /// Uploads a volume frame of `level` (dims `[ni_L, nj_L, nk_L]`, codes), or a surface
    /// frame of the surface pyramid's `level` (dims `[ni_L, nj_L, 1]`).
    pub fn upload(
        gpu: &crate::GpuContext,
        level: u8,
        frame: u32,
        t: &TexFrame,
    ) -> Result<Self, UploadError> {
        let companding = codes_of(t)?;
        let texture = texture_3d(gpu, &format!("volume L{level} f{frame}"), t.dims, &t.buf)?;
        Ok(ResidentVolume { level, frame, texture, companding, offset: [0; 2] })
    }
}

impl ResidentPlane {
    /// Uploads a plane of `level` as read by `SceneStore::read_plane`: dims
    /// `[ni_L, nj_L, 1]` (depth), `[1, nj_L, nk_L]` (E–W) or `[ni_L, 1, nk_L]` (N–S); `index`
    /// is the level-`level` index ([`plane_index_at_level`] of the slice's level-0 index).
    pub fn upload(
        gpu: &crate::GpuContext,
        slice_id: u32,
        level: u8,
        index: u32,
        frame: u32,
        t: &TexFrame,
    ) -> Result<Self, UploadError> {
        let companding = codes_of(t)?;
        let label = format!("plane {slice_id} L{level}@{index} f{frame}");
        let texture = texture_3d(gpu, &label, t.dims, &t.buf)?;
        Ok(ResidentPlane {
            slice_id,
            level,
            index,
            frame,
            texture,
            companding,
            grid: 0,
            offset: [0; 2],
        })
    }
}

impl ResidentStatic {
    /// Uploads a static volume of `level` (peak codes, f16 Vs or mask).
    pub fn upload(gpu: &crate::GpuContext, level: u8, t: &TexFrame) -> Result<Self, UploadError> {
        let texture = texture_3d(gpu, &format!("static L{level}"), t.dims, &t.buf)?;
        Ok(ResidentStatic { level, texture, decode: decode_params(&t.buf) })
    }
}

/// `[ni, nj, nk]` of a 3D texture made by this module.
pub fn texture_dims(t: &wgpu::Texture) -> [usize; 3] {
    let s = t.size();
    if t.usage().contains(IJ_MARKER) {
        return [s.height as usize, s.width as usize, 1];
    }
    [s.depth_or_array_layers as usize, s.height as usize, s.width as usize]
}

/// WP-L1: an affine from [`tex_from_world`] (rows u ↔ k, v ↔ j, w ↔ i) for `t`'s layout:
/// rows (j, i, k) for an ij-layout texture, unchanged otherwise.
pub fn layout_affine(t: &wgpu::Texture, m: [[f64; 4]; 3]) -> [[f64; 4]; 3] {
    if t.usage().contains(IJ_MARKER) { [m[1], m[2], m[0]] } else { m }
}

/// The §15.2 affine for a node block with node (0, 0, 0) at SW4 `origin_m`, spacing `h_m`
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
/// (§27.1: origin + (f − 1)·h/2, spacing f·h per axis).
pub fn level_affine(level_grid: &NodeGrid, dims: [usize; 3]) -> [[f64; 4]; 3] {
    tex_from_world(level_grid.origin_m, level_grid.h_m, dims)
}

/// The affine of the plane normal to `axis` at level index `index` of `level_grid` (its
/// node block starts at `index` along the normal and has extent 1 there).
pub fn plane_affine(level_grid: &NodeGrid, axis: Axis, index: usize) -> [[f64; 4]; 3] {
    let a = axis.index();
    let mut origin = level_grid.origin_m;
    origin[a] += index as f64 * level_grid.h_m[a];
    let mut dims = level_grid.shape;
    dims[a] = 1;
    tex_from_world(origin, level_grid.h_m, dims)
}

/// WP-MG2: [`plane_affine`] for a plane texture of `dims` (a slab's level-0 plane has fewer
/// layers than the level grid; its layers start at the grid's first).
pub fn plane_affine_dims(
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

/// The index of the plane of `level_grid` nearest to the level-0 plane `axis` = `index0`
/// of `grid` (rounding as `plane_index`): the plane texture an axis slice at `index0`
/// uses at that level.
pub fn plane_index_at_level(
    grid: &NodeGrid,
    level_grid: &NodeGrid,
    axis: Axis,
    index0: usize,
) -> usize {
    let mut node = [0; 3];
    node[axis.index()] = index0;
    level_grid.plane_index(axis, grid.node_world_km(node).to_array()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn apply(m: &[[f64; 4]; 3], p: [f64; 3]) -> [f64; 3] {
        m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[3])
    }

    fn grid() -> NodeGrid {
        NodeGrid::isotropic(200.0, [6000.0, 6000.0, 0.0], [40, 36, 20])
    }

    #[test]
    fn node_centres_are_texel_centres_at_every_level() {
        let grid = grid();
        // The 2× pyramid and an anisotropic level (§27.1 stops an axis below 16 nodes).
        for factors in [[1, 1, 1], [2, 2, 2], [4, 4, 4], [2, 2, 1], [4, 4, 2]] {
            let g = grid.level_grid(factors);
            let m = level_affine(&g, g.shape);
            for node in [[0, 0, 0], [3, 7, 2], [g.shape[0] - 1, g.shape[1] - 1, g.shape[2] - 1]] {
                let p = g.node_world_km(node).to_array();
                let [u, v, w] = apply(&m, p);
                let want = [
                    (node[2] as f64 + 0.5) / g.shape[2] as f64,
                    (node[1] as f64 + 0.5) / g.shape[1] as f64,
                    (node[0] as f64 + 0.5) / g.shape[0] as f64,
                ];
                for (got, want) in [u, v, w].iter().zip(want) {
                    assert!((got - want).abs() < 1e-12, "{factors:?} {node:?}: {got} vs {want}");
                }
            }
        }
        // Level [2, 2, 2]'s first node sits at level-0 offset h/2: world X = (y0 + h/2)/1000.
        let g1 = grid.level_grid([2, 2, 2]);
        let m = level_affine(&g1, g1.shape);
        let [_, v, _] = apply(&m, [6.1, 6.1, -0.1]);
        assert!((v - 0.5 / 18.0).abs() < 1e-12);
    }

    #[test]
    fn plane_affine_centres_the_normal() {
        let grid = grid();
        for factors in [[1, 1, 1], [2, 2, 1], [4, 4, 2]] {
            let g = grid.level_grid(factors);
            let p = g.node_world_km([5, 3, 4]).to_array();
            for (axis, idx) in [(Axis::X, 5), (Axis::Y, 3), (Axis::Z, 4)] {
                let [u, v, w] = apply(&plane_affine(&g, axis, idx), p);
                let along = [w, v, u][axis.index()];
                assert!((along - 0.5).abs() < 1e-12, "{factors:?} {axis:?}");
            }
        }
    }

    #[test]
    fn plane_index_at_a_level() {
        let grid = grid();
        let g = grid.level_grid([4, 4, 2]);
        // Level-0 i = 12 at x0 + 2400 m; level i' = (2400 − 300)/800 = 2.625 → 3.
        assert_eq!(plane_index_at_level(&grid, &g, Axis::X, 12), 3);
        // k = 7 at 1400 m; (1400 − 100)/400 = 3.25 → 3.
        assert_eq!(plane_index_at_level(&grid, &g, Axis::Z, 7), 3);
        assert_eq!(plane_index_at_level(&grid, &grid, Axis::Y, 9), 9);
    }
}
