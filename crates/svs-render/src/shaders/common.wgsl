// Shared declarations of every svs pipeline (DESIGN.md §15.3). Group 0 is bound once per
// draw call with the same layout in every pipeline; each shader uses what it needs.
//
// R4 departures from §15.3's sketch (same content, regrouped): affines are three vec4
// rows (WGSL's mat3x4 is 3 columns, not 3 rows); the decode parameters and the wavefield
// affine travel with the texture they belong to (a slice may sample the volume, a plane
// texture or the surface frame, each with its own level and companding), so they sit in
// the per-slice group, not in `Display`/`Level`; `wave_opacity` is per slice
// (`SliceLayer::WaveOverVs` carries it).
//
// R9 (§24.2, §26): the wavefield is one scalar, `mag`, stored as 8-bit log codes in
// R8Unorm textures. A decode vector q = (a, c, max_code, 1) gives v = exp(a·u + c) for a
// sample u = code/max_code (`Companding::shader_params`); q.w = 0 means an f16 texture
// read as is (Vs, mask). Display kinds: 0 mag, 1 peak_mag; all unsigned.

struct Frame {
    view_proj: mat4x4<f32>,   // exaggerated world km -> clip
    eye_km: vec4<f32>,        // exaggerated frame
    viewport: vec4<f32>,      // width, height, 1/width, 1/height (px)
    params: vec4<f32>,        // vertical exaggeration, time_s, slip frame, line depth pull
};

struct Display {
    mode: vec4<u32>,          // kind (0 mag, 1 peak_mag), scale (0 linear, 1 log, 2 asinh), -, LUT row
    flags: vec4<u32>,         // has peak, has Vs, has mask, -
    norm: vec4<f32>,          // 1/vmax, 1/v0, 1/asinh(vmax/v0), log10(2)/decades
    surface_norm: vec4<f32>,  // the same with surface_vmax
    vsn: vec4<f32>,           // -, -, log10(Vs p1), 1/log10(p99/p1)
    peak_r0: vec4<f32>, peak_r1: vec4<f32>, peak_r2: vec4<f32>, peak_q: vec4<f32>,
    vs_r0: vec4<f32>, vs_r1: vec4<f32>, vs_r2: vec4<f32>, vs_q: vec4<f32>,
    mask_r0: vec4<f32>, mask_r1: vec4<f32>, mask_r2: vec4<f32>, mask_q: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<uniform> disp: Display;
@group(0) @binding(2) var lut: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var peak_tex: texture_3d<f32>;
@group(0) @binding(5) var vs_tex: texture_3d<f32>;
@group(0) @binding(6) var mask_tex: texture_3d<f32>;

// colour.MASKED_RGB = (90, 90, 90).
const MASKED: vec3<f32> = vec3<f32>(0.35294117647058826, 0.35294117647058826, 0.35294117647058826);
const LOG10_2: f32 = 0.30102999566398120;

fn to_clip(p: vec3<f32>) -> vec4<f32> {
    return frame.view_proj * vec4<f32>(p.x, p.y, p.z * frame.params.x, 1.0);
}

// NaN or ±inf, by bits: comparisons with NaN may be folded away by a driver.
fn non_finite(x: f32) -> bool {
    return (bitcast<u32>(x) & 0x7fffffffu) >= 0x7f800000u;
}

// LUT rows (`lut_row`): magnitude, vs, slip.
const LUT_VS: u32 = 1u;
const LUT_SLIP: u32 = 2u;

// LUT entry floor(s·255 + 0.5) of row `row` (§15.1: textureLoad, bytes unchanged).
fn lut_rgb(row: u32, s: f32) -> vec3<f32> {
    let i = i32(floor(clamp(s, 0.0, 1.0) * 255.0 + 0.5));
    return textureLoad(lut, vec2<i32>(i, i32(row)), 0).rgb;
}

// §15.2 affine: texture coordinate (u ↔ k, v ↔ j, w ↔ i) of a world point (true km).
fn affine(r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let h = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(r0, h), dot(r1, h), dot(r2, h));
}

// Whether the texel nearest to normalised coordinate `t` holds a NaN (or ±inf), read
// unfiltered. R4: masked nodes are NaN in f16 (§15.2), but what a linear filter returns
// next to a NaN is hardware-dependent (measured: NVIDIA flushes it to 0, lavapipe
// propagates it), so masking is decided on the nearest node, like §3's cells.
fn nearest_texel(tex: texture_3d<f32>, t: vec3<f32>) -> f32 {
    let d = vec3<i32>(textureDimensions(tex));
    let i = clamp(vec3<i32>(floor(t * vec3<f32>(d))), vec3<i32>(0), d - vec3<i32>(1));
    return textureLoad(tex, i, 0).r;
}

fn nearest_non_finite(tex: texture_3d<f32>, t: vec3<f32>) -> bool {
    return non_finite(nearest_texel(tex, t));
}

// Whether the texel nearest to `t` holds code 0 ("below the floor", §23.2) of a code
// texture (q.w = 1); decided unfiltered, like masking.
fn nearest_is_floor(tex: texture_3d<f32>, t: vec3<f32>, q: vec4<f32>) -> bool {
    return q.w != 0.0 && nearest_texel(tex, t) * q.z < 0.5;
}

// Physical value of a (filtered) sample: f16 as is, codes by the inverse companding.
// R9: linear filtering happens on the codes, i.e. on log10 of the value, not on the value
// itself. This is deliberate: the tool is display-only (§23), and interpolating codes is
// a geometric mean between nodes, which is what a log colour scale shows anyway. A
// filtered code below 1 (next to a floor node) reads as code 1, the floor value.
fn decode(raw: f32, q: vec4<f32>) -> f32 {
    if q.w == 0.0 {
        return raw;
    }
    return exp(q.x * max(raw, 1.0 / q.z) + q.y);
}

fn masked_at(p: vec3<f32>) -> bool {
    if disp.flags.z == 0u {
        return false;
    }
    let t = affine(disp.mask_r0, disp.mask_r1, disp.mask_r2, p);
    let m = decode(textureSampleLevel(mask_tex, samp, t, 0.0).r, disp.mask_q);
    return m > 0.5;
}
