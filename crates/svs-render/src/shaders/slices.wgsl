// Slices and the free surface (§15.1 steps 2–3, §15.3): a quad per slice; each fragment
// maps its world position to a texture coordinate, samples the `mag` codes (linear, clamp
// to edge), decodes them to m/s by the inverse companding, normalises (§7, f32) and looks
// the colour up in the LUT. Oblique slices are clipped to the domain box here.

struct Slice {
    origin_km: vec4<f32>,     // quad corner
    axis_x_km: vec4<f32>,     // edge vectors
    axis_y_km: vec4<f32>,
    clip_lo: vec4<f32>,       // box clip (world km)
    clip_hi: vec4<f32>,
    src_r0: vec4<f32>,        // texture-from-world affine of the bound wavefield textures
    src_r1: vec4<f32>,
    src_r2: vec4<f32>,
    q: vec4<f32>,             // decode vector of the bound texture (see common.wgsl)
    flags: vec4<u32>,         // layer (0 wave, 1 Vs, 2 wave over Vs, 3 relief), is surface, has wave data, highlight
    extra: vec4<f32>,         // wave opacity
    // WP-TOPO (all zero for a flat store, which draws one quad exactly as before):
    mesh: vec4<u32>,          // segments along edge x, edge y, flags (TOPO_*), -
    lat_axes: vec4<u32>,      // lattice: world component along edge x, along edge y, fixed component
    lat_ab: vec4<f32>,        // lattice: min, max along edge x; min, max along edge y (km)
    lat_fixed: vec4<f32>,     // lattice: the fixed component's value (km)
    topo_o: vec4<f32>,        // grid origin x0, y0, z0 (SW4 m), mean elevation (m)
    topo_h: vec4<f32>,        // spacing h_i, h_j, h_k (m), nk
    topo_l: vec4<f32>,        // elevation level: factor, ni_L, nj_L, -
    light: vec4<f32>,         // light direction (world, unit), shading strength
    // WP-MG3: slab-bottom blend (all zero: none), see wave_colour; blend_* is the other
    // piece.s texture (level 1 for the slab piece, the slab.s level 0 for the rest).
    blend_r0: vec4<f32>,
    blend_r1: vec4<f32>,
    blend_r2: vec4<f32>,
    blend_q: vec4<f32>,
    blend_z: vec4<f32>,       // z_L (last slab layer), z_L - one coarse cell (flat km), on, primary is level 0
};

@group(1) @binding(0) var<uniform> sl: Slice;
@group(1) @binding(1) var tex_w: texture_3d<f32>;
@group(1) @binding(2) var elev_tex: texture_2d<f32>;     // R32Float, x = j, y = i (level topo_l)
@group(1) @binding(3) var profile_tex: texture_2d<f32>;  // R32Float, nk × 2: depth d(k), weight w(k)
@group(1) @binding(4) var tex_b: texture_3d<f32>;        // WP-MG3: the slab's level-0 plane

const TOPO_ON: u32 = 1u;       // displace vertices by the relief
const TOPO_SHADE: u32 = 2u;    // hill-shade fragments (depth planes and the surface)
const TOPO_LATTICE: u32 = 4u;  // axis-aligned: vertices on an exact lattice (shared edges match)
const TOPO_FLIP_U: u32 = 8u;   // lattice index along edge x runs max -> min
const TOPO_FLIP_V: u32 = 16u;
// topo.rs SHADE_AMBIENT, SHADE_SKY and RELIEF_GREY.
const SHADE_AMBIENT: f32 = 0.5;
const SHADE_SKY: f32 = 0.24;
const RELIEF_GREY: f32 = 0.62;

// Bilinear elevation (m) at fractional level-0 (i, j), clamped (topo.rs ElevationLevel::at).
fn elevation(fi: f32, fj: f32) -> f32 {
    let f = sl.topo_l.x;
    let off = (f - 1.0) * 0.5;
    let u = clamp((fi - off) / f, 0.0, sl.topo_l.y - 1.0);
    let v = clamp((fj - off) / f, 0.0, sl.topo_l.z - 1.0);
    let i0 = i32(floor(u));
    let j0 = i32(floor(v));
    let i1 = min(i0 + 1, i32(sl.topo_l.y) - 1);
    let j1 = min(j0 + 1, i32(sl.topo_l.z) - 1);
    let a = u - f32(i0);
    let b = v - f32(j0);
    let e00 = textureLoad(elev_tex, vec2<i32>(j0, i0), 0).r;
    let e01 = textureLoad(elev_tex, vec2<i32>(j1, i0), 0).r;
    let e10 = textureLoad(elev_tex, vec2<i32>(j0, i1), 0).r;
    let e11 = textureLoad(elev_tex, vec2<i32>(j1, i1), 0).r;
    let top = e00 + (e01 - e00) * b;
    let bot = e10 + (e11 - e10) * b;
    return top + (bot - top) * a;
}

// (d, w) at k (already clamped to [0, nk - 1]), linear between layers.
fn profile(k: f32) -> vec2<f32> {
    let nk = i32(sl.topo_h.w);
    let k0 = min(i32(floor(k)), nk - 1);
    let k1 = min(k0 + 1, nk - 1);
    let t = k - f32(k0);
    let a = vec2<f32>(textureLoad(profile_tex, vec2<i32>(k0, 0), 0).r,
                      textureLoad(profile_tex, vec2<i32>(k0, 1), 0).r);
    let b = vec2<f32>(textureLoad(profile_tex, vec2<i32>(k1, 0), 0).r,
                      textureLoad(profile_tex, vec2<i32>(k1, 1), 0).r);
    return a + (b - a) * t;
}

// Fractional level-0 (i, j, k) of a world point (km): i from Y, j from X, k from -Z.
fn frac_ijk(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>((p.y * 1000.0 - sl.topo_o.x) / sl.topo_h.x,
                     (p.x * 1000.0 - sl.topo_o.y) / sl.topo_h.y,
                     (-p.z * 1000.0 - sl.topo_o.z) / sl.topo_h.z);
}

// topo.rs Topography::displace_km_at: the flat index-space point moved to the model depth
// d(k) - (e - mean e) w(k), k clamped to the grid.
fn displace(p: vec3<f32>) -> vec3<f32> {
    let f = frac_ijk(p);
    let kc = clamp(f.z, 0.0, sl.topo_h.w - 1.0);
    let dw = profile(kc);
    let dz = dw.x - (elevation(f.x, f.y) - sl.topo_o.w) * dw.y;
    let nominal = sl.topo_o.z + kc * sl.topo_h.z;
    return vec3<f32>(p.x, p.y, p.z - (dz - nominal) / 1000.0);
}

// Lattice coordinate i/n between a and b, exactly b at i = n (and a at 0).
fn lattice(a: f32, b: f32, i: u32, n: u32) -> f32 {
    return select(a + (b - a) * (f32(i) / f32(n)), b, i == n);
}

// Hill-shade factor at flat point p (topo.rs Topography::shade_factor): the displayed
// surface's normal in the exaggerated frame from central differences of the elevation
// one level texel apart, scaled by w(k); exactly 1 where the ground is flat.
fn shade(p: vec3<f32>) -> vec2<f32> {
    let f = frac_ijk(p);
    let s = sl.topo_l.x;
    let w = profile(clamp(f.z, 0.0, sl.topo_h.w - 1.0)).y;
    let de_di = (elevation(f.x + s, f.y) - elevation(f.x - s, f.y)) / (2.0 * s * sl.topo_h.x);
    let de_dj = (elevation(f.x, f.y + s) - elevation(f.x, f.y - s)) / (2.0 * s * sl.topo_h.y);
    let ve = frame.params.x;
    // World X ↔ j, Y ↔ i; the surface rises by w·e.
    let n = normalize(vec3<f32>(-ve * w * de_dj, -ve * w * de_di, 1.0));
    let l = sl.light.xyz;
    let lambert = max(dot(n, l), 0.0) / l.z;
    return vec2<f32>(1.0 + sl.light.w * (1.0 - SHADE_AMBIENT) * (lambert - 1.0), lambert);
}

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_slice(@builtin(vertex_index) vi: u32) -> VOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0), vec2<f32>(0.0, 1.0));
    // WP-TOPO: a mesh of mesh.x × mesh.y cells, 6 vertices each (one cell, the plain
    // quad, for a flat store: the same 6 corners as before).
    let nu = max(sl.mesh.x, 1u);
    let nv = max(sl.mesh.y, 1u);
    let cell = vi / 6u;
    let k = corners[vi % 6u];
    let iu = cell % nu + u32(k.x);
    let iv = cell / nu + u32(k.y);
    let c = vec2<f32>((f32(cell % nu) + k.x) / f32(nu), (f32(cell / nu) + k.y) / f32(nv));
    var p = sl.origin_km.xyz + c.x * sl.axis_x_km.xyz + c.y * sl.axis_y_km.xyz;
    var shown = p;
    let fl = sl.mesh.z;
    if (fl & TOPO_ON) != 0u {
        if (fl & TOPO_LATTICE) != 0u {
            let ju = select(iu, nu - iu, (fl & TOPO_FLIP_U) != 0u);
            let jv = select(iv, nv - iv, (fl & TOPO_FLIP_V) != 0u);
            var q = vec3<f32>(0.0, 0.0, 0.0);
            q[sl.lat_axes.x] = lattice(sl.lat_ab.x, sl.lat_ab.y, ju, nu);
            q[sl.lat_axes.y] = lattice(sl.lat_ab.z, sl.lat_ab.w, jv, nv);
            q[sl.lat_axes.z] = sl.lat_fixed.x;
            p = q;
        }
        shown = displace(p);
    }
    var o: VOut;
    o.pos = to_clip(shown);
    o.world = p;
    return o;
}

// §7 normaliser in f32: s in [0, 1] (the caller has rejected non-finite v). Unsigned
// only (§26.3).
fn normalise(v: f32, n: vec4<f32>) -> f32 {
    var s: f32;
    switch disp.mode.y {
        case 0u: { s = v * n.x; }
        case 1u: {
            if v <= 0.0 {
                s = 0.0;
            } else {
                s = 1.0 + log2(v * n.x) * n.w;
            }
        }
        default: { s = asinh_f(v * n.y) * n.z; }
    }
    return clamp(s, 0.0, 1.0);
}

// asinh without the cancellation of log(x + sqrt(x² + 1)) at negative x.
fn asinh_f(x: f32) -> f32 {
    let a = abs(x);
    let r = log(a + sqrt(a * a + 1.0));
    return select(r, -r, x < 0.0);
}

// Wave colour and blend weight s; weight −1 = masked. A node of code 0 ("below the
// floor", §24.2) draws the floor colour, the LUT's s = 0 entry, with weight 0.
fn wave_colour(p: vec3<f32>) -> vec4<f32> {
    if masked_at(p) {
        return vec4<f32>(MASKED, -1.0);
    }
    let floor_colour = vec4<f32>(lut_rgb(disp.mode.w, 0.0), 0.0);
    var v: f32;
    if disp.mode.x == 1u {
        if disp.flags.x == 0u {
            return vec4<f32>(MASKED, -1.0);
        }
        let t = affine(disp.peak_r0, disp.peak_r1, disp.peak_r2, p);
        if nearest_is_floor(peak_tex, t, disp.peak_q) {
            return floor_colour;
        }
        v = decode(textureSampleLevel(peak_tex, samp, t, 0.0).r, disp.peak_q);
    } else {
        if sl.flags.z == 0u {
            return vec4<f32>(MASKED, -1.0);
        }
        let t = affine(sl.src_r0, sl.src_r1, sl.src_r2, p);
        if nearest_is_floor(tex_w, t, sl.q) {
            return floor_colour;
        }
        v = decode(textureSampleLevel(tex_w, samp, t, 0.0).r, sl.q);
        if sl.blend_z.z > 0.0 && p.z < sl.blend_z.x {
            // WP-MG3 slab bottom: log v = log v1 + w (log v0 - log v1(z_L)), v0 the slab's
            // level 0 (clamped below its last layer z_L by the sampler), v1 level 1, w
            // from 1 at z_L to 0 one coarse cell lower. Primary is v0 when blend_z.w = 1.
            let w = clamp((p.z - sl.blend_z.y) / (sl.blend_z.x - sl.blend_z.y), 0.0, 1.0);
            let pl = vec3<f32>(p.x, p.y, sl.blend_z.x);
            let tb = affine(sl.blend_r0, sl.blend_r1, sl.blend_r2, p);
            let vs = decode(textureSampleLevel(tex_b, samp, tb, 0.0).r, sl.blend_q);
            var v0 = v;
            var v1 = vs;
            var v1l: f32;
            if sl.blend_z.w > 0.5 {
                v1l = decode(textureSampleLevel(tex_b, samp, affine(sl.blend_r0, sl.blend_r1, sl.blend_r2, pl), 0.0).r, sl.blend_q);
            } else {
                v0 = vs;
                v1 = v;
                v1l = decode(textureSampleLevel(tex_w, samp, affine(sl.src_r0, sl.src_r1, sl.src_r2, pl), 0.0).r, sl.q);
            }
            if v0 > 0.0 && v1 > 0.0 && v1l > 0.0 {
                v = exp(log(v1) + w * (log(v0) - log(v1l)));
            }
        }
    }
    if non_finite(v) {
        return vec4<f32>(MASKED, -1.0);
    }
    let s = normalise(v, select(disp.norm, disp.surface_norm, sl.flags.y == 1u));
    return vec4<f32>(lut_rgb(disp.mode.w, s), s);
}

// Vs colour: log10(Vs) between log10 p1 and log10 p99 (colour.vs_normaliser), `vs` LUT.
fn vs_colour(p: vec3<f32>) -> vec3<f32> {
    if disp.flags.y == 0u {
        return MASKED;
    }
    let t = affine(disp.vs_r0, disp.vs_r1, disp.vs_r2, p);
    if nearest_non_finite(vs_tex, t) {
        return MASKED;
    }
    let v = decode(textureSampleLevel(vs_tex, samp, t, 0.0).r, disp.vs_q);
    if non_finite(v) || masked_at(p) {
        return MASKED;
    }
    var s = 0.0;
    if v > 0.0 {
        s = (log2(v) * LOG10_2 - disp.vsn.z) * disp.vsn.w;
    }
    return lut_rgb(LUT_VS, s);
}

@fragment
fn fs_slice(in: VOut) -> @location(0) vec4<f32> {
    let p = in.world;
    if any(p < sl.clip_lo.xyz) || any(p > sl.clip_hi.xyz) {
        discard;
    }
    var rgb: vec3<f32>;
    switch sl.flags.x {
        case 0u: { rgb = wave_colour(p).rgb; }
        case 1u: { rgb = vs_colour(p); }
        case 2u, default: {
            let w = wave_colour(p);
            if w.a < 0.0 {
                rgb = w.rgb;
            } else {
                rgb = mix(vs_colour(p), w.rgb, clamp(sl.extra.x * w.a, 0.0, 1.0));
            }
        }
        case 3u: { rgb = vec3<f32>(RELIEF_GREY, RELIEF_GREY, RELIEF_GREY); }
    }
    if (sl.mesh.z & TOPO_SHADE) != 0u {
        // WP-TOPO2: multiplicative shade plus an additive sky light weighted by the
        // colour's darkness, so the relief reads on near-black floor colours without
        // washing out bright ones (topo.rs Topography::shade_rgb). Strength 0: rgb as is.
        let sh = shade(p);
        let luma = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let lift = sl.light.w * SHADE_SKY * (1.0 - luma) * sh.y;
        rgb = clamp(rgb * sh.x + vec3<f32>(lift), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return vec4<f32>(rgb, 1.0);
}
