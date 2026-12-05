// Rupture mesh (§15.5): unshared quads, one flat colour per cell. Vertex 4c..4c+3 belongs
// to cell c (§6: "each occupied cell has its own 4 vertices"), so the cell index is
// vertex_index / 4. Slip so far is interpolated between slip frames here and held at the
// history's last frame; cells with onset > t are a fixed dark grey.

struct Rupture {
    params: vec4<f32>,   // first slip time, 1/frame interval, 1/slip_max, -
    counts: vec4<u32>,   // nr, Nc, -, -
};

@group(1) @binding(0) var<uniform> ru: Rupture;
@group(1) @binding(1) var<storage, read> slip: array<f32>;    // nr × Nc, row-major by frame
@group(1) @binding(2) var<storage, read> onset: array<f32>;   // Nc

// "Not yet ruptured" (60, 60, 60).
const NOT_YET: vec3<f32> = vec3<f32>(0.23529411764705882, 0.23529411764705882, 0.23529411764705882);

struct ROut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) rgb: vec3<f32>,
};

@vertex
fn vs_rupture(@builtin(vertex_index) vi: u32, @location(0) pos: vec3<f32>) -> ROut {
    let cell = vi / 4u;
    let t = frame.params.y;
    let nr = ru.counts.x;
    let nc = ru.counts.y;
    var rgb = NOT_YET;
    if onset[cell] <= t {
        let f = clamp((t - ru.params.x) * ru.params.y, 0.0, f32(nr - 1u));
        let f0 = u32(floor(f));
        let f1 = min(f0 + 1u, nr - 1u);
        let a = f - f32(f0);
        let s0 = slip[f0 * nc + cell];
        let s1 = slip[f1 * nc + cell];
        rgb = lut_rgb(LUT_SLIP, (s0 + (s1 - s0) * a) * ru.params.z);
    }
    var o: ROut;
    o.pos = to_clip(pos);
    o.rgb = rgb;
    return o;
}

@fragment
fn fs_rupture(in: ROut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.rgb, 1.0);
}
