// Line lists (§15.1 steps 5–6): isochrones, domain box, slice outlines. Pulled towards the
// camera by `frame.params.w` in NDC depth so lines lying on a slice's edge win the depth
// test (Vulkan's depth bias does not apply to line primitives).

// Fraction of a vertex's distance to the eye by which perspective lines are pulled.
const LINE_RAY_PULL: f32 = 0.002;

struct LIn {
    @location(0) pos: vec3<f32>,
    @location(1) colour: vec4<f32>,
};

struct LOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) rgb: vec3<f32>,
};

@vertex
fn vs_line(in: LIn) -> LOut {
    var c = to_clip(in.pos);
    let w_row = vec3<f32>(frame.view_proj[0][3], frame.view_proj[1][3], frame.view_proj[2][3]);
    if (dot(w_row, w_row) > 0.0) {
        // WP-MG3: perspective. Slide the vertex along its ray towards the eye by
        // LINE_RAY_PULL of its distance: the same pixel, but in front of the relief
        // meshes it lies on, whose triangles bulge by more than a constant NDC pull
        // (box edges vanished behind the lower pieces of cut views).
        let q = vec3<f32>(in.pos.x, in.pos.y, in.pos.z * frame.params.x);
        let r = q + (frame.eye_km.xyz - q) * LINE_RAY_PULL;
        c = frame.view_proj * vec4<f32>(r, 1.0);
    }
    c.z = c.z - frame.params.w * c.w;
    var o: LOut;
    o.pos = c;
    o.rgb = in.colour.rgb;
    return o;
}

@fragment
fn fs_line(in: LOut) -> @location(0) vec4<f32> {
    return vec4<f32>(in.rgb, 1.0);
}
