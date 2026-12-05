// Line lists (§15.1 steps 5–6): isochrones, domain box, slice outlines. Pulled towards the
// camera by `frame.params.w` in NDC depth so lines lying on a slice's edge win the depth
// test (Vulkan's depth bias does not apply to line primitives).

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
