// WP-CTX2: screen-space wide, anti-aliased line segments (geographic context draped on
// the ground). One instance per segment; a quad around the projected segment, widened by
// the width plus one pixel of anti-aliasing and extended by half the width at both ends
// so consecutive segments overlap at the joins. Depth-tested at the segment's points,
// pulled towards the eye by a few pixels' worth of distance so a line on the ground wins
// against the ground mesh; alpha-blended, no depth write.

struct WIn {
    @location(0) a: vec3<f32>,
    @location(1) b: vec3<f32>,
    @location(2) colour: vec4<f32>,
    @location(3) width_px: f32,
};

struct WOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) colour: vec4<f32>,
    @location(1) across: f32,                         // pixels from the centre line
    @location(2) @interpolate(flat) half_w: f32,      // half the core width (px)
};

const PULL_PX: f32 = 3.0;

fn wide_pulled_depth(p: vec3<f32>, clip: vec4<f32>) -> f32 {
    let e = vec3<f32>(p.x, p.y, p.z * frame.params.x);
    let to_eye = frame.eye_km.xyz - e;
    let dist = length(to_eye);
    if dist <= 0.0 {
        return clamp(clip.z / clip.w, 0.0, 1.0);
    }
    let d = to_eye / dist;
    var t = cross(d, vec3<f32>(0.0, 0.0, 1.0));
    if length(t) < 1e-3 {
        t = vec3<f32>(1.0, 0.0, 0.0);
    }
    t = normalize(t);
    let c1 = frame.view_proj * vec4<f32>(e + t, 1.0);
    let px_per_km = length((c1.xy / c1.w - clip.xy / clip.w) * frame.viewport.xy * 0.5);
    let pull_km = min(PULL_PX / max(px_per_km, 1e-6), 0.5 * dist);
    let c2 = frame.view_proj * vec4<f32>(e + d * pull_km, 1.0);
    return clamp(c2.z / c2.w, 0.0, 1.0);
}

@vertex
fn vs_wide(@builtin(vertex_index) vi: u32, in: WIn) -> WOut {
    // (end, side) per vertex of two triangles.
    var ends = array<f32, 6>(0.0, 1.0, 1.0, 0.0, 1.0, 0.0);
    var sides = array<f32, 6>(-1.0, -1.0, 1.0, -1.0, 1.0, 1.0);
    let at_b = ends[vi];
    let side = sides[vi];
    let ca = to_clip(in.a);
    let cb = to_clip(in.b);
    var o: WOut;
    o.colour = in.colour;
    o.half_w = 0.5 * in.width_px;
    if ca.w <= 0.0 || cb.w <= 0.0 {
        o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        o.across = 0.0;
        return o;
    }
    let half_vp = frame.viewport.xy * 0.5;
    let sa = ca.xy / ca.w * half_vp;
    let sb = cb.xy / cb.w * half_vp;
    var dir = sb - sa;
    let len = length(dir);
    if len < 1e-4 {
        dir = vec2<f32>(1.0, 0.0);
    } else {
        dir = dir / len;
    }
    let n = vec2<f32>(-dir.y, dir.x);
    let half = o.half_w + 1.0;
    let ext = 0.5 * o.half_w;
    var s: vec2<f32>;
    var clip: vec4<f32>;
    var depth: f32;
    if at_b > 0.5 {
        s = sb + dir * ext;
        clip = cb;
        depth = wide_pulled_depth(in.b, cb);
    } else {
        s = sa - dir * ext;
        clip = ca;
        depth = wide_pulled_depth(in.a, ca);
    }
    s = s + n * side * half;
    o.pos = vec4<f32>(s / half_vp * clip.w, depth * clip.w, clip.w);
    o.across = side * half;
    return o;
}

@fragment
fn fs_wide(in: WOut) -> @location(0) vec4<f32> {
    let cover = clamp(in.half_w + 0.5 - abs(in.across), 0.0, 1.0);
    if cover <= 0.0 {
        discard;
    }
    return vec4<f32>(in.colour.rgb, in.colour.a * cover);
}
