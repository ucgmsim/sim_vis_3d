// Screen-space markers (§15.1 step 7). WP-TOPO2: depth-tested at the marker's point,
// pulled towards the eye by its radius so a marker on a surface wins; drawn twice — the
// normal style where in front (LessEqual) and an "occluded" style where behind (Greater:
// a dimmed checkerboard fill inside a full-colour outline) so hidden markers stay findable.
// Markers: hypocentre star, pick discs,
// receiver triangles. One instance per marker; a quad of the marker's pixel size (plus
// the outline) centred on the projected point; the shape is a signed distance in pixels,
// filled with the marker colour and outlined in black. No antialiasing (deterministic).

struct MIn {
    @location(0) pos: vec3<f32>,
    @location(1) colour: vec4<f32>,
    @location(2) size_px: f32,
    @location(3) shape: u32,     // 0 disc, 1 five-point star, 2 inverted triangle, 3 triangle
};

struct MOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) q: vec2<f32>,                       // pixels from the centre, y up
    @location(1) @interpolate(flat) rgb: vec3<f32>,
    @location(2) @interpolate(flat) radius: f32,
    @location(3) @interpolate(flat) shape: u32,
};

const OUTLINE_PX: f32 = 1.5;

@vertex
fn vs_marker(@builtin(vertex_index) vi: u32, in: MIn) -> MOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = corners[vi];
    let radius = 0.5 * in.size_px;
    let half = radius + OUTLINE_PX + 1.0;
    let clip = to_clip(in.pos);
    var o: MOut;
    if clip.w <= 0.0 {
        // Behind the camera: a degenerate triangle outside the clip volume.
        o.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    } else {
        let off = c * half * 2.0 * frame.viewport.zw;   // NDC per pixel = 2 / size
        o.pos = vec4<f32>(clip.xy + off * clip.w, pulled_depth(in.pos, clip, half) * clip.w, clip.w);
    }
    o.q = c * half;
    o.rgb = in.colour.rgb;
    o.radius = radius;
    o.shape = in.shape;
    return o;
}

// NDC depth of the marker: its point moved towards the eye by `half_px` pixels' worth of
// world distance (exaggerated frame), clamped into the depth range.
fn pulled_depth(p: vec3<f32>, clip: vec4<f32>, half_px: f32) -> f32 {
    let e = vec3<f32>(p.x, p.y, p.z * frame.params.x);
    let to_eye = frame.eye_km.xyz - e;
    let dist = length(to_eye);
    if dist <= 0.0 {
        return clamp(clip.z / clip.w, 0.0, 1.0);
    }
    let d = to_eye / dist;
    // A unit vector perpendicular to the view ray: its projected length gives px per km.
    var t = cross(d, vec3<f32>(0.0, 0.0, 1.0));
    if length(t) < 1e-3 {
        t = vec3<f32>(1.0, 0.0, 0.0);
    }
    t = normalize(t);
    let c1 = frame.view_proj * vec4<f32>(e + t, 1.0);
    let px_per_km = length((c1.xy / c1.w - clip.xy / clip.w) * frame.viewport.xy * 0.5);
    let pull_km = min((half_px + 1.0) / max(px_per_km, 1e-6), 0.5 * dist);
    let c2 = frame.view_proj * vec4<f32>(e + d * pull_km, 1.0);
    return clamp(c2.z / c2.w, 0.0, 1.0);
}

// Inigo Quilez's 5-point star (MIT), outer radius r, inner ratio rf; y up.
fn sd_star5(p_in: vec2<f32>, r: f32, rf: f32) -> f32 {
    let k1 = vec2<f32>(0.809016994375, -0.587785252292);
    let k2 = vec2<f32>(-k1.x, k1.y);
    var p = vec2<f32>(abs(p_in.x), p_in.y);
    p = p - 2.0 * max(dot(k1, p), 0.0) * k1;
    p = p - 2.0 * max(dot(k2, p), 0.0) * k2;
    p.x = abs(p.x);
    p.y = p.y - r;
    let ba = rf * vec2<f32>(-k1.y, k1.x) - vec2<f32>(0.0, 1.0);
    let h = clamp(dot(p, ba) / dot(ba, ba), 0.0, r);
    return length(p - ba * h) * sign(p.y * ba.x - p.x * ba.y);
}

// Inigo Quilez's equilateral triangle (MIT), circumradius-ish r, apex up.
fn sd_triangle(p_in: vec2<f32>, r: f32) -> f32 {
    let k = sqrt(3.0);
    var p = vec2<f32>(abs(p_in.x) - r, p_in.y + r / k);
    if p.x + k * p.y > 0.0 {
        p = vec2<f32>(p.x - k * p.y, -k * p.x - p.y) / 2.0;
    }
    p.x = p.x - clamp(p.x, -2.0 * r, 0.0);
    return -length(p) * sign(p.y);
}

fn marker_sd(in: MOut) -> f32 {
    var d: f32;
    switch in.shape {
        case 1u: { d = sd_star5(in.q, in.radius, 0.45); }
        case 2u: { d = sd_triangle(vec2<f32>(in.q.x, -in.q.y), in.radius); }
        case 3u: { d = sd_triangle(in.q, in.radius); }
        default: { d = length(in.q) - in.radius; }
    }
    return d;
}

@fragment
fn fs_marker(in: MOut) -> @location(0) vec4<f32> {
    let d = marker_sd(in);
    if d > OUTLINE_PX {
        discard;
    }
    if d > 0.0 {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(in.rgb, 1.0);
}

// The occluded style: outline in the marker colour, the inside a checkerboard of the
// colour at 45 % (the other cells discarded, showing what hides the marker).
@fragment
fn fs_marker_behind(in: MOut) -> @location(0) vec4<f32> {
    let d = marker_sd(in);
    if d > OUTLINE_PX {
        discard;
    }
    if d > -OUTLINE_PX {
        return vec4<f32>(in.rgb, 1.0);
    }
    let cell = vec2<u32>(in.pos.xy) / 2u;
    if ((cell.x + cell.y) & 1u) == 1u {
        discard;
    }
    return vec4<f32>(in.rgb * 0.45, 1.0);
}
