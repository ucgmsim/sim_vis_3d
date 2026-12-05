//! Topography for display (WP-TOPO): the relief of a curvilinear (topography-following)
//! top grid, rebuilt from the store's `/grid/surface_elevation_m`, `/grid/layer_depth_m`
//! and `/grid/layer_weight`.
//!
//! The store keeps a curvilinear run in index space (§23.8). The viewer draws every point
//! of that index space displaced to its SW4 depth by the separable model
//!
//! ```text
//! z(i, j, k) = d(k) − (e(i, j) − ē)·w(k)          (m, down)
//! ```
//!
//! with e the free-surface elevation (m, up), d(k) the layer's mean depth, ē = −d(0) the
//! mean elevation and w(k) the per-layer weight (1 at the surface, 0 at the flat bottom).
//! SW4's grid is separable in exactly this form (least-squares w fits the RCH case's z to
//! < 1 m); stores without `/grid/layer_weight` fall back to w linear in d(k).
//!
//! TOPO: this is the brief's `z = −e·w + d'` with `d'(k) = d(k) + ē·w(k)` (so `d'(0) = 0`
//! and the bottom stays at `d(nk − 1)`); written with ē so the mean depths are kept.
//!
//! A world point (km, Z up, exaggeration undone) maps through fractional level-0 indices
//! (i from Y, j from X, k from −Z): k is clamped to the grid for the displacement, so
//! anything above layer 0 (the cell box's top half-cell) or below the last layer moves
//! with that layer. Display only (§23): no exactness is claimed beyond the model.

use crate::geometry::NodeGrid;
use glam::DVec3;

/// Elevation at one level of the 2× block-mean pyramid.
#[derive(Debug, Clone, PartialEq)]
pub struct ElevationLevel {
    /// Cumulative factor along i and j (2^L).
    pub factor: u32,
    /// (ni_L, nj_L).
    pub shape: [usize; 2],
    /// Elevation (m, up), `[i][j]` (j fastest).
    pub elevation_m: Vec<f32>,
}

impl ElevationLevel {
    /// Bilinear elevation at fractional level-0 indices (clamped to the grid).
    pub fn at(&self, fi: f64, fj: f64) -> f64 {
        let f = f64::from(self.factor);
        let off = (f - 1.0) / 2.0;
        let [ni, nj] = self.shape;
        let u = ((fi - off) / f).clamp(0.0, (ni - 1) as f64);
        let v = ((fj - off) / f).clamp(0.0, (nj - 1) as f64);
        let (i0, j0) = (u.floor() as usize, v.floor() as usize);
        let (i1, j1) = ((i0 + 1).min(ni - 1), (j0 + 1).min(nj - 1));
        let (a, b) = (u - i0 as f64, v - j0 as f64);
        let e = |i: usize, j: usize| f64::from(self.elevation_m[i * nj + j]);
        let top = e(i0, j0) + (e(i0, j1) - e(i0, j0)) * b;
        let bot = e(i1, j0) + (e(i1, j1) - e(i1, j0)) * b;
        top + (bot - top) * a
    }
}

/// The relief of a curvilinear store (see the module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Topography {
    /// Level-0 node grid of the store.
    pub grid: NodeGrid,
    /// Elevation pyramid, level 0 (the store's `(ni, nj)`) first, each level the 2× block
    /// mean of the previous, down to a level with both sides ≤ 2.
    pub levels: Vec<ElevationLevel>,
    /// d(k): mean SW4 depth of each layer (m, down).
    pub layer_depth_m: Vec<f32>,
    /// w(k): per-layer weight.
    pub layer_weight: Vec<f32>,
    /// WP-TOPO2: whether w(k) is the linear fallback (the store has no
    /// `/grid/layer_weight`, an older conversion).
    pub layer_weight_fallback: bool,
    /// WP-L1: [min, max] of level 0, computed once: [`Self::elevation_range_m`] was a scan
    /// of every node, called per face per frame (≈ 50 ms a frame on a 3261 × 1541 grid).
    range_m: [f64; 2],
}

/// TOPO: hill-shade light (§WP-TOPO 4): from the north-west at 45° altitude.
pub const LIGHT_AZIMUTH_DEG: f64 = 315.0;
/// Hill-shade light altitude (degrees).
pub const LIGHT_ALTITUDE_DEG: f64 = 45.0;
/// Hill-shade ambient: the darkest factor a slope facing away from the light gets.
pub const SHADE_AMBIENT: f64 = 0.5;
/// WP-TOPO2: additive sky light of the hill shade, weighted by the colour's darkness
/// (1 − luma) and by the Lambert term, so relief reads on near-black colours.
pub const SHADE_SKY: f64 = 0.24;
/// Neutral grey of the bare relief (`relief` face layer), 0..1.
pub const RELIEF_GREY: f32 = 0.62;

impl Topography {
    /// Builds the relief. `elevation_m` is `[i][j]` of the grid's (ni, nj); `layer_depth_m`
    /// has nk entries; `layer_weight` defaults to `1 − (d(k) − d(0)) / (d(nk−1) − d(0))`.
    pub fn new(
        grid: NodeGrid,
        elevation_m: Vec<f32>,
        layer_depth_m: Vec<f32>,
        layer_weight: Option<Vec<f32>>,
    ) -> Result<Topography, String> {
        let [ni, nj, nk] = grid.shape;
        if ni == 0 || nj == 0 || nk == 0 {
            return Err("topography: empty grid".into());
        }
        if elevation_m.len() != ni * nj {
            return Err(format!(
                "topography: {} elevations for a {ni} x {nj} grid",
                elevation_m.len()
            ));
        }
        if layer_depth_m.len() != nk {
            return Err(format!("topography: {} layer depths for nk = {nk}", layer_depth_m.len()));
        }
        if elevation_m.iter().chain(&layer_depth_m).any(|v| !v.is_finite()) {
            return Err("topography: non-finite elevation or layer depth".into());
        }
        let layer_weight_fallback = layer_weight.is_none();
        let layer_weight = match layer_weight {
            Some(w) if w.len() == nk && w.iter().all(|v| v.is_finite()) => w,
            Some(w) => return Err(format!("topography: bad layer weight ({} values)", w.len())),
            None => {
                let d0 = f64::from(layer_depth_m[0]);
                let span = f64::from(layer_depth_m[nk - 1]) - d0;
                layer_depth_m
                    .iter()
                    .map(|&d| if span > 0.0 { 1.0 - (f64::from(d) - d0) / span } else { 1.0 })
                    .map(|w| w as f32)
                    .collect()
            }
        };
        let mut levels = vec![ElevationLevel { factor: 1, shape: [ni, nj], elevation_m }];
        loop {
            let last = levels.last().expect("level 0");
            let [a, b] = last.shape;
            if a <= 2 && b <= 2 {
                break;
            }
            let shape = [a.div_ceil(2), b.div_ceil(2)];
            // WP-L1: row pairs, no per-node bounds arithmetic (≈ 4× faster on 3261 × 1541);
            // the same means in the same order (pairs along j, then the rows) as before.
            let mut out = Vec::with_capacity(shape[0] * shape[1]);
            let e = &last.elevation_m;
            for i in 0..shape[0] {
                let r0 = &e[2 * i * b..(2 * i + 1) * b];
                let r1 = (2 * i + 1 < a).then(|| &e[(2 * i + 1) * b..(2 * i + 2) * b]);
                for j in 0..shape[1] {
                    let j1 = 2 * j + 1;
                    let (mut s, mut n) = (f64::from(r0[2 * j]), 1u32);
                    if j1 < b {
                        s += f64::from(r0[j1]);
                        n += 1;
                    }
                    if let Some(r1) = r1 {
                        s += f64::from(r1[2 * j]);
                        n += 1;
                        if j1 < b {
                            s += f64::from(r1[j1]);
                            n += 1;
                        }
                    }
                    out.push((s / f64::from(n)) as f32);
                }
            }
            levels.push(ElevationLevel { factor: last.factor * 2, shape, elevation_m: out });
        }
        let range_m = levels[0].elevation_m.iter().fold([f64::MAX, f64::MIN], |[lo, hi], &e| {
            [lo.min(f64::from(e)), hi.max(f64::from(e))]
        });
        Ok(Topography { grid, levels, layer_depth_m, layer_weight, layer_weight_fallback, range_m })
    }

    /// WP-L2: the same relief over another layer profile (a stacked scene grid with this
    /// grid's (ni, nj)), reusing the elevation pyramid instead of rebuilding it.
    pub fn restacked(
        &self,
        grid: NodeGrid,
        layer_depth_m: Vec<f32>,
        layer_weight: Vec<f32>,
    ) -> Result<Topography, String> {
        let [ni, nj, nk] = grid.shape;
        if [ni, nj] != [self.grid.shape[0], self.grid.shape[1]] {
            return Err(format!("topography: restacked onto a {ni} x {nj} grid"));
        }
        if layer_depth_m.len() != nk
            || layer_weight.len() != nk
            || layer_depth_m.iter().chain(&layer_weight).any(|v| !v.is_finite())
        {
            return Err(format!("topography: bad layer profile for nk = {nk}"));
        }
        Ok(Topography {
            grid,
            levels: self.levels.clone(),
            layer_depth_m,
            layer_weight,
            layer_weight_fallback: false,
            range_m: self.range_m,
        })
    }

    /// ē = −d(0) (m): the model is exact at the surface (w(0) = 1).
    pub fn mean_elevation_m(&self) -> f64 {
        -f64::from(self.layer_depth_m[0])
    }

    /// Level-0 elevation range (m).
    pub fn elevation_range_m(&self) -> [f64; 2] {
        self.range_m
    }

    /// Fractional level-0 (i, j, k) of a world point (km).
    pub fn fractional_ijk(&self, p: DVec3) -> [f64; 3] {
        let [x0, y0, z0] = self.grid.origin_m;
        let [hi, hj, hk] = self.grid.h_m;
        [(p.y * 1000.0 - x0) / hi, (p.x * 1000.0 - y0) / hj, (-p.z * 1000.0 - z0) / hk]
    }

    /// (d, w) at fractional k, linear between layers, clamped to the grid.
    pub fn profile(&self, fk: f64) -> (f64, f64) {
        let nk = self.layer_depth_m.len();
        let k = fk.clamp(0.0, (nk - 1) as f64);
        let k0 = (k.floor() as usize).min(nk - 1);
        let k1 = (k0 + 1).min(nk - 1);
        let t = k - k0 as f64;
        let lerp = |v: &[f32]| f64::from(v[k0]) + (f64::from(v[k1]) - f64::from(v[k0])) * t;
        (lerp(&self.layer_depth_m), lerp(&self.layer_weight))
    }

    /// Elevation (m) at fractional level-0 (i, j) from pyramid level `level` (clamped).
    pub fn elevation_at(&self, level: usize, fi: f64, fj: f64) -> f64 {
        self.levels[level.min(self.levels.len() - 1)].at(fi, fj)
    }

    /// Model SW4 depth (m, down) at fractional level-0 (i, j, k), k clamped.
    pub fn depth_m(&self, level: usize, fi: f64, fj: f64, fk: f64) -> f64 {
        let (d, w) = self.profile(fk);
        d - (self.elevation_at(level, fi, fj) - self.mean_elevation_m()) * w
    }

    /// The displayed position (world km, true scale) of a flat index-space world point,
    /// with elevations from pyramid level `level`. See the module docs.
    pub fn displace_km_at(&self, level: usize, p: DVec3) -> DVec3 {
        let [fi, fj, fk] = self.fractional_ijk(p);
        let nk = self.layer_depth_m.len();
        let kc = fk.clamp(0.0, (nk - 1) as f64);
        let nominal = self.grid.origin_m[2] + kc * self.grid.h_m[2];
        let delta = self.depth_m(level, fi, fj, kc) - nominal;
        DVec3::new(p.x, p.y, p.z - delta / 1000.0)
    }

    /// WP-TOPO2: the true-scale z range (km) the relief moves flat points with z in
    /// `[z_lo, z_hi]` to, over every elevation of the grid (bounds for culling and level
    /// selection). Evaluated at both ends and every layer in between, with the lowest and
    /// highest ground.
    pub fn shown_z_range_km(&self, z_lo: f64, z_hi: f64) -> [f64; 2] {
        let nk = self.layer_depth_m.len();
        let (z0, hk) = (self.grid.origin_m[2], self.grid.h_m[2]);
        let fk = |z: f64| ((-z * 1000.0 - z0) / hk).clamp(0.0, (nk - 1) as f64);
        let (k_top, k_bot) = (fk(z_hi), fk(z_lo));
        // (flat z, clamped k): the two ends (outside the grid they shift like the clamped
        // layer), then every layer between them.
        let mut zk = vec![(z_hi, k_top), (z_lo, k_bot)];
        zk.extend(
            (k_top.ceil() as usize..=k_bot.floor() as usize)
                .map(|k| (-(z0 + k as f64 * hk) / 1000.0, k as f64)),
        );
        let [emin, emax] = self.elevation_range_m();
        let mut out = [f64::MAX, f64::MIN];
        for (z, k) in zk {
            let (d, w) = self.profile(k);
            for e in [emin, emax] {
                let delta = (d - (e - self.mean_elevation_m()) * w - (z0 + k * hk)) / 1000.0;
                out[0] = out[0].min(z - delta);
                out[1] = out[1].max(z - delta);
            }
        }
        out
    }

    /// [`Self::displace_km_at`] with level-0 elevations.
    pub fn displace_km(&self, p: DVec3) -> DVec3 {
        self.displace_km_at(0, p)
    }

    /// Inverse of [`Self::displace_km`] (the model is monotone in k): the flat point whose
    /// displaced position is `q`.
    pub fn undisplace_km(&self, q: DVec3) -> DVec3 {
        let [fi, fj, _] = self.fractional_ijk(q);
        let nk = self.layer_depth_m.len();
        let hk = self.grid.h_m[2];
        let z = -q.z * 1000.0;
        let e = self.elevation_at(0, fi, fj) - self.mean_elevation_m();
        let depth =
            |k: usize| f64::from(self.layer_depth_m[k]) - e * f64::from(self.layer_weight[k]);
        let (top, bottom) = (depth(0), depth(nk - 1));
        let fk = if z <= top || nk == 1 {
            (z - top) / hk
        } else if z >= bottom {
            (nk - 1) as f64 + (z - bottom) / hk
        } else {
            // Largest k with depth(k) <= z.
            let (mut lo, mut hi) = (0usize, nk - 1);
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if depth(mid) <= z { lo = mid } else { hi = mid }
            }
            let (a, b) = (depth(lo), depth(hi));
            lo as f64 + if b > a { (z - a) / (b - a) } else { 0.0 }
        };
        let zf = -(self.grid.origin_m[2] + fk * hk) / 1000.0;
        DVec3::new(q.x, q.y, zf)
    }

    /// TOPO (§WP-TOPO 5): how far (km, up) to lift a source point drawn at world (x, y).
    /// SW4 places rupture and point-source depths below the LOCAL free surface (its
    /// `depth` is measured from the topography), so the source sits e(x, y) above the
    /// position its nominal depth gives; the full elevation, not e·w, because the drawn
    /// frame is SW4's physical z.
    pub fn source_lift_km(&self, p: DVec3) -> f64 {
        let [fi, fj, _] = self.fractional_ijk(p);
        self.elevation_at(0, fi, fj) / 1000.0
    }

    /// The light direction (world, unit, towards the light) for `azimuth_deg` of the
    /// georeference: from [`LIGHT_AZIMUTH_DEG`] at [`LIGHT_ALTITUDE_DEG`].
    pub fn light_world(georef: &crate::geometry::Sw4Georef) -> DVec3 {
        let (sa, ca) = LIGHT_AZIMUTH_DEG.to_radians().sin_cos();
        let (se, ce) = LIGHT_ALTITUDE_DEG.to_radians().sin_cos();
        let sw4 = georef.from_enu([sa * ce, ca * ce, se]);
        // World (X, Y, Z) = (y, x, −z).
        DVec3::new(sw4[1], sw4[0], -sw4[2]).normalize()
    }

    /// Hill-shade factor for a surface normal (world, unit, exaggerated frame):
    /// `1 + strength·(1 − ambient)·(max(n·L, 0)/L_z − 1)`; exactly 1 on flat ground.
    pub fn shade_factor(n: DVec3, light: DVec3, strength: f64) -> f64 {
        let lambert = n.dot(light).max(0.0) / light.z;
        1.0 + strength * (1.0 - SHADE_AMBIENT) * (lambert - 1.0)
    }

    /// WP-TOPO2: the shaded colour (`slices.wgsl` `fs_slice`): `rgb·shade_factor +
    /// strength·SHADE_SKY·(1 − luma)·max(n·L, 0)/L_z`, clamped to [0, 1]. Strength 0
    /// returns `rgb` unchanged.
    pub fn shade_rgb(rgb: [f64; 3], n: DVec3, light: DVec3, strength: f64) -> [f64; 3] {
        let lambert = n.dot(light).max(0.0) / light.z;
        let m = Self::shade_factor(n, light, strength);
        let luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        let lift = strength * SHADE_SKY * (1.0 - luma) * lambert;
        rgb.map(|c| (c * m + lift).clamp(0.0, 1.0))
    }

    /// A smooth analytic hill on `grid` for tests and the synthetic store: a Gaussian of
    /// height `peak_m` centred in (i, j) with σ = a sixth of the smaller side, over a
    /// `base_m` plain; d(k) = k·h_k + d0 spread so the bottom stays flat; w linear in k.
    pub fn synthetic_hill(grid: NodeGrid, base_m: f64, peak_m: f64) -> Topography {
        let [ni, nj, nk] = grid.shape;
        let (ci, cj) = ((ni as f64 - 1.0) / 2.0, (nj as f64 - 1.0) / 2.0);
        let sigma = (ni.min(nj) as f64 / 6.0).max(1.0);
        let mut e = Vec::with_capacity(ni * nj);
        for i in 0..ni {
            for j in 0..nj {
                let r2 = ((i as f64 - ci).powi(2) + (j as f64 - cj).powi(2)) / (sigma * sigma);
                e.push((base_m + peak_m * (-0.5 * r2).exp()) as f32);
            }
        }
        let mean = e.iter().map(|&v| f64::from(v)).sum::<f64>() / e.len() as f64;
        let bottom = grid.origin_m[2] + (nk.max(2) - 1) as f64 * grid.h_m[2];
        let weight: Vec<f32> = (0..nk).map(|k| 1.0 - k as f32 / (nk.max(2) - 1) as f32).collect();
        // d(k) = mean depth of the layer: surface −e at the top, flat `bottom` at the base,
        // linear in w between them.
        let depth: Vec<f32> = weight
            .iter()
            .map(|&w| (-mean * f64::from(w) + bottom * (1.0 - f64::from(w))) as f32)
            .collect();
        Topography::new(grid, e, depth, Some(weight)).expect("valid synthetic hill")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hill() -> Topography {
        let grid = NodeGrid::isotropic(200.0, [0.0, 0.0, 0.0], [41, 51, 21]);
        Topography::synthetic_hill(grid, 100.0, 2000.0)
    }

    #[test]
    fn surface_is_exact_and_bottom_flat() {
        let t = hill();
        let g = t.grid;
        for (i, j) in [(0, 0), (20, 25), (10, 40)] {
            let p = g.node_world_km([i, j, 0]);
            let e = f64::from(t.levels[0].elevation_m[i * 51 + j]);
            assert!((t.displace_km(p).z - e / 1000.0).abs() < 1e-6, "{i} {j}");
            let b = t.displace_km(g.node_world_km([i, j, 20]));
            assert!((b.z + 4.0).abs() < 1e-6, "bottom {b}");
        }
    }

    #[test]
    fn undisplace_inverts_displace() {
        let t = hill();
        for p in [
            DVec3::new(5.0, 4.0, -0.05),
            DVec3::new(5.0, 4.0, 0.1),
            DVec3::new(1.0, 7.0, -2.3),
            DVec3::new(9.9, 3.3, -4.1),
        ] {
            let q = t.displace_km(p);
            let r = t.undisplace_km(q);
            assert!((r - p).length() < 1e-9, "{p} -> {q} -> {r}");
        }
    }

    #[test]
    fn pyramid_halves_by_block_mean() {
        let t = hill();
        assert_eq!(t.levels[1].shape, [21, 26]);
        let l0 = &t.levels[0];
        let m =
            (l0.elevation_m[0] + l0.elevation_m[1] + l0.elevation_m[51] + l0.elevation_m[52]) / 4.0;
        assert!((t.levels[1].elevation_m[0] - m).abs() < 1e-3);
        assert!(t.levels.last().unwrap().shape.iter().all(|&n| n <= 2));
    }

    #[test]
    fn shade_is_one_on_flat_ground() {
        let l = DVec3::new(-0.5, 0.5, 0.5f64.sqrt()).normalize();
        assert_eq!(Topography::shade_factor(DVec3::Z, l, 0.6), 1.0);
        assert!(Topography::shade_factor(DVec3::new(-0.3, 0.3, 0.9).normalize(), l, 1.0) > 1.0);
    }

    /// WP-TOPO2: the shown z range bounds every displaced point of the slab.
    #[test]
    fn shown_z_range_bounds_the_displaced_points() {
        let t = hill();
        let g = t.grid;
        let (z_hi, z_lo) = (g.node_world_km([0, 0, 2]).z, g.node_world_km([0, 0, 9]).z);
        let [lo, hi] = t.shown_z_range_km(z_lo, z_hi);
        let mut seen = [f64::MAX, f64::MIN];
        for i in (0..g.shape[0]).step_by(3) {
            for j in (0..g.shape[1]).step_by(3) {
                for k in 2..=9 {
                    let z = t.displace_km(g.node_world_km([i, j, k])).z;
                    assert!(z >= lo - 1e-9 && z <= hi + 1e-9, "{z} outside [{lo}, {hi}]");
                    seen = [seen[0].min(z), seen[1].max(z)];
                }
            }
        }
        assert!(seen[1] - seen[0] > 0.5 * (hi - lo), "range {lo}..{hi} too loose: {seen:?}");
    }

    /// WP-TOPO2: relief reads on near-black colours (lit vs shadowed slopes differ by
    /// > 0.2), bright colours change little, and strength 0 is the identity.
    #[test]
    fn shade_rgb_lifts_dark_colours_only() {
        let l = DVec3::new(-0.5, 0.5, 0.5f64.sqrt()).normalize();
        let lit = DVec3::new(-0.4, 0.4, 0.8).normalize();
        let away = DVec3::new(0.4, -0.4, 0.8).normalize();
        let dark = [0.02, 0.0, 0.06];
        let bright = [0.99, 0.93, 0.62];
        let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        for c in [dark, bright, [0.5, 0.2, 0.4]] {
            for n in [lit, away, DVec3::Z] {
                assert_eq!(Topography::shade_rgb(c, n, l, 0.0), c);
            }
        }
        let d = luma(Topography::shade_rgb(dark, lit, l, 1.0))
            - luma(Topography::shade_rgb(dark, away, l, 1.0));
        assert!(d > 0.2, "dark contrast {d}");
        let b = luma(Topography::shade_rgb(bright, DVec3::Z, l, 1.0)) - luma(bright);
        assert!(b.abs() < 0.03, "bright flat changed by {b}");
    }
}
