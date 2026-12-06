//! The plan (`svs::plan`), the one place that decides what a view draws and requests:
//! visible faces and hidden slices, piece levels against the pixel size (relief
//! included), one piece per part a vertical plane crosses, levels the part allows, the
//! grid owning a depth, the surface-drop rule, culling, crops and their hysteresis, and
//! `Plan::resolve` (fallbacks, the finest resident texture while data arrives, crop
//! strips, slab blends, surface Vs). No GPU.

mod common;

use common::cut_at;
use glam::{DVec3, DVec4};
use std::collections::HashSet;
use std::sync::Arc;
use svs::camera::{Camera, Projection};
use svs::plan::Face;
use svs::plan::{self, CropMemory, Owner, Piece, Plan, Statics};
use svs::plan::{DataKey, Source};
use svs::render::geom::{self, Quad};
use svs::state::{CutSide, Cuts, Slice, SliceLayer, ViewState};
use svs_store::{Axis, Crop, DisplayKind, SceneInfo};
use svs_store::{LevelInfo, NodeGrid, StaticField};

const VP: [u32; 2] = [320, 240];

fn area(q: &Quad) -> f64 {
    q.edge_x.cross(q.edge_y).length()
}

/// The scene with one more (synthetic) coarser level on every grid, so level 1 is not
/// the coarsest and has plane requests (no store reads: planning and resolving only).
fn with_extra_level(mut scene: SceneInfo) -> SceneInfo {
    for g in &mut scene.grids {
        let mut extra = *g.levels.last().unwrap();
        extra.level += 1;
        extra.factors = extra.factors.map(|f| f * 2);
        extra.shape = extra.shape.map(|s| s.div_ceil(2));
        extra.h_m = extra.h_m.map(|h| h * 2.0);
        g.levels.push(extra);
    }
    scene
}

fn slice(scene: &SceneInfo, axis: Axis, index: u32, layer: SliceLayer) -> Slice {
    Slice { layer, ..Slice::at(scene, axis, index) }
}

/// The views compared, each named.
fn views(scene: &SceneInfo) -> Vec<(String, ViewState)> {
    let base = ViewState::initial(scene);
    let [ni, nj, nk] = scene.grid.shape.map(|n| n as u32);
    let mut cams: Vec<(String, ViewState)> = Vec::new();
    for (cname, yaw, pitch) in [
        ("default", base.camera.yaw_deg, base.camera.pitch_deg),
        ("map", 0.0, 90.0),
        ("along-x", 90.0, 0.0),
        ("along-y", 0.0, 0.0),
        ("along-z-below", 0.0, -90.0),
        ("north-east-low", 45.0, 15.0),
    ] {
        let mut s = base.clone();
        s.camera.yaw_deg = yaw;
        s.camera.pitch_deg = pitch;
        cams.push((cname.into(), s));
    }
    let mut close = base.clone();
    close.camera.distance_km *= 0.25;
    cams.push(("close".into(), close));
    let mut closer = base.clone();
    closer.camera.distance_km *= 0.08;
    closer.camera.pitch_deg = 60.0;
    cams.push(("closer".into(), closer));

    // Block cuts.
    let mut cuts: Vec<(String, Cuts)> = vec![("full".into(), Cuts::default())];
    let mut cut = |name: String, a: usize, side: usize, v: u32| {
        let mut b = base.clone();
        cut_at(scene, &mut b, a, side, v);
        cuts.push((name, b.cuts));
    };
    for (a, n) in [(0, ni), (1, nj), (2, nk)] {
        cut(format!("cut{a}lo"), a, 0, n / 3);
        cut(format!("cut{a}hi"), a, 1, 2 * n / 3);
    }
    let g0 = &scene.grids[0];
    if g0.has_slab() {
        let kl = (g0.k_offset + g0.level0_nk) as u32;
        cut("cut-slab-bottom".into(), 2, 0, kl - 1);
        cut("cut-below-slab".into(), 2, 0, kl);
        cut("cut-hi-slab".into(), 2, 1, kl - 1);
    }
    for (n, g) in scene.grids.iter().enumerate().skip(1) {
        let k = g.k_offset as u32;
        cut(format!("cut-grid{n}-iface"), 2, 0, k);
        cut(format!("cut-grid{n}-iface-1"), 2, 0, k - 1);
        cut(format!("cut-grid{n}-hi"), 2, 1, k);
    }

    let mut out = Vec::new();
    for (cname, cam) in &cams {
        for (bname, b) in &cuts {
            let mut s = cam.clone();
            s.cuts = *b;
            out.push((format!("{cname}/{bname}"), s));
        }
    }
    // Free slices of each layer on each axis, outside or through a half block.
    let layers = [
        SliceLayer::Wave,
        SliceLayer::Vs,
        SliceLayer::WaveOverVs { wave_opacity: 0.6 },
        SliceLayer::Relief,
    ];
    for (cname, cam) in cams.iter().take(2).chain(cams.iter().skip(6)) {
        for layer in layers {
            let mut s = cam.clone();
            cut_at(scene, &mut s, 0, 1, ni / 2);
            s.slices = vec![
                slice(scene, Axis::Z, nk / 2, layer),
                slice(scene, Axis::Y, nj / 2, layer),
                slice(scene, Axis::X, 3 * ni / 4, layer),
            ];
            out.push((format!("{cname}/slices-{layer:?}"), s.clone()));
            // A depth slice at k = 0 (no surface under it) and one hidden in the block.
            s.slices.push(slice(scene, Axis::Z, 0, layer));
            s.slices.push(slice(scene, Axis::X, ni / 4, layer));
            out.push((format!("{cname}/slices-top-{layer:?}"), s));
        }
    }
    // Face layers (Vs at k = 0 samples the volume and the surface Vs).
    for (cname, cam) in cams.iter().take(2).chain(cams.iter().skip(6)) {
        for layer in layers {
            let mut s = cam.clone();
            s.display.face_layer = layer;
            out.push((format!("{cname}/face-{layer:?}"), s.clone()));
            cut_at(scene, &mut s, 0, 0, ni / 3);
            out.push((format!("{cname}/face-{layer:?}-cut"), s));
        }
    }
    // Exaggeration × projection.
    let mut more = Vec::new();
    for (name, s) in &out {
        for ve in [1.0, 5.0] {
            for ortho in [false, true] {
                let mut s = s.clone();
                s.camera.vertical_exaggeration = ve;
                if ortho {
                    s.camera.projection =
                        Projection::Orthographic { height_km: s.camera.distance_km * 0.7 };
                }
                more.push((format!("{name}/ve{ve}/{}", if ortho { "ortho" } else { "persp" }), s));
            }
        }
    }
    more
}

fn z_range(points: &[DVec3]) -> [f64; 2] {
    points.iter().fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)])
}

/// The parts (top down) a vertical plane's outline crosses, each with its z range in it.
fn crossed(scene: &SceneInfo, outline: &[DVec3]) -> Vec<(svs_store::Part, [f64; 2])> {
    let [z0, z1] = z_range(outline);
    let parts = scene.parts().into_iter();
    let ranges = parts.map(|q| (q, q.z_range_km(&scene.grid, z0, z1)));
    ranges.filter(|(_, [zb, zt])| zt - zb > 1e-12).collect()
}

// ---------------------------------------------------------------------------------------
// planning
// ---------------------------------------------------------------------------------------

#[test]
fn a_vertical_plane_is_one_piece_per_part_it_crosses() {
    let scene = (**common::multigrid_store().scene()).clone();
    let parts = scene.parts();
    let s0 = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s0, [4000, 3000], None);
    let mut seen = 0;
    for pl in p.planes.iter().filter(|pl| pl.axis != Axis::Z) {
        let pieces: Vec<&Piece> = p.pieces.iter().filter(|pc| pc.owner == pl.owner).collect();
        // Each part the plane's z range crosses, top down, meeting edge to edge.
        let crossed = crossed(&scene, &pl.outline);
        assert_eq!(pieces.len(), crossed.len(), "{:?}", pl.owner);
        for (pc, (part, [zb, zt])) in pieces.iter().zip(crossed) {
            assert_eq!(pc.part, part);
            let [lo, hi] = z_range(&pc.quad.corners());
            assert!((lo - zb).abs() < 1e-9 && (hi - zt).abs() < 1e-9, "{lo} {hi} vs {zb} {zt}");
        }
        assert!(pieces[0].outline.is_some() && pieces[1..].iter().all(|pc| pc.outline.is_none()));
        seen += 1;
    }
    assert!(seen >= 2 && parts.len() >= 3, "side faces of a stack ({seen}, {} parts)", parts.len());
    // Close: grid 0's level-0 slab (a plane request), its level-1 rest (its coarsest,
    // from the volume), then the one-level lower grids, each grid's volume wanted. Far:
    // grid 0's slab and rest both at level 1, no plane request.
    let side = |p: &Plan, face: Face| -> Vec<(u8, u8, bool)> {
        let of = p.pieces.iter().filter(|pc| pc.owner == Owner::Face(face));
        of.map(|pc| (pc.part.grid, pc.level, pc.request.is_some())).collect()
    };
    for face in [Face::ILo, Face::JLo] {
        let s = side(&p, face);
        assert_eq!(s[..2], [(0, 0, true), (0, 1, false)], "{face:?}");
        assert_eq!((s[2].0, s[2].1, s[3].0, s[3].1), (1, 0, 2, 0), "{face:?}");
        let far = side(&plan::plan(&scene, &s0, [16, 12], None), face);
        assert_eq!(far[..2], [(0, 1, false), (0, 1, false)], "{face:?}");
    }
    let vols: Vec<(u8, u8)> = p.volumes.iter().map(|k| (k.grid, k.level)).collect();
    assert_eq!(vols[1..], [(1, 0), (2, 0)]);
}

#[test]
fn a_depth_cut_samples_the_grid_that_owns_its_depth() {
    let scene = (**common::multigrid_store().scene()).clone();
    // 0.99 km: grid 0's last layer (the interface at 1 km is grid 0's), at its coarsest
    // level, from its volume; 1.01 km: grid 1's first layer (one level, from its volume).
    for (km, k, grid, level) in [(0.99, 5, 0, 1), (1.01, 6, 1, 0)] {
        let mut s = ViewState::initial(&scene);
        s.set_cut(&scene, Axis::Z, CutSide::Lo, km);
        let p = plan::plan(&scene, &s, [4000, 3000], None);
        let top: Vec<_> =
            (p.pieces.iter()).filter(|pc| pc.owner == Owner::Face(Face::Top)).collect();
        assert_eq!(top.len(), 1, "{km} km");
        let t = top[0];
        assert_eq!((t.index0, t.part.grid, t.level, t.request), (k, grid, level, None), "{km} km");
    }
}

/// Requests name only levels a part stores and grids in view: on the multi-grid store
/// grid 0's level 0 only above its slab (k < 4), no lower grid when cut away or out of
/// view; on the single store with its volume from level 1, level 0 only for the surface.
#[test]
fn requests_name_only_stored_levels_and_grids_in_view() {
    type Edit = fn(&SceneInfo, &mut ViewState);
    let plan_of = |scene: &SceneInfo, edit: Edit| {
        let mut s = ViewState::initial(scene);
        edit(scene, &mut s);
        s.clamp(scene);
        plan::plan(scene, &s, [4000, 3000], None)
    };
    let mg = (**common::multigrid_store().scene()).clone();
    let edits: [Edit; 4] = [
        |_, _| {},
        |sc, s| drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, 2)),
        |sc, s| drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, 5)),
        |_, s| s.display.face_layer = SliceLayer::Vs,
    ];
    let keys: Vec<DataKey> = edits.iter().flat_map(|e| plan_of(&mg, *e).keys(0)).collect();
    let l0 = |k: &&DataKey| k.grid == 0 && k.level == 0;
    assert!(keys.iter().filter(l0).any(|k| matches!(k.source, Source::Plane { .. })));
    for k in keys.iter().filter(l0) {
        match k.source {
            Source::Plane { axis: Axis::Z, index, .. } => {
                assert!(index < 4, "below the slab: {k:?}")
            }
            Source::Plane { .. } | Source::Surface { .. } => {}
            _ => panic!("no level-0 volume or static: {k:?}"),
        }
    }
    let away: [Edit; 2] =
        [|sc, s| drop(s.set_cut(sc, Axis::Z, CutSide::Hi, 0.5)), |_, s| s.camera.pitch_deg = 90.0];
    for e in away {
        let p = plan_of(&mg, e);
        assert!(p.keys(3).iter().all(|k| k.grid == 0) && p.volumes.len() == 1, "{p:?}");
    }

    let mut scene = (**common::single_store().scene()).clone();
    scene.volume_finest_level = 1;
    scene.grids[0].volume_finest_level = 1;
    scene.grids[0].level0_nk = 0;
    let p = plan_of(&scene, |_, _| {});
    assert!(p.pieces.iter().all(|pc| pc.level == u8::from(!pc.surface)), "{p:?}");
    let edits: [Edit; 4] = [
        |sc, s| drop(s.add_slice(sc, Axis::Z, 2.0)),
        |sc, s| drop(s.set_cut_index(sc, Axis::Z, CutSide::Lo, 5)),
        |_, s| s.display.face_layer = SliceLayer::WaveOverVs { wave_opacity: 0.5 },
        |_, s| s.display.kind = DisplayKind::PeakMag,
    ];
    let keys: Vec<DataKey> = edits.iter().flat_map(|e| plan_of(&scene, *e).keys(0)).collect();
    let surface = |k: &DataKey| matches!(k.source, Source::Surface { .. });
    assert!(keys.iter().any(|k| surface(k) && k.level == 0));
    assert!(keys.iter().any(|k| matches!(k.source, Source::Static(_))), "{keys:?}");
    assert!(keys.iter().all(|k| surface(k) || k.level >= 1), "{keys:?}");
}

#[test]
fn pieces_take_only_levels_their_part_allows() {
    for store in [common::single_store(), common::multigrid_store()] {
        let scene = (**store.scene()).clone();
        for (name, s) in views(&scene) {
            let p = plan::plan(&scene, &s, VP, None);
            let coarse = p.coarsened(&scene, None);
            for pc in p.pieces.iter().chain(&coarse.pieces).filter(|pc| !pc.surface) {
                let g = &scene.grids[usize::from(pc.part.grid)];
                assert!(pc.part.allows(g, pc.level), "{name}: {:?} at {}", pc.owner, pc.level);
                if let Some(k) = pc.request {
                    assert_eq!((k.grid, k.level), (pc.part.grid, pc.level));
                }
            }
        }
    }
}

#[test]
fn slab_pieces_blend_with_each_others_textures() {
    let scene = (**common::single_store().scene()).clone();
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
    let r = p.resolve(&scene, &|k| keys.contains(k));
    assert_eq!(r.pieces.len(), p.pieces.len(), "no crops, no strips");
    let (mut slab, mut rest) = (0, 0);
    for (d, pc) in r.pieces.iter().zip(&p.pieces) {
        let Some((partner, z, primary_l0)) = d.blend else {
            assert!(pc.axis == Axis::Z || !scene.grids[usize::from(pc.part.grid)].has_slab());
            continue;
        };
        assert_eq!(primary_l0, pc.part.slab);
        let other = p.pieces.iter().find(|q| q.owner == pc.owner && q.part.slab != pc.part.slab);
        if pc.part.slab {
            slab += 1;
            assert_eq!(d.tex.map(|k| k.level), Some(0), "the slab samples its level 0");
            assert_eq!(Some(partner), other.and_then(|q| q.request).or(Some(pc.fallback)));
            assert!(partner.level > 0);
        } else {
            rest += 1;
            assert_eq!(partner.level, 0, "the rest's partner is the slab's level 0");
            assert_eq!(Some(partner), other.and_then(|q| q.request));
        }
        assert!(z[0] > z[1], "the band runs down from the slab's last layer: {z:?}");
    }
    assert!(slab > 0 && rest > 0, "{slab} slab and {rest} rest pieces blend");
}

#[test]
fn the_surface_is_dropped_under_a_depth_plane_at_k0() {
    let scene = (**common::single_store().scene()).clone();
    let mut s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    let last = p.pieces.last().unwrap();
    assert!(last.surface && last.owner == Owner::Face(Face::Top), "the surface is drawn last");
    assert_eq!(p.pieces.iter().filter(|pc| pc.surface).count(), 1);
    // A free depth slice at k = 0 (shown: the top face is cut away).
    cut_at(&scene, &mut s, 0, 1, scene.grid.shape[0] as u32 / 2);
    s.slices = vec![slice(&scene, Axis::Z, 0, SliceLayer::Wave)];
    let p = plan::plan(&scene, &s, VP, None);
    assert!(p.pieces.iter().any(|pc| pc.owner == Owner::Slice(0)));
    assert!(p.pieces.iter().all(|pc| !pc.surface), "no surface under the k = 0 plane");
    // Its statics are the surface Vs (when resident).
    let top = p.pieces.iter().find(|pc| pc.owner == Owner::Slice(0)).unwrap();
    assert_eq!(top.statics, Statics::SurfaceVs);
}

#[test]
fn culled_pieces_are_not_planned() {
    let (mut fewer, mut total) = (0, 0);
    for store in [common::single_store(), common::multigrid_store()] {
        let scene = (**store.scene()).clone();
        for (_, s) in views(&scene) {
            let p = plan::plan(&scene, &s, VP, None);
            for pl in p.planes.iter().filter(|pl| pl.axis != Axis::Z && !pl.hidden) {
                let n = p.pieces.iter().filter(|pc| pc.owner == pl.owner).count();
                let crossed = crossed(&scene, &pl.outline).len();
                assert!(n <= crossed);
                fewer += usize::from(n < crossed);
                total += 1;
            }
            // Requests and volumes only for planned pieces.
            let grids: HashSet<u8> =
                p.pieces.iter().map(|pc| pc.fallback.grid).chain([0]).collect();
            assert_eq!(p.volumes.len(), grids.len());
        }
    }
    assert!(fewer > 0 && fewer < total, "some planes lose off-screen pieces ({fewer}/{total})");
}

// ---------------------------------------------------------------------------------------
// resolve
// ---------------------------------------------------------------------------------------

#[test]
fn resolve_falls_back_to_the_coarse_volume() {
    let scene = (**common::single_store().scene()).clone();
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    assert!(p.pieces.iter().any(|pc| pc.request.is_some()), "plane textures wanted");
    let vols: HashSet<DataKey> = p.volumes.iter().copied().collect();
    let r = p.resolve(&scene, &|k| vols.contains(k));
    assert_eq!(r.pieces.len(), p.pieces.len(), "no crop, no split");
    for (a, b) in r.pieces.iter().zip(&p.pieces) {
        assert_eq!(a.tex, Some(b.fallback));
        assert_eq!(a.quad, b.quad);
        assert_eq!(a.outline, b.outline);
        assert_eq!(a.blend, None, "no blend without the slab's level 0");
    }
    let r = p.resolve(&scene, &|_| false);
    assert!(r.pieces.iter().all(|pc| pc.tex.is_none() && pc.blend.is_none()), "nothing resident");
}

#[test]
fn while_data_arrives_a_piece_draws_the_finest_resident_texture_its_part_allows() {
    let scene = with_extra_level((**common::single_store().scene()).clone());
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    // Slab pieces at level 0, rest pieces at level 1 (a plane request: not the coarsest).
    let p = p.with_levels(&scene, &|pc| if pc.surface || pc.part.slab { 0 } else { 1 }, None);
    let i = (p.pieces.iter())
        .position(|pc| pc.part.slab && pc.axis != Axis::Z)
        .expect("a vertical slab piece");
    let (own, rest) = (
        p.pieces[i].request.unwrap(),
        p.pieces.iter().find(|pc| {
            pc.owner == p.pieces[i].owner && !pc.part.slab && pc.part.grid == p.pieces[i].part.grid
        }),
    );
    let rest = rest.and_then(|pc| pc.request).expect("the rest piece's level-1 plane");
    assert_eq!((own.level, rest.level), (0, 1));
    let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
    let at = |r: &svs::render::DrawList| r.pieces[i].tex;
    // Everything resident: the slab's own level 0.
    assert_eq!(at(&p.resolve(&scene, &|k| keys.contains(k))), Some(own));
    // Its level 0 still decoding: the rest's level-1 plane (the slab part allows it), not
    // the coarsest volume.
    assert_eq!(at(&p.resolve(&scene, &|k| *k != own && keys.contains(k))), Some(rest));
    // Neither: the coarsest volume.
    let r = p.resolve(&scene, &|k| *k != own && *k != rest && keys.contains(k));
    assert_eq!(at(&r), Some(p.pieces[i].fallback));
    // The rest part never draws level 0.
    let j = p.pieces.iter().position(|pc| pc.request == Some(rest)).unwrap();
    let r = p.resolve(&scene, &|k| *k != rest && keys.contains(k));
    assert_eq!(r.pieces[j].tex, Some(p.pieces[j].fallback));
}

#[test]
fn resolve_splits_a_cropped_resident_texture() {
    for store in [common::single_store(), common::multigrid_store()] {
        let scene = (**store.scene()).clone();
        let chunks = common::uniform_chunks(&scene, [4, 4]);
        let (mut cropped, mut strips) = (0, 0);
        for (name, s) in views(&scene) {
            let p = plan::plan(&scene, &s, VP, Some(&mut CropMemory::new(chunks.clone())));
            let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
            let r = p.resolve(&scene, &|k| keys.contains(k));
            // The split pieces cover each piece exactly once, the outline stays on the first.
            let sum = |qs: &mut dyn Iterator<Item = &Quad>| qs.map(area).sum::<f64>();
            let (a, b) = (
                sum(&mut p.pieces.iter().map(|pc| &pc.quad)),
                sum(&mut r.pieces.iter().map(|d| &d.quad)),
            );
            assert!((a - b).abs() <= 1e-9 * a.max(1.0), "{name}: area {a} -> {b}");
            assert_eq!(
                r.pieces.iter().filter(|d| d.outline.is_some()).count(),
                p.pieces.iter().filter(|pc| pc.outline.is_some()).count()
            );
            let any_crop = p.pieces.iter().any(|pc| {
                matches!(
                    pc.request.map(|k| k.source),
                    Some(Source::Plane { crop: Some(_), .. } | Source::Surface { crop: Some(_) })
                )
            });
            cropped += usize::from(any_crop);
            strips += r.pieces.len() - p.pieces.len();
            if !any_crop {
                assert_eq!(r.pieces.len(), p.pieces.len(), "{name}");
            }
            // Strips sample the coarsest volume and never blend.
            for d in &r.pieces {
                if d.tex.is_some_and(|k| k.source == Source::Volume)
                    && let Some((partner, _, _)) = d.blend
                {
                    assert!(partner.level == 0, "{name}: only a rest piece on its volume blends");
                }
            }
        }
        assert!(
            cropped > 0 && strips > 0,
            "crops split ({cropped} cropped views, {strips} strips)"
        );
    }
}

#[test]
fn a_blend_is_kept_only_with_its_partner() {
    let scene = (**common::single_store().scene()).clone();
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, VP, None);
    let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
    let without = |gone: DataKey| p.resolve(&scene, &|k| *k != gone && keys.contains(k)).pieces;
    let all = p.resolve(&scene, &|k| keys.contains(k)).pieces;
    let rest = (all.iter().zip(&p.pieces))
        .position(|(d, pc)| d.blend.is_some() && !pc.part.slab)
        .expect("a rest piece blends with the slab");
    let partner = all[rest].blend.unwrap().0;
    assert_eq!(partner.level, 0, "the rest piece's partner is the slab's level 0");
    assert_eq!(without(partner)[rest].blend, None);

    let slab = (all.iter().zip(&p.pieces))
        .position(|(d, pc)| d.blend.is_some() && pc.part.slab)
        .expect("a slab piece blends with the rest");
    let (partner, z, _) = all[slab].blend.unwrap();
    // The slab's own level-0 texture gone: no blend (the piece samples a coarser one).
    assert_eq!(without(all[slab].tex.unwrap())[slab].blend, None);
    let fallback = p.pieces[slab].fallback;
    if partner != fallback {
        // The rest's plane gone: the slab blends with the coarsest volume, over its band.
        let kept = without(partner)[slab].blend.expect("blend with the volume");
        assert_eq!(kept.0, fallback);
        assert!(kept.1[1] <= z[1], "a coarser band: {:?} vs {z:?}", kept.1);
    }
}

#[test]
fn the_top_plane_samples_the_surface_vs_only_when_resident() {
    let scene = (**common::single_store().scene()).clone();
    let mut s = ViewState::initial(&scene);
    s.display.face_layer = SliceLayer::Vs;
    let p = plan::plan(&scene, &s, VP, None);
    let surface_vs = (p.statics.iter())
        .find(|k| k.source == Source::Static(StaticField::SurfaceVs))
        .copied()
        .expect("surface Vs requested");
    let keys: HashSet<DataKey> = p.keys(s.frame(&scene)).into_iter().collect();
    let top = p.pieces.iter().position(|pc| pc.owner == Owner::Face(Face::Top)).unwrap();
    let r = p.resolve(&scene, &|k| keys.contains(k));
    assert_eq!(r.pieces[top].statics.vs, Some(surface_vs));
    assert_eq!(r.base.vs.map(|k| k.source), Some(Source::Static(StaticField::Vs)));
    let r = p.resolve(&scene, &|k| *k != surface_vs && keys.contains(k));
    assert_eq!(r.pieces[top].statics, r.base, "grid 0's statics instead");
}

#[test]
fn crop_identity_is_shared_by_the_pieces_of_one_request() {
    let crop_of = |k: DataKey| match k.source {
        Source::Plane { crop, .. } | Source::Surface { crop } => crop,
        _ => None,
    };
    let holds = |o: Option<svs_store::Crop>, i: Option<svs_store::Crop>| match (o, i) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(o), Some(i)) => (0..2).all(|a| o[a][0] <= i[a][0] && i[a][1] <= o[a][1]),
    };
    let mut shared = 0;
    for store in [common::single_store(), common::multigrid_store()] {
        // Level 1 not the coarsest, so slab and rest pieces at level 1 share a plane
        // request (hence one crop).
        let scene = with_extra_level((**store.scene()).clone());
        let chunks = common::uniform_chunks(&scene, [4, 4]);
        let mem = || Some(CropMemory::new(chunks.clone()));
        let at_1 = |pc: &Piece| {
            let g = &scene.grids[usize::from(pc.part.grid)];
            if pc.surface { pc.level } else { pc.part.level_for(g, 1) }
        };
        for (_, s) in views(&scene) {
            let p = plan::plan(&scene, &s, VP, mem().as_mut());
            let q = p.with_levels(&scene, &at_1, mem().as_mut());
            for (n, a) in q.pieces.iter().enumerate() {
                for b in &q.pieces[n + 1..] {
                    let (Some(ka), Some(kb)) = (a.request, b.request) else { continue };
                    if a.owner != b.owner || ka.grid != kb.grid || ka.level != kb.level {
                        continue;
                    }
                    assert_eq!(ka, kb, "one crop per identity");
                    if crop_of(ka).is_none() {
                        continue;
                    }
                    shared += 1;
                    // Each piece alone would need no more than the shared crop.
                    for one in [a, b] {
                        let mut solo = q.clone();
                        solo.pieces.retain(|pc| pc == one);
                        let solo = solo.with_levels(&scene, &|pc| pc.level, mem().as_mut());
                        let k = solo.pieces[0].request.unwrap();
                        assert!(holds(crop_of(ka), crop_of(k)), "union {ka:?} holds {k:?}");
                    }
                }
            }
        }
    }
    assert!(shared > 0, "two pieces shared a cropped request");
}

#[test]
fn split_quad_is_inside_then_minus_x_plus_x_minus_y_plus_y() {
    let q = Quad {
        corner: glam::DVec3::new(0.0, 0.0, -1.0),
        edge_x: glam::DVec3::new(10.0, 0.0, 0.0),
        edge_y: glam::DVec3::new(0.0, 10.0, 0.0),
    };
    let parts = plan::split_quad(&q, Some([[2.0, 4.0], [3.0, 5.0]]));
    let boxes: Vec<([f64; 2], [f64; 2], bool)> = parts
        .iter()
        .map(|(p, fine)| {
            let a = p.corner;
            let b = p.corner + p.edge_x + p.edge_y;
            ([a.x, b.x], [a.y, b.y], *fine)
        })
        .collect();
    assert_eq!(
        boxes,
        vec![
            ([2.0, 4.0], [3.0, 5.0], true),
            ([0.0, 2.0], [0.0, 10.0], false),
            ([4.0, 10.0], [0.0, 10.0], false),
            ([2.0, 4.0], [0.0, 3.0], false),
            ([2.0, 4.0], [5.0, 10.0], false),
        ]
    );
    // A crop at the quad's edge leaves fewer strips.
    assert_eq!(plan::split_quad(&q, Some([[0.0, 4.0], [0.0, 10.0]])).len(), 2);
    assert_eq!(plan::split_quad(&q, None), vec![(q, true)]);
}

#[test]
fn hidden_slices_are_planes_without_pieces() {
    let scene = (**common::single_store().scene()).clone();
    let mut s = ViewState::initial(&scene);
    let k = scene.grid.shape[2] as u32 / 2;
    s.slices = vec![slice(&scene, Axis::Z, k, SliceLayer::Wave)];
    let p = plan::plan(&scene, &s, VP, None);
    let pl = p.planes.iter().find(|pl| pl.owner == Owner::Slice(0)).expect("the slice's plane");
    assert!(pl.hidden, "inside the closed block");
    assert_eq!((pl.axis, pl.index0), (Axis::Z, k));
    assert_eq!(pl.outline, geom::axis_quad(&scene.grid, Axis::Z, k as usize).corners());
    assert!(p.pieces.iter().all(|pc| pc.owner != Owner::Slice(0)), "not drawn");
    assert!(p.planes.iter().any(|pl| matches!(pl.owner, Owner::Face(_)) && !pl.hidden));
    // An invisible slice is no plane at all; cut the block and the slice shows.
    cut_at(&scene, &mut s, 0, 1, scene.grid.shape[0] as u32 / 2);
    let p = plan::plan(&scene, &s, VP, None);
    let pl = p.planes.iter().find(|pl| pl.owner == Owner::Slice(0)).unwrap();
    assert!(!pl.hidden);
    assert!(p.pieces.iter().any(|pc| pc.owner == Owner::Slice(0)));
    s.slices[0].visible = false;
    let p = plan::plan(&scene, &s, VP, None);
    assert!(p.planes.iter().all(|pl| pl.owner != Owner::Slice(0)));
}

// ---------------------------------------------------------------------------------------
// faces, hidden slices and levels
// ---------------------------------------------------------------------------------------

const PERSPECTIVE: Projection = Projection::Perspective { fov_y_deg: 40.0 };
const ORTHO: Projection = Projection::Orthographic { height_km: 20.0 };

fn centre(g: &NodeGrid) -> DVec3 {
    (g.node_world_km([0, 0, 0]) + g.node_world_km(g.shape.map(|n| n - 1))) / 2.0
}

/// `scene`'s initial state seen from (`yaw`, `pitch`) 60 km from the domain centre.
fn look(scene: &SceneInfo, yaw: f64, pitch: f64, projection: Projection) -> ViewState {
    let mut s = ViewState::initial(scene);
    s.camera = Camera {
        target_km: centre(&scene.grid).to_array(),
        yaw_deg: yaw,
        pitch_deg: pitch,
        distance_km: 60.0,
        projection,
        vertical_exaggeration: 1.0,
    };
    s
}

fn faces_of(scene: &SceneInfo, s: &ViewState) -> Vec<Face> {
    let mut f: Vec<Face> = (plan::planes(scene, s).iter())
        .filter_map(|p| match p.owner {
            Owner::Face(f) => Some(f),
            Owner::Slice(_) => None,
        })
        .collect();
    f.sort();
    f
}

#[test]
fn three_faces_face_each_octant_and_the_top_alone_a_map_view() {
    let scene = common::scene();
    // to_eye = (sin yaw cos pitch, cos yaw cos pitch, sin pitch): X east, Y north, Z up.
    for projection in [PERSPECTIVE, ORTHO] {
        for (yaw, x, y) in [
            (45.0, Face::JHi, Face::IHi),
            (135.0, Face::JHi, Face::ILo),
            (225.0, Face::JLo, Face::ILo),
            (315.0, Face::JLo, Face::IHi),
        ] {
            for (pitch, z) in [(30.0, Face::Top), (-30.0, Face::Bottom)] {
                let mut want = vec![x, y, z];
                want.sort();
                let got = faces_of(&scene, &look(&scene, yaw, pitch, projection));
                assert_eq!(got, want, "yaw {yaw} pitch {pitch} {projection:?}");
            }
        }
        for yaw in [0.0, 180.0, 225.0] {
            let got = faces_of(&scene, &look(&scene, yaw, 90.0, projection));
            assert_eq!(got, [Face::Top], "{projection:?} yaw {yaw}");
        }
    }
    assert_eq!(faces_of(&scene, &look(&scene, 0.0, -90.0, ORTHO)), [Face::Bottom]);
}

#[test]
fn cuts_clip_the_faces_and_expose_hidden_slices() {
    let scene = common::scene();
    let g = scene.grid;
    let cut = |cuts: &[(usize, usize, u32)]| {
        let mut s = look(&scene, 225.0, 30.0, PERSPECTIVE);
        for &(a, side, i) in cuts {
            cut_at(&scene, &mut s, a, side, i);
        }
        s
    };
    let mut s = cut(&[(0, 0, 5), (0, 1, 30), (2, 0, 4)]);
    let planes = plan::planes(&scene, &s);
    let face = |f| planes.iter().find(|p| p.owner == Owner::Face(f)).unwrap();
    assert_eq!(faces_of(&scene, &s), [Face::ILo, Face::JLo, Face::Top]);
    let (lo, hi) = (g.node_world_km([5, 0, 20]), g.node_world_km([30, 35, 4]));
    for f in [Face::ILo, Face::JLo, Face::Top] {
        for v in face(f).outline {
            assert!(v.cmpge(lo - 1e-12).all() && v.cmple(hi + 1e-12).all(), "{v} outside the cut");
        }
    }
    // Each face at its cut index; the top face at k = 4 has moved off the free surface.
    assert_eq!([face(Face::ILo).index0, face(Face::JLo).index0, face(Face::Top).index0], [5, 0, 4]);
    assert!(face(Face::Top).outline.iter().all(|v| (v.z - hi.z).abs() < 1e-12));
    assert!(face(Face::ILo).outline.iter().all(|v| v.y == lo.y));
    // Eye inside the block: nothing is front-facing.
    s.camera.distance_km = 0.5;
    assert!(faces_of(&scene, &s).is_empty());

    let hidden = |cuts: &[(usize, usize, u32)], axis: Axis, index: u32| {
        let mut s = cut(cuts);
        s.slices = vec![Slice::at(&scene, axis, index)];
        plan::planes(&scene, &s).iter().find(|p| p.owner == Owner::Slice(0)).unwrap().hidden
    };
    assert!(hidden(&[], Axis::Z, 10));
    assert!(!hidden(&[(2, 0, 12)], Axis::Z, 10), "the top cut below the slice exposes it");
    assert!(!hidden(&[(0, 1, 20)], Axis::Z, 10), "the side cut: the slice pokes out");
    assert!(hidden(&[(0, 1, 20)], Axis::X, 10), "an E–W section inside the cut block");
    assert!(!hidden(&[(0, 1, 20)], Axis::X, 30));
}

/// The analytic scene with levels whose factors stop halving k at level 1.
fn level_scene() -> SceneInfo {
    common::with_levels(common::scene(), &[[1, 1, 1], [2, 2, 2], [4, 4, 2], [8, 8, 2]])
}

#[test]
fn piece_levels_follow_the_pixel_size_at_the_nearest_point() {
    let scene = level_scene();
    let c = centre(&scene.grid);
    let vp = [64, 48];
    // Orthographic: (km per pixel, normal axis of the one face seen, exaggeration) → level.
    let table: [(f64, Axis, f64, u8); 12] = [
        (0.1, Axis::Z, 1.0, 0), // finer than L0: L0 (never finer than stored)
        (0.2, Axis::Z, 1.0, 0), // exactly one L0 texel per pixel
        (0.39, Axis::Z, 1.0, 0),
        (0.4, Axis::Z, 1.0, 1),
        (0.8, Axis::Z, 1.0, 2),
        (1.6, Axis::Z, 1.0, 3),
        (50.0, Axis::Z, 1.0, 3), // coarsest
        // Vertical planes include k, which stops at h_k = 400 m from L1 on.
        (0.8, Axis::X, 1.0, 2),
        (0.8, Axis::Y, 1.0, 2),
        // Exaggeration 4: k texels look 4× taller, so k (400 m · 4) needs 1.6 km pixels.
        (0.8, Axis::X, 4.0, 0),
        (1.6, Axis::X, 4.0, 3),
        // A depth plane ignores exaggeration.
        (0.8, Axis::Z, 4.0, 2),
    ];
    for (kpp, axis, ve, want) in table {
        // A map view, or face-on from the south (the i = 0 face) or the west (j = 0).
        let (yaw, pitch) = match axis {
            Axis::Z => (180.0, 90.0),
            Axis::X => (180.0, 0.0),
            Axis::Y => (270.0, 0.0),
        };
        let mut s = ViewState::initial(&scene);
        s.camera =
            Camera { vertical_exaggeration: ve, ..common::ortho_camera(c, yaw, pitch, kpp, vp) };
        let got: Vec<_> =
            plan::plan(&scene, &s, vp, None).pieces.iter().map(|p| (p.axis, p.level)).collect();
        assert_eq!(got, [(axis, want)], "{kpp} km/px, {axis:?}, VE {ve}");
    }
    // Perspective from 100 km above, fov 90°: a pixel at depth w spans 2 w / 500 km; the
    // top face is nearest straight below (w = 100) → 0.4 km → L1. Tilted and close, its
    // nearest point needs L0; turned away, nothing is planned.
    let vp = [500, 500];
    let mut s = ViewState::initial(&scene);
    s.camera = Camera {
        projection: Projection::Perspective { fov_y_deg: 90.0 },
        distance_km: 100.0,
        ..common::ortho_camera(DVec3::new(c.x, c.y, 0.0), 180.0, 90.0, 1.0, vp)
    };
    let levels = |s: &ViewState| -> Vec<u8> {
        plan::plan(&scene, s, vp, None).pieces.iter().map(|p| p.level).collect()
    };
    assert_eq!(levels(&s), [1]);
    (s.camera.pitch_deg, s.camera.distance_km) = (30.0, 20.0);
    assert!(levels(&s).contains(&0), "{:?}", levels(&s));
    s.camera.target_km[0] += 1000.0;
    assert!(levels(&s).is_empty());
}

/// Culling and level selection use the displaced geometry. A low, narrow camera at VE 5
/// sees only the hill's upper flank: the flat top face is below the view, the displaced
/// one in it; seen from above, relief never makes the level coarser.
#[test]
fn culling_and_levels_use_the_displaced_top_face() {
    let flat = common::scene();
    let mut hill = flat.clone();
    hill.topography = Some(Arc::new(svs_store::Topography::synthetic_hill(flat.grid, 0.0, 1500.0)));
    let c = centre(&flat.grid);
    let mut s = ViewState::initial(&flat);
    s.camera = Camera {
        target_km: [c.x, c.y, 1.2],
        yaw_deg: 180.0,
        pitch_deg: 0.0,
        distance_km: 60.0,
        projection: Projection::Perspective { fov_y_deg: 4.0 },
        vertical_exaggeration: 5.0,
    };
    let top = |scene: &SceneInfo, s: &ViewState| {
        let p = plan::plan(scene, s, [1600, 1000], None);
        p.pieces.iter().find(|p| p.owner == Owner::Face(Face::Top)).map(|p| p.level)
    };
    assert_eq!(top(&flat, &s), None, "the flat top face is below the view");
    assert!(top(&hill, &s).is_some(), "the displaced top face is culled");
    (s.camera.target_km[2], s.camera.pitch_deg, s.camera.projection) = (0.0, 20.0, PERSPECTIVE);
    let (f, r) = (top(&flat, &s).unwrap(), top(&hill, &s).unwrap());
    assert!(r <= f, "{r} with relief vs {f} flat");
}

/// Level selection at production dimensions (the 1 Hz top grid stored at 200 m,
/// 3261 × 1541 × 18, pyramid factors 1, 2, 4, 8 in i and j): the whole-domain default view
/// at 1080p never asks for level 0 of the surface or the faces, every chosen plane fits a
/// 2048-texel texture side, and a close view refines to level 0.
#[test]
fn level_selection_at_production_dimensions() {
    // The fixture store's scene with the grid, levels and grids replaced.
    let mut scene = (**common::single_store().scene()).clone();
    let grid = NodeGrid::isotropic(200.0, [0.0, 0.0, 0.0], [3261, 1541, 18]);
    scene.grid = grid;
    scene.levels = [[1, 1, 1], [2, 2, 1], [4, 4, 1], [8, 8, 1]]
        .iter()
        .enumerate()
        .map(|(l, &f)| LevelInfo::of(&grid, l as u8, f))
        .collect();
    scene.volume_finest_level = 0;
    scene.grids = vec![svs_store::GridInfo::new(grid, scene.levels.clone(), 0, 18, None, false)];
    scene.topography = None;
    let state = ViewState::initial(&scene);
    let p = plan::plan(&scene, &state, [1920, 1080], None);
    let table: Vec<(String, u8)> = p.pieces.iter().map(|pl| (pl.label(), pl.level)).collect();
    assert!(!p.pieces.is_empty());
    for pl in &p.pieces {
        assert!(pl.level >= 1, "the whole domain at 1080p needs no level 0: {table:?}");
        let shape = scene.levels[usize::from(pl.level)].shape;
        let side = match pl.axis {
            Axis::Z => shape[0].max(shape[1]),
            Axis::X => shape[1].max(shape[2]),
            Axis::Y => shape[0].max(shape[2]),
        };
        assert!(side <= 2048, "{}: level {} is {side} texels wide", pl.label(), pl.level);
    }
    // Close to the middle of the surface: level 0.
    let mut close = state.clone();
    let c = grid.node_world_km([1630, 770, 0]);
    close.camera.target_km = [c.x, c.y, 0.0];
    close.camera.distance_km = 5.0;
    let p = plan::plan(&scene, &close, [1920, 1080], None);
    let top = p.pieces.iter().find(|pl| pl.label() == "face:top").expect("top face");
    assert_eq!(top.level, 0);
}

// ---------------------------------------------------------------------------------------
// crops
// ---------------------------------------------------------------------------------------

const CROP_VIEW: [u32; 2] = [400, 300];
const CHUNK: usize = 4;

/// A top-down close-up of the domain centre from 1.5 km, offset by `dx_km` east.
fn close_up(scene: &SceneInfo, dx_km: f64) -> ViewState {
    let c = scene.grid.node_world_km(scene.grid.shape.map(|n| n / 2));
    let mut s = ViewState::initial(scene);
    let cam = &mut s.camera;
    cam.target_km = [c.x + dx_km, c.y, 0.0];
    (cam.distance_km, cam.pitch_deg, cam.yaw_deg) = (1.5, 90.0, 180.0);
    s
}

/// The level-0 node box `[[i_lo, i_hi], [j_lo, j_hi]]` (fractional) of the ground (z = 0)
/// seen by the camera: the viewport's corner rays met with z = 0.
fn seen_nodes(g: &NodeGrid, camera: &Camera) -> [[f64; 2]; 2] {
    let inv = camera.matrices(CROP_VIEW).view_proj.inverse();
    let mut b = [[f64::MAX, f64::MIN], [f64::MAX, f64::MIN]];
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let p = |z: f64| {
            let v = inv * DVec4::new(x, y, z, 1.0);
            DVec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        };
        let (a, f) = (p(0.0), p(1.0));
        let w = a + (f - a) * (a.z / (a.z - f.z));
        // World Y ↔ i, world X ↔ j.
        let (i, j) =
            ((w.y * 1000.0 - g.origin_m[0]) / g.h_m[0], (w.x * 1000.0 - g.origin_m[1]) / g.h_m[1]);
        b = [[b[0][0].min(i), b[0][1].max(i)], [b[1][0].min(j), b[1][1].max(j)]];
    }
    b
}

/// The level and crop of `p`'s surface request.
fn surface_request(p: &Plan) -> (u8, Option<Crop>) {
    let k = p.pieces.iter().find(|pc| pc.surface).and_then(|pc| pc.request).expect("surface");
    let Source::Surface { crop } = k.source else { panic!("{k:?}") };
    (k.level, crop)
}

#[test]
fn a_close_up_requests_the_chunks_in_view_and_keeps_them_while_panning_within_the_margin() {
    let scene = (**common::single_store().scene()).clone();
    let mut mem = CropMemory::new(common::uniform_chunks(&scene, [CHUNK; 2]));
    let mut at = |dx: f64| {
        surface_request(&plan::plan(&scene, &close_up(&scene, dx), CROP_VIEW, Some(&mut mem)))
    };
    let (level, crop) = at(0.0);
    assert_eq!(level, 0, "a 1.5 km top-down view needs level 0");
    let crop = crop.expect("a close-up surface request is cropped");
    let shape = scene.grid.shape;
    let seen = seen_nodes(&scene.grid, &close_up(&scene, 0.0).camera);
    for a in 0..2 {
        let [lo, hi] = crop[a].map(|v| v as usize);
        assert!(lo % CHUNK == 0 && (hi % CHUNK == 0 || hi == shape[a]), "aligned: {crop:?}");
        assert!(hi - lo < shape[a], "smaller than the surface: {crop:?}");
        // Every chunk touches the view or is the one chunk of margin.
        let first = (seen[a][0].floor().max(0.0) as usize / CHUNK).saturating_sub(1) * CHUNK;
        let last = ((seen[a][1].ceil() as usize).min(shape[a] - 1) / CHUNK + 2) * CHUNK;
        assert!(lo >= first && hi <= last.min(shape[a]), "axis {a}: {crop:?} vs {seen:?}");
        assert!(
            lo as f64 <= seen[a][0].max(0.0) && hi as f64 >= seen[a][1].min(shape[a] as f64 - 1.0)
        );
    }
    // 0.3 km = 1.5 nodes, less than one chunk: the same request. 3 km leaves the margin.
    assert_eq!(at(0.3), (0, Some(crop)));
    let (_, moved) = at(3.0);
    assert!(moved.is_some() && moved != Some(crop), "{moved:?}");
}

#[test]
fn a_close_side_face_requests_only_the_columns_in_view() {
    let scene = (**common::single_store().scene()).clone();
    let g = scene.grid;
    // From the south, 1.5 km from the middle of the low-i face (world Y ↔ i).
    let c = g.node_world_km([0, g.shape[1] / 2, g.shape[2] / 2]);
    let mut s = ViewState::initial(&scene);
    let cam = &mut s.camera;
    cam.target_km = c.to_array();
    (cam.distance_km, cam.pitch_deg, cam.yaw_deg) = (1.5, 5.0, 180.0);
    let mut mem = CropMemory::new(common::uniform_chunks(&scene, [CHUNK; 2]));
    let p = plan::plan(&scene, &s, CROP_VIEW, Some(&mut mem));
    let crops: Vec<(Axis, Crop)> = (p.keys(p.frame).into_iter())
        .filter_map(|k| match k.source {
            Source::Plane { axis, crop: Some(c), .. } => Some((axis, c)),
            _ => None,
        })
        .collect();
    assert!(!crops.is_empty(), "the face is requested cropped: {:?}", p.keys(p.frame));
    let n = |b: usize| scene.levels[0].shape[b] as u32;
    for (axis, crop) in crops {
        let (a, lateral) = (axis.index(), 1 - axis.index());
        assert_eq!(crop[a], [0, n(a)], "the normal's range is the plane");
        assert!(crop[lateral][1] - crop[lateral][0] < n(lateral), "{crop:?}");
    }
}
