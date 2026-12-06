//! The piece model (`svs::plan`): planning rules (one piece per part a vertical
//! plane crosses, levels the part allows, the surface-drop rule, culling, crop identity)
//! and `Plan::resolve` (fallbacks, the finest resident texture while data arrives, crop
//! strips, slab blends, surface Vs). No GPU.

mod common;

use std::collections::{HashMap, HashSet};
use svs::camera::Projection;
use svs::crop::Chunks;
use svs::faces::Face;
use svs::plan::{self, CropMemory, Owner, Piece, Statics};
use svs::plan::{DataKey, Source};
use svs::render::geom::{self, Quad};
use svs::state::{CutSide, Cuts, Slice, SliceLayer, ViewState};
use svs_store::StaticField;
use svs_store::scene_info;
use svs_store::{Axis, SceneInfo};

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

/// Cut axis `a` (`[i, j, k]`) on `side` (0 lo, 1 hi) to node `index`.
fn cut_at(scene: &SceneInfo, s: &mut ViewState, a: usize, side: usize, index: u32) {
    let axis = [Axis::X, Axis::Y, Axis::Z][a];
    let side = [CutSide::Lo, CutSide::Hi][side];
    s.set_cut_index(scene, axis, side, index);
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

// ---------------------------------------------------------------------------------------
// planning
// ---------------------------------------------------------------------------------------

#[test]
fn a_vertical_plane_is_one_piece_per_part_it_crosses() {
    let scene = scene_info(&*common::multigrid_store());
    let parts = scene.parts();
    let s = ViewState::initial(&scene);
    let p = plan::plan(&scene, &s, [4000, 3000], None);
    let mut seen = 0;
    for pl in p.planes.iter().filter(|pl| pl.axis != Axis::Z) {
        let pieces: Vec<&Piece> = p.pieces.iter().filter(|pc| pc.owner == pl.owner).collect();
        // Each part the plane's z range crosses, top down, meeting edge to edge.
        let zq =
            pl.outline.iter().fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]);
        let crossed: Vec<_> = parts
            .iter()
            .filter(|q| {
                let [zb, zt] = q.z_range_km(&scene.grid, zq[0], zq[1]);
                zt - zb > 1e-12
            })
            .collect();
        assert_eq!(pieces.len(), crossed.len(), "{:?}", pl.owner);
        for (pc, part) in pieces.iter().zip(&crossed) {
            assert_eq!(pc.part, **part);
            let [zb, zt] = part.z_range_km(&scene.grid, zq[0], zq[1]);
            let z: Vec<f64> = pc.quad.corners().iter().map(|c| c.z).collect();
            let (lo, hi) = (
                z.iter().copied().fold(f64::MAX, f64::min),
                z.iter().copied().fold(f64::MIN, f64::max),
            );
            assert!((lo - zb).abs() < 1e-9 && (hi - zt).abs() < 1e-9, "{lo} {hi} vs {zb} {zt}");
        }
        assert!(pieces[0].outline.is_some() && pieces[1..].iter().all(|pc| pc.outline.is_none()));
        seen += 1;
    }
    assert!(seen >= 2 && parts.len() >= 3, "side faces of a stack ({seen}, {} parts)", parts.len());
}

#[test]
fn pieces_take_only_levels_their_part_allows() {
    for store in [common::single_store(), common::multigrid_store()] {
        let scene = scene_info(&*store);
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
    let scene = scene_info(&*common::single_store());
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
    let scene = scene_info(&*common::single_store());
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
        let scene = scene_info(&*store);
        let parts = scene.parts();
        for (_, s) in views(&scene) {
            let p = plan::plan(&scene, &s, VP, None);
            for pl in p.planes.iter().filter(|pl| pl.axis != Axis::Z && !pl.hidden) {
                let n = p.pieces.iter().filter(|pc| pc.owner == pl.owner).count();
                let zq = pl
                    .outline
                    .iter()
                    .fold([f64::MAX, f64::MIN], |a, c| [a[0].min(c.z), a[1].max(c.z)]);
                let crossed = (parts.iter())
                    .filter(|q| {
                        let [zb, zt] = q.z_range_km(&scene.grid, zq[0], zq[1]);
                        zt - zb > 1e-12
                    })
                    .count();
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
    let scene = scene_info(&*common::single_store());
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
    let scene = with_extra_level(scene_info(&*common::single_store()));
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
    let at = |r: &svs::render::DrawList<DataKey>| r.pieces[i].tex;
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
    for store in [common::Counting::single(), common::Counting::multigrid()] {
        let store = store.with_chunk([4, 4]);
        let scene = scene_info(&*store);
        let chunks = Chunks::of(&*store, &scene);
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
    let scene = scene_info(&*common::single_store());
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
    let scene = scene_info(&*common::single_store());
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
    for store in [common::Counting::single(), common::Counting::multigrid()] {
        // Level 1 not the coarsest, so slab and rest pieces at level 1 share a plane
        // request (hence one crop).
        let scene = with_extra_level(scene_info(&*store));
        let mut m = HashMap::new();
        for (n, g) in scene.grids.iter().enumerate() {
            for l in 0..g.levels.len() as u8 {
                m.insert((n as u8, l, false), [4, 4]);
                m.insert((n as u8, l, true), [4, 4]);
            }
        }
        let chunks = Chunks::from_map(m);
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
    let scene = scene_info(&*common::single_store());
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
