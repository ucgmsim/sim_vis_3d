//! Restructure Step 3a: the piece planner (`svs_engine::piece`) beside the old path.
//!
//! The heart: for both fixtures over many views, the draws `Renderer::draws_from_pieces`
//! makes from `piece::Plan::resolve` equal today's `slice_draws` (uniform bytes, texture
//! identity, statics choice, outline vertices, order), with culled pieces kept; dropping
//! them removes only off-screen draws. Also `resolve` with synthetic crops, crop identity
//! and hidden slices in `plan.planes`.

mod common;

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use svs_core::{Axis, Companding, Projection, SceneInfo};
use svs_engine::piece::{self, CropMemory, Owner, Piece};
use svs_engine::{Chunks, DataKey, FACE_ID_BASE, Face, Source, apply_crops, plan, scene_info};
use svs_render::geom::{self, Quad};
use svs_render::{
    DrawClips, GpuContext, PieceTexture, Renderer, ResidentGrid, ResidentPlane, ResidentStatic,
    ResidentView, ResidentVolume, SliceDrawRecord, StaticScene, ViewInputs, upload,
};
use svs_session::{BlockState, Orientation, Slice, SliceLayer, ViewState};
use svs_store::{SceneStore, StaticField, TexFrame};

const VP: [u32; 2] = [320, 240];

#[derive(Clone)]
enum Tex {
    Volume(ResidentVolume),
    Static(ResidentStatic),
    Plane(wgpu::Texture, Companding, [u32; 2]),
}

fn crop_offset(source: Source) -> [u32; 2] {
    match source {
        Source::Surface { crop: Some(c) } => [c[0][0], c[1][0]],
        Source::Plane { axis, crop: Some(c), .. } => {
            std::array::from_fn(|a| if a == axis.index() { 0 } else { c[a][0] })
        }
        _ => [0; 2],
    }
}

fn read(store: &dyn SceneStore, k: &DataKey) -> TexFrame {
    let (g, l, f) = (k.grid, k.level, k.frame as usize);
    match k.source {
        Source::Volume => store.read_grid_frame(g, l, f),
        Source::Plane { axis, index, crop } => {
            store.read_grid_plane(g, axis, index as usize, f, l, crop)
        }
        Source::Static(w) => store.read_grid_static(g, w, l),
        Source::Surface { crop } => store.read_surface(f, l, crop),
    }
    .unwrap_or_else(|e| panic!("read {k:?}: {e}"))
}

/// As `Engine::upload`.
fn upload_key(gpu: &GpuContext, k: &DataKey, t: &TexFrame) -> Tex {
    match k.source {
        Source::Volume | Source::Surface { .. } => {
            let mut v = ResidentVolume::upload(gpu, k.level, k.frame, t).unwrap();
            v.offset = crop_offset(k.source);
            Tex::Volume(v)
        }
        Source::Static(_) => Tex::Static(ResidentStatic::upload(gpu, k.level, t).unwrap()),
        Source::Plane { .. } => Tex::Plane(
            upload::texture_3d(gpu, "svs plane", t.dims, &t.buf).unwrap(),
            t.buf.companding().unwrap_or(Companding::standard(1.0, 1.0).unwrap()),
            crop_offset(k.source),
        ),
    }
}

struct Ctx {
    store: Arc<dyn SceneStore>,
    scene: SceneInfo,
    gpu: GpuContext,
    renderer: Renderer,
    tex: HashMap<DataKey, Tex>,
}

impl Ctx {
    fn new(store: Arc<dyn SceneStore>, gpu: GpuContext) -> Ctx {
        let scene = scene_info(&*store);
        let statics = StaticScene {
            luts: store.meta().luts.clone(),
            rupture: store.rupture().cloned().map(Arc::new),
        };
        let renderer = Renderer::new(&gpu, &scene, &statics);
        Ctx { store, scene, gpu, renderer, tex: HashMap::new() }
    }

    fn load(&mut self, keys: &[DataKey]) {
        for k in keys {
            if !self.tex.contains_key(k) {
                let t = read(&*self.store, k);
                let up = upload_key(&self.gpu, k, &t);
                self.tex.insert(*k, up);
            }
        }
    }
}

/// The old renderer inputs, as `Engine::draw` and `render_state` build them.
fn old_inputs(
    ctx: &Ctx,
    state: &ViewState,
    p: &svs_engine::Plan,
    frame: u32,
) -> (ResidentView, ViewState, DrawClips) {
    let get = |k: &DataKey| ctx.tex.get(k);
    let mut resident = ResidentView::default();
    for &(grid, level) in &p.volumes {
        let mut r = ResidentGrid { grid, ..Default::default() };
        if let Some(Tex::Volume(v)) = get(&DataKey { grid, source: Source::Volume, level, frame }) {
            r.volume = Some(v.clone());
        }
        for s in &p.statics {
            let key = DataKey { grid, source: Source::Static(*s), level, frame: 0 };
            if let Some(Tex::Static(st)) = get(&key) {
                match s {
                    StaticField::Vs => r.vs = Some(st.clone()),
                    StaticField::PeakMag => r.peak = Some(st.clone()),
                    StaticField::SurfaceVs => resident.surface_vs = Some(st.clone()),
                }
            }
        }
        resident.grids.push(r);
    }
    for pl in &p.planes {
        let Some(source) = pl.source else { continue };
        let key = DataKey { grid: pl.grid, source, level: pl.level, frame };
        match (source, get(&key)) {
            (Source::Surface { .. }, Some(Tex::Volume(v))) => resident.surface = Some(v.clone()),
            (Source::Plane { index, .. }, Some(Tex::Plane(t, c, offset))) => {
                let dup = resident.planes.iter().any(|r| {
                    r.slice_id == pl.render_id
                        && r.grid == pl.grid
                        && r.level == pl.level
                        && r.index == index
                });
                if !dup {
                    resident.planes.push(ResidentPlane {
                        slice_id: pl.render_id,
                        level: pl.level,
                        index,
                        frame,
                        texture: t.clone(),
                        companding: *c,
                        grid: pl.grid,
                        offset: *offset,
                    })
                }
            }
            _ => {}
        }
    }
    let mut rs = state.clone();
    let mut clips = DrawClips::default();
    rs.slices = Vec::new();
    for pl in &p.planes {
        if pl.surface {
            clips.surface = pl.clip;
            continue;
        }
        rs.slices.push(Slice {
            id: pl.render_id,
            orientation: pl.orientation,
            visible: true,
            layer: pl.layer,
            label: None,
        });
        if let Some(c) = pl.clip {
            clips.slices.push((pl.render_id, c));
        }
    }
    rs.layers.surface = p.planes.iter().any(|pl| pl.surface);
    (resident, rs, clips)
}

fn render_id(state: &ViewState, o: Owner) -> u32 {
    match o {
        Owner::Face(f) => FACE_ID_BASE + Face::ALL.iter().position(|&x| x == f).unwrap() as u32,
        Owner::Slice(n) => state.slices[n].id,
    }
}

fn piece_textures(ctx: &Ctx, keys: &HashSet<DataKey>) -> HashMap<DataKey, PieceTexture> {
    let mut m = HashMap::new();
    for k in keys {
        let Some(place) = piece::tex_place(k) else { continue };
        let (texture, companding) = match &ctx.tex[k] {
            Tex::Volume(v) => (v.texture.clone(), v.companding),
            Tex::Plane(t, c, _) => (t.clone(), *c),
            Tex::Static(_) => continue,
        };
        m.insert(*k, PieceTexture { texture, companding, place });
    }
    m
}

fn diff(a: &SliceDrawRecord, b: &SliceDrawRecord) -> String {
    let mut out = Vec::new();
    if a.uniform != b.uniform {
        let words = |u: &[u8]| -> Vec<u32> {
            u.as_chunks::<4>().0.iter().map(|w| u32::from_ne_bytes(*w)).collect()
        };
        let (f, g) = (words(&a.uniform), words(&b.uniform));
        let idx: Vec<usize> = (0..f.len()).filter(|&i| f[i] != g[i]).collect();
        out.push(format!("uniform words {idx:?}"));
    }
    if a.texture != b.texture {
        out.push(format!("texture {:?} vs {:?}", a.texture.is_some(), b.texture.is_some()));
    }
    if a.blend_texture != b.blend_texture {
        out.push("blend texture".into());
    }
    if (a.grid, a.top, a.cells) != (b.grid, b.top, b.cells) {
        out.push(format!(
            "grid/top/cells {:?} vs {:?}",
            (a.grid, a.top, a.cells),
            (b.grid, b.top, b.cells)
        ));
    }
    if a.outline != b.outline {
        out.push(format!("outline {} vs {} vertices", a.outline.len(), b.outline.len()));
    }
    out.join("; ")
}

#[derive(Default, Debug)]
struct Tally {
    views: usize,
    draws: usize,
    old_draws: usize,
    culled: usize,
    cropped: usize,
    blends: usize,
}

/// Checks one view; adds to `tally`.
fn check(ctx: &mut Ctx, name: &str, state: &ViewState, chunks: Option<&Chunks>, tally: &mut Tally) {
    let scene = ctx.scene.clone();
    let frame = state.time.frame;
    let mut old = plan(&scene, state, VP);
    if let Some(c) = chunks {
        apply_crops(&mut old, &scene, c, &mut HashMap::new());
    }
    let mem = || chunks.map(|c| CropMemory::new(c.clone()));
    let all = piece::plan_with(&scene, state, VP, mem().as_mut(), true);
    let shown = piece::plan_with(&scene, state, VP, mem().as_mut(), false);
    assert_eq!(piece::plan(&scene, state, VP, mem().as_mut()), shown, "{name}: plan()");

    // Decode keys: today's, less a surface frame the old planner requested under a depth
    // plane at k = 0 (never drawn; the piece planner drops it).
    let old_keys = old.keys(frame);
    let new_keys = shown.keys(frame);
    assert_eq!(all.keys(frame), new_keys, "{name}: culled pieces request nothing");
    let surface_drawn = shown.pieces.iter().any(|p| p.surface);
    for k in &new_keys {
        assert!(old_keys.contains(k), "{name}: new key {k:?} not requested today");
    }
    for k in &old_keys {
        assert!(
            new_keys.contains(k) || matches!(k.source, Source::Surface { .. }) && !surface_drawn,
            "{name}: key {k:?} lost"
        );
    }
    let mut order: Vec<DataKey> =
        old_keys.iter().filter(|k| new_keys.contains(k)).copied().collect();
    let mut new_order = new_keys.clone();
    // The surface key moves after the free slices' keys (draw order).
    let not_surface = |k: &DataKey| !matches!(k.source, Source::Surface { .. });
    order.retain(not_surface);
    new_order.retain(not_surface);
    assert_eq!(order, new_order, "{name}: key order");

    ctx.load(&old_keys);
    let resident: HashSet<DataKey> = old_keys.iter().copied().collect();

    // Today's draws.
    let (res_view, rs, clips) = old_inputs(ctx, state, &old, frame);
    let old_draws = ctx.renderer.slice_draw_records(
        &ViewInputs { state: &rs, camera: &state.camera, size: VP },
        &res_view,
        &clips,
    );

    // Pieces, culled kept.
    let textures = piece_textures(ctx, &resident);
    let view = ViewInputs { state, camera: &state.camera, size: VP };
    let pieces = all.resolve(&|k| resident.contains(k));
    let dps: Vec<_> = pieces.iter().map(Piece::draw_piece).collect();
    let new_draws = ctx.renderer.piece_draw_records(&view, &dps, &textures);
    assert_eq!(new_draws.len(), pieces.len());

    // Today a plane is drawn once per planned piece run (`render_state` pushes one
    // synthetic slice per old planned piece): repeat each plane's draws that many times.
    let mut expected = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let o = pieces[i].owner;
        let surface = pieces[i].surface;
        let j = (i..pieces.len())
            .find(|&j| pieces[j].owner != o || pieces[j].surface != surface)
            .unwrap_or(pieces.len());
        let reps = if surface {
            1
        } else {
            let id = render_id(state, o);
            old.planes.iter().filter(|pl| !pl.surface && pl.render_id == id).count()
        };
        for _ in 0..reps {
            expected.extend(new_draws[i..j].iter().cloned());
        }
        i = j;
    }
    assert_eq!(
        expected.len(),
        old_draws.len(),
        "{name}: draw count (pieces {}, old planned {})",
        pieces.len(),
        old.planes.len()
    );
    for (n, (a, b)) in expected.iter().zip(&old_draws).enumerate() {
        assert!(a == b, "{name}: draw {n} differs: {}", diff(a, b));
    }

    // Statics: the same lower-grid groups and surface Vs.
    let old_lower: Vec<u8> = res_view.grids.iter().map(|g| g.grid).filter(|&g| g > 0).collect();
    let new_lower: Vec<u8> = all.volumes.iter().map(|k| k.grid).filter(|&g| g > 0).collect();
    assert_eq!(old_lower, new_lower, "{name}: statics groups");
    let new_svs = all
        .statics
        .iter()
        .any(|k| k.source == Source::Static(StaticField::SurfaceVs) && resident.contains(k));
    assert_eq!(res_view.surface_vs.is_some(), new_svs, "{name}: surface Vs group");

    // Culled dropped: exactly the off-screen pieces go, the outline moves to the first
    // remaining piece of its plane.
    let shown_pieces = shown.resolve(&|k| resident.contains(k));
    let shown_dps: Vec<_> = shown_pieces.iter().map(Piece::draw_piece).collect();
    let shown_draws = ctx.renderer.piece_draw_records(&view, &shown_dps, &textures);
    let mut want: Vec<SliceDrawRecord> = Vec::new();
    let mut outline_of: HashMap<Owner, Vec<glam::DVec3>> = HashMap::new();
    let mut seen: HashSet<Owner> = HashSet::new();
    for (p, d) in pieces.iter().zip(&new_draws) {
        if !d.outline.is_empty() {
            outline_of.insert(p.owner, d.outline.clone());
        }
        if p.culled {
            tally.culled += 1;
            let g = &scene.grids[usize::from(p.part.grid)];
            let shown_level = svs_engine::select_level_shown(
                &state.camera,
                VP,
                &p.quad.corners(),
                p.axis,
                &g.levels,
                scene.topography.as_deref(),
            );
            assert!(shown_level.is_none(), "{name}: a culled piece is on screen: {p:?}");
            continue;
        }
        let mut d = d.clone();
        if !p.surface && seen.insert(p.owner) {
            d.outline = outline_of.get(&p.owner).cloned().unwrap_or_default();
        }
        want.push(d);
    }
    assert_eq!(shown_draws.len(), want.len(), "{name}: culled-dropped count");
    for (n, (a, b)) in shown_draws.iter().zip(&want).enumerate() {
        assert!(a == b, "{name}: culled-dropped draw {n} differs: {}", diff(a, b));
    }

    tally.views += 1;
    tally.draws += new_draws.len();
    tally.old_draws += old_draws.len();
    tally.cropped += all.pieces.iter().filter(|p| p.tex_xy.is_some()).count();
    tally.blends += pieces.iter().filter(|p| p.blend.is_some()).count();
}

fn slice(id: u32, orientation: Orientation, layer: SliceLayer) -> Slice {
    Slice { id, orientation, visible: true, layer, label: None }
}

/// The views compared, each named.
fn views(scene: &SceneInfo) -> Vec<(String, ViewState)> {
    let base = ViewState::initial(scene);
    let [ni, nj, nk] = scene.grid.shape.map(|n| n as u32);
    let full = BlockState::full(scene);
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
    let mut cuts: Vec<(String, BlockState)> = vec![("full".into(), full)];
    let mut cut = |name: String, a: usize, side: usize, v: u32| {
        let mut b = full;
        b.cuts[a][side] = v;
        cuts.push((name, b));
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
            s.block = *b;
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
            s.block.cuts[0][1] = ni / 2;
            s.slices = vec![
                slice(1, Orientation::Depth { k: nk / 2 }, layer),
                slice(2, Orientation::NorthSouth { j: nj / 2 }, layer),
                slice(3, Orientation::EastWest { i: 3 * ni / 4 }, layer),
            ];
            out.push((format!("{cname}/slices-{layer:?}"), s.clone()));
            // A depth slice at k = 0 (no surface under it) and one hidden in the block.
            s.slices.push(slice(4, Orientation::Depth { k: 0 }, layer));
            s.slices.push(slice(5, Orientation::EastWest { i: ni / 4 }, layer));
            out.push((format!("{cname}/slices-top-{layer:?}"), s));
        }
    }
    // Face layers (Vs at k = 0 samples the volume and the surface Vs).
    for (cname, cam) in cams.iter().take(2).chain(cams.iter().skip(6)) {
        for layer in layers {
            let mut s = cam.clone();
            s.display.face_layer = layer;
            out.push((format!("{cname}/face-{layer:?}"), s.clone()));
            s.block.cuts[0][0] = ni / 3;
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

fn run(store: Arc<dyn SceneStore>, chunk: Option<[usize; 2]>, label: &str) -> Tally {
    let mut ctx = Ctx::new(store.clone(), common::gpu());
    let chunks = chunk.map(|_| Chunks::of(&*store, &ctx.scene));
    let mut tally = Tally::default();
    let scene = ctx.scene.clone();
    for (name, s) in views(&scene) {
        check(&mut ctx, &format!("{label}:{name}"), &s, chunks.as_ref(), &mut tally);
    }
    eprintln!("{label}: {tally:?}");
    tally
}

#[test]
fn pieces_draw_exactly_what_slice_draws_draws() {
    let single = run(common::single(), None, "single");
    let multi = run(common::multigrid(), None, "multigrid");
    assert!(single.blends > 0 && multi.blends > 0, "slab blends compared");
    assert!(single.culled + multi.culled > 0, "culled pieces compared");
}

#[test]
fn pieces_draw_exactly_what_slice_draws_draws_with_crops() {
    // Small lateral chunks, so close views crop on the small fixtures.
    let single = run(common::Counting::single().with_chunk([4, 4]), Some([4, 4]), "single/crops");
    let multi =
        run(common::Counting::multigrid().with_chunk([4, 4]), Some([4, 4]), "multigrid/crops");
    assert!(single.cropped > 0 && multi.cropped > 0, "crops compared");
}

// ---------------------------------------------------------------------------------------
// resolve, crops and planes (no GPU)
// ---------------------------------------------------------------------------------------

#[test]
fn resolve_falls_back_to_the_coarse_volume() {
    let scene = scene_info(&*common::single());
    let s = ViewState::initial(&scene);
    let p = piece::plan(&scene, &s, VP, None);
    assert!(p.pieces.iter().any(|pc| pc.tex.is_some()), "plane textures wanted");
    let vols: HashSet<DataKey> = p.volumes.iter().copied().collect();
    let r = p.resolve(&|k| vols.contains(k));
    assert_eq!(r.len(), p.pieces.len(), "no crop, no split");
    for (a, b) in r.iter().zip(&p.pieces) {
        assert_eq!(a.tex, Some(b.fallback));
        assert_eq!(a.blend, None, "no blend without its textures");
        assert_eq!(a.quad, b.quad);
        assert_eq!(a.outline, b.outline);
    }
    let r = p.resolve(&|_| false);
    assert!(r.iter().all(|pc| pc.tex.is_none() && pc.blend.is_none()), "nothing resident");
}

#[test]
fn split_quad_is_inside_then_minus_x_plus_x_minus_y_plus_y() {
    let q = Quad {
        corner: glam::DVec3::new(0.0, 0.0, -1.0),
        edge_x: glam::DVec3::new(10.0, 0.0, 0.0),
        edge_y: glam::DVec3::new(0.0, 10.0, 0.0),
    };
    let parts = piece::split_quad(&q, Some([[2.0, 4.0], [3.0, 5.0]]));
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
    assert_eq!(piece::split_quad(&q, Some([[0.0, 4.0], [0.0, 10.0]])).len(), 2);
    assert_eq!(piece::split_quad(&q, None), vec![(q, true)]);
}

#[test]
fn resolve_splits_a_cropped_resident_texture() {
    for store in [common::Counting::single(), common::Counting::multigrid()] {
        let store = store.with_chunk([4, 4]);
        let scene = scene_info(&*store);
        let chunks = Chunks::of(&*store, &scene);
        let (mut found, mut strips) = (0, 0);
        for (_, s) in views(&scene) {
            let p = piece::plan(&scene, &s, VP, Some(&mut CropMemory::new(chunks.clone())));
            let keys: HashSet<DataKey> = p.keys(s.time.frame).into_iter().collect();
            let r = p.resolve(&|k| keys.contains(k));
            let mut at = 0;
            for pc in &p.pieces {
                // The resolved pieces of `pc`: what `split_quad` gives for the crop of its
                // texture and its blend partner's.
                let crop = match (pc.tex_xy, pc.blend.and_then(|b| b.partner_xy)) {
                    (Some(a), Some(b)) => Some(std::array::from_fn(|n| {
                        [a[n][0].max(b[n][0]), a[n][1].min(b[n][1]).max(a[n][0].max(b[n][0]))]
                    })),
                    (x, None) | (None, x) => x,
                };
                let split = piece::split_quad(&pc.quad, crop);
                let mine = &r[at..at + split.len()];
                at += split.len();
                for (n, (q, (quad, fine))) in mine.iter().zip(&split).enumerate() {
                    assert_eq!(q.quad, *quad);
                    assert_eq!(
                        q.tex,
                        if *fine { pc.tex.or(Some(pc.fallback)) } else { Some(pc.fallback) }
                    );
                    assert_eq!(q.outline.is_some(), n == 0 && pc.outline.is_some());
                    if !fine {
                        assert_eq!(q.blend, None, "strips do not blend");
                    }
                }
                if crop.is_some() {
                    found += 1;
                    strips += split.len() - 1;
                    assert!(split[0].1, "the inside first");
                }
            }
            assert_eq!(at, r.len());
        }
        assert!(found > 0 && strips > 0, "crops split ({found} cropped, {strips} strips)");
    }
}

#[test]
fn a_blend_is_kept_only_with_its_partner() {
    let scene = scene_info(&*common::single());
    let s = ViewState::initial(&scene);
    let p = piece::plan(&scene, &s, VP, None);
    let keys: HashSet<DataKey> = p.keys(s.time.frame).into_iter().collect();
    let without = |gone: DataKey| {
        let keys = &keys;
        p.resolve(&move |k| *k != gone && keys.contains(k))
    };
    let rest = p
        .pieces
        .iter()
        .position(|pc| pc.blend.is_some_and(|b| !b.primary_is_l0))
        .expect("a rest piece blends with the slab");
    let all = p.resolve(&|k| keys.contains(k));
    assert!(all[rest].blend.is_some());
    let partner = p.pieces[rest].blend.unwrap().partner;
    assert_eq!(partner.level, 0, "the rest piece's partner is the slab's level 0");
    assert_eq!(without(partner)[rest].blend, None);

    let slab = p
        .pieces
        .iter()
        .position(|pc| pc.blend.is_some_and(|b| b.primary_is_l0))
        .expect("a slab piece blends with the rest");
    let b = p.pieces[slab].blend.unwrap();
    assert!(all[slab].blend.is_some());
    // The slab's own level-0 texture gone: no blend (the piece samples the volume).
    assert_eq!(without(p.pieces[slab].tex.unwrap())[slab].blend, None);
    if b.partner != p.pieces[slab].fallback {
        // The rest's plane gone: today's renderer blends with the coarsest volume.
        let r = without(b.partner);
        let kept = r[slab].blend.expect("blend with the volume");
        assert_eq!(kept.partner, p.pieces[slab].fallback);
        assert_eq!(kept.z_km, b.z_fallback_km);
    }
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
        let store = store.with_chunk([4, 4]);
        let mut scene = scene_info(&*store);
        // A synthetic coarser level on every grid, so level 1 is not the coarsest and
        // slab and rest pieces at level 1 share a plane request (hence one crop).
        let mut m = HashMap::new();
        for (n, g) in scene.grids.iter_mut().enumerate() {
            let mut extra = *g.levels.last().unwrap();
            extra.level += 1;
            extra.factors = extra.factors.map(|f| f * 2);
            extra.shape = extra.shape.map(|s| s.div_ceil(2));
            extra.h_m = extra.h_m.map(|h| h * 2.0);
            g.levels.push(extra);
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
            let p = piece::plan(&scene, &s, VP, mem().as_mut());
            // The decode keys are today's (crop union = the old merged piece's crop).
            let mut old = plan(&scene, &s, VP);
            apply_crops(&mut old, &scene, &chunks, &mut HashMap::new());
            let old_keys: HashSet<DataKey> = old.keys(0).into_iter().collect();
            assert!(p.keys(0).iter().all(|k| old_keys.contains(k)));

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
fn hidden_slices_are_planes_without_pieces() {
    let scene = scene_info(&*common::single());
    let mut s = ViewState::initial(&scene);
    let k = scene.grid.shape[2] as u32 / 2;
    s.slices = vec![slice(7, Orientation::Depth { k }, SliceLayer::Wave)];
    let p = piece::plan(&scene, &s, VP, None);
    let pl = p.planes.iter().find(|pl| pl.owner == Owner::Slice(0)).expect("the slice's plane");
    assert!(pl.hidden, "inside the closed block");
    assert_eq!((pl.axis, pl.index0), (Axis::Z, k));
    assert_eq!(pl.outline, geom::axis_quad(&scene.grid, Axis::Z, k as usize).corners());
    assert!(p.pieces.iter().all(|pc| pc.owner != Owner::Slice(0)), "not drawn");
    assert!(p.planes.iter().any(|pl| matches!(pl.owner, Owner::Face(_)) && !pl.hidden));
    // An invisible slice is no plane at all; cut the block and the slice shows.
    s.block.cuts[0][1] = scene.grid.shape[0] as u32 / 2;
    let p = piece::plan(&scene, &s, VP, None);
    let pl = p.planes.iter().find(|pl| pl.owner == Owner::Slice(0)).unwrap();
    assert!(!pl.hidden);
    assert!(p.pieces.iter().any(|pc| pc.owner == Owner::Slice(0)));
    s.slices[0].visible = false;
    let p = piece::plan(&scene, &s, VP, None);
    assert!(p.planes.iter().all(|pl| pl.owner != Owner::Slice(0)));
}
