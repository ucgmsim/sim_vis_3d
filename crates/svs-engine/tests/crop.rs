//! WP-L2: cropped plane and surface reads (only the chunks the view needs, one chunk of
//! margin, hysteresis), the coarse fallback around a crop, and coarse-first presentation.

mod common;

use common::{Counting, Kind, engine, gpu, options, submit, tick_until, tick_until_ready};
use glam::{DVec3, DVec4};
use std::time::{Duration, Instant};
use svs_core::Camera;
use svs_engine::Engine;
use svs_session::{CameraPatch, Command, SessionHandle};

const VIEW: [u32; 2] = [400, 300];
const CHUNK: usize = 4;

/// A top-down close-up of the domain centre, offset by `dx_km` east.
fn close_up(e: &Engine, dx_km: f64) -> u64 {
    let g = e.scene().grid;
    let c = g.node_world_km(g.shape.map(|n| n / 2));
    submit(
        e,
        vec![Command::SetCamera {
            camera: CameraPatch {
                target_km: Some([c.x + dx_km, c.y, 0.0]),
                distance_km: Some(1.5),
                pitch_deg: Some(90.0),
                yaw_deg: Some(180.0),
                ..Default::default()
            },
        }],
    )
}

/// The level-0 node box `[[i_lo, i_hi], [j_lo, j_hi]]` (fractional) of the ground (z = 0)
/// seen by the camera: the viewport's corner rays met with z = 0.
fn seen_nodes(e: &Engine, camera: &Camera) -> [[f64; 2]; 2] {
    let inv = camera.matrices(VIEW).view_proj.inverse();
    let g = e.scene().grid;
    let mut b = [[f64::MAX, f64::MIN], [f64::MAX, f64::MIN]];
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let p = |z: f64| {
            let v = inv * DVec4::new(x, y, z, 1.0);
            DVec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        };
        let (a, f) = (p(0.0), p(1.0));
        let t = a.z / (a.z - f.z);
        let w = a + (f - a) * t;
        // World Y ↔ i, world X ↔ j.
        let (i, j) =
            ((w.y * 1000.0 - g.origin_m[0]) / g.h_m[0], (w.x * 1000.0 - g.origin_m[1]) / g.h_m[1]);
        b = [[b[0][0].min(i), b[0][1].max(i)], [b[1][0].min(j), b[1][1].max(j)]];
    }
    b
}

fn surface_crops(store: &Counting) -> Vec<(u8, Option<[[u32; 2]; 2]>)> {
    store.calls().iter().filter(|c| c.kind == Kind::Surface).map(|c| (c.level, c.crop)).collect()
}

#[test]
fn only_the_chunks_the_view_needs_are_requested() {
    let store = Counting::analytic().with_chunk([CHUNK; 2]);
    let e = engine(store.clone(), None, options(2, VIEW));
    tick_until_ready(&e);
    store.clear();
    close_up(&e, 0.0);
    tick_until_ready(&e);
    let crops = surface_crops(&store);
    assert!(!crops.is_empty(), "the close-up reads the surface");
    let shape = e.scene().grid.shape;
    let seen = seen_nodes(&e, &e.snapshot().state.camera);
    for (level, crop) in crops {
        assert_eq!(level, 0, "a 1.5 km top-down view needs level 0");
        let crop = crop.expect("a close-up surface read is cropped");
        for a in 0..2 {
            let [lo, hi] = crop[a].map(|v| v as usize);
            assert!(lo % CHUNK == 0 && (hi % CHUNK == 0 || hi == shape[a]), "aligned: {crop:?}");
            assert!(hi - lo < shape[a], "smaller than the surface: {crop:?}");
            // Every chunk read touches the view or is the one chunk of margin.
            let first = (seen[a][0].floor().max(0.0) as usize / CHUNK).saturating_sub(1) * CHUNK;
            let last = ((seen[a][1].ceil() as usize).min(shape[a] - 1) / CHUNK + 2) * CHUNK;
            assert!(lo >= first && hi <= last.min(shape[a]), "axis {a}: {crop:?} vs {seen:?}");
            assert!(
                lo as f64 <= seen[a][0].max(0.0)
                    && hi as f64 >= seen[a][1].min(shape[a] as f64 - 1.0)
            );
        }
    }
}

#[test]
fn panning_by_less_than_the_margin_requests_nothing() {
    let store = Counting::analytic().with_chunk([CHUNK; 2]);
    let e = engine(store.clone(), None, options(2, VIEW));
    close_up(&e, 0.0);
    tick_until_ready(&e);
    store.clear();
    // 0.3 km = 1.5 nodes, less than one 4-node chunk.
    close_up(&e, 0.3);
    tick_until_ready(&e);
    let planes: Vec<_> = store
        .calls()
        .into_iter()
        .filter(|c| matches!(c.kind, Kind::Surface | Kind::Plane(..)))
        .collect();
    assert!(planes.is_empty(), "a pan inside the margin re-reads nothing: {planes:?}");
    // A pan of 3 km leaves the margin: one new crop.
    close_up(&e, 3.0);
    tick_until_ready(&e);
    let crops = surface_crops(&store);
    assert!(!crops.is_empty() && crops.iter().all(|c| c.1.is_some()), "{crops:?}");
}

#[test]
fn a_scrub_shows_the_coarse_frame_first_then_refines() {
    let store = Counting::analytic();
    let e = engine(store.clone(), None, options(2, VIEW));
    close_up(&e, 0.0);
    tick_until_ready(&e);
    store.set_planes_open(false);
    submit(&e, vec![Command::SetFrame { frame: 7 }]);
    tick_until(&e, |e| e.status().shown_frame == 7);
    let st = e.status();
    assert!(!st.frame_stats.complete && !st.ready, "{st:?}");
    let coarse = (e.scene().levels.len() - 1) as u8;
    let top = st.frame_stats.levels.iter().find(|l| l.plane == "face:top").unwrap();
    assert_eq!((top.level, top.shown), (0, Some(coarse)), "drawn from the coarse volume");
    store.set_planes_open(true);
    tick_until_ready(&e);
    let st = e.status();
    let top = st.frame_stats.levels.iter().find(|l| l.plane == "face:top").unwrap();
    assert!(st.frame_stats.complete && top.shown == Some(0), "{st:?}");
}

fn background_pixels(rgba: &[u8]) -> usize {
    let [r, g, b] = svs_render::BACKGROUND_RGB;
    rgba.chunks(4).filter(|p| p[0] == r && p[1] == g && p[2] == b).count()
}

#[test]
fn a_cropped_close_up_draws_as_the_whole_plane_does() {
    let gpu = gpu();
    let render = |chunked: bool| {
        let store = Counting::analytic();
        let store = if chunked { store.with_chunk([CHUNK; 2]) } else { store };
        let e = engine(store.clone(), Some(gpu.clone()), options(2, VIEW));
        submit(&e, vec![Command::SetFrame { frame: 12 }]);
        close_up(&e, 0.4);
        tick_until_ready(&e);
        let crops = surface_crops(&store);
        assert_eq!(crops.iter().any(|c| c.1.is_some()), chunked, "{crops:?}");
        e.read_frame_rgba().unwrap().0
    };
    let (whole, cropped) = (render(false), render(true));
    assert_eq!(background_pixels(&whole), 0, "the face fills the view");
    let differ = whole.iter().zip(&cropped).filter(|(a, b)| a.abs_diff(**b) > 2).count();
    assert!(differ * 1000 < whole.len(), "{differ} channels differ");
}

#[test]
fn outside_a_stale_crop_the_coarse_volume_leaves_no_pixel_blank() {
    let store = Counting::analytic().with_chunk([CHUNK; 2]);
    let e = engine(store.clone(), Some(gpu()), options(2, VIEW));
    close_up(&e, -1.0);
    tick_until_ready(&e);
    assert_eq!(background_pixels(&e.read_frame_rgba().unwrap().0), 0);
    // The new crop never arrives: the old one is gone and the face is drawn from the
    // coarse volume (whole, then around any resident crop).
    store.set_planes_open(false);
    let rev = close_up(&e, 1.5);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_millis(300) {
        e.tick(Instant::now());
        std::thread::sleep(Duration::from_millis(5));
    }
    let st = e.status();
    assert!(st.frame_stats.revision == rev && !st.frame_stats.complete, "{st:?}");
    assert_eq!(background_pixels(&e.read_frame_rgba().unwrap().0), 0, "nothing blank");
    store.set_planes_open(true);
    tick_until_ready(&e);
    assert!(e.status().frame_stats.complete);
    assert_eq!(background_pixels(&e.read_frame_rgba().unwrap().0), 0);
}

#[test]
fn a_close_side_face_reads_only_the_columns_in_view() {
    let store = Counting::analytic().with_chunk([CHUNK; 2]);
    let e = engine(store.clone(), None, options(2, VIEW));
    tick_until_ready(&e);
    store.clear();
    // From the south, 1.5 km from the middle of the low-i face (world Y ↔ i).
    let g = e.scene().grid;
    let c = g.node_world_km([0, g.shape[1] / 2, g.shape[2] / 2]);
    submit(
        &e,
        vec![Command::SetCamera {
            camera: CameraPatch {
                target_km: Some([c.x, c.y, c.z]),
                distance_km: Some(1.5),
                pitch_deg: Some(5.0),
                yaw_deg: Some(180.0),
                ..Default::default()
            },
        }],
    );
    tick_until_ready(&e);
    let planes: Vec<_> = store
        .calls()
        .into_iter()
        .filter_map(|c| match c.kind {
            Kind::Plane(axis, _) => c.crop.map(|crop| (axis, crop)),
            _ => None,
        })
        .collect();
    assert!(!planes.is_empty(), "the face is read cropped: {:?}", store.calls());
    for (axis, crop) in planes {
        let a = axis.index();
        let lateral = 1 - a;
        let n = |b: usize| e.scene().levels[0].shape[b] as u32;
        assert_eq!(crop[a], [0, n(a)], "the normal's range is the plane");
        assert!(crop[lateral][1] - crop[lateral][0] < n(lateral), "{crop:?}");
    }
}
