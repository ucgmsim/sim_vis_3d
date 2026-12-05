//! CPU picking (§15.7) on the synthetic scene: rays from svs-core's camera.

mod common;

use common::*;
use svs_core::Axis;
use svs_session::{Orientation, PickTarget, SliceLayer};

fn fixture() -> (svs_core::SceneInfo, svs_render::StaticScene) {
    let store = svs_store::SyntheticStore::analytic();
    let scene = scene_info(&store);
    let statics = svs_render::StaticScene {
        luts: svs_core::Luts::reference(),
        rupture: svs_store::SceneStore::rupture(&store).cloned().map(std::sync::Arc::new),
    };
    (scene, statics)
}

#[test]
fn slice_hit_snaps_to_its_node() {
    let (scene, statics) = fixture();
    let g = scene.grid;
    let state = bare_state(&scene, &[(Orientation::Depth { k: 5 }, SliceLayer::Wave)]);
    let size = [304, 336];
    let cam = map_camera(&scene, 0.025, size);
    let node = [12usize, 30, 5];
    let (px, _) = cam.project(size, g.node_world_km(node).to_array());
    let hit = svs_render::pick(&scene, &statics, &state, &cam.ray_through_pixel(size, px)).unwrap();
    assert_eq!(hit.target, PickTarget::Slice { id: 1 });
    assert_eq!(hit.node, [12, 30, 5]);
    assert!((hit.hit_km[2] - g.node_world_km(node).z).abs() < 1e-9);
    // Off the slice: nothing.
    let miss = cam.ray_through_pixel(size, [1.0, 1.0]);
    assert!(svs_render::pick(&scene, &statics, &state, &miss).is_none());
}

#[test]
fn rupture_beats_slices_at_the_hypocentre_and_reports_slip() {
    let (scene, statics) = fixture();
    let g = scene.grid;
    let h = scene.rupture.as_ref().unwrap().hypocentre_km;
    // Sections at the nodes nearest the hypocentre (§18.6 item 3) lie up to h/2 off it, so
    // seen face-on to the fault they may occlude it: the nearest surface must win.
    let i = g.plane_index(Axis::X, h).unwrap() as u32;
    let j = g.plane_index(Axis::Y, h).unwrap() as u32;
    let sections = bare_state(
        &scene,
        &[
            (Orientation::EastWest { i }, SliceLayer::Wave),
            (Orientation::NorthSouth { j }, SliceLayer::Wave),
        ],
    )
    .slices;
    let mut state = bare_state(&scene, &[]);
    state.layers.rupture = true;
    state.time.time_s = 3.0;
    // Look straight at the fault from its up-dip side.
    let n = svs_core::ObliquePlane { point_km: h, strike_deg: 59.0, dip_deg: 60.0 }.axes()[2];
    let cam = ortho_camera(
        glam::DVec3::from_array(h),
        n.x.atan2(n.y).to_degrees(),
        n.z.asin().to_degrees(),
        0.01,
        [400, 300],
    );
    let (px, _) = cam.project([400, 300], h);
    let hit =
        svs_render::pick(&scene, &statics, &state, &cam.ray_through_pixel([400, 300], px)).unwrap();
    let PickTarget::Rupture { segment, cell } = &hit.target else { panic!("{:?}", hit.target) };
    assert_eq!(segment, "synthetic");
    // Hypocentre at (1.25, 1.25) km in 0.5 km cells: cell (dip 2, strike 2), or a neighbour
    // when it sits on a cell edge.
    assert!(cell[0].abs_diff(2) <= 1 && cell[1].abs_diff(2) <= 1, "{cell:?}");
    let r = hit.rupture.unwrap();
    assert!(r.slip_so_far_m > 0.0 && (r.slip_so_far_m - r.final_slip_m).abs() < 1e-4, "{r:?}");
    assert!((glam::DVec3::from_array(hit.hit_km) - glam::DVec3::from_array(h)).length() < 0.02);
    // With the sections: whatever is hit is no farther than the rupture hit.
    let ray = cam.ray_through_pixel([400, 300], px);
    state.slices = sections;
    let with = svs_render::pick(&scene, &statics, &state, &ray).unwrap();
    let dist = |p: [f64; 3]| (glam::DVec3::from_array(p) - ray.origin_km).length();
    assert!(dist(with.hit_km) <= dist(hit.hit_km) + 1e-9, "{with:?}");
    if let PickTarget::Slice { id } = with.target {
        let plane = if id == 1 {
            g.node_world_km([i as usize, 0, 0]).y
        } else {
            g.node_world_km([0, j as usize, 0]).x
        };
        let coord = if id == 1 { with.hit_km[1] } else { with.hit_km[0] };
        assert!((coord - plane).abs() < 1e-9);
    }
}

#[test]
fn surface_then_a_top_depth_slice() {
    let (scene, statics) = fixture();
    let mut state = bare_state(&scene, &[]);
    state.layers.surface = true;
    let size = [304, 336];
    let cam = map_camera(&scene, 0.025, size);
    let node = scene.grid.node_world_km([12, 9, 0]).to_array();
    let (px, _) = cam.project(size, node);
    let ray = cam.ray_through_pixel(size, [px[0] + 3.0, px[1]]);
    assert_eq!(
        svs_render::pick(&scene, &statics, &state, &ray).unwrap().target,
        PickTarget::Surface
    );
    // A depth slice at k = 0 hides the surface (and is hit instead).
    state.slices = bare_state(&scene, &[(Orientation::Depth { k: 0 }, SliceLayer::Wave)]).slices;
    assert_eq!(
        svs_render::pick(&scene, &statics, &state, &ray).unwrap().target,
        PickTarget::Slice { id: 1 }
    );
}
