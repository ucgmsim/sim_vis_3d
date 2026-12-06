//! Camera maths: the yaw/pitch/exaggeration meaning, the basis, project/unproject/matrices
//! laws over arbitrary cameras, the orthographic scale and points behind the camera.

use glam::DVec3;
use proptest::prelude::*;
use svs::camera::{Camera, Projection};

fn dist_point_ray(p: DVec3, o: DVec3, d: DVec3) -> f64 {
    let d = d.normalize();
    let v = p - o;
    (v - d * v.dot(d)).length()
}

fn camera() -> impl Strategy<Value = Camera> {
    let projection = prop_oneof![
        (20.0f64..80.0).prop_map(|fov_y_deg| Projection::Perspective { fov_y_deg }),
        (2.0f64..40.0).prop_map(|height_km| Projection::Orthographic { height_km }),
    ];
    (
        (-20.0f64..20.0, -20.0f64..20.0, -10.0f64..0.0),
        0.0f64..360.0,
        -89.5f64..=90.0,
        2.0f64..60.0,
        projection,
        1.0f64..=5.0,
    )
        .prop_map(|((x, y, z), yaw_deg, pitch_deg, distance_km, projection, e)| Camera {
            target_km: [x, y, z],
            yaw_deg,
            pitch_deg,
            distance_km,
            projection,
            vertical_exaggeration: e,
        })
}

const SIZE: [u32; 2] = [800, 500];

proptest! {
    #![proptest_config(ProptestConfig { cases: 256, failure_persistence: None, ..ProptestConfig::default() })]

    /// For any camera: the basis is orthonormal, right-handed (right × up = −forward) with
    /// right horizontal; a point on a pixel's ray projects back to that pixel; a visible
    /// point lies ahead on the ray back through its pixel; the target lands on the view's
    /// centre; the matrices compose, put the eye at the origin and the target ahead.
    #[test]
    fn camera_laws(
        c in camera(),
        px in (0.0f64..799.0, 0.0f64..499.0),
        along in 0.1f64..0.9,
        offset in (-5.0f64..5.0, -5.0f64..5.0, -5.0f64..5.0),
    ) {
        let (r, u, f) = c.basis();
        for v in [r, u, f] {
            prop_assert!((v.length() - 1.0).abs() < 1e-12);
        }
        prop_assert!(r.dot(u).abs() < 1e-12 && r.dot(f).abs() < 1e-12 && u.dot(f).abs() < 1e-12);
        prop_assert!((r.cross(u) + f).length() < 1e-12);
        prop_assert!(r.z.abs() < 1e-12, "right stays horizontal");

        let px = [px.0, px.1];
        let ray = c.ray_through_pixel(SIZE, px);
        let p = ray.origin_km + ray.dir.normalize() * (along * c.distance_km);
        let (back, visible) = c.project(SIZE, p.to_array());
        prop_assert!(visible);
        prop_assert!((back[0] - px[0]).abs() < 1e-6 && (back[1] - px[1]).abs() < 1e-6, "{back:?}");

        let t = c.target_km;
        let q = [t[0] + offset.0, t[1] + offset.1, t[2] + offset.2];
        let (qpx, visible) = c.project(SIZE, q);
        if visible {
            let ray = c.ray_through_pixel(SIZE, qpx);
            let q = DVec3::from_array(q);
            let d = dist_point_ray(q, ray.origin_km, ray.dir);
            prop_assert!(d < 1e-8, "ray misses by {d} km");
            prop_assert!((q - ray.origin_km).dot(ray.dir) > 0.0, "behind");
        }

        let (tpx, visible) = c.project(SIZE, t);
        prop_assert!(visible && (tpx[0] - 399.5).abs() < 1e-8 && (tpx[1] - 249.5).abs() < 1e-8);
        let m = c.matrices(SIZE);
        prop_assert!((m.view_proj - m.proj * m.view).abs_diff_eq(glam::DMat4::ZERO, 1e-12));
        prop_assert!((m.view * m.eye_km.extend(1.0)).truncate().length() < 1e-9);
        let tv = m.view * glam::DVec4::new(t[0], t[1], t[2] * c.exaggeration(), 1.0);
        prop_assert!((tv.truncate() - DVec3::new(0.0, 0.0, -c.distance_km)).length() < 1e-9);
    }
}

#[test]
fn eye_from_yaw_and_pitch() {
    let c = Camera {
        target_km: [1.0, 2.0, -3.0],
        yaw_deg: 225.0,
        pitch_deg: 0.0,
        distance_km: 10.0,
        ..Default::default()
    };
    // From the south-west: eye west (−X) and south (−Y) of the target.
    let e = c.eye_km();
    let h = 10.0 * std::f64::consts::FRAC_1_SQRT_2;
    assert!((e - DVec3::new(1.0 - h, 2.0 - h, -3.0)).length() < 1e-12, "{e}");
    // Top-down, yaw 180: east right, north up.
    let top = Camera { pitch_deg: 90.0, yaw_deg: 180.0, ..c };
    let (r, u, f) = top.basis();
    assert!((r - DVec3::X).length() < 1e-12 && (u - DVec3::Y).length() < 1e-12);
    assert!((f + DVec3::Z).length() < 1e-12);
    // Exaggeration: the eye orbits the exaggerated target, returned in true km.
    let ex = Camera { pitch_deg: 90.0, vertical_exaggeration: 2.0, ..c };
    let e = ex.eye_km();
    assert!((e - DVec3::new(1.0, 2.0, (-6.0 + 10.0) / 2.0)).length() < 1e-12, "{e}");
}

#[test]
fn orthographic_scale_and_behind_camera() {
    // Top-down orthographic, 10 km tall over 1000 px: 100 px per km, north up.
    let c = Camera {
        target_km: [0.0, 0.0, 0.0],
        yaw_deg: 180.0,
        pitch_deg: 90.0,
        distance_km: 10.0,
        projection: Projection::Orthographic { height_km: 10.0 },
        vertical_exaggeration: 1.0,
    };
    let (a, _) = c.project([1000, 1000], [0.0, 0.0, -1.0]);
    let (b, _) = c.project([1000, 1000], [1.0, 2.0, -1.0]);
    assert!((b[0] - a[0] - 100.0).abs() < 1e-9 && (b[1] - a[1] + 200.0).abs() < 1e-9);
    // Perspective: a point behind the eye is not visible.
    let p = Camera { projection: Projection::Perspective { fov_y_deg: 30.0 }, ..c };
    assert!(!p.project([1000, 1000], [0.0, 0.0, 20.0]).1);
    assert!(!p.project([1000, 1000], [0.0, 0.0, 9.95]).1, "inside the near plane");
    assert!(p.project([1000, 1000], [0.0, 0.0, 9.0]).1);
}
