//! Camera maths (WP-R4): basis, matrices, project/unproject round trips, exaggeration.

use glam::DVec3;
use svs_core::{Camera, Projection};

fn cameras() -> Vec<Camera> {
    let mut out = Vec::new();
    for projection in [
        Projection::Perspective { fov_y_deg: 30.0 },
        Projection::Perspective { fov_y_deg: 70.0 },
        Projection::Orthographic { height_km: 12.0 },
    ] {
        for (yaw, pitch) in [(225.0, 35.0), (0.0, 0.0), (180.0, 90.0), (59.0, -40.0), (300.0, 89.0)]
        {
            for e in [1.0, 3.0] {
                out.push(Camera {
                    target_km: [9.5, 7.0, -2.0],
                    yaw_deg: yaw,
                    pitch_deg: pitch,
                    distance_km: 25.0,
                    projection,
                    vertical_exaggeration: e,
                });
            }
        }
    }
    out
}

fn dist_point_ray(p: DVec3, o: DVec3, d: DVec3) -> f64 {
    let d = d.normalize();
    let v = p - o;
    (v - d * v.dot(d)).length()
}

#[test]
fn basis_is_orthonormal_and_right_handed() {
    for c in cameras() {
        let (r, u, f) = c.basis();
        for v in [r, u, f] {
            assert!((v.length() - 1.0).abs() < 1e-12);
        }
        assert!(r.dot(u).abs() < 1e-12 && r.dot(f).abs() < 1e-12 && u.dot(f).abs() < 1e-12);
        // Right-handed view: right × up = −forward (camera looks down −z).
        assert!((r.cross(u) + f).length() < 1e-12);
        assert!(r.z.abs() < 1e-15, "right stays horizontal");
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
fn project_then_ray_round_trip() {
    let size = [1920, 1080];
    let points = [
        [9.5, 7.0, -2.0],
        [6.0, 6.0, 0.0],
        [13.0, 13.8, -3.8],
        [8.1, 10.2, -0.7],
        [11.0, 5.0, -5.0],
    ];
    let mut checked = 0;
    for c in cameras() {
        for p in points {
            let (px, visible) = c.project(size, p);
            if !visible {
                continue;
            }
            let ray = c.ray_through_pixel(size, px);
            let d = dist_point_ray(DVec3::from_array(p), ray.origin_km, ray.dir);
            assert!(d < 1e-9, "{c:?} {p:?}: ray misses by {d} km");
            // The point is ahead of the ray origin.
            assert!((DVec3::from_array(p) - ray.origin_km).dot(ray.dir) > 0.0);
            checked += 1;
        }
    }
    assert!(checked > 40, "only {checked} visible points");
}

#[test]
fn ray_then_project_round_trip() {
    let size = [800, 500];
    for c in cameras() {
        for px in [[0.0, 0.0], [399.5, 249.5], [799.0, 499.0], [123.25, 401.75]] {
            let ray = c.ray_through_pixel(size, px);
            // A point a little way along the ray (in front of the near plane).
            let p = ray.origin_km + ray.dir.normalize() * (0.5 * c.distance_km);
            let (back, visible) = c.project(size, p.to_array());
            assert!(visible, "{c:?} {px:?}");
            assert!((back[0] - px[0]).abs() < 1e-7 && (back[1] - px[1]).abs() < 1e-7, "{back:?}");
        }
    }
}

#[test]
fn target_projects_to_viewport_centre() {
    // Integer pixel coordinates are pixel centres: the centre of an 800 × 500 view is
    // (399.5, 249.5).
    for c in cameras() {
        let (px, visible) = c.project([800, 500], c.target_km);
        assert!(visible);
        assert!((px[0] - 399.5).abs() < 1e-9 && (px[1] - 249.5).abs() < 1e-9, "{px:?}");
    }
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

#[test]
fn matrices_agree_with_project() {
    let c = &cameras()[0];
    let m = c.matrices([640, 480]);
    assert!((m.view_proj - m.proj * m.view).abs_diff_eq(glam::DMat4::ZERO, 1e-12));
    // The eye maps to view-space origin.
    let v = m.view * m.eye_km.extend(1.0);
    assert!(v.truncate().length() < 1e-9);
    // The target is straight ahead at distance d.
    let t = c.target_km;
    let t = m.view * glam::DVec4::new(t[0], t[1], t[2] * c.exaggeration(), 1.0);
    assert!((t.truncate() - DVec3::new(0.0, 0.0, -c.distance_km)).length() < 1e-9);
}
