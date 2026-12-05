//! Property-style tests over random command sequences (DESIGN.md §18.3), with a seeded
//! generator (`proptest` is not in the workspace lock): the reducer never panics, keeps the
//! invariants (indices in range, ids unique and never reused, revision monotone, state
//! serialisable), leaves the state alone when it refuses a batch, and applying a batch
//! equals applying its commands one by one.

mod common;

use common::*;
use std::collections::BTreeSet;
use svs_session::*;

/// xorshift64*: small, deterministic, good enough for test inputs.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// A float in [lo, hi], sometimes an edge or a non-finite value.
    fn float(&mut self, lo: f64, hi: f64) -> f64 {
        match self.below(20) {
            0 => f64::NAN,
            1 => lo,
            2 => hi,
            3 => -1e9,
            4 => 1e9,
            _ => lo + (hi - lo) * self.unit(),
        }
    }
    fn pick<T: Clone>(&mut self, xs: &[T]) -> T {
        xs[self.below(xs.len() as u64) as usize].clone()
    }
}

/// An id: mostly one in use, sometimes not.
fn some_id(r: &mut Rng, ids: &[u32]) -> u32 {
    if ids.is_empty() || r.chance(0.15) { r.below(30) as u32 } else { r.pick(ids) }
}

fn random_command(r: &mut Rng, scene: &SceneInfo, other: &SceneInfo, s: &ViewState) -> Command {
    let slices: Vec<u32> = s.slices.iter().map(|x| x.id).collect();
    let picks: Vec<u32> = s.picks.iter().map(|x| x.id).collect();
    let nt = scene.nt() as u32;
    match r.below(28) {
        0 => Command::SetTime { time_s: r.float(-2.0, 12.0) },
        1 => Command::SetFrame { frame: r.below(u64::from(nt) + 3) as u32 },
        2 => Command::StepFrames { delta: r.below(100) as i32 - 50 },
        3 => Command::Play,
        4 => Command::Pause,
        5 => Command::TogglePlay,
        6 => Command::SetSpeed { speed: r.float(0.0, 10.0) },
        7 => Command::SetLooping { looping: r.chance(0.5) },
        8 | 9 => {
            let spec = match r.below(4) {
                0 => SliceSpec::Depth { depth_km: r.float(-1.0, 6.0) },
                1 => SliceSpec::EastWest { north_km: r.float(-1.0, 10.0) },
                2 => SliceSpec::NorthSouth { east_km: r.float(-1.0, 10.0) },
                _ => SliceSpec::Oblique {
                    point_km: [r.float(-1.0, 9.0), r.float(-1.0, 9.0), r.float(-5.0, 1.0)],
                    strike_deg: r.float(-400.0, 400.0),
                    dip_deg: r.float(-5.0, 95.0),
                },
            };
            Command::AddSlice { spec, label: r.chance(0.3).then(|| "x".into()) }
        }
        10 | 11 => {
            let to = match r.below(4) {
                0 => SlicePosition::PositionKm(r.float(-2.0, 10.0)),
                1 => SlicePosition::DeltaKm(r.float(-5.0, 5.0)),
                2 => SlicePosition::Index(r.below(60) as u32),
                _ => SlicePosition::DeltaNodes(r.below(80) as i32 - 40),
            };
            Command::MoveSlice { id: some_id(r, &slices), to }
        }
        12 => Command::SetOblique {
            id: some_id(r, &slices),
            point_km: r
                .chance(0.5)
                .then(|| [r.float(0.0, 7.0), r.float(0.0, 8.0), r.float(-4.0, 0.0)]),
            strike_deg: r.chance(0.5).then(|| r.float(0.0, 360.0)),
            dip_deg: r.chance(0.5).then(|| r.float(-10.0, 100.0)),
        },
        13 => Command::RemoveSlice { id: some_id(r, &slices) },
        14 => Command::SetSliceVisible { id: some_id(r, &slices), visible: r.chance(0.5) },
        15 => Command::SetSliceLayer {
            id: some_id(r, &slices),
            layer: match r.below(3) {
                0 => SliceLayer::Wave,
                1 => SliceLayer::Vs,
                _ => SliceLayer::WaveOverVs { wave_opacity: r.float(-0.2, 1.2) as f32 },
            },
        },
        16 => Command::SetLayers {
            layers: LayersPatch {
                rupture: r.chance(0.5).then(|| r.chance(0.5)),
                surface: r.chance(0.5).then(|| r.chance(0.5)),
                isochrones: r.chance(0.5).then(|| r.chance(0.5)),
                ..Default::default()
            },
        },
        17 => Command::SetDisplay {
            display: DisplayPatch {
                kind: r.chance(0.5).then(|| r.pick(DisplayKind::ALL)),
                scale: r.chance(0.4).then(|| {
                    r.chance(0.8).then(|| r.pick(&[Scale::Linear, Scale::Log, Scale::Asinh]))
                }),
                vmax: r.chance(0.4).then(|| r.chance(0.8).then(|| r.float(-0.1, 1.0))),
                decades: r.chance(0.2).then(|| r.chance(0.8).then(|| r.float(-1.0, 4.0))),
                ..Default::default()
            },
        },
        18 => Command::ResetDisplay,
        19 => Command::SetCamera {
            camera: CameraPatch {
                yaw_deg: r.chance(0.5).then(|| r.float(-720.0, 720.0)),
                pitch_deg: r.chance(0.5).then(|| r.float(-120.0, 120.0)),
                distance_km: r.chance(0.3).then(|| r.float(-1.0, 100.0)),
                target_km: r.chance(0.3).then(|| [r.float(-5.0, 15.0), 1.0, -1.0]),
                ..Default::default()
            },
        },
        20 => r.pick(&[Command::ResetCamera, Command::FrameAll]),
        21 | 22 => {
            let shape = scene.grid.shape;
            let node = [0, 1, 2].map(|a| r.below(shape[a] as u64 + 2) as u32);
            let target = match r.below(4) {
                0 => PickTarget::Slice { id: some_id(r, &slices) },
                1 => PickTarget::Rupture {
                    segment: r.pick(&["seg0".to_string(), "nope".to_string()]),
                    cell: [r.below(12) as u32, r.below(22) as u32],
                },
                2 => PickTarget::Surface,
                _ => PickTarget::World,
            };
            let node_km =
                [0.2 * f64::from(node[1]), 0.2 * f64::from(node[0]), -0.2 * f64::from(node[2])];
            Command::AddPick {
                hit: PickHit { target, hit_km: node_km, node, node_km, rupture: None, grid: None },
            }
        }
        23 => Command::RemovePick { id: some_id(r, &picks) },
        24 => Command::ClearPicks,
        25 => Command::SetPlot {
            plot: PlotPatch { moment_curve: r.chance(0.5).then(|| r.pick(MomentCurve::ALL)) },
        },
        26 => Command::SetLod {
            lod: LodPolicy {
                play_level: if r.chance(0.5) {
                    LevelChoice::Auto
                } else {
                    LevelChoice::Level(r.below(5) as u8)
                },
                pause_full_resolution: r.chance(0.5),
            },
        },
        _ => {
            if r.chance(0.2) {
                // Mostly ±1, sometimes an invalid direction.
                Command::SetDirection { direction: r.pick(&[1, -1, 1, -1, 0, 2, -128]) }
            } else if r.chance(0.3) {
                Command::Advance
            } else {
                // A view of this session, or of the other store's initial state.
                let view = if r.chance(0.5) {
                    SavedView::capture(scene, s)
                } else {
                    SavedView::capture(other, &ViewState::with_sections(other))
                };
                Command::LoadView { view: Box::new(view), strict: r.chance(0.3) }
            }
        }
    }
}

fn run_sequences(scene: &SceneInfo, other: &SceneInfo, seed: u64, steps: usize) -> (usize, usize) {
    let mut r = Rng(seed);
    let mut s = snap(scene);
    let mut issued_slices: BTreeSet<u32> = s.state.slices.iter().map(|x| x.id).collect();
    let mut issued_picks: BTreeSet<u32> = BTreeSet::new();
    let (mut accepted, mut refused) = (0, 0);
    for _ in 0..steps {
        let n = 1 + r.below(4) as usize;
        let mut cmds = Vec::new();
        for _ in 0..n {
            cmds.push(random_command(&mut r, scene, other, &s.state));
        }
        let origin = r.pick(&[Origin::Gui, Origin::Playback, Origin::Api { client: "p".into() }]);
        let b = CommandBatch { commands: cmds, if_revision: r.chance(0.1).then(|| r.below(3)) };
        let before = s.clone();
        match apply(scene, &s, origin.clone(), &b) {
            Ok((s1, a)) => {
                accepted += 1;
                assert_eq!(s1.revision, before.revision + 1);
                assert_eq!(s1.last_origin, origin);
                check_invariants(scene, &s1.state);
                // New ids were never issued before (no reuse, even across removals and
                // loads of views with lower ids).
                let loads = b.commands.iter().any(|c| matches!(c, Command::LoadView { .. }));
                for id in &a.created.slices {
                    assert!(issued_slices.insert(*id), "slice id {id} reused");
                }
                for id in &a.created.picks {
                    assert!(issued_picks.insert(*id), "pick id {id} reused");
                }
                if loads {
                    issued_slices.extend(s1.state.slices.iter().map(|x| x.id));
                    issued_picks.extend(s1.state.picks.iter().map(|x| x.id));
                }
                assert!(a.notes.iter().all(|n| n.command < b.commands.len()));
                assert!(a.changed.windows(2).all(|w| w[0] < w[1]), "changed sorted, unique");
                // `changed` is exactly the parts that differ.
                let field = |f: StateField| a.changed.contains(&f);
                assert_eq!(field(StateField::Camera), s1.state.camera != before.state.camera);
                assert_eq!(field(StateField::Display), s1.state.display != before.state.display);
                s = s1;
            }
            Err(e) => {
                refused += 1;
                assert!(
                    matches!(
                        e.code,
                        ErrorCode::Invalid | ErrorCode::NotFound | ErrorCode::Conflict
                    ),
                    "{e:?}"
                );
                assert_eq!(s, before);
            }
        }
    }
    (accepted, refused)
}

#[test]
fn random_sequences_keep_invariants() {
    let fine = scene();
    let coarse = coarse_scene();
    let mut total = (0, 0);
    for seed in 1..=40u64 {
        let (a, r) = run_sequences(&fine, &coarse, seed.wrapping_mul(0x9E37_79B9_7F4A_7C15), 150);
        total = (total.0 + a, total.1 + r);
        let (a, r) = run_sequences(&coarse, &fine, seed ^ 0xDEAD_BEEF, 60);
        total = (total.0 + a, total.1 + r);
    }
    // The generator exercises both paths substantially.
    assert!(total.0 > 2000 && total.1 > 1000, "accepted {}, refused {}", total.0, total.1);
}

#[test]
fn batch_equals_sequential() {
    let scene = scene();
    let other = coarse_scene();
    let mut r = Rng(0x5EED);
    let mut compared = 0;
    let mut refused_compared = 0;
    let mut s = snap(&scene);
    for _ in 0..3000 {
        let n = 2 + r.below(5) as usize;
        // Commands are generated against the evolving state so most are valid.
        let mut cmds = Vec::new();
        let mut probe = s.state.clone();
        for _ in 0..n {
            let c = random_command(&mut r, &scene, &other, &probe);
            if let Ok((p, _)) = reduce(&scene, &probe, &batch(vec![c.clone()])) {
                probe = p;
            }
            cmds.push(c);
        }
        let whole = apply(&scene, &s, Origin::Gui, &batch(cmds.clone()));
        // One by one.
        let mut seq = s.clone();
        let mut created = Created::default();
        let mut notes = Vec::new();
        let mut failed = None;
        for (i, c) in cmds.iter().enumerate() {
            match apply(&scene, &seq, Origin::Gui, &batch(vec![c.clone()])) {
                Ok((next, a)) => {
                    seq = next;
                    created.slices.extend(a.created.slices);
                    created.picks.extend(a.created.picks);
                    notes.extend(a.notes.into_iter().map(|n| (i, n.message)));
                }
                Err(e) => {
                    failed = Some((i, e.code));
                    break;
                }
            }
        }
        match (whole, failed) {
            (Ok((w, a)), None) => {
                compared += 1;
                assert_eq!(w.state, seq.state);
                assert_eq!(w.revision, s.revision + 1);
                assert_eq!(seq.revision, s.revision + cmds.len() as u64);
                assert_eq!(a.created, created);
                let wn: Vec<_> = a.notes.into_iter().map(|n| (n.command, n.message)).collect();
                assert_eq!(wn, notes);
                s = w;
            }
            (Err(e), Some((i, code))) => {
                refused_compared += 1;
                assert_eq!(e.command, Some(i));
                assert_eq!(e.code, code);
            }
            (w, f) => panic!("batch and sequence disagree: {w:?} vs {f:?} on {cmds:?}"),
        }
        if r.chance(0.05) {
            s = snap(&scene);
        }
    }
    assert!(compared > 500 && refused_compared > 100, "{compared} / {refused_compared}");
}
