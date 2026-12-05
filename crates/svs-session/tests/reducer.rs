//! Table-driven reducer tests (DESIGN.md §18.3): each command's success, its clamping
//! notes and each of its errors; batches, revisions, ids, the pick cap, time snapping.

mod common;

use common::*;
use svs_session::*;

type Check = Box<dyn Fn(&Snapshot, &Applied)>;

enum Expect {
    Ok(Check),
    Err(ErrorCode),
}

fn yes(f: impl Fn(&Snapshot, &Applied) + 'static) -> Expect {
    Expect::Ok(Box::new(f))
}

fn no(code: ErrorCode) -> Expect {
    Expect::Err(code)
}

struct Case {
    name: &'static str,
    /// Applied first, as its own batch (must succeed).
    prelude: Vec<Command>,
    /// The batch under test; an error is expected from its last command.
    cmds: Vec<Command>,
    expect: Expect,
}

fn case(name: &'static str, prelude: Vec<Command>, cmds: Vec<Command>, expect: Expect) -> Case {
    Case { name, prelude, cmds, expect }
}

fn orient(s: &Snapshot, id: u32) -> Orientation {
    s.state.slices.iter().find(|x| x.id == id).expect("slice").orientation
}

fn n_notes(a: &Applied) -> usize {
    a.notes.len()
}

fn depth(km: f64) -> Command {
    Command::AddSlice { spec: SliceSpec::Depth { depth_km: km }, label: None }
}

fn obl(point: [f64; 3], strike: f64, dip: f64) -> Command {
    Command::AddSlice {
        spec: SliceSpec::Oblique { point_km: point, strike_deg: strike, dip_deg: dip },
        label: None,
    }
}

fn mv(id: u32, to: SlicePosition) -> Command {
    Command::MoveSlice { id, to }
}

fn disp(p: DisplayPatch) -> Command {
    Command::SetDisplay { display: p }
}

fn cam(p: CameraPatch) -> Command {
    Command::SetCamera { camera: p }
}

fn pick(node: [u32; 3], target: PickTarget) -> Command {
    Command::AddPick { hit: hit(node, target) }
}

fn cases() -> Vec<Case> {
    use Command as C;
    use ErrorCode::*;
    use SlicePosition as P;
    let nt = NT as u32;
    vec![
        // ---- set_time -------------------------------------------------------------
        case(
            "set_time exact",
            vec![],
            vec![C::SetTime { time_s: 5.0 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, 19);
                assert_eq!(s.state.time.time_s, 5.0);
                assert_eq!(a.changed, vec![StateField::Time]);
                assert!(a.notes.is_empty());
            }),
        ),
        case(
            "set_time half-way rounds up",
            vec![],
            vec![C::SetTime { time_s: 0.375 }],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 1);
                assert_eq!(s.state.time.time_s, 0.5);
            }),
        ),
        case(
            "set_time half-way 2",
            vec![],
            vec![C::SetTime { time_s: 0.625 }],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 2);
            }),
        ),
        case(
            "set_time just below half-way",
            vec![],
            vec![C::SetTime { time_s: 0.6249 }],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 1);
            }),
        ),
        case(
            "set_time before the first frame clamps",
            vec![],
            vec![C::SetTime { time_s: -3.0 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, 0);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "set_time t=0 (no t=0 frame) clamps",
            vec![],
            vec![C::SetTime { time_s: 0.0 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, 0);
                // u = −1: floor(−0.5) = −1, outside the frames, so a clamp note.
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "set_time after the last frame clamps",
            vec![],
            vec![C::SetTime { time_s: 1e6 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, NT as u32 - 1);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case("set_time NaN", vec![], vec![C::SetTime { time_s: f64::NAN }], no(Invalid)),
        // ---- set_frame --------------------------------------------------------------
        case(
            "set_frame",
            vec![],
            vec![C::SetFrame { frame: 7 }],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 7);
                assert_eq!(s.state.time.time_s, 2.0);
            }),
        ),
        case("set_frame last", vec![], vec![C::SetFrame { frame: nt - 1 }], yes(|_, _| {})),
        case("set_frame ≥ nt", vec![], vec![C::SetFrame { frame: nt }], no(Invalid)),
        // ---- step_frames -----------------------------------------------------------
        case(
            "step_frames",
            vec![],
            vec![C::StepFrames { delta: 3 }],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 3);
            }),
        ),
        case(
            "step_frames clamps at 0",
            vec![],
            vec![C::StepFrames { delta: -5 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, 0);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "step_frames clamps at the end",
            vec![],
            vec![C::StepFrames { delta: 1000 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, NT as u32 - 1);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "step_frames wraps when looping",
            vec![C::SetLooping { looping: true }],
            vec![C::StepFrames { delta: -1 }],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, NT as u32 - 1);
                assert!(a.notes.is_empty());
            }),
        ),
        // ---- play / pause / toggle ------------------------------------------------
        case(
            "play",
            vec![],
            vec![C::Play],
            yes(|s, a| {
                assert!(s.state.time.playing);
                assert!(a.notes.is_empty());
            }),
        ),
        case(
            "play at the end restarts",
            vec![C::SetFrame { frame: nt - 1 }],
            vec![C::Play],
            yes(|s, a| {
                assert!(s.state.time.playing);
                assert_eq!(s.state.time.frame, 0);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "play at the end while looping keeps the frame",
            vec![C::SetFrame { frame: nt - 1 }, C::SetLooping { looping: true }],
            vec![C::Play],
            yes(|s, _| assert_eq!(s.state.time.frame, NT as u32 - 1)),
        ),
        case("pause", vec![C::Play], vec![C::Pause], yes(|s, _| assert!(!s.state.time.playing))),
        case(
            "toggle_play on",
            vec![],
            vec![C::TogglePlay],
            yes(|s, _| assert!(s.state.time.playing)),
        ),
        case(
            "toggle_play off",
            vec![C::Play],
            vec![C::TogglePlay],
            yes(|s, _| assert!(!s.state.time.playing)),
        ),
        // ---- set_speed ---------------------------------------------------------------
        case(
            "set_speed",
            vec![],
            vec![C::SetSpeed { speed: 2.0 }],
            yes(|s, _| assert_eq!(s.state.time.speed, 2.0)),
        ),
        case(
            "set_speed bounds",
            vec![],
            vec![C::SetSpeed { speed: 0.05 }, C::SetSpeed { speed: 8.0 }],
            yes(|s, _| assert_eq!(s.state.time.speed, 8.0)),
        ),
        case("set_speed too slow", vec![], vec![C::SetSpeed { speed: 0.01 }], no(Invalid)),
        case("set_speed too fast", vec![], vec![C::SetSpeed { speed: 9.0 }], no(Invalid)),
        case("set_speed NaN", vec![], vec![C::SetSpeed { speed: f64::NAN }], no(Invalid)),
        case(
            "set_looping",
            vec![],
            vec![C::SetLooping { looping: true }],
            yes(|s, _| assert!(s.state.time.looping)),
        ),
        case(
            "set_direction backward",
            vec![],
            vec![C::SetDirection { direction: -1 }],
            yes(|s, a| {
                assert_eq!(s.state.time.direction, -1);
                assert_eq!(a.changed, vec![StateField::Time]);
            }),
        ),
        case(
            "set_direction forward",
            vec![C::SetDirection { direction: -1 }],
            vec![C::SetDirection { direction: 1 }],
            yes(|s, _| assert_eq!(s.state.time.direction, 1)),
        ),
        case("set_direction 0", vec![], vec![C::SetDirection { direction: 0 }], no(Invalid)),
        case("set_direction 2", vec![], vec![C::SetDirection { direction: 2 }], no(Invalid)),
        case(
            "advance backward",
            vec![C::SetFrame { frame: 5 }, C::SetDirection { direction: -1 }, C::Play],
            vec![C::Advance],
            yes(|s, _| assert_eq!(s.state.time.frame, 4)),
        ),
        case(
            "play backward at frame 0 restarts from the last frame",
            vec![C::SetDirection { direction: -1 }],
            vec![C::Play],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, NT as u32 - 1);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "advance backward at frame 0 wraps when looping",
            vec![C::SetDirection { direction: -1 }, C::SetLooping { looping: true }, C::Play],
            vec![C::Advance],
            yes(|s, _| assert_eq!(s.state.time.frame, NT as u32 - 1)),
        ),
        // ---- advance ---------------------------------------------------------------------
        case(
            "advance while playing",
            vec![C::Play],
            vec![C::Advance],
            yes(|s, _| assert_eq!(s.state.time.frame, 1)),
        ),
        case(
            "advance while paused is a no-op",
            vec![],
            vec![C::Advance],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, 0);
                assert!(a.changed.is_empty());
            }),
        ),
        case(
            "advance at the end stops",
            vec![C::SetFrame { frame: nt - 2 }, C::Play],
            vec![C::Advance, C::Advance],
            yes(|s, a| {
                assert_eq!(s.state.time.frame, NT as u32 - 1);
                assert!(!s.state.time.playing);
                assert_eq!(a.notes.len(), 1);
                assert_eq!(a.notes[0].command, 1);
            }),
        ),
        case(
            "advance at the end wraps when looping",
            vec![C::SetFrame { frame: nt - 1 }, C::SetLooping { looping: true }, C::Play],
            vec![C::Advance],
            yes(|s, _| {
                assert_eq!(s.state.time.frame, 0);
                assert!(s.state.time.playing);
            }),
        ),
        // ---- add_slice ---------------------------------------------------------------
        case(
            "add_slice depth",
            vec![],
            vec![depth(4.0)],
            yes(|s, a| {
                assert_eq!(a.created.slices, vec![4]);
                assert_eq!(orient(s, 4), Orientation::Depth { k: 20 });
                assert_eq!(s.state.next_slice_id, 5);
                assert_eq!(a.changed, vec![StateField::Slices]);
                let sl = s.state.slices.last().unwrap();
                assert!(sl.visible);
                assert_eq!(sl.layer, SliceLayer::Wave);
            }),
        ),
        case(
            "add_slice depth half-way rounds up",
            vec![],
            vec![depth(0.3)],
            yes(|s, _| assert_eq!(orient(s, 4), Orientation::Depth { k: 2 })),
        ),
        case(
            "add_slice depth below the grid clamps",
            vec![],
            vec![depth(10.0)],
            yes(|s, a| {
                assert_eq!(orient(s, 4), Orientation::Depth { k: 20 });
                assert_eq!(n_notes(a), 1);
                assert!(a.notes[0].message.contains("clamped"), "{}", a.notes[0].message);
            }),
        ),
        case(
            "add_slice depth above the datum clamps",
            vec![],
            vec![depth(-1.0)],
            yes(|s, a| {
                assert_eq!(orient(s, 4), Orientation::Depth { k: 0 });
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "add_slice east_west with label",
            vec![],
            vec![C::AddSlice {
                spec: SliceSpec::EastWest { north_km: 3.0 },
                label: Some("x".into()),
            }],
            yes(|s, _| {
                assert_eq!(orient(s, 4), Orientation::EastWest { i: 15 });
                assert_eq!(s.state.slices.last().unwrap().label.as_deref(), Some("x"));
            }),
        ),
        case(
            "add_slice north_south",
            vec![],
            vec![C::AddSlice { spec: SliceSpec::NorthSouth { east_km: 6.9 }, label: None }],
            yes(|s, _| assert_eq!(orient(s, 4), Orientation::NorthSouth { j: 35 })),
        ),
        case(
            "add_slice north_south NaN",
            vec![],
            vec![C::AddSlice { spec: SliceSpec::NorthSouth { east_km: f64::NAN }, label: None }],
            no(Invalid),
        ),
        case(
            "add_slice oblique",
            vec![],
            vec![obl([3.0, 4.0, -2.0], 59.0, 60.0)],
            yes(|s, a| {
                assert_eq!(
                    orient(s, 4),
                    Orientation::Oblique {
                        point_km: [3.0, 4.0, -2.0],
                        strike_deg: 59.0,
                        dip_deg: 60.0
                    }
                );
                assert!(a.notes.is_empty());
            }),
        ),
        case(
            "add_slice oblique strike wraps",
            vec![],
            vec![obl([3.0, 4.0, -2.0], -30.0, 90.0)],
            yes(|s, _| {
                let Orientation::Oblique { strike_deg, .. } = orient(s, 4) else { panic!() };
                assert_eq!(strike_deg, 330.0);
            }),
        ),
        case(
            "add_slice oblique point outside clamps",
            vec![],
            vec![obl([30.0, 4.0, 1.0], 0.0, 45.0)],
            yes(|s, a| {
                let Orientation::Oblique { point_km, .. } = orient(s, 4) else { panic!() };
                assert_eq!(point_km, [7.0, 4.0, 0.0]);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "add_slice oblique dip > 90",
            vec![],
            vec![obl([3.0, 4.0, -2.0], 0.0, 95.0)],
            no(Invalid),
        ),
        case(
            "add_slice oblique dip < 0",
            vec![],
            vec![obl([3.0, 4.0, -2.0], 0.0, -1.0)],
            no(Invalid),
        ),
        case(
            "add_slice oblique NaN point",
            vec![],
            vec![obl([f64::NAN, 4.0, -2.0], 0.0, 45.0)],
            no(Invalid),
        ),
        // ---- move_slice ---------------------------------------------------------------
        case(
            "move_slice position_km",
            vec![],
            vec![mv(2, P::PositionKm(3.0))],
            yes(|s, a| {
                assert_eq!(orient(s, 2), Orientation::EastWest { i: 15 });
                assert!(a.notes.is_empty());
            }),
        ),
        case(
            "move_slice position_km clamps",
            vec![],
            vec![mv(2, P::PositionKm(18.0))],
            yes(|s, a| {
                assert_eq!(orient(s, 2), Orientation::EastWest { i: 40 });
                assert_eq!(n_notes(a), 1);
                assert!(a.notes[0].message.starts_with("slice 2:"), "{}", a.notes[0].message);
            }),
        ),
        case(
            "move_slice delta_km",
            vec![],
            vec![mv(1, P::DeltaKm(-1.0))],
            yes(|s, _| assert_eq!(orient(s, 1), Orientation::Depth { k: 5 })),
        ),
        case(
            "move_slice index",
            vec![],
            vec![mv(3, P::Index(4))],
            yes(|s, _| assert_eq!(orient(s, 3), Orientation::NorthSouth { j: 4 })),
        ),
        case(
            "move_slice index clamps",
            vec![],
            vec![mv(3, P::Index(99))],
            yes(|s, a| {
                assert_eq!(orient(s, 3), Orientation::NorthSouth { j: 35 });
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "move_slice delta_nodes",
            vec![],
            vec![mv(1, P::DeltaNodes(-3))],
            yes(|s, _| assert_eq!(orient(s, 1), Orientation::Depth { k: 7 })),
        ),
        case(
            "move_slice delta_nodes clamps",
            vec![],
            vec![mv(1, P::DeltaNodes(i32::MIN))],
            yes(|s, a| {
                assert_eq!(orient(s, 1), Orientation::Depth { k: 0 });
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case("move_slice unknown id", vec![], vec![mv(9, P::Index(1))], no(NotFound)),
        case("move_slice NaN", vec![], vec![mv(1, P::PositionKm(f64::NAN))], no(Invalid)),
        case(
            "move_slice oblique position_km",
            vec![obl([3.5, 4.0, -2.0], 0.0, 0.0)],
            vec![mv(4, P::PositionKm(-1.0))],
            yes(|s, a| {
                // Horizontal plane (dip 0): normal +Z; centre Z = -2 km; offset -1 → Z = -3.
                let Orientation::Oblique { point_km, .. } = orient(s, 4) else { panic!() };
                assert!((point_km[2] + 3.0).abs() < 1e-12, "{point_km:?}");
                assert!(a.notes.is_empty());
            }),
        ),
        case(
            "move_slice oblique delta_km clamps",
            vec![obl([3.5, 4.0, -2.0], 0.0, 0.0)],
            vec![mv(4, P::DeltaKm(100.0))],
            yes(|s, a| {
                let Orientation::Oblique { point_km, .. } = orient(s, 4) else { panic!() };
                assert!(point_km[2].abs() < 1e-12, "{point_km:?}");
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "move_slice oblique by index",
            vec![obl([3.5, 4.0, -2.0], 0.0, 0.0)],
            vec![mv(4, P::Index(3))],
            no(Invalid),
        ),
        // ---- set_oblique --------------------------------------------------------------
        case(
            "set_oblique",
            vec![obl([3.0, 4.0, -2.0], 59.0, 60.0)],
            vec![C::SetOblique { id: 4, point_km: None, strike_deg: Some(10.0), dip_deg: None }],
            yes(|s, _| {
                assert_eq!(
                    orient(s, 4),
                    Orientation::Oblique {
                        point_km: [3.0, 4.0, -2.0],
                        strike_deg: 10.0,
                        dip_deg: 60.0
                    }
                )
            }),
        ),
        case(
            "set_oblique bad dip",
            vec![obl([3.0, 4.0, -2.0], 59.0, 60.0)],
            vec![C::SetOblique { id: 4, point_km: None, strike_deg: None, dip_deg: Some(91.0) }],
            no(Invalid),
        ),
        case(
            "set_oblique on an axis slice",
            vec![],
            vec![C::SetOblique { id: 1, point_km: None, strike_deg: Some(1.0), dip_deg: None }],
            no(Invalid),
        ),
        case(
            "set_oblique unknown id",
            vec![],
            vec![C::SetOblique { id: 77, point_km: None, strike_deg: Some(1.0), dip_deg: None }],
            no(NotFound),
        ),
        // ---- remove / visible / layer ----------------------------------------------------
        case(
            "remove_slice",
            vec![],
            vec![C::RemoveSlice { id: 2 }],
            yes(|s, _| {
                assert_eq!(s.state.slices.iter().map(|x| x.id).collect::<Vec<_>>(), vec![1, 3]);
            }),
        ),
        case(
            "ids are not reused after removal",
            vec![],
            vec![C::RemoveSlice { id: 3 }, depth(1.0)],
            yes(|s, a| {
                assert_eq!(a.created.slices, vec![4]);
                assert!(s.state.slices.iter().all(|x| x.id != 3));
            }),
        ),
        case("remove_slice unknown", vec![], vec![C::RemoveSlice { id: 4 }], no(NotFound)),
        case(
            "remove_slice twice",
            vec![],
            vec![C::RemoveSlice { id: 1 }, C::RemoveSlice { id: 1 }],
            no(NotFound),
        ),
        case(
            "set_slice_visible",
            vec![],
            vec![C::SetSliceVisible { id: 1, visible: false }],
            yes(|s, _| assert!(!s.state.slices[0].visible)),
        ),
        case(
            "set_slice_visible unknown",
            vec![],
            vec![C::SetSliceVisible { id: 0, visible: false }],
            no(NotFound),
        ),
        case(
            "set_slice_layer",
            vec![],
            vec![C::SetSliceLayer { id: 2, layer: SliceLayer::WaveOverVs { wave_opacity: 0.5 } }],
            yes(|s, _| {
                assert_eq!(s.state.slices[1].layer, SliceLayer::WaveOverVs { wave_opacity: 0.5 })
            }),
        ),
        case(
            "set_slice_layer opacity > 1",
            vec![],
            vec![C::SetSliceLayer { id: 2, layer: SliceLayer::WaveOverVs { wave_opacity: 1.5 } }],
            no(Invalid),
        ),
        case(
            "set_slice_layer unknown",
            vec![],
            vec![C::SetSliceLayer { id: 9, layer: SliceLayer::Vs }],
            no(NotFound),
        ),
        // ---- layers --------------------------------------------------------------------
        case(
            "set_layers changes only given fields",
            vec![],
            vec![C::SetLayers {
                layers: LayersPatch {
                    isochrones: Some(true),
                    surface: Some(false),
                    ..Default::default()
                },
            }],
            yes(|s, a| {
                let want = Layers { isochrones: true, surface: false, ..Layers::default() };
                assert_eq!(s.state.layers, want);
                assert_eq!(a.changed, vec![StateField::Layers]);
            }),
        ),
        case(
            "WP-CTX2 context layers default and toggle",
            vec![],
            vec![C::SetLayers {
                layers: LayersPatch {
                    rivers: Some(true),
                    towns: Some(false),
                    ..Default::default()
                },
            }],
            yes(|s, _| {
                let d = Layers::default();
                assert!(d.towns && d.stations && d.lakes && d.coast && d.basins);
                assert!(!d.rivers && !d.roads && d.any_context());
                let want = Layers { rivers: true, towns: false, ..Layers::default() };
                assert_eq!(s.state.layers, want);
            }),
        ),
        case(
            "WP-CTX2 label density in range",
            vec![],
            vec![disp(DisplayPatch { label_density: Some(0.5), ..Default::default() })],
            yes(|s, _| assert_eq!(s.state.display.label_density, 0.5)),
        ),
        case(
            "WP-CTX2 label density out of range",
            vec![],
            vec![disp(DisplayPatch { label_density: Some(2.5), ..Default::default() })],
            no(Invalid),
        ),
        // ---- display ---------------------------------------------------------------------
        case(
            "set_display",
            vec![],
            vec![disp(DisplayPatch {
                kind: Some(DisplayKind::PeakMag),
                vmax: Some(Some(0.05)),
                scale: Some(Some(Scale::Asinh)),
                ..Default::default()
            })],
            yes(|s, _| {
                let d = &s.state.display;
                assert_eq!(
                    (d.kind, d.vmax, d.scale),
                    (DisplayKind::PeakMag, Some(0.05), Some(Scale::Asinh))
                );
                assert_eq!(d.decades, None);
            }),
        ),
        case(
            "set_display null resets",
            vec![disp(DisplayPatch {
                vmax: Some(Some(0.05)),
                decades: Some(Some(3.0)),
                ..Default::default()
            })],
            vec![disp(DisplayPatch { vmax: Some(None), ..Default::default() })],
            yes(|s, _| {
                assert_eq!(s.state.display.vmax, None);
                assert_eq!(s.state.display.decades, Some(3.0));
            }),
        ),
        case(
            "set_display vmax 0",
            vec![],
            vec![disp(DisplayPatch { vmax: Some(Some(0.0)), ..Default::default() })],
            no(Invalid),
        ),
        case(
            "set_display decades < 0",
            vec![],
            vec![disp(DisplayPatch { decades: Some(Some(-1.0)), ..Default::default() })],
            no(Invalid),
        ),
        // R9: every kind is unsigned (§26.3), so a log scale is always accepted and is kept
        // when the kind changes.
        case(
            "set_display log on peak_mag",
            vec![],
            vec![disp(DisplayPatch {
                kind: Some(DisplayKind::PeakMag),
                scale: Some(Some(Scale::Log)),
                ..Default::default()
            })],
            yes(|s, a| {
                assert_eq!(s.state.display.scale, Some(Scale::Log));
                assert_eq!(n_notes(a), 0);
            }),
        ),
        case(
            "set_display kind change keeps an earlier log scale",
            vec![disp(DisplayPatch { scale: Some(Some(Scale::Log)), ..Default::default() })],
            vec![disp(DisplayPatch { kind: Some(DisplayKind::PeakMag), ..Default::default() })],
            yes(|s, a| {
                assert_eq!(s.state.display.scale, Some(Scale::Log));
                assert_eq!(n_notes(a), 0);
            }),
        ),
        case(
            "set_display vs range reversed",
            vec![],
            vec![disp(DisplayPatch {
                vs_range_m_s: Some(Some([3000.0, 500.0])),
                ..Default::default()
            })],
            no(Invalid),
        ),
        case(
            "set_display slip_max 0",
            vec![],
            vec![disp(DisplayPatch { slip_max_m: Some(Some(0.0)), ..Default::default() })],
            no(Invalid),
        ),
        case(
            "reset_display keeps the kind",
            vec![disp(DisplayPatch {
                kind: Some(DisplayKind::PeakMag),
                vmax: Some(Some(0.2)),
                surface_own_range: Some(false),
                ..Default::default()
            })],
            vec![C::ResetDisplay],
            yes(|s, _| {
                let want = DisplayState { kind: DisplayKind::PeakMag, ..DisplayState::default() };
                assert_eq!(s.state.display, want);
            }),
        ),
        // ---- camera ----------------------------------------------------------------------
        case(
            "set_camera",
            vec![],
            vec![cam(CameraPatch {
                yaw_deg: Some(200.0),
                pitch_deg: Some(30.0),
                ..Default::default()
            })],
            yes(|s, a| {
                assert_eq!((s.state.camera.yaw_deg, s.state.camera.pitch_deg), (200.0, 30.0));
                assert_eq!(a.changed, vec![StateField::Camera]);
            }),
        ),
        case(
            "set_camera yaw wraps",
            vec![],
            vec![cam(CameraPatch { yaw_deg: Some(-90.0), ..Default::default() })],
            yes(|s, _| assert_eq!(s.state.camera.yaw_deg, 270.0)),
        ),
        case(
            "set_camera pitch clamps",
            vec![],
            vec![cam(CameraPatch { pitch_deg: Some(120.0), ..Default::default() })],
            yes(|s, a| {
                assert_eq!(s.state.camera.pitch_deg, 90.0);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "set_camera pitch 90 is a map view",
            vec![],
            vec![cam(CameraPatch { pitch_deg: Some(90.0), ..Default::default() })],
            yes(|s, a| {
                assert_eq!(s.state.camera.pitch_deg, 90.0);
                assert_eq!(n_notes(a), 0);
            }),
        ),
        case(
            "set_camera distance 0",
            vec![],
            vec![cam(CameraPatch { distance_km: Some(0.0), ..Default::default() })],
            no(Invalid),
        ),
        case(
            "set_camera fov 180",
            vec![],
            vec![cam(CameraPatch {
                projection: Some(Projection::Perspective { fov_y_deg: 180.0 }),
                ..Default::default()
            })],
            no(Invalid),
        ),
        case(
            "set_camera orthographic",
            vec![],
            vec![cam(CameraPatch {
                projection: Some(Projection::Orthographic { height_km: 10.0 }),
                ..Default::default()
            })],
            yes(|s, _| {
                assert_eq!(s.state.camera.projection, Projection::Orthographic { height_km: 10.0 })
            }),
        ),
        case(
            "set_camera vertical exaggeration 0",
            vec![],
            vec![cam(CameraPatch { vertical_exaggeration: Some(0.0), ..Default::default() })],
            no(Invalid),
        ),
        case(
            "reset_camera",
            vec![cam(CameraPatch {
                yaw_deg: Some(10.0),
                target_km: Some([100.0, 0.0, 0.0]),
                ..Default::default()
            })],
            vec![C::ResetCamera],
            yes(|s, _| assert_eq!(s.state.camera, ViewState::initial(&scene()).camera)),
        ),
        // WP-TOPO2: `set_view map` (the GUI's `m`) is orthographic, straight down, map
        // north up and east right whatever the camera was; `set_camera pitch 90` alone
        // keeps the yaw (the cause of the "map E up" report).
        case(
            "set_view map puts map north up",
            vec![cam(CameraPatch {
                yaw_deg: Some(225.0),
                vertical_exaggeration: Some(3.0),
                ..Default::default()
            })],
            vec![C::SetView { view: ViewPreset::Map }],
            yes(|s, _| {
                let c = &s.state.camera;
                assert_eq!(c.pitch_deg, 90.0);
                assert!(matches!(c.projection, Projection::Orthographic { .. }));
                assert_eq!(c.vertical_exaggeration, 3.0);
                let (r, u, _) = c.basis();
                let (sa, ca) = scene().georef.sin_cos_az();
                let north_up = -sa * u.x + ca * u.y;
                let east_right = ca * r.x + sa * r.y;
                assert!((north_up - 1.0).abs() < 1e-9, "north·up {north_up}");
                assert!((east_right - 1.0).abs() < 1e-9, "east·right {east_right}");
            }),
        ),
        case(
            "set_view default and z",
            vec![C::SetView { view: ViewPreset::Map }],
            vec![C::SetView { view: ViewPreset::Default }],
            yes(|s, _| assert_eq!(s.state.camera, ViewState::initial(&scene()).camera)),
        ),
        case(
            "set_view z is perspective, straight down",
            vec![C::SetView { view: ViewPreset::Map }],
            vec![C::SetView { view: ViewPreset::Z }],
            yes(|s, _| {
                let c = &s.state.camera;
                assert_eq!((c.yaw_deg, c.pitch_deg), (180.0, 90.0));
                assert!(matches!(c.projection, Projection::Perspective { .. }));
            }),
        ),
        case(
            "frame_all keeps the direction",
            vec![cam(CameraPatch {
                yaw_deg: Some(10.0),
                target_km: Some([100.0, 0.0, 0.0]),
                ..Default::default()
            })],
            vec![C::FrameAll],
            yes(|s, _| {
                assert_eq!(s.state.camera.yaw_deg, 10.0);
                assert_eq!(s.state.camera.target_km, [3.5, 4.0, -2.0]);
            }),
        ),
        // ---- picks -------------------------------------------------------------------------
        case(
            "add_pick on a slice",
            vec![],
            vec![pick([10, 15, 10], PickTarget::Slice { id: 1 })],
            yes(|s, a| {
                assert_eq!(a.created.picks, vec![1]);
                let p = &s.state.picks[0];
                assert_eq!(p.label, "1: depth 2.0 km, node (10, 15, 10)");
                assert_eq!(p.colour, PICK_PALETTE[0]);
                assert_eq!(p.node_km, [3.0, 2.0, -2.0]);
                assert_eq!(s.state.next_pick_id, 2);
            }),
        ),
        case(
            "add_pick on the rupture",
            vec![],
            vec![pick([20, 15, 12], PickTarget::Rupture { segment: "seg0".into(), cell: [3, 4] })],
            yes(|s, _| {
                assert_eq!(s.state.picks[0].label, "1: seg0 cell (3, 4), node (20, 15, 12)")
            }),
        ),
        case(
            "add_pick slice, world and surface",
            vec![],
            vec![
                pick([20, 20, 0], PickTarget::Slice { id: 2 }),
                pick([0, 0, 0], PickTarget::World),
                pick([0, 0, 0], PickTarget::Surface),
            ],
            yes(|s, a| {
                assert_eq!(a.created.picks, vec![1, 2, 3]);
                let colours: Vec<_> = s.state.picks.iter().map(|p| p.colour).collect();
                assert_eq!(colours, PICK_PALETTE[..3].to_vec());
            }),
        ),
        case(
            "add_pick fixes a wrong node_km with a note",
            vec![],
            vec![Command::AddPick {
                hit: PickHit { node_km: [9.0, 9.0, 9.0], ..hit([1, 1, 1], PickTarget::World) },
            }],
            yes(|s, a| {
                assert_eq!(s.state.picks[0].node_km, [0.2, 0.2, -0.2]);
                assert_eq!(n_notes(a), 1);
            }),
        ),
        case(
            "the ninth pick drops the oldest",
            (0..8).map(|n| pick([n, 0, 0], PickTarget::World)).collect(),
            vec![pick([9, 0, 0], PickTarget::World)],
            yes(|s, a| {
                assert_eq!(s.state.picks.len(), MAX_PICKS);
                assert_eq!(s.state.picks[0].id, 2);
                assert_eq!(s.state.picks[7].id, 9);
                assert_eq!(a.created.picks, vec![9]);
                assert_eq!(n_notes(a), 1);
                // The dropped pick's colour is reused, so colours stay distinct.
                let mut c: Vec<_> = s.state.picks.iter().map(|p| p.colour).collect();
                c.sort();
                c.dedup();
                assert_eq!(c.len(), MAX_PICKS);
            }),
        ),
        case(
            "add_pick node outside the grid",
            vec![],
            vec![pick([41, 0, 0], PickTarget::World)],
            no(Invalid),
        ),
        case(
            "add_pick unknown slice",
            vec![],
            vec![pick([0, 0, 0], PickTarget::Slice { id: 9 })],
            no(NotFound),
        ),
        case(
            "add_pick unknown segment",
            vec![],
            vec![pick([0, 0, 0], PickTarget::Rupture { segment: "segX".into(), cell: [0, 0] })],
            no(NotFound),
        ),
        case(
            "add_pick cell outside the segment",
            vec![],
            vec![pick([0, 0, 0], PickTarget::Rupture { segment: "seg0".into(), cell: [10, 0] })],
            no(Invalid),
        ),
        case(
            "add_pick NaN hit",
            vec![],
            vec![Command::AddPick {
                hit: PickHit { hit_km: [f64::NAN, 0.0, 0.0], ..hit([1, 1, 1], PickTarget::World) },
            }],
            no(Invalid),
        ),
        case(
            "remove_pick",
            vec![pick([1, 0, 0], PickTarget::World), pick([2, 0, 0], PickTarget::World)],
            vec![C::RemovePick { id: 1 }],
            yes(|s, _| assert_eq!(s.state.picks.iter().map(|p| p.id).collect::<Vec<_>>(), vec![2])),
        ),
        case("remove_pick unknown", vec![], vec![C::RemovePick { id: 1 }], no(NotFound)),
        case(
            "clear_picks keeps ids moving",
            vec![pick([1, 0, 0], PickTarget::World)],
            vec![C::ClearPicks, pick([2, 0, 0], PickTarget::World)],
            yes(|s, a| {
                assert_eq!(a.created.picks, vec![2]);
                assert_eq!(s.state.picks.len(), 1);
            }),
        ),
        // ---- plot and lod --------------------------------------------------------------
        case(
            "set_plot",
            vec![],
            vec![C::SetPlot { plot: PlotPatch { moment_curve: Some(MomentCurve::Generator) } }],
            yes(|s, a| {
                assert_eq!(s.state.plot.moment_curve, MomentCurve::Generator);
                assert_eq!(a.changed, vec![StateField::Plot]);
            }),
        ),
        case(
            "set_lod",
            vec![],
            vec![C::SetLod {
                lod: LodPolicy { play_level: LevelChoice::Level(2), pause_full_resolution: false },
            }],
            yes(|s, _| assert_eq!(s.state.lod.play_level, LevelChoice::Level(2))),
        ),
        case(
            "set_lod level absent",
            vec![],
            vec![C::SetLod {
                lod: LodPolicy { play_level: LevelChoice::Level(3), pause_full_resolution: true },
            }],
            no(Invalid),
        ),
        // ---- batches -----------------------------------------------------------------------
        case(
            "a failing command refuses the whole batch",
            vec![],
            vec![C::SetFrame { frame: 5 }, depth(1.0), C::RemoveSlice { id: 99 }],
            no(NotFound),
        ),
        case(
            "notes carry their command index",
            vec![],
            vec![C::Play, depth(99.0), C::SetFrame { frame: 2 }, depth(-5.0)],
            yes(|s, a| {
                assert_eq!(a.notes.iter().map(|n| n.command).collect::<Vec<_>>(), vec![1, 3]);
                assert_eq!(a.created.slices, vec![4, 5]);
                assert_eq!(a.ops, vec!["play", "add_slice", "set_frame", "add_slice"]);
                assert_eq!(a.changed, vec![StateField::Time, StateField::Slices]);
                assert_eq!(s.state.time.frame, 2);
            }),
        ),
        case(
            "an empty batch is a new revision",
            vec![],
            vec![],
            yes(|_, a| {
                assert!(a.changed.is_empty());
                assert!(a.ops.is_empty());
            }),
        ),
    ]
}

#[test]
fn table() {
    let scene = scene();
    let mut names = std::collections::BTreeSet::new();
    for c in cases() {
        assert!(names.insert(c.name), "duplicate case name {}", c.name);
        let s0 = snap(&scene);
        let s0 = if c.prelude.is_empty() { s0 } else { ok(&scene, &s0, c.prelude.clone()).0 };
        check_invariants(&scene, &s0.state);
        let got = run(&scene, &s0, c.cmds.clone());
        match (&c.expect, got) {
            (Expect::Ok(check), Ok((s1, a))) => {
                assert_eq!(s1.revision, s0.revision + 1, "{}: revision", c.name);
                assert_eq!(a.revision, s1.revision, "{}", c.name);
                check_invariants(&scene, &s1.state);
                check(&s1, &a);
            }
            (Expect::Err(code), Err(e)) => {
                assert_eq!(e.code, *code, "{}: {e:?}", c.name);
                assert_eq!(e.command, Some(c.cmds.len() - 1), "{}: index", c.name);
                // The JSON error body carries the index too.
                let api: ApiError = e.into();
                assert_eq!(api.detail.unwrap()["command"], c.cmds.len() - 1, "{}", c.name);
            }
            (Expect::Ok(_), Err(e)) => panic!("{}: refused: {e:?}", c.name),
            (Expect::Err(code), Ok((s, _))) => {
                panic!("{}: accepted, expected {code:?}: {:?}", c.name, s.state)
            }
        }
    }
    // Every op of §12.2 has at least one case.
    for op in [
        "set_time",
        "set_frame",
        "step_frames",
        "play",
        "pause",
        "toggle_play",
        "set_speed",
        "set_looping",
        "set_direction",
        "add_slice",
        "move_slice",
        "set_oblique",
        "remove_slice",
        "set_slice_visible",
        "set_slice_layer",
        "set_layers",
        "set_display",
        "reset_display",
        "set_camera",
        "reset_camera",
        "frame_all",
        "set_view",
        "add_pick",
        "remove_pick",
        "clear_picks",
        "set_plot",
        "set_lod",
        "advance",
    ] {
        assert!(
            cases().iter().any(|c| c.cmds.iter().any(|x| x.op_name() == op)),
            "no case for {op}"
        );
    }
}

#[test]
fn initial_state() {
    let scene = scene();
    // §27.8: the uncut block, no free slices.
    let b = ViewState::initial(&scene);
    check_invariants(&scene, &b);
    assert!(b.slices.is_empty());
    assert_eq!(b.next_slice_id, 1);
    assert_eq!(b.block, BlockState::full(&scene));
    assert_eq!(b.block.cuts, [[0, 40], [0, 35], [0, 20]]);
    let s = ViewState::with_sections(&scene);
    assert_eq!(s.camera, b.camera);
    assert_eq!(s.block, b.block);
    check_invariants(&scene, &s);
    // 2 km → k = 10; hypocentre Y = 4.3 km → u = 21.5 → i = 22; X = 3.1 km → u = 15.5 → j = 16.
    let o: Vec<_> = s.slices.iter().map(|x| (x.id, x.orientation)).collect();
    assert_eq!(
        o,
        vec![
            (1, Orientation::Depth { k: 10 }),
            (2, Orientation::EastWest { i: 22 }),
            (3, Orientation::NorthSouth { j: 16 }),
        ]
    );
    assert_eq!(s.next_slice_id, 4);
    assert_eq!((s.time.frame, s.time.playing, s.time.speed), (0, false, 1.0));
    assert_eq!(s.time.time_s, DT);
    assert_eq!(s.camera.pitch_deg, 35.0);
    assert_eq!(s.camera.yaw_deg, 225.0, "from the south-west");
    assert_eq!(s.camera.target_km, [3.5, 4.0, -2.0]);
    assert!(s.camera.distance_km > 2.0 * 0.5 * (7.0f64 * 7.0 + 8.0 * 8.0 + 4.0 * 4.0).sqrt());
    assert_eq!(s.layers, Layers::default());

    // Without a rupture: sections through the domain centre, rupture layers off.
    let mut bare = scene.clone();
    bare.rupture = None;
    let s = ViewState::with_sections(&bare);
    check_invariants(&bare, &s);
    assert_eq!(s.slices[1].orientation, Orientation::EastWest { i: 20 });
    assert_eq!(s.slices[2].orientation, Orientation::NorthSouth { j: 18 }, "3.5 km → 17.5 → 18");
    assert!(!s.layers.rupture && !s.layers.hypocentre && !s.layers.isochrones);
    assert!(s.layers.surface);
}

#[test]
fn set_layers_without_rupture_keeps_them_off() {
    let mut scene = scene();
    scene.rupture = None;
    let s0 = snap(&scene);
    let (s1, a) = ok(
        &scene,
        &s0,
        vec![Command::SetLayers {
            layers: LayersPatch { rupture: Some(true), compass: Some(false), ..Default::default() },
        }],
    );
    assert!(!s1.state.layers.rupture);
    assert!(!s1.state.layers.compass);
    assert_eq!(a.notes.len(), 1);
}

#[test]
fn if_revision_and_revisions() {
    let scene = scene();
    let s0 = snap(&scene);
    let b = CommandBatch { commands: vec![Command::Play], if_revision: Some(0) };
    let (s1, a) = apply(&scene, &s0, Origin::Api { client: "claude".into() }, &b).unwrap();
    assert_eq!((s1.revision, a.revision), (1, 1));
    assert_eq!(s1.last_origin, Origin::Api { client: "claude".into() });
    // The same batch again is stale.
    let e = apply(&scene, &s1, Origin::Gui, &b).unwrap_err();
    assert_eq!(e.code, ErrorCode::Conflict);
    assert_eq!(e.command, None);
    assert_eq!(e.detail.unwrap()["revision"], 1);
    // A batch of many commands is one revision.
    let (s2, _) = ok(&scene, &s1, vec![Command::Pause, Command::Play, Command::Pause]);
    assert_eq!(s2.revision, 2);
}

#[test]
fn refused_batch_leaves_state_alone() {
    let scene = scene();
    let s0 = snap(&scene);
    let before = s0.clone();
    let e = run(
        &scene,
        &s0,
        vec![Command::SetFrame { frame: 5 }, Command::ClearPicks, Command::SetFrame { frame: 999 }],
    )
    .unwrap_err();
    assert_eq!(e.code, ErrorCode::Invalid);
    assert_eq!(e.command, Some(2));
    assert_eq!(s0, before);
    // `reduce` itself is pure: same input, same output.
    let b =
        batch(vec![Command::AddSlice { spec: SliceSpec::Depth { depth_km: 1.0 }, label: None }]);
    assert_eq!(reduce(&scene, &s0.state, &b).unwrap(), reduce(&scene, &s0.state, &b).unwrap());
}

#[test]
fn time_s_on_input_is_ignored() {
    let scene = scene();
    let mut s0 = snap(&scene);
    s0.state.time.time_s = 123.0;
    s0.state.time.frame = 3;
    let (s1, a) = ok(&scene, &s0, vec![]);
    assert_eq!(s1.state.time.time_s, 1.0);
    assert_eq!(a.changed, vec![StateField::Time]);
}

#[test]
fn reduce_effects() {
    let scene = scene();
    let s0 = snap(&scene);
    let b = batch(vec![
        Command::AddSlice { spec: SliceSpec::Depth { depth_km: 99.0 }, label: None },
        Command::AddPick { hit: hit([0, 0, 0], PickTarget::World) },
    ]);
    let (_, effects) = reduce(&scene, &s0.state, &b).unwrap();
    assert!(matches!(effects[0], Effect::Note(Note { command: 0, .. })));
    assert_eq!(effects[1], Effect::SliceCreated(4));
    assert_eq!(effects[2], Effect::PickCreated(1));
    assert_eq!(
        effects[3..],
        [Effect::Changed(StateField::Slices), Effect::Changed(StateField::Picks)]
    );
}

/// R9 (§26.3): every display kind is unsigned with a log default, so a log scale is
/// accepted on each (the signed-kind rules of §7 no longer apply).
#[test]
fn every_kind_takes_a_log_scale() {
    use svs_core::colour::display_spec;
    for &k in DisplayKind::ALL {
        assert_eq!(display_spec(k).scale, Scale::Log, "{k:?}");
        let scene = scene();
        let r = run(
            &scene,
            &snap(&scene),
            vec![Command::SetDisplay {
                display: DisplayPatch {
                    kind: Some(k),
                    scale: Some(Some(Scale::Log)),
                    ..Default::default()
                },
            }],
        );
        assert!(r.is_ok(), "{k:?}: log scale");
    }
}
