//! The block view's cuts (§27.8): `set_cut` and `reset_cuts`.

mod common;

use common::*;
use svs_session::*;

fn cut(axis: CutAxis, side: CutSide, to: SlicePosition) -> Command {
    Command::SetCut { axis, side, to }
}

#[test]
fn cuts_move_faces_clamp_and_reset() {
    let scene = scene();
    let s0 = snap(&scene);
    assert_eq!(s0.state.block.cuts, [[0, 40], [0, 35], [0, 20]]);

    // Depth: 1 km → k = 5 (h = 200 m); E–W by index; N–S by delta in nodes.
    let (s, a) = ok(
        &scene,
        &s0,
        vec![
            cut(CutAxis::Depth, CutSide::Lo, SlicePosition::PositionKm(1.0)),
            cut(CutAxis::EastWest, CutSide::Hi, SlicePosition::Index(30)),
            cut(CutAxis::NorthSouth, CutSide::Lo, SlicePosition::DeltaNodes(4)),
        ],
    );
    check_invariants(&scene, &s.state);
    assert_eq!(s.state.block.cuts, [[0, 30], [4, 35], [5, 20]]);
    assert_eq!(a.changed, vec![StateField::Block]);
    assert_eq!(a.ops, vec!["set_cut", "set_cut", "set_cut"]);

    // Past the other face: clamps with a note.
    let (s2, a) =
        ok(&scene, &s, vec![cut(CutAxis::EastWest, CutSide::Lo, SlicePosition::Index(35))]);
    assert_eq!(s2.state.block.cuts[0], [30, 30]);
    assert!(a.notes.iter().any(|n| n.message.contains("cut")), "{:?}", a.notes);
    // Outside the grid: clamps with a note naming the cut, not a slice.
    let (s3, a) =
        ok(&scene, &s, vec![cut(CutAxis::Depth, CutSide::Hi, SlicePosition::PositionKm(99.0))]);
    assert_eq!(s3.state.block.cuts[2], [5, 20]);
    assert!(a.notes.iter().all(|n| !n.message.contains("slice 0")), "{:?}", a.notes);

    let (s4, a) = ok(&scene, &s3, vec![Command::ResetCuts]);
    assert_eq!(s4.state.block, BlockState::full(&scene));
    assert_eq!(a.changed, vec![StateField::Block]);
    let json =
        serde_json::to_value(cut(CutAxis::Depth, CutSide::Hi, SlicePosition::Index(3))).unwrap();
    assert_eq!(
        json,
        serde_json::json!({"op": "set_cut", "axis": "depth", "side": "hi", "to": {"index": 3}})
    );
    assert!(
        serde_json::from_value::<Command>(serde_json::json!({"op": "reset_cuts", "x": 1})).is_err()
    );
}

#[test]
fn cuts_survive_saved_views_and_default_clamps() {
    let scene = scene();
    let (s, _) =
        ok(&scene, &snap(&scene), vec![cut(CutAxis::Depth, CutSide::Hi, SlicePosition::Index(10))]);
    let view = SavedView::capture(&scene, &s.state);
    let (s2, _) = ok(
        &scene,
        &snap(&scene),
        vec![Command::LoadView { view: Box::new(view.clone()), strict: false }],
    );
    assert_eq!(s2.state.block.cuts[2], [0, 10]);
    // A view without the field (older build) loads as the uncut block.
    let mut v = serde_json::to_value(&view).unwrap();
    v["state"].as_object_mut().unwrap().remove("block");
    let old: SavedView = serde_json::from_value(v).unwrap();
    let (s3, _) = ok(&scene, &s2, vec![Command::LoadView { view: Box::new(old), strict: false }]);
    assert_eq!(s3.state.block, BlockState::full(&scene));
}
