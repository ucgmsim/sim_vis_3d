//! The view state ([`ViewState`], in km and seconds), the GUI's [`Playback`], their
//! edits and the one validator [`ViewState::clamp`]; see [`spec`].

mod geom;
pub mod spec;

pub use geom::{Snapped, frame_of_time};
pub use spec::*;
pub use svs_core::{Axis, Camera, DisplayKind, Projection, Scale, SceneInfo};
pub use svs_schema::LutName;
