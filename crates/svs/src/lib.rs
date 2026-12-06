//! `svs`: the viewer window and headless pictures.
//!
//! ```text
//! svs view STORE [--size WxH] [--state FILE|JSON]                native window
//! svs render STORE [--state FILE|JSON|-] [--time S] [--view NAME] [--set PATH=JSON]...
//!                  [--size WxH] [--timeout-s 60] [--print-state] -o OUT.png
//!                                                                one picture, no window
//! ```
//!
//! The library exists so the integration tests (`tests/`) and `examples/load_bench.rs`
//! reach the modules; nothing outside this repository uses it.
//!
//! - [`state`]: the km/seconds view state and its clamp; [`camera`], [`colour`];
//! - [`plan`] (with [`faces`], [`lod`], [`crop`]): the piece plan, the draw list;
//! - [`engine`] and [`pool`]: residency, decode workers, playback;
//! - [`render`]: wgpu, overlays, context, relief, picking;
//! - [`gui`]: egui panels and 3D-view interaction;
//! - `view` and `render_cmd`: the two commands.

pub mod camera;
pub mod colour;
pub mod crop;
pub mod engine;
pub mod faces;
pub mod gui;
pub mod lod;
pub mod plan;
pub mod pool;
pub mod render;
mod render_cmd;
pub mod state;
mod view;
use clap::{Parser, Subcommand};
use std::process::ExitCode;
use std::sync::Arc;
use svs_store::SceneStore;

/// The sim-vis-3d viewer.
#[derive(Debug, Parser)]
#[command(name = "svs", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Native window.
    View(view::ViewArgs),
    /// One PNG from a km/seconds view state (no window).
    Render(render_cmd::RenderArgs),
}

/// Largest image or window side accepted by `--size`.
const MAX_SIDE: u32 = 8192;

/// Parses `WxH`.
pub(crate) fn parse_size(s: &str) -> Result<[u32; 2], String> {
    let (w, h) = s.split_once(['x', 'X']).ok_or_else(|| format!("{s:?}: expected WxH"))?;
    let w: u32 = w.trim().parse().map_err(|e| format!("{s:?}: {e}"))?;
    let h: u32 = h.trim().parse().map_err(|e| format!("{s:?}: {e}"))?;
    if w == 0 || h == 0 || w > MAX_SIDE || h > MAX_SIDE {
        return Err(format!("{s:?}: sides must be 1..={MAX_SIDE}"));
    }
    Ok([w, h])
}

/// Opens the store.
pub(crate) fn open_store(path: &std::path::Path) -> Result<Arc<dyn SceneStore>, String> {
    match svs_store::Hdf5Store::open(path) {
        Ok(s) => Ok(Arc::new(s)),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// The `svs` command line (the binary is `main.rs`, which only calls this).
pub fn main() -> ExitCode {
    match Cli::parse().command {
        Command::View(args) => view::run(args),
        Command::Render(args) => render_cmd::run(args),
    }
}
