//! `svs`: one binary, several faces.
//!
//! ```text
//! svs view STORE [--size WxH] [--no-api] [--port N] [--token T] [--state VIEW.json]
//!                                                            native window + embedded HTTP API
//! svs render STORE [--state FILE|JSON|-] [--time S] [--view NAME] [--set PATH=JSON]...
//!                  [--size WxH] [--timeout-s 60] [--print-state] -o OUT.png
//!                                                            one picture, no window or server
//! svs serve STORE [--port N] [--bind ADDR] [--token T] [--size WxH]
//!                                                            the same session with no window
//! svs ctl ...                                                CLI client of the HTTP API
//! svs check-store STORE [--deep]                             reader self-check
//! ```

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

mod check_store;
mod ctl;
mod render_cmd;
mod serve;
mod view;

/// The sim-vis-3d viewer.
#[derive(Debug, Parser)]
#[command(name = "svs", version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Native window with the embedded HTTP API.
    View(view::ViewArgs),
    /// One PNG from a km/seconds view state (no window, no server).
    Render(render_cmd::RenderArgs),
    /// The same session with no window (agents, CI, a GPU node).
    Serve(serve::ServeArgs),
    /// CLI client of a running session's HTTP API.
    Ctl(ctl::CtlArgs),
    /// Reader self-check: schema, chunk table, Rust decode == libhdf5.
    CheckStore {
        /// Store (`*.svs.h5`).
        store: PathBuf,
        /// Decode every chunk and compare with libhdf5.
        #[arg(long)]
        deep: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::View(args) => view::run(args),
        Command::Render(args) => render_cmd::run(args),
        Command::Serve(args) => serve::run(args),
        Command::Ctl(args) => ctl::run(args),
        Command::CheckStore { store, deep } => check_store::run(&store, deep),
    }
}
