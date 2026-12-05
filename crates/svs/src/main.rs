//! `svs`: one binary, several faces (DESIGN.md §10.1).
//!
//! ```text
//! svs view STORE [--synthetic] [--size WxH] [--no-api] [--port N] [--token T] [--state VIEW.json]
//!                                                            native window + embedded HTTP API
//! svs serve STORE [--port N] [--bind ADDR] [--token T] [--size WxH] [--synthetic]
//!                                                            the same session with no window
//! svs ctl ...                                                CLI client of the HTTP API
//! svs mcp [--url URL | --spawn STORE]                        MCP stdio server over the HTTP API
//! svs check-store STORE [--deep]                             reader self-check
//! svs api-schema                                             JSON Schema of every API type
//! ```
//!
//! Owners: WP-R8a (`main.rs`, `serve.rs`, `ctl.rs`), WP-R6 (`view.rs`), WP-R8b (`mcp.rs`,
//! the remaining `ctl` verbs), WP-R2 (`check_store.rs`). `api-schema` is implemented (R0).

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

mod check_store;
mod ctl;
mod mcp;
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
    /// The same session with no window (agents, CI, a GPU node).
    Serve(serve::ServeArgs),
    /// CLI client of a running session's HTTP API.
    Ctl(ctl::CtlArgs),
    /// MCP stdio server over the HTTP API.
    Mcp(mcp::McpArgs),
    /// Reader self-check: schema, chunk table, Rust decode == libhdf5.
    CheckStore {
        /// Store (`*.svs.h5`).
        store: PathBuf,
        /// Decode every chunk and compare with libhdf5.
        #[arg(long)]
        deep: bool,
    },
    /// Print the JSON Schema of every API type.
    ApiSchema,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match cli.command {
        Command::View(args) => view::run(args),
        Command::Serve(args) => serve::run(args),
        Command::Ctl(args) => ctl::run(args),
        Command::Mcp(args) => mcp::run(args),
        Command::CheckStore { store, deep } => check_store::run(&store, deep),
        Command::ApiSchema => {
            let schema = svs_session::schema::api_schema();
            println!("{}", serde_json::to_string_pretty(&schema).expect("schema serialises"));
            ExitCode::SUCCESS
        }
    }
}
