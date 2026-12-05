//! `svs mcp`: MCP stdio server (rmcp 3.12.1) over the HTTP API (§14.2); tool input
//! schemas come from the svs-session types (schemars), so MCP and HTTP cannot diverge.

use clap::Args;
use std::path::PathBuf;
use std::process::ExitCode;

/// `svs mcp` arguments.
#[derive(Debug, Args)]
pub struct McpArgs {
    /// Connect to this session URL (default: discovery file).
    #[arg(long, conflicts_with = "spawn")]
    pub url: Option<String>,
    /// Start `svs serve STORE` headless and own it.
    #[arg(long)]
    pub spawn: Option<PathBuf>,
}

/// Serves MCP on stdio.
pub fn run(args: McpArgs) -> ExitCode {
    let _ = args;
    todo!("WP-R8b: svs mcp (§14.2)")
}
