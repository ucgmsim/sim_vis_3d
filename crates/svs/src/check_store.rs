//! `svs check-store STORE [--deep]` (§18.2): runs `Hdf5Store::check` and prints each
//! problem; exit 0 when there are none.

use std::path::Path;
use std::process::ExitCode;

/// Checks a store.
pub(crate) fn run(store: &Path, deep: bool) -> ExitCode {
    let s = match svs_store::Hdf5Store::open(store) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("svs check-store: {}: {e}", store.display());
            return ExitCode::FAILURE;
        }
    };
    match s.check(deep) {
        Ok(problems) if problems.is_empty() => {
            println!("{}: ok{}", store.display(), if deep { " (deep)" } else { "" });
            ExitCode::SUCCESS
        }
        Ok(problems) => {
            for p in &problems {
                println!("{p}");
            }
            eprintln!("svs check-store: {} problem(s)", problems.len());
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("svs check-store: {}: {e}", store.display());
            ExitCode::FAILURE
        }
    }
}
