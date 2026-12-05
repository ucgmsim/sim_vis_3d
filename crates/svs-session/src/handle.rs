//! [`SessionHandle`]: the only way the GUI and the server reach the session (DESIGN.md §10.4).

use crate::command::{Applied, CommandBatch, Origin};
use crate::error::CommandError;
use crate::state::Snapshot;
use crate::status::Status;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use svs_core::SceneInfo;

/// A boxed, sendable future (as `futures::future::BoxFuture`, without the dependency).
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The session host as its clients see it (implemented by `svs_engine::Engine`).
pub trait SessionHandle: Send + Sync {
    /// Applies a batch atomically; on success the revision is incremented by 1, a new
    /// snapshot is published. Checks `if_revision`.
    fn submit(&self, origin: Origin, batch: CommandBatch) -> Result<Applied, CommandError>;
    /// The latest snapshot (state + revision).
    fn snapshot(&self) -> Arc<Snapshot>;
    /// The latest residency status.
    fn status(&self) -> Arc<Status>;
    /// The open store, as the session sees it.
    fn scene(&self) -> &SceneInfo;
    /// The moment-rate curve; `None` without a rupture.
    fn moment_rate(&self) -> Option<Arc<MomentRate>>;
}

/// The moment-rate curve (`GET /moment-rate`, §13.2):
/// `{"time_s", "rate_nm_s", "m0_nm", "units": "N m/s"}`. Time may be negative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MomentRate {
    /// Sample times (s).
    pub time_s: Vec<f64>,
    /// Moment rate (N m/s).
    pub rate_nm_s: Vec<f64>,
    /// Seismic moment with SW4's rigidity (N m).
    pub m0_nm: f64,
    /// `"N m/s"`.
    pub units: String,
}
