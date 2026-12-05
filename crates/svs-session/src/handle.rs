//! [`SessionHandle`]: the only way the GUI and the server reach the session (DESIGN.md §10.4).

use crate::command::{Applied, CommandBatch, Origin};
use crate::error::CommandError;
use crate::state::Snapshot;
use crate::status::Status;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use svs_core::SceneInfo;
use svs_schema::MomentCurve;

/// A boxed, sendable future.
///
/// R0: §10.4 uses `BoxFuture` without saying where it comes from. Defined here as the
/// usual alias (identical to `futures::future::BoxFuture`) so the session crate needs no
/// `futures` dependency.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// The session host as its clients see it (implemented by `svs_engine::Engine`).
pub trait SessionHandle: Send + Sync {
    /// Applies a batch atomically; on success the revision is incremented by 1, a new
    /// snapshot is published and a `state` event broadcast. Checks `if_revision`.
    fn submit(&self, origin: Origin, batch: CommandBatch) -> Result<Applied, CommandError>;
    /// The latest snapshot (state + revision).
    fn snapshot(&self) -> Arc<Snapshot>;
    /// The latest residency status.
    fn status(&self) -> Arc<Status>;
    /// The open store, as the session sees it.
    fn scene(&self) -> &SceneInfo;
    /// A moment-rate curve; `None` without a rupture. R9: the only plot data the session
    /// exposes (§26.2: no series).
    fn moment_rate(&self, curve: MomentCurve) -> Option<Arc<MomentRate>>;
}

/// A moment-rate curve (`GET /moment-rate`, §13.2):
/// `{"curve", "time_s", "rate_nm_s", "m0_nm", "units": "N m/s"}`. Time may be negative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MomentRate {
    /// Which curve.
    pub curve: MomentCurve,
    /// Sample times (s).
    pub time_s: Vec<f64>,
    /// Moment rate (N m/s).
    pub rate_nm_s: Vec<f64>,
    /// Seismic moment of this curve's rigidity (N m).
    pub m0_nm: f64,
    /// `"N m/s"`.
    pub units: String,
}
