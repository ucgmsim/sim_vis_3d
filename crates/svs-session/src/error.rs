//! Errors of the reducer and the API (DESIGN.md §13.3).
//!
//! HTTP bodies are `{"error": {"code": "...", "message": "...", "detail": {...}}}`
//! ([`ApiErrorBody`]); SSE `error` events carry the inner object ([`ApiError`]).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Error codes of §13.3, plus `decode_failed` from §12.4's event example.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema, thiserror::Error,
)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// 400: malformed JSON, unknown op or field.
    #[error("bad_request")]
    BadRequest,
    /// 401: missing or wrong token.
    #[error("unauthorised")]
    Unauthorised,
    /// 403: bad `Host` or foreign `Origin`.
    #[error("forbidden")]
    Forbidden,
    /// 404: unknown slice, pick, segment, curve.
    #[error("not_found")]
    NotFound,
    /// 409: `if_revision` mismatch, or a strict `LoadView` on another store.
    #[error("conflict")]
    Conflict,
    /// 409: waiting for `ready` while playing.
    #[error("playing")]
    Playing,
    /// 422: value out of domain.
    #[error("invalid")]
    Invalid,
    /// 503: store or GPU failure; headless without an adapter.
    #[error("unavailable")]
    Unavailable,
    /// 504: `wait` or screenshot readiness exceeded `timeout_ms` (detail has `status`).
    #[error("timeout")]
    Timeout,
    /// R0: §12.4 shows an `error` event with code `decode_failed`, absent from §13.3's
    /// table. As an HTTP status it maps to 503.
    #[error("decode_failed")]
    DecodeFailed,
}

impl ErrorCode {
    /// The HTTP status of this code (§13.3).
    pub const fn http_status(self) -> u16 {
        match self {
            ErrorCode::BadRequest => 400,
            ErrorCode::Unauthorised => 401,
            ErrorCode::Forbidden => 403,
            ErrorCode::NotFound => 404,
            ErrorCode::Conflict | ErrorCode::Playing => 409,
            ErrorCode::Invalid => 422,
            ErrorCode::Unavailable | ErrorCode::DecodeFailed => 503,
            ErrorCode::Timeout => 504,
        }
    }
}

/// An API error: the inner object of an error body or SSE `error` event.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, thiserror::Error)]
#[error("{code}: {message}")]
pub struct ApiError {
    /// Machine-readable code.
    pub code: ErrorCode,
    /// Human-readable message.
    pub message: String,
    /// Extra data (e.g. `status` for timeouts, `revision` for conflicts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<serde_json::Value>,
}

impl ApiError {
    /// An error with no detail.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        ApiError { code, message: message.into(), detail: None }
    }
}

/// The HTTP error body `{"error": ApiError}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ApiErrorBody {
    /// The error.
    pub error: ApiError,
}

/// Why a batch was refused (nothing applied).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema, thiserror::Error)]
#[error("{code}: {message}")]
pub struct CommandError {
    /// `not_found`, `invalid` or `conflict` from the reducer and host.
    pub code: ErrorCode,
    /// Human-readable message.
    pub message: String,
    /// Index of the offending command in the batch, if one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub command: Option<usize>,
    /// Extra data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<serde_json::Value>,
}

impl CommandError {
    /// An error of `code` about command `command`.
    pub fn new(code: ErrorCode, command: Option<usize>, message: impl Into<String>) -> Self {
        CommandError { code, message: message.into(), command, detail: None }
    }
}

impl From<CommandError> for ApiError {
    fn from(e: CommandError) -> Self {
        let mut detail = e.detail.unwrap_or(serde_json::Value::Null);
        if let Some(i) = e.command {
            if !detail.is_object() {
                detail = serde_json::json!({});
            }
            detail["command"] = serde_json::json!(i);
        }
        ApiError { code: e.code, message: e.message, detail: (!detail.is_null()).then_some(detail) }
    }
}
