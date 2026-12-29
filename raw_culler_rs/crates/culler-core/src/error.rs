use std::path::PathBuf;
use thiserror::Error;

/// Unified error hierarchy across the `raw_culler_rs` workspace.
#[derive(Debug, Error)]
pub enum CullerError {
    #[error("Pipeline execution cancelled by user")]
    Cancelled,

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Database error: {0}")]
    Database(String),

    #[error("RAW thumbnail/EXIF error on '{path}': {reason}")]
    RawExtraction { path: PathBuf, reason: String },

    #[error("Untrusted model download URL '{url}': {reason}")]
    UntrustedModelUrl { url: String, reason: String },

    #[error("SHA-256 checksum mismatch for '{filename}': expected {expected}, got {actual}")]
    ChecksumMismatch {
        filename: String,
        expected: String,
        actual: String,
    },

    #[error("Model download failed for '{filename}': {reason}")]
    ModelDownload { filename: String, reason: String },

    #[error("Memory discipline violation: attempted to load '{requested}' while '{active}' is still resident in RAM")]
    SingleModelGuardViolation { requested: String, active: String },

    #[error("ONNX inference error ({model}): {reason}")]
    OnnxInference { model: String, reason: String },

    #[error("Non-destructive safety violation: {0}")]
    NonDestructiveGuard(String),

    #[error("Invalid input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, CullerError>;
