//! ONNX model manifest, async background SHA-256 downloader (`reqwest` + `sha2`),
//! OpenAI CLIP BPE tokenizer, and strict single-model-in-RAM ONNX Runtime manager (`ort` 2.0.0-rc.15).

pub mod downloader;
pub mod manager;
pub mod manifest;
pub mod tokenizer;

pub use downloader::{ensure_models_ready_async, ModelManagerEvent};
pub use manager::{
    compute_ear_from_6pts, l2_normalize, ClipSessionGuard, DinoV2SessionGuard,
    FaceMeshSessionGuard, InsightFaceSessionGuard, ModelsManager,
};
pub use manifest::{
    compute_file_sha256, digests_match, load_manifest, validate_trusted_url, verify_models_on_disk,
};
pub use tokenizer::ClipTokenizer;
