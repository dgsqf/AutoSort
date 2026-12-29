use directories::BaseDirs;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Supported camera RAW file extensions (case-insensitive without leading dot).
pub const RAW_EXTENSIONS: &[&str] = &["cr2", "cr3", "nef", "arw", "raf", "dng", "orf", "rw2"];

/// Canonical label for unclustered / singleton noise subjects.
pub const UNCLASSIFIED_CLUSTER_LABEL: &str = "uncategorized";

/// Business-model tier flag (Free vs optional Pro tier).
///
/// Licensing architecture:
/// - Slint UI under Royalty-Free 2.0 Desktop License (with `AboutSlint` widget in About dialog)
/// - LibRaw dynamically linked at runtime (`.dylib` / `.dll` / `.so`) for LGPLv2.1 compliance
/// - ONNX Runtime dynamically loaded via `ort` `load-dynamic` (MIT license)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LicenseTier {
    #[default]
    Free,
    Pro,
}

impl LicenseTier {
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Free => "Free Edition",
            Self::Pro => "Pro Edition",
        }
    }
}

/// Non-destructive file placement strategy when exporting `out/`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ExportLinkMode {
    /// Hardlink on same filesystem with automatic symlink fallback across volumes (default).
    #[default]
    HardlinkOrSymlink,
    /// Full byte-for-byte copy into `out/` without touching original RAW files.
    Copy,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelPathsConfig {
    pub models_dir: PathBuf,
    pub manifest_path: Option<PathBuf>,
    pub clip_image_onnx: String,
    pub clip_text_onnx: String,
    pub clip_tokenizer_json: String,
    pub clip_text_cache_json: String,
    pub dinov2_onnx: String,
    pub insightface_det_onnx: String,
    pub insightface_rec_onnx: String,
    pub facemesh_onnx: String,
}

/// Returns the platform-appropriate AutoSort application data directory.
/// - macOS: `~/Library/Application Support/AutoSort`
/// - Windows: `%LOCALAPPDATA%\AutoSort`
/// - Linux: `~/.local/share/AutoSort`
pub fn default_app_data_dir() -> PathBuf {
    BaseDirs::new()
        .map(|dirs| dirs.data_local_dir().join("AutoSort"))
        .unwrap_or_else(|| std::env::temp_dir().join("AutoSort"))
}

impl Default for ModelPathsConfig {
    fn default() -> Self {
        let models_dir = default_app_data_dir().join("models");

        Self {
            models_dir,
            manifest_path: None,
            clip_image_onnx: "clip_vit_b32_visual.onnx".to_string(),
            clip_text_onnx: "clip_vit_b32_text.onnx".to_string(),
            clip_tokenizer_json: "clip_tokenizer.json".to_string(),
            clip_text_cache_json: "clip_vit_b32_text_4cats.json".to_string(),
            dinov2_onnx: "dinov2_vits14.onnx".to_string(),
            insightface_det_onnx: "buffalo_s_det.onnx".to_string(),
            insightface_rec_onnx: "buffalo_s_rec.onnx".to_string(),
            facemesh_onnx: "mediapipe_facemesh.onnx".to_string(),
        }
    }
}

impl ModelPathsConfig {
    pub fn resolve(&self, filename: &str) -> PathBuf {
        self.models_dir.join(filename)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusteringConfig {
    pub min_cluster_size: usize,
    pub min_samples: usize,
    /// Maximum Euclidean distance between L2 CLIP embeddings (+ temporal feature) for same subject.
    /// For L2 vectors, `dist = sqrt(2 * (1 - cos_sim))`; `0.55` corresponds to `cos_sim >= ~0.85`.
    pub subject_max_euclidean_distance: f32,
    pub temporal_window_seconds: f64,
    pub temporal_feature_weight: f32,
    pub arcface_cosine_threshold: f32,
    pub dinov2_cosine_threshold: f32,
    pub phash_max_hamming_distance: u32,
    pub burst_max_time_delta_seconds: f64,
}

impl Default for ClusteringConfig {
    fn default() -> Self {
        Self {
            min_cluster_size: 2,
            min_samples: 2,
            subject_max_euclidean_distance: 0.55,
            temporal_window_seconds: 900.0,
            temporal_feature_weight: 0.20,
            arcface_cosine_threshold: 0.62,
            dinov2_cosine_threshold: 0.88,
            phash_max_hamming_distance: 12,
            burst_max_time_delta_seconds: 45.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScoringConfig {
    pub sharpness_laplacian_ref: f32,
    pub eyes_sharpness_laplacian_ref: f32,
    pub thumbnail_max_dim: u32,
    pub shadow_clip_value: u8,
    pub highlight_clip_value: u8,
    pub clip_tolerance_ratio: f32,
    pub clip_penalty_multiplier: f32,
    pub highlight_clip_penalty_weight: f32,
    pub shadow_clip_penalty_weight: f32,
    pub severe_highlight_clip_threshold: f32,
    pub enable_auto_neutral_grade_for_thumbs: bool,
    pub enable_auto_neutral_grade_for_embeddings: bool,
    pub ear_open_ref: f32,
    pub ear_closed_threshold: f32,
    pub closed_eyes_penalty_factor: f32,
    pub weight_general_sharpness: f32,
    pub weight_general_exposure: f32,
    pub weight_portrait_sharpness_global: f32,
    pub weight_portrait_sharpness_eyes: f32,
    pub weight_portrait_ear: f32,
    pub weight_portrait_exposure: f32,
    pub low_quality_score_threshold: f32,
    pub alternative_min_score_ratio: f32,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            sharpness_laplacian_ref: 160.0,
            eyes_sharpness_laplacian_ref: 140.0,
            thumbnail_max_dim: 1024,
            shadow_clip_value: 5,
            highlight_clip_value: 250,
            clip_tolerance_ratio: 0.02,
            clip_penalty_multiplier: 220.0,
            highlight_clip_penalty_weight: 250.0,
            shadow_clip_penalty_weight: 150.0,
            severe_highlight_clip_threshold: 0.15,
            enable_auto_neutral_grade_for_thumbs: true,
            enable_auto_neutral_grade_for_embeddings: false,
            ear_open_ref: 0.26,
            ear_closed_threshold: 0.17,
            closed_eyes_penalty_factor: 0.45,
            weight_general_sharpness: 0.65,
            weight_general_exposure: 0.35,
            weight_portrait_sharpness_global: 0.20,
            weight_portrait_sharpness_eyes: 0.45,
            weight_portrait_ear: 0.15,
            weight_portrait_exposure: 0.20,
            low_quality_score_threshold: 32.0,
            alternative_min_score_ratio: 0.55,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub db_path: PathBuf,
    pub thumbs_cache_dir: PathBuf,
    pub out_dir: PathBuf,
    pub export_mode: ExportLinkMode,
    pub prefer_hardlink: bool,
    pub dry_run: bool,
    pub mock_models: bool,
    pub hash_chunk_bytes: usize,
    pub license_tier: LicenseTier,
    pub models: ModelPathsConfig,
    pub clustering: ClusteringConfig,
    pub scoring: ScoringConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        let app_dir = default_app_data_dir();
        let thumbs_cache_dir = app_dir.join("cache").join("thumbs");

        Self {
            db_path: app_dir.join("autosort.sqlite3"),
            thumbs_cache_dir,
            out_dir: app_dir.join("out"),
            export_mode: ExportLinkMode::HardlinkOrSymlink,
            prefer_hardlink: true,
            dry_run: false,
            mock_models: false,
            hash_chunk_bytes: 65536,
            license_tier: LicenseTier::Free,
            models: ModelPathsConfig::default(),
            clustering: ClusteringConfig::default(),
            scoring: ScoringConfig::default(),
        }
    }
}

impl AppConfig {
    /// Creates the AutoSort application data, models, and cache directories if missing.
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        if let Some(parent) = self.db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::create_dir_all(&self.models.models_dir)?;
        std::fs::create_dir_all(&self.thumbs_cache_dir)?;
        std::fs::create_dir_all(self.import_thumbs_cache_dir())?;
        Ok(())
    }

    /// Directory for cached import-dialog RAW preview thumbnails inside the AutoSort cache folder.
    pub fn import_thumbs_cache_dir(&self) -> PathBuf {
        self.thumbs_cache_dir
            .parent()
            .unwrap_or(&self.thumbs_cache_dir)
            .join("import_thumbs")
    }

    /// Returns true if `path` has a supported camera RAW extension.
    pub fn is_supported_raw_path(path: &Path) -> bool {
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            return false;
        };
        if name.starts_with('.') {
            return false;
        }
        path.extension()
            .and_then(|e| e.to_str())
            .map(|ext| {
                let lower = ext.to_ascii_lowercase();
                RAW_EXTENSIONS.contains(&lower.as_str())
            })
            .unwrap_or(false)
    }
}
