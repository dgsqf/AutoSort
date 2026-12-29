use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Exact 4 zero-shot categories mandated by the CLIP/SigLIP classifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Category {
    Portrait,
    Landscape,
    Wildlife,
    Other,
}

impl Category {
    pub const ALL: [Category; 4] = [
        Category::Portrait,
        Category::Landscape,
        Category::Wildlife,
        Category::Other,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Portrait => "portrait",
            Self::Landscape => "landscape",
            Self::Wildlife => "wildlife",
            Self::Other => "other",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::Portrait => "Portrait",
            Self::Landscape => "Landscape",
            Self::Wildlife => "Wildlife",
            Self::Other => "Other",
        }
    }

    pub fn clip_prompt(self) -> &'static str {
        match self {
            Self::Portrait => {
                "a portrait photograph of a person, human face, model, headshot, people"
            }
            Self::Landscape => {
                "a landscape photograph of nature, mountains, sea, sky, scenery, architecture outdoors"
            }
            Self::Wildlife => {
                "a wildlife photograph of an animal, bird, pet, mammal, macro insect in nature"
            }
            Self::Other => {
                "a still life photograph, object, food, street detail, interior, document, miscellaneous"
            }
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "portrait" => Some(Self::Portrait),
            "landscape" => Some(Self::Landscape),
            "wildlife" => Some(Self::Wildlife),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

impl std::fmt::Display for Category {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Sequential processing statuses for rows in `photos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhotoStatus {
    Ingested,
    Classified,
    Clustered,
    Scored,
    Exported,
}

impl PhotoStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ingested => "ingested",
            Self::Classified => "classified",
            Self::Clustered => "clustered",
            Self::Scored => "scored",
            Self::Exported => "exported",
        }
    }

    pub fn from_slug(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "classified" => Self::Classified,
            "clustered" => Self::Clustered,
            "scored" => Self::Scored,
            "exported" => Self::Exported,
            _ => Self::Ingested,
        }
    }
}

/// Lifecycle state of a photoshoot project.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PhotoshootStatus {
    Draft,
    Running,
    Ready,
    Cancelled,
    Error,
}

impl PhotoshootStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draft => "draft",
            Self::Running => "running",
            Self::Ready => "ready",
            Self::Cancelled => "cancelled",
            Self::Error => "error",
        }
    }

    pub fn from_slug(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "running" => Self::Running,
            "ready" => Self::Ready,
            "cancelled" => Self::Cancelled,
            "error" => Self::Error,
            _ => Self::Draft,
        }
    }
}

/// Extracted EXIF capture parameters persisted as JSON in `photos.exif_json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExifMetadata {
    pub captured_at_iso: Option<String>,
    pub focal_length: Option<f32>,
    pub iso: Option<u32>,
    pub shutter_speed: Option<String>,
    pub aperture: Option<f32>,
    pub camera_model: Option<String>,
}

/// Source selection persisted in `photoshoots.source_paths_json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PhotoshootSources {
    pub files: Vec<String>,
    pub folders: Vec<String>,
    pub recursive: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoshootRecord {
    pub id: i64,
    pub name: String,
    pub created_at: f64,
    pub source_paths_json: String,
    pub status: PhotoshootStatus,
    pub cover_photo_id: Option<i64>,
    pub cover_thumb_path: Option<String>,
    pub out_dir: String,
    pub needs_sync: bool,
    pub last_error: Option<String>,
    pub photo_count: usize,
    pub rejected_count: usize,
}

impl PhotoshootRecord {
    pub fn parsed_sources(&self) -> PhotoshootSources {
        serde_json::from_str(&self.source_paths_json).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectRecord {
    pub id: i64,
    pub photoshoot_id: i64,
    pub cluster_key: String,
    pub category: Category,
    pub name: String,
    pub cover_photo_id: Option<i64>,
    pub cover_thumb_path: Option<String>,
    pub sort_order: i64,
    pub photo_count: usize,
    pub total_photo_count: usize,
    pub rejected_count: usize,
    pub pose_count: usize,
    pub top_score: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseRecord {
    pub id: i64,
    pub photoshoot_id: i64,
    pub subject_id: i64,
    pub group_key: String,
    pub name: String,
    pub sort_order: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoRecord {
    pub id: i64,
    pub photoshoot_id: Option<i64>,
    pub subject_id: Option<i64>,
    pub pose_id: Option<i64>,
    pub filepath: String,
    pub file_hash: String,
    pub captured_at: Option<f64>,
    pub exif_json: String,
    pub thumb_path: Option<String>,
    pub photo_type: Option<Category>,
    pub type_confidence: Option<f32>,
    pub subject_cluster_id: Option<String>,
    pub duplicate_group_id: Option<String>,
    pub phash: Option<String>,
    pub sharpness_global: Option<f32>,
    pub sharpness_eyes: Option<f32>,
    pub ear_score: Option<f32>,
    pub exposure_score: Option<f32>,
    pub highlight_clip_ratio: Option<f32>,
    pub shadow_clip_ratio: Option<f32>,
    pub final_score: Option<f32>,
    pub rank_in_pose: Option<i32>,
    pub xmp_rating: Option<i32>,
    pub manual_rating: Option<i32>,
    pub is_rejected: bool,
    pub status: PhotoStatus,
    pub subject_name: Option<String>,
    pub pose_name: Option<String>,
    pub face_mesh_json: Option<String>,
}

impl PhotoRecord {
    pub fn filename(&self) -> String {
        std::path::Path::new(&self.filepath)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&self.filepath)
            .to_string()
    }

    pub fn parsed_exif(&self) -> ExifMetadata {
        serde_json::from_str(&self.exif_json).unwrap_or_default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryCountSummary {
    pub category: Category,
    pub active_photo_count: usize,
    pub total_photo_count: usize,
    pub subject_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotoshootCategoriesOverview {
    pub photoshoot_id: i64,
    pub categories: Vec<CategoryCountSummary>,
    pub rejected_count: usize,
    pub active_photo_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoseWithPhotos {
    pub pose: PoseRecord,
    pub photos: Vec<PhotoRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubjectDetailView {
    pub subject: SubjectRecord,
    pub poses: Vec<PoseWithPhotos>,
}

/// Eye bounding boxes and Eye Aspect Ratio (EAR) from MediaPipe Face Mesh.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EyeLandmarksResult {
    pub face_detected: bool,
    pub left_eye_bbox: Option<(u32, u32, u32, u32)>,
    pub right_eye_bbox: Option<(u32, u32, u32, u32)>,
    pub left_ear: Option<f32>,
    pub right_ear: Option<f32>,
    pub mean_ear: Option<f32>,
    #[serde(default)]
    pub landmarks_norm: Vec<[f32; 2]>,
    #[serde(default)]
    pub face_bbox_norm: Option<[f32; 4]>,
    #[serde(default)]
    pub left_eye_bbox_norm: Option<[f32; 4]>,
    #[serde(default)]
    pub right_eye_bbox_norm: Option<[f32; 4]>,
}

/// Exposure and highlight/shadow clipping metrics computed on the original ungraded image.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct ExposureMetrics {
    pub highlight_clip_ratio: f32,
    pub shadow_clip_ratio: f32,
    pub mean_luma: f32,
    pub exposure_score: f32,
}

/// Computed per-photo technical quality metrics (0.0 - 100.0).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PhotoTechnicalMetrics {
    pub sharpness_global: f32,
    pub exposure_score: f32,
    pub highlight_clip_ratio: f32,
    pub shadow_clip_ratio: f32,
    pub sharpness_eyes: Option<f32>,
    pub ear_score: Option<f32>,
    pub eyes_closed: bool,
    pub final_score: f32,
}

/// Specification entry inside `models_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelArtifactSpec {
    pub key: String,
    pub filename: String,
    pub url: String,
    pub byte_size: u64,
    pub sha256: String,
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub allowed_domains: Vec<String>,
    pub models: Vec<ModelArtifactSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactCheckState {
    Valid,
    Missing,
    ChecksumMismatch,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactStatusReport {
    pub spec: ModelArtifactSpec,
    pub path: PathBuf,
    pub state: ArtifactCheckState,
    pub actual_sha256: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PipelinePhase {
    Ingest = 1,
    Classify = 2,
    Cluster = 3,
    Score = 4,
    Export = 5,
}

impl PipelinePhase {
    pub fn title(self) -> &'static str {
        match self {
            Self::Ingest => "1. Ingesting RAW & Thumbnails",
            Self::Classify => "2. Zero-Shot CLIP Classification",
            Self::Cluster => "3. Clustering Subjects & Poses",
            Self::Score => "4. Algorithmic & Eye Scoring",
            Self::Export => "5. Exporting out/ & Adobe XMP",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineProgress {
    pub photoshoot_id: i64,
    pub phase: PipelinePhase,
    pub current: usize,
    pub total: usize,
    pub current_item: String,
    pub elapsed_secs: f64,
    pub log_line: Option<String>,
}
