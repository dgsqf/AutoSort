//! Shared domain types, configuration, licensing tiers, and error definitions for `raw_culler_rs`.

pub mod config;
pub mod error;
pub mod models;

pub use config::{
    default_app_data_dir,
    AppConfig, ClusteringConfig, ExportLinkMode, LicenseTier, ModelPathsConfig, ScoringConfig,
    RAW_EXTENSIONS, UNCLASSIFIED_CLUSTER_LABEL,
};
pub use error::{CullerError, Result};
pub use models::{
    ArtifactCheckState, ArtifactStatusReport, Category, CategoryCountSummary, ExifMetadata,
    ExposureMetrics, EyeLandmarksResult, ModelArtifactSpec, ModelManifest, PhotoRecord,
    PhotoStatus, PhotoTechnicalMetrics, PhotoshootCategoriesOverview, PhotoshootRecord,
    PhotoshootSources, PhotoshootStatus, PipelinePhase, PipelineProgress, PoseRecord,
    PoseWithPhotos, SubjectDetailView, SubjectRecord,
};
