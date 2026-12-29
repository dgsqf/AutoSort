//! 5-Phase Local RAW Culling Pipeline (`culler-pipeline`):
//! 1. `ingest`   — Recursive RAW scan, fast BLAKE2 hash, EXIF, LibRaw embedded JPEG preview cache
//! 2. `classify` — Zero-shot CLIP/SigLIP classification (`portrait, landscape, wildlife, other`) + L2 BLOB
//! 3. `cluster`  — HDBSCAN/DBSCAN subject clustering -> InsightFace portrait refinement -> DINOv2 + pHash poses
//! 4. `score`    — Laplacian sharpness, luminance histogram exposure, MediaPipe Face Mesh eye sharpness & EAR
//! 5. `export`   — Non-destructive `out/<category>/<subject>/` hardlinks/symlinks/copies + Adobe `.xmp` sidecars

pub mod classify;
pub mod cluster;
pub mod color_grade;
pub mod export;
pub mod ingest;
pub mod score;

use culler_core::{
    AppConfig, CullerError, PhotoshootStatus, PipelinePhase, PipelineProgress, Result,
};
use culler_db::Database;
use culler_models::ModelsManager;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub use classify::{run_classify_phase, ClassifyStats};
pub use cluster::{
    complete_linkage_groups, compute_phash_hex, phash_hamming_distance, run_cluster_phase,
    run_density_clustering, ClusterStats,
};
pub use color_grade::{
    analyze_exposure, analyze_exposure_with_config, auto_neutral_grade, graded_thumb_path,
};
pub use export::{build_xmp_sidecar, run_export_phase, ExportStats};
pub use ingest::{run_ingest_phase, IngestStats};
pub use score::{
    assign_pose_group_ratings, compute_exposure_score, compute_eyes_sharpness,
    compute_final_photo_score, compute_final_photo_score_with_exposure, compute_sharpness_score,
    run_score_phase, ScoreStats,
};

#[derive(Debug, Clone, Default)]
pub struct FullPipelineReport {
    pub ingest: IngestStats,
    pub classify: ClassifyStats,
    pub cluster: ClusterStats,
    pub score: ScoreStats,
    pub export: ExportStats,
    pub elapsed_secs: f64,
}

/// Executes all 5 culling phases sequentially for `photoshoot_id`, strictly loading and unloading
/// at most one ONNX model per phase and honoring clean cancellation via `cancel_token`.
pub fn run_full_pipeline(
    photoshoot_id: i64,
    db: &Database,
    models_manager: &ModelsManager,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut progress_cb: impl FnMut(PipelineProgress),
) -> Result<FullPipelineReport> {
    let shoot = db.get_photoshoot(photoshoot_id)?.ok_or_else(|| {
        CullerError::InvalidInput(format!("Photoshoot {photoshoot_id} does not exist"))
    })?;
    let sources = shoot.parsed_sources();
    let shoot_out_dir = PathBuf::from(&shoot.out_dir);

    db.update_photoshoot_status(photoshoot_id, PhotoshootStatus::Running, None, None)?;
    let started = Instant::now();

    let mut emit = |phase: PipelinePhase,
                    current: usize,
                    total: usize,
                    item: &str,
                    log: Option<String>| {
        progress_cb(PipelineProgress {
            photoshoot_id,
            phase,
            current,
            total,
            current_item: item.to_string(),
            elapsed_secs: started.elapsed().as_secs_f64(),
            log_line: log,
        });
    };

    let run_res = (|| -> Result<FullPipelineReport> {
        emit(
            PipelinePhase::Ingest,
            0,
            0,
            "Scanning RAW sources...",
            Some(format!("Starting Phase 1 (Ingest) for '{}'", shoot.name)),
        );
        let ingest = run_ingest_phase(
            photoshoot_id,
            &sources,
            db,
            config,
            cancel_token,
            &mut emit,
        )?;
        emit(
            PipelinePhase::Ingest,
            ingest.discovered,
            ingest.discovered,
            "Ingest complete",
            Some(format!(
                "Phase 1 done: {} discovered ({} new, {} cached, {} failed)",
                ingest.discovered, ingest.ingested_new, ingest.cached_skipped, ingest.failed_corrupt
            )),
        );

        if cancel_token.load(Ordering::Relaxed) {
            return Err(CullerError::Cancelled);
        }

        emit(
            PipelinePhase::Classify,
            0,
            0,
            "Loading CLIP ONNX...",
            Some("Starting Phase 2 (Zero-Shot CLIP Classification)".into()),
        );
        let classify = run_classify_phase(
            photoshoot_id,
            db,
            models_manager,
            config,
            cancel_token,
            &mut emit,
        )?;
        debug_assert!(models_manager.active_model_name().is_none());
        emit(
            PipelinePhase::Classify,
            classify.processed,
            classify.processed,
            "CLIP unloaded from RAM",
            Some(format!(
                "Phase 2 done: {} classified (CLIP session dropped)",
                classify.processed
            )),
        );

        emit(
            PipelinePhase::Cluster,
            0,
            0,
            "Clustering subjects & poses...",
            Some("Starting Phase 3 (HDBSCAN + InsightFace + DINOv2 + pHash)".into()),
        );
        let cluster = run_cluster_phase(
            photoshoot_id,
            db,
            models_manager,
            config,
            cancel_token,
            &mut emit,
        )?;
        debug_assert!(models_manager.active_model_name().is_none());
        emit(
            PipelinePhase::Cluster,
            cluster.total_photos,
            cluster.total_photos,
            "Clustering models unloaded",
            Some(format!(
                "Phase 3 done: {} subject clusters, {} portraits refined, {} multi-photo poses",
                cluster.subject_clusters,
                cluster.portraits_refined,
                cluster.multi_photo_pose_groups
            )),
        );

        emit(
            PipelinePhase::Score,
            0,
            0,
            "Scoring sharpness, exposure & eyes...",
            Some("Starting Phase 4 (Laplacian + Luminance + MediaPipe FaceMesh)".into()),
        );
        let score = run_score_phase(
            photoshoot_id,
            db,
            models_manager,
            config,
            cancel_token,
            &mut emit,
        )?;
        debug_assert!(models_manager.active_model_name().is_none());
        emit(
            PipelinePhase::Score,
            score.scored_photos,
            score.scored_photos,
            "FaceMesh unloaded",
            Some(format!(
                "Phase 4 done: {} scored (★5={}, ★3={}, ★1={}, closed-eyes={})",
                score.scored_photos,
                score.five_star_count,
                score.three_star_count,
                score.one_star_count,
                score.closed_eyes_detected
            )),
        );

        emit(
            PipelinePhase::Export,
            0,
            0,
            "Writing out/ & Adobe .xmp sidecars...",
            Some(format!(
                "Starting Phase 5 (Exporting to {})",
                shoot_out_dir.display()
            )),
        );
        let export = run_export_phase(
            photoshoot_id,
            Some(&shoot_out_dir),
            true,
            db,
            config,
            cancel_token,
            &mut emit,
        )?;
        emit(
            PipelinePhase::Export,
            export.exported_files,
            export.exported_files,
            "Export complete",
            Some(format!(
                "Phase 5 done: {} RAW files linked/copied, {} .xmp sidecars generated",
                export.exported_files, export.xmp_written
            )),
        );

        Ok(FullPipelineReport {
            ingest,
            classify,
            cluster,
            score,
            export,
            elapsed_secs: started.elapsed().as_secs_f64(),
        })
    })();

    match run_res {
        Ok(rep) => {
            db.update_photoshoot_status(photoshoot_id, PhotoshootStatus::Ready, None, Some(false))?;
            Ok(rep)
        }
        Err(CullerError::Cancelled) => {
            let _ = db.sync_photoshoot_structure_from_pipeline(photoshoot_id);
            db.update_photoshoot_status(
                photoshoot_id,
                PhotoshootStatus::Cancelled,
                Some("Cancelled by user"),
                None,
            )?;
            Err(CullerError::Cancelled)
        }
        Err(err) => {
            let msg = err.to_string();
            db.update_photoshoot_status(
                photoshoot_id,
                PhotoshootStatus::Error,
                Some(&msg),
                None,
            )?;
            Err(err)
        }
    }
}
