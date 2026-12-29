//! Phase 2 — Classify (`classify.rs`):
//! Loads CLIP/SigLIP via `ort`, computes L2-normalized image embeddings and dot-product against
//! text embeddings for `portrait`, `landscape`, `wildlife`, `other`, explicitly `drop(session)`
//! to release RAM, and persists `photo_type`, `type_confidence`, and embedding BLOBs to SQLite.

use crate::color_grade::auto_neutral_grade;
use culler_core::{AppConfig, Category, CullerError, PhotoStatus, PipelinePhase, Result};
use culler_db::Database;
use culler_models::ModelsManager;
use image::DynamicImage;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

#[derive(Debug, Clone, Default)]
pub struct ClassifyStats {
    pub processed: usize,
    pub failed: usize,
    pub counts_by_category: HashMap<Category, usize>,
}

pub fn run_classify_phase(
    photoshoot_id: i64,
    db: &Database,
    models_manager: &ModelsManager,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut on_progress: impl FnMut(PipelinePhase, usize, usize, &str, Option<String>),
) -> Result<ClassifyStats> {
    let mut stats = ClassifyStats::default();
    for cat in Category::ALL {
        stats.counts_by_category.insert(cat, 0);
    }

    let pending = db.list_photos(photoshoot_id, Some(&[PhotoStatus::Ingested]), true)?;
    if pending.is_empty() {
        return Ok(stats);
    }

    let total = pending.len();
    let mut embedding_rows: Vec<(i64, &str, Vec<f32>)> = Vec::with_capacity(total);
    let mut classification_updates: Vec<(i64, Category, f32)> = Vec::with_capacity(total);

    {
        let mut clip_session = models_manager.acquire_clip()?;

        for (idx, photo) in pending.iter().enumerate() {
            if cancel_token.load(Ordering::Relaxed) {
                drop(clip_session);
                return Err(CullerError::Cancelled);
            }

            let raw_name = photo.filename();
            on_progress(PipelinePhase::Classify, idx + 1, total, &raw_name, None);

            let Some(thumb_path) = photo.thumb_path.as_deref() else {
                warn!("Missing cached thumbnail path for photo id={}", photo.id);
                stats.failed += 1;
                continue;
            };

            // CLIP ViT-B/32 resizes to 224x224; decode the fast 1024px thumb instead of full-res.
            let img = match image::open(thumb_path) {
                Ok(im) => im,
                Err(e) => {
                    warn!(
                        "Failed to decode analysis image '{}': {}",
                        thumb_path,
                        e
                    );
                    stats.failed += 1;
                    continue;
                }
            };

            let img = if config.scoring.enable_auto_neutral_grade_for_embeddings {
                DynamicImage::ImageRgb8(auto_neutral_grade(&img.to_rgb8()))
            } else {
                img
            };

            let (emb, category, confidence) =
                clip_session.encode_and_classify(&img, &raw_name)?;
            embedding_rows.push((photo.id, "clip", emb));
            classification_updates.push((photo.id, category, confidence));
            *stats.counts_by_category.entry(category).or_insert(0) += 1;
            stats.processed += 1;
        }

        // Strict RAM discipline: unload CLIP ONNX session immediately before SQLite write
        drop(clip_session);
    }

    db.save_embeddings_batch(&embedding_rows)?;
    db.update_classifications_batch(&classification_updates)?;
    Ok(stats)
}
