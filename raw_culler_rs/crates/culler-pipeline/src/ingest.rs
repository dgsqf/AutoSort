//! Phase 1 — Ingest (`ingest.rs`):
//! Recursively scans selected RAW files/folders (`.CR2, .CR3, .NEF, .ARW, .RAF, .DNG, .ORF, .RW2`),
//! computes fast BLAKE2 file fingerprints to skip already-ingested files, extracts EXIF via `kamadak-exif`,
//! and unpacks embedded JPEG previews via dynamically linked LibRaw (or embedded JPEG fallback) into disk cache.

use culler_core::{AppConfig, CullerError, PhotoshootSources, PipelinePhase, Result};
use culler_db::Database;
use culler_raw::{
    compute_fast_file_hash, discover_raw_inputs, extract_exif_metadata, extract_raw_thumbnail,
    read_exif_orientation,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing::warn;

#[derive(Debug, Clone, Default)]
pub struct IngestStats {
    pub discovered: usize,
    pub ingested_new: usize,
    pub cached_skipped: usize,
    pub failed_corrupt: usize,
}

pub fn run_ingest_phase(
    photoshoot_id: i64,
    sources: &PhotoshootSources,
    db: &Database,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut on_progress: impl FnMut(PipelinePhase, usize, usize, &str, Option<String>),
) -> Result<IngestStats> {
    let explicit_files: Vec<PathBuf> = sources.files.iter().map(PathBuf::from).collect();
    let folders: Vec<PathBuf> = sources.folders.iter().map(PathBuf::from).collect();
    let raw_files = discover_raw_inputs(&explicit_files, &folders, sources.recursive);

    let mut stats = IngestStats {
        discovered: raw_files.len(),
        ..Default::default()
    };

    std::fs::create_dir_all(&config.thumbs_cache_dir)?;

    for (idx, raw_path) in raw_files.iter().enumerate() {
        if cancel_token.load(Ordering::Relaxed) {
            return Err(CullerError::Cancelled);
        }

        let filename = raw_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RAW");
        on_progress(
            PipelinePhase::Ingest,
            idx + 1,
            stats.discovered,
            filename,
            None,
        );

        let filepath_str = raw_path.to_string_lossy().to_string();
        match ingest_single_raw(photoshoot_id, raw_path, &filepath_str, db, config) {
            Ok(true) => stats.ingested_new += 1,
            Ok(false) => stats.cached_skipped += 1,
            Err(e) => {
                stats.failed_corrupt += 1;
                let msg = format!("Skipped unreadable RAW '{}': {}", filename, e);
                warn!("{msg}");
                on_progress(
                    PipelinePhase::Ingest,
                    idx + 1,
                    stats.discovered,
                    filename,
                    Some(msg),
                );
            }
        }
    }

    Ok(stats)
}

fn ingest_single_raw(
    photoshoot_id: i64,
    raw_path: &std::path::Path,
    filepath_str: &str,
    db: &Database,
    config: &AppConfig,
) -> Result<bool> {
    let file_hash = compute_fast_file_hash(raw_path, config.hash_chunk_bytes)?;
    let thumb_dest = config.thumbs_cache_dir.join(format!("{file_hash}.jpg"));

    let raw_orientation = read_exif_orientation(raw_path);
    let cached_thumb_needs_rotation = if thumb_dest.is_file() && matches!(raw_orientation, 5..=8) {
        image::image_dimensions(&thumb_dest)
            .map(|(w, h)| w > h)
            .unwrap_or(false)
    } else {
        false
    };

    if let Some(existing) = db.get_photo_by_filepath(photoshoot_id, filepath_str)? {
        if existing.file_hash == file_hash && !cached_thumb_needs_rotation {
            if let Some(tp) = &existing.thumb_path {
                if std::path::Path::new(tp).is_file() {
                    return Ok(false);
                }
            }
        }
    }

    if !thumb_dest.is_file() || cached_thumb_needs_rotation {
        extract_raw_thumbnail(raw_path, &thumb_dest, config.scoring.thumbnail_max_dim)?;
    }

    let (captured_at, exif) = extract_exif_metadata(raw_path);
    let thumb_str = thumb_dest.to_string_lossy().to_string();
    let (_, is_new) = db.upsert_ingested_photo(
        photoshoot_id,
        filepath_str,
        &file_hash,
        captured_at,
        &exif,
        Some(&thumb_str),
    )?;
    Ok(is_new)
}
