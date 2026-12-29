//! Phase 1 — Ingest (`ingest.rs`):
//! Recursively scans selected RAW files/folders (`.CR2, .CR3, .NEF, .ARW, .RAF, .DNG, .ORF, .RW2`),
//! computes fast BLAKE2 file fingerprints to skip already-ingested files, extracts EXIF via `kamadak-exif`,
//! and unpacks embedded JPEG previews via dynamically linked LibRaw (or embedded JPEG fallback) into disk cache.

use crate::color_grade::{auto_neutral_grade, graded_thumb_path};
use culler_core::{AppConfig, CullerError, PhotoshootSources, PipelinePhase, Result};
use culler_db::Database;
use culler_raw::{
    compute_fast_file_hash, discover_raw_inputs, extract_exif_metadata,
    extract_raw_highres_render, extract_raw_thumbnail, highres_cache_path, read_exif_orientation,
};
use image::imageops::FilterType;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tracing::warn;

/// Longest-edge cap for cached high-res Loupe renders (`{file_hash}_highres.jpg`).
/// Capping at 2400px avoids storing/decoding uncapped 24–60 MP sensor renders while keeping
/// Loupe HD zoom sharp and fast.
pub const HIGHRES_RENDER_MAX_DIM: u32 = 2400;

/// Returns the cached high-res render path (`{file_hash}_highres.jpg`) when present,
/// falling back to the standard thumbnail path otherwise.
#[allow(dead_code)]
pub(crate) fn preferred_analysis_path(thumb_path: &str) -> PathBuf {
    let tp = Path::new(thumb_path);
    let hr = highres_cache_path(tp);
    if hr.is_file() {
        hr
    } else {
        tp.to_path_buf()
    }
}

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

    if stats.discovered == 0 {
        return Ok(stats);
    }

    // Bound worker count to 1..=4 so parallel LibRaw extraction stays within predictable RAM.
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(1, 4)
        .min(stats.discovered);

    if worker_count <= 1 {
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
        return Ok(stats);
    }

    // Parallel fan-out for CPU/IO-heavy extraction; single-threaded fan-in for SQLite & progress.
    let next_idx = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<(String, Result<Option<PreparedIngest>>)>();
    let total = stats.discovered;

    std::thread::scope(|s| {
        for _ in 0..worker_count {
            let tx_w = tx.clone();
            let raw_files_ref = &raw_files;
            let next_idx_ref = &next_idx;
            s.spawn(move || loop {
                if cancel_token.load(Ordering::Relaxed) {
                    break;
                }
                let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                if idx >= raw_files_ref.len() {
                    break;
                }
                let raw_path = &raw_files_ref[idx];
                let filename = raw_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("RAW")
                    .to_string();
                let filepath_str = raw_path.to_string_lossy().to_string();
                let res = prepare_single_raw(photoshoot_id, raw_path, &filepath_str, db, config);
                if tx_w.send((filename, res)).is_err() {
                    break;
                }
            });
        }
        drop(tx);

        let mut completed = 0usize;
        for (filename, res) in rx {
            if cancel_token.load(Ordering::Relaxed) {
                return Err(CullerError::Cancelled);
            }
            completed += 1;
            match res {
                Ok(Some(prepared)) => {
                    match db.upsert_ingested_photo(
                        photoshoot_id,
                        &prepared.filepath_str,
                        &prepared.file_hash,
                        prepared.captured_at,
                        &prepared.exif,
                        Some(&prepared.thumb_str),
                    ) {
                        Ok((_, true)) => stats.ingested_new += 1,
                        Ok((_, false)) => stats.cached_skipped += 1,
                        Err(e) => {
                            stats.failed_corrupt += 1;
                            let msg = format!("Skipped unreadable RAW '{}': {}", filename, e);
                            warn!("{msg}");
                            on_progress(PipelinePhase::Ingest, completed, total, &filename, Some(msg));
                            continue;
                        }
                    }
                    on_progress(PipelinePhase::Ingest, completed, total, &filename, None);
                }
                Ok(None) => {
                    stats.cached_skipped += 1;
                    on_progress(PipelinePhase::Ingest, completed, total, &filename, None);
                }
                Err(e) => {
                    stats.failed_corrupt += 1;
                    let msg = format!("Skipped unreadable RAW '{}': {}", filename, e);
                    warn!("{msg}");
                    on_progress(PipelinePhase::Ingest, completed, total, &filename, Some(msg));
                }
            }
        }
        Ok(())
    })?;

    Ok(stats)
}

struct PreparedIngest {
    filepath_str: String,
    file_hash: String,
    captured_at: Option<f64>,
    exif: culler_core::ExifMetadata,
    thumb_str: String,
}

fn prepare_single_raw(
    photoshoot_id: i64,
    raw_path: &std::path::Path,
    filepath_str: &str,
    db: &Database,
    config: &AppConfig,
) -> Result<Option<PreparedIngest>> {
    let file_hash = compute_fast_file_hash(raw_path, config.hash_chunk_bytes)?;
    let thumb_dest = config.thumbs_cache_dir.join(format!("{file_hash}.jpg"));
    let highres_dest = highres_cache_path(&thumb_dest);

    let raw_orientation = read_exif_orientation(raw_path);
    let needs_rot = |p: &Path| -> bool {
        if p.is_file() && matches!(raw_orientation, 5..=8) {
            image::image_dimensions(p)
                .map(|(w, h)| w > h)
                .unwrap_or(false)
        } else {
            false
        }
    };
    let cached_highres_needs_rotation = needs_rot(&highres_dest);
    let cached_thumb_needs_rotation = needs_rot(&thumb_dest);

    if let Some(existing) = db.get_photo_by_filepath(photoshoot_id, filepath_str)? {
        if existing.file_hash == file_hash
            && !cached_thumb_needs_rotation
            && !cached_highres_needs_rotation
            && highres_dest.is_file()
        {
            if let Some(tp) = &existing.thumb_path {
                if Path::new(tp).is_file() {
                    return Ok(None);
                }
            }
        }
    }

    if !highres_dest.is_file() || cached_highres_needs_rotation {
        extract_raw_highres_render(raw_path, &highres_dest, HIGHRES_RENDER_MAX_DIM)?;
    }

    // Downscale fast grid thumbnail & generate auto-graded preview from a single decode
    // to avoid reading the RAW or re-decoding JPEGs multiple times per photo.
    let need_thumb = !thumb_dest.is_file() || cached_thumb_needs_rotation;
    let need_graded = config.scoring.enable_auto_neutral_grade_for_thumbs && {
        let graded_dest = graded_thumb_path(&thumb_dest);
        !graded_dest.is_file() || cached_thumb_needs_rotation
    };

    if need_thumb || need_graded {
        let max_dim = config.scoring.thumbnail_max_dim;
        let thumb_rgb = if need_thumb {
            if let Ok(hr_img) = image::open(&highres_dest) {
                let (w, h) = (hr_img.width(), hr_img.height());
                let resized = if max_dim > 0 && w.max(h) > max_dim {
                    hr_img.resize(max_dim, max_dim, FilterType::Triangle)
                } else {
                    hr_img
                };
                let rgb = resized.to_rgb8();
                if let Err(e) = rgb.save(&thumb_dest) {
                    warn!(
                        "Failed to save downscaled thumbnail '{}': {}; falling back to RAW extractor",
                        thumb_dest.display(),
                        e
                    );
                    extract_raw_thumbnail(raw_path, &thumb_dest, max_dim)?;
                    image::open(&thumb_dest).ok().map(|im| im.to_rgb8())
                } else {
                    Some(rgb)
                }
            } else {
                extract_raw_thumbnail(raw_path, &thumb_dest, max_dim)?;
                image::open(&thumb_dest).ok().map(|im| im.to_rgb8())
            }
        } else {
            image::open(&thumb_dest).ok().map(|im| im.to_rgb8())
        };

        // Generate a neutral auto-graded preview thumbnail alongside the original ungraded cache.
        // The original `{file_hash}.jpg` stays untouched so Phase 4 exposure/clipping analysis
        // always inspects true camera luminance and clipping.
        if need_graded {
            if let Some(orig_rgb) = thumb_rgb {
                let graded_dest = graded_thumb_path(&thumb_dest);
                let graded_rgb = auto_neutral_grade(&orig_rgb);
                if let Err(e) = graded_rgb.save(&graded_dest) {
                    warn!(
                        "Failed to save auto-graded thumbnail '{}': {}",
                        graded_dest.display(),
                        e
                    );
                }
            }
        }
    }

    let (captured_at, exif) = extract_exif_metadata(raw_path);
    let thumb_str = thumb_dest.to_string_lossy().to_string();
    Ok(Some(PreparedIngest {
        filepath_str: filepath_str.to_string(),
        file_hash,
        captured_at,
        exif,
        thumb_str,
    }))
}

fn ingest_single_raw(
    photoshoot_id: i64,
    raw_path: &std::path::Path,
    filepath_str: &str,
    db: &Database,
    config: &AppConfig,
) -> Result<bool> {
    let Some(prepared) = prepare_single_raw(photoshoot_id, raw_path, filepath_str, db, config)?
    else {
        return Ok(false);
    };
    let (_, is_new) = db.upsert_ingested_photo(
        photoshoot_id,
        &prepared.filepath_str,
        &prepared.file_hash,
        prepared.captured_at,
        &prepared.exif,
        Some(&prepared.thumb_str),
    )?;
    Ok(is_new)
}
