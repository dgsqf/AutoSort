//! Phase 4 — Algorithmic Scoring (`score.rs`):
//! Computes normalized technical quality scores (`0.0..=100.0`) using `image` / `imageproc`:
//! - Global sharpness: 2D Laplacian (`imageproc::filter::filter3x3`) variance on the thumbnail.
//! - Exposure: ITU-R BT.601 luminance histogram penalizing clipped highlights (`> 250`) & crushed shadows (`< 5`).
//! - Portrait specifics: Loads MediaPipe Face Mesh ONNX ONLY on portrait photos, isolates eye bounding boxes
//!   for targeted eye sharpness (Laplacian) and EAR (strongly penalizing closed eyes), then explicitly `drop(session)`.
//! - Ranks photos inside each pose group (excluding rejected photos from 5-star winner calculations) and assigns
//!   Adobe XMP ratings (`5` for winner, `3` for acceptable alternates, `1` for blurry/blinking duplicates).

use crate::color_grade::analyze_exposure_with_config;
use culler_core::{
    AppConfig, Category, CullerError, ExposureMetrics, EyeLandmarksResult, PhotoRecord,
    PhotoStatus, PhotoTechnicalMetrics, PipelinePhase, Result, ScoringConfig,
};
use culler_db::{Database, ScoreUpdateRow};
use culler_models::ModelsManager;
use image::{DynamicImage, GrayImage};
use imageproc::filter::filter3x3;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Default)]
pub struct ScoreStats {
    pub scored_photos: usize,
    pub portraits_with_eyes: usize,
    pub closed_eyes_detected: usize,
    pub five_star_count: usize,
    pub three_star_count: usize,
    pub one_star_count: usize,
}

/// Computes normalized sharpness (`0.0..=100.0`) from the variance of the 3x3 Laplacian response
/// (`imageproc::filter::filter3x3` with kernel `[0, 1, 0, 1, -4, 1, 0, 1, 0]`) via
/// `100.0 * (1.0 - (-var / laplacian_ref).exp())`.
pub fn compute_sharpness_score(gray: &GrayImage, laplacian_ref: f32) -> f32 {
    let (w, h) = gray.dimensions();
    if w < 3 || h < 3 {
        return 0.0;
    }
    const LAPLACIAN_KERNEL: [f32; 9] = [0.0, 1.0, 0.0, 1.0, -4.0, 1.0, 0.0, 1.0, 0.0];
    let response: image::ImageBuffer<image::Luma<f32>, Vec<f32>> =
        filter3x3(gray, &LAPLACIAN_KERNEL);

    let vals = response.as_raw();
    let n = vals.len() as f64;
    if n < 9.0 {
        return 0.0;
    }
    let mean = vals.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = vals
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;

    let ref_val = (laplacian_ref as f64).max(1e-3);
    let score = 100.0 * (1.0 - (-var / ref_val).exp());
    (score as f32).clamp(0.0, 100.0)
}

/// Evaluates exposure quality (`0.0..=100.0`) from Rec.709 luminance on the **original,
/// ungraded** image via `color_grade::analyze_exposure_with_config`.
pub fn compute_exposure_score(img: &DynamicImage, cfg: &ScoringConfig) -> f32 {
    analyze_exposure_with_config(&img.to_rgb8(), cfg).exposure_score
}

pub fn compute_eyes_sharpness(
    gray: &GrayImage,
    eyes: &EyeLandmarksResult,
    cfg: &ScoringConfig,
) -> Option<f32> {
    if !eyes.face_detected {
        return None;
    }
    let (w, h) = gray.dimensions();
    let mut scores = Vec::with_capacity(2);
    for bbox in [eyes.left_eye_bbox, eyes.right_eye_bbox].into_iter().flatten() {
        let (x1, y1, x2, y2) = bbox;
        let cx1 = x1.min(w);
        let cy1 = y1.min(h);
        let cx2 = x2.min(w);
        let cy2 = y2.min(h);
        if cx2 >= cx1 + 4 && cy2 >= cy1 + 4 {
            let sub = image::imageops::crop_imm(gray, cx1, cy1, cx2 - cx1, cy2 - cy1).to_image();
            scores.push(compute_sharpness_score(&sub, cfg.eyes_sharpness_laplacian_ref));
        }
    }
    if scores.is_empty() {
        None
    } else {
        Some(scores.iter().sum::<f32>() / scores.len() as f32)
    }
}

pub fn compute_final_photo_score(
    sharpness_global: f32,
    exposure_score: f32,
    sharpness_eyes: Option<f32>,
    ear_value: Option<f32>,
    cfg: &ScoringConfig,
) -> PhotoTechnicalMetrics {
    compute_final_photo_score_with_exposure(
        sharpness_global,
        ExposureMetrics {
            exposure_score,
            ..ExposureMetrics::default()
        },
        sharpness_eyes,
        ear_value,
        cfg,
    )
}

pub fn compute_final_photo_score_with_exposure(
    sharpness_global: f32,
    exposure: ExposureMetrics,
    sharpness_eyes: Option<f32>,
    ear_value: Option<f32>,
    cfg: &ScoringConfig,
) -> PhotoTechnicalMetrics {
    let round2 = |v: f32| (v * 100.0).round() / 100.0;
    let round4 = |v: f32| (v * 10_000.0).round() / 10_000.0;

    if let (Some(se), Some(ear)) = (sharpness_eyes, ear_value) {
        let eyes_closed = ear < cfg.ear_closed_threshold;
        let ear_norm_100 = ((ear / cfg.ear_open_ref.max(1e-4)) * 100.0).clamp(0.0, 100.0);
        let mut weighted = cfg.weight_portrait_sharpness_global * sharpness_global
            + cfg.weight_portrait_sharpness_eyes * se
            + cfg.weight_portrait_ear * ear_norm_100
            + cfg.weight_portrait_exposure * exposure.exposure_score;
        if eyes_closed {
            weighted *= cfg.closed_eyes_penalty_factor;
        }
        if exposure.highlight_clip_ratio > cfg.severe_highlight_clip_threshold {
            weighted *= 0.65;
        }
        return PhotoTechnicalMetrics {
            sharpness_global: round2(sharpness_global),
            exposure_score: round2(exposure.exposure_score),
            highlight_clip_ratio: round4(exposure.highlight_clip_ratio),
            shadow_clip_ratio: round4(exposure.shadow_clip_ratio),
            sharpness_eyes: Some(round2(se)),
            ear_score: Some(round4(ear)),
            eyes_closed,
            final_score: round2(weighted.clamp(0.0, 100.0)),
        };
    }

    let mut weighted = cfg.weight_general_sharpness * sharpness_global
        + cfg.weight_general_exposure * exposure.exposure_score;
    if exposure.highlight_clip_ratio > cfg.severe_highlight_clip_threshold {
        weighted *= 0.65;
    }
    PhotoTechnicalMetrics {
        sharpness_global: round2(sharpness_global),
        exposure_score: round2(exposure.exposure_score),
        highlight_clip_ratio: round4(exposure.highlight_clip_ratio),
        shadow_clip_ratio: round4(exposure.shadow_clip_ratio),
        sharpness_eyes: None,
        ear_score: None,
        eyes_closed: false,
        final_score: round2(weighted.clamp(0.0, 100.0)),
    }
}

/// Ranks photos inside a pose group (excluding rejected photos from 5-star winner calculations)
/// and assigns XMP ratings (`5` winner, `3` acceptable alternate, `1` blurry/closed-eyes).
pub fn assign_pose_group_ratings(
    items: &[(&PhotoRecord, PhotoTechnicalMetrics)],
    cfg: &ScoringConfig,
) -> Vec<(i64, PhotoTechnicalMetrics, i32, i32)> {
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| {
        a.0.is_rejected
            .cmp(&b.0.is_rejected)
            .then_with(|| {
                b.1.final_score
                    .partial_cmp(&a.1.final_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                b.1.sharpness_global
                    .partial_cmp(&a.1.sharpness_global)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.0.id.cmp(&b.0.id))
    });

    let active_count = sorted.iter().filter(|(p, _)| !p.is_rejected).count();
    let best_active_score = sorted
        .iter()
        .find(|(p, _)| !p.is_rejected)
        .map(|(_, m)| m.final_score)
        .unwrap_or(0.0);

    let mut results = Vec::with_capacity(sorted.len());
    let mut active_rank = 0i32;

    for (photo, metrics) in sorted {
        if photo.is_rejected {
            results.push((photo.id, metrics, 999, 1));
            continue;
        }
        active_rank += 1;
        let is_blurry = metrics.final_score < cfg.low_quality_score_threshold
            || metrics.sharpness_global < 18.0;

        let rating = if active_count >= 2 {
            if active_rank == 1 {
                5
            } else if metrics.eyes_closed || is_blurry {
                1
            } else if best_active_score > 0.0
                && (metrics.final_score / best_active_score) < cfg.alternative_min_score_ratio
            {
                1
            } else {
                3
            }
        } else if metrics.eyes_closed || is_blurry {
            1
        } else {
            5
        };

        results.push((photo.id, metrics, active_rank, rating));
    }

    results
}

pub fn run_score_phase(
    photoshoot_id: i64,
    db: &Database,
    models_manager: &ModelsManager,
    config: &AppConfig,
    cancel_token: &AtomicBool,
    mut on_progress: impl FnMut(PipelinePhase, usize, usize, &str, Option<String>),
) -> Result<ScoreStats> {
    let mut stats = ScoreStats::default();
    let photos = db.list_photos(
        photoshoot_id,
        Some(&[
            PhotoStatus::Clustered,
            PhotoStatus::Scored,
            PhotoStatus::Exported,
        ]),
        true,
    )?;
    if photos.is_empty() {
        return Ok(stats);
    }

    let mut groups: HashMap<String, Vec<&PhotoRecord>> = HashMap::new();
    for p in &photos {
        let key = p
            .duplicate_group_id
            .clone()
            .unwrap_or_else(|| format!("single_{}", p.id));
        groups.entry(key).or_default().push(p);
    }

    // Prioritize pose groups containing >= 2 photos
    let mut ordered_groups: Vec<(String, Vec<&PhotoRecord>)> = groups.into_iter().collect();
    ordered_groups.sort_by(|a, b| {
        let pa = if a.1.len() >= 2 { 0 } else { 1 };
        let pb = if b.1.len() >= 2 { 0 } else { 1 };
        pa.cmp(&pb).then_with(|| a.0.cmp(&b.0))
    });

    let ordered_photos: Vec<&PhotoRecord> = ordered_groups
        .iter()
        .flat_map(|(_, m)| m.iter().copied())
        .collect();

    // 1. Run MediaPipe Face Mesh ONLY on Portrait photos, then unload from RAM immediately
    let portraits: Vec<&PhotoRecord> = ordered_photos
        .iter()
        .copied()
        .filter(|p| p.photo_type == Some(Category::Portrait))
        .collect();
    let mut eyes_by_id: HashMap<i64, EyeLandmarksResult> = HashMap::new();

    if !portraits.is_empty() {
        let mut facemesh = models_manager.acquire_facemesh()?;
        for (idx, p) in portraits.iter().enumerate() {
            if cancel_token.load(Ordering::Relaxed) {
                drop(facemesh);
                return Err(CullerError::Cancelled);
            }
            let raw_name = p.filename();
            on_progress(
                PipelinePhase::Score,
                idx + 1,
                portraits.len(),
                &format!("FaceMesh: {raw_name}"),
                None,
            );
            if let Some(tp) = p.thumb_path.as_deref() {
                if let Ok(img) = image::open(tp) {
                    let res = facemesh.analyze_eyes(&img, &raw_name)?;
                    eyes_by_id.insert(p.id, res);
                }
            }
        }
        // Explicit unload of MediaPipe Face Mesh ONNX session
        drop(facemesh);
    }

    // 2. Compute Laplacian sharpness + luminance exposure + combined score
    let mut metrics_by_id: HashMap<i64, PhotoTechnicalMetrics> =
        HashMap::with_capacity(ordered_photos.len());
    let total = ordered_photos.len();

    for (idx, p) in ordered_photos.iter().enumerate() {
        if cancel_token.load(Ordering::Relaxed) {
            return Err(CullerError::Cancelled);
        }
        let raw_name = p.filename();
        on_progress(PipelinePhase::Score, idx + 1, total, &raw_name, None);

        let Some(tp) = p.thumb_path.as_deref() else {
            metrics_by_id.insert(p.id, PhotoTechnicalMetrics::default());
            continue;
        };
        let Ok(img) = image::open(tp) else {
            metrics_by_id.insert(p.id, PhotoTechnicalMetrics::default());
            continue;
        };

        let gray = img.to_luma8();
        let sharp_global = compute_sharpness_score(&gray, config.scoring.sharpness_laplacian_ref);
        // STRICT ORDER: analyze exposure & clipping on the original ungraded render.
        let exposure = analyze_exposure_with_config(&img.to_rgb8(), &config.scoring);

        let mut sharp_eyes = None;
        let mut ear_val = None;
        if let Some(eye_res) = eyes_by_id.get(&p.id) {
            if eye_res.face_detected {
                sharp_eyes = compute_eyes_sharpness(&gray, eye_res, &config.scoring);
                ear_val = eye_res.mean_ear;
                if sharp_eyes.is_some() && ear_val.is_some() {
                    stats.portraits_with_eyes += 1;
                }
            }
        }

        let metrics = compute_final_photo_score_with_exposure(
            sharp_global,
            exposure,
            sharp_eyes,
            ear_val,
            &config.scoring,
        );
        if metrics.eyes_closed {
            stats.closed_eyes_detected += 1;
        }
        metrics_by_id.insert(p.id, metrics);
    }

    // 3. Intra-pose ranking & XMP star rating assignment
    let mut updates = Vec::with_capacity(ordered_photos.len());
    for (_, members) in &ordered_groups {
        let pairs: Vec<(&PhotoRecord, PhotoTechnicalMetrics)> = members
            .iter()
            .map(|&p| (p, metrics_by_id[&p.id]))
            .collect();
        for (photo_id, m, rank, rating) in assign_pose_group_ratings(&pairs, &config.scoring) {
            match rating {
                5 => stats.five_star_count += 1,
                3 => stats.three_star_count += 1,
                _ => stats.one_star_count += 1,
            }
            stats.scored_photos += 1;
            let face_mesh_json = eyes_by_id
                .get(&photo_id)
                .filter(|eye_res| eye_res.face_detected)
                .and_then(|eye_res| serde_json::to_string(eye_res).ok());
            updates.push(ScoreUpdateRow {
                photo_id,
                sharpness_global: m.sharpness_global,
                sharpness_eyes: m.sharpness_eyes,
                ear_score: m.ear_score,
                exposure_score: m.exposure_score,
                highlight_clip_ratio: m.highlight_clip_ratio,
                shadow_clip_ratio: m.shadow_clip_ratio,
                final_score: m.final_score,
                rank_in_pose: rank,
                xmp_rating: rating,
                face_mesh_json,
            });
        }
    }

    db.update_scores_batch(&updates)?;
    db.sync_photoshoot_structure_from_pipeline(photoshoot_id)?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb, RgbImage};

    #[test]
    fn test_sharp_checkerboard_beats_flat_blur_and_closed_eyes_penalized() {
        let cfg = ScoringConfig::default();
        let mut sharp_gray = GrayImage::new(128, 128);
        let mut flat_gray = GrayImage::new(128, 128);
        for y in 0..128 {
            for x in 0..128 {
                let v = if ((x / 2) + (y / 2)) % 2 == 0 {
                    210u8
                } else {
                    45u8
                };
                sharp_gray.put_pixel(x, y, Luma([v]));
                flat_gray.put_pixel(x, y, Luma([128]));
            }
        }
        let s_sharp = compute_sharpness_score(&sharp_gray, cfg.sharpness_laplacian_ref);
        let s_flat = compute_sharpness_score(&flat_gray, cfg.sharpness_laplacian_ref);
        assert!(s_sharp > 85.0);
        assert!(s_flat < 1.0);

        let mut mid_rgb = RgbImage::new(64, 64);
        let mut blown_rgb = RgbImage::new(64, 64);
        for y in 0..64 {
            for x in 0..64 {
                mid_rgb.put_pixel(x, y, Rgb([125, 130, 120]));
                blown_rgb.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let exp_good = compute_exposure_score(&DynamicImage::ImageRgb8(mid_rgb), &cfg);
        let exp_blown = compute_exposure_score(&DynamicImage::ImageRgb8(blown_rgb), &cfg);
        assert!(exp_good > 95.0);
        assert!(exp_blown <= 20.0);

        let open_m = compute_final_photo_score(88.0, 90.0, Some(92.0), Some(0.28), &cfg);
        let blink_m = compute_final_photo_score(88.0, 90.0, Some(92.0), Some(0.11), &cfg);
        assert!(!open_m.eyes_closed);
        assert!(blink_m.eyes_closed);
        assert!(blink_m.final_score < open_m.final_score * 0.55);

        let normal_exp = ExposureMetrics {
            highlight_clip_ratio: 0.05,
            shadow_clip_ratio: 0.0,
            mean_luma: 122.0,
            exposure_score: 80.0,
        };
        let severe_clip_exp = ExposureMetrics {
            highlight_clip_ratio: 0.25,
            shadow_clip_ratio: 0.0,
            mean_luma: 150.0,
            exposure_score: 80.0,
        };
        let m_normal = compute_final_photo_score_with_exposure(90.0, normal_exp, None, None, &cfg);
        let m_clipped =
            compute_final_photo_score_with_exposure(90.0, severe_clip_exp, None, None, &cfg);
        assert!(
            (m_clipped.final_score - m_normal.final_score * 0.65).abs() < 0.05,
            "Expected 0.65 severe highlight clip multiplier: normal={}, clipped={}",
            m_normal.final_score,
            m_clipped.final_score
        );
    }
}
