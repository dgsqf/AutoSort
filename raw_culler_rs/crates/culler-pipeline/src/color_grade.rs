//! Neutral auto color grading preprocessing (Gray-World WB + clamped gamma auto-exposure via LUTs)
//! and un-graded Rec.709 exposure & highlight/shadow clipping analysis.
//!
//! Strict order of operations:
//! - ALWAYS run `analyze_exposure` / `analyze_exposure_with_config` on the original, ungraded image.
//! - Only apply `auto_neutral_grade` afterwards (for balanced preview thumbnails and optionally
//!   before CLIP/DINOv2 inference when enabled in `ScoringConfig`).

use culler_core::{ExposureMetrics, ScoringConfig};
use image::{Rgb, RgbImage};
use std::path::{Path, PathBuf};

const MID_GRAY_LUMA: f64 = 122.0;
const MID_GRAY_NORM: f64 = 0.48;
const WB_GAIN_MIN: f64 = 0.75;
const WB_GAIN_MAX: f64 = 1.35;
const GAMMA_MIN: f64 = 0.55;
const GAMMA_MAX: f64 = 1.8;
const MAX_HIGHLIGHT_PENALTY: f32 = 60.0;
const MAX_SHADOW_PENALTY: f32 = 40.0;

#[inline]
fn rec709_luma(r: u8, g: u8, b: u8) -> f32 {
    0.2126 * r as f32 + 0.7152 * g as f32 + 0.0722 * b as f32
}

/// Returns the canonical companion cache path for the auto-graded preview thumbnail.
/// For example: `cache/thumbs/abc123.jpg` -> `cache/thumbs/abc123_graded.jpg`.
pub fn graded_thumb_path(orig_thumb_path: &Path) -> PathBuf {
    let stem = orig_thumb_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("thumb");
    let ext = orig_thumb_path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("jpg");
    orig_thumb_path.with_file_name(format!("{stem}_graded.{ext}"))
}

/// Analyzes exposure and highlight/shadow clipping on an **original, ungraded** RGB image
/// using default `ScoringConfig` weights.
pub fn analyze_exposure(img: &RgbImage) -> ExposureMetrics {
    analyze_exposure_with_config(img, &ScoringConfig::default())
}

/// Analyzes exposure and highlight/shadow clipping on an **original, ungraded** RGB image
/// using Rec.709 luminance and configurable penalty weights.
pub fn analyze_exposure_with_config(img: &RgbImage, cfg: &ScoringConfig) -> ExposureMetrics {
    let total_pixels = (img.width() as usize) * (img.height() as usize);
    if total_pixels == 0 {
        return ExposureMetrics::default();
    }

    let mut highlight_clipped = 0usize;
    let mut shadow_clipped = 0usize;
    let mut luma_sum = 0.0_f64;

    for px in img.pixels() {
        let [r, g, b] = px.0;
        let luma = rec709_luma(r, g, b);
        luma_sum += luma as f64;

        if luma >= 250.0 || (r == 255 && g == 255 && b == 255) {
            highlight_clipped += 1;
        }
        if luma <= 5.0 {
            shadow_clipped += 1;
        }
    }

    let total_f = total_pixels as f32;
    let highlight_clip_ratio = (highlight_clipped as f32 / total_f).clamp(0.0, 1.0);
    let shadow_clip_ratio = (shadow_clipped as f32 / total_f).clamp(0.0, 1.0);
    let mean_luma = (luma_sum / total_pixels as f64).clamp(0.0, 255.0) as f32;

    let highlight_penalty =
        (highlight_clip_ratio * cfg.highlight_clip_penalty_weight).clamp(0.0, MAX_HIGHLIGHT_PENALTY);
    let shadow_penalty =
        (shadow_clip_ratio * cfg.shadow_clip_penalty_weight).clamp(0.0, MAX_SHADOW_PENALTY);

    // Mild penalty when average luminance drifts far from neutral mid-gray (122.0).
    let drift = (mean_luma as f64 - MID_GRAY_LUMA).abs();
    let mean_drift_penalty = if drift > 45.0 {
        (((drift - 45.0) / 88.0) * 20.0).clamp(0.0, 20.0) as f32
    } else {
        0.0
    };

    let exposure_score =
        (100.0 - highlight_penalty - shadow_penalty - mean_drift_penalty).clamp(0.0, 100.0);

    ExposureMetrics {
        highlight_clip_ratio,
        shadow_clip_ratio,
        mean_luma,
        exposure_score,
    }
}

/// Applies neutral auto color grading to an RGB image in a single pass using three 256-entry LUTs:
/// 1. Gray-World White Balance with per-channel gains clamped to `0.75..=1.35`
/// 2. Clamped gamma auto-exposure toward neutral mid-gray (`0.48`) with gamma in `0.55..=1.8`
pub fn auto_neutral_grade(img: &RgbImage) -> RgbImage {
    let (w, h) = img.dimensions();
    let total_pixels = (w as usize) * (h as usize);
    if total_pixels == 0 {
        return img.clone();
    }

    let mut sum_r = 0.0_f64;
    let mut sum_g = 0.0_f64;
    let mut sum_b = 0.0_f64;
    let mut sum_luma = 0.0_f64;

    for px in img.pixels() {
        let [r, g, b] = px.0;
        let rf = r as f64;
        let gf = g as f64;
        let bf = b as f64;
        sum_r += rf;
        sum_g += gf;
        sum_b += bf;
        sum_luma += 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
    }

    let n = total_pixels as f64;
    let avg_r = sum_r / n;
    let avg_g = sum_g / n;
    let avg_b = sum_b / n;
    let avg_gray = (avg_r + avg_g + avg_b) / 3.0;

    let (gain_r, gain_g, gain_b) = if avg_gray <= 1.0 {
        (1.0, 1.0, 1.0)
    } else {
        (
            (avg_gray / avg_r.max(1e-3)).clamp(WB_GAIN_MIN, WB_GAIN_MAX),
            (avg_gray / avg_g.max(1e-3)).clamp(WB_GAIN_MIN, WB_GAIN_MAX),
            (avg_gray / avg_b.max(1e-3)).clamp(WB_GAIN_MIN, WB_GAIN_MAX),
        )
    };

    let mean_luma_norm = (sum_luma / n) / 255.0;
    let gamma = if mean_luma_norm <= 0.01 || mean_luma_norm >= 0.99 {
        1.0
    } else {
        (MID_GRAY_NORM.ln() / mean_luma_norm.ln()).clamp(GAMMA_MIN, GAMMA_MAX)
    };

    let build_lut = |gain: f64| -> [u8; 256] {
        let mut lut = [0u8; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let balanced = ((i as f64 / 255.0) * gain).clamp(0.0, 1.0);
            let exposed = balanced.powf(gamma).clamp(0.0, 1.0);
            *slot = (exposed * 255.0).round() as u8;
        }
        lut
    };

    let lut_r = build_lut(gain_r);
    let lut_g = build_lut(gain_g);
    let lut_b = build_lut(gain_b);

    let mut out = RgbImage::new(w, h);
    for (src, dst) in img.pixels().zip(out.pixels_mut()) {
        *dst = Rgb([
            lut_r[src.0[0] as usize],
            lut_g[src.0[1] as usize],
            lut_b[src.0[2] as usize],
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_channels(img: &RgbImage) -> (f64, f64, f64) {
        let n = (img.width() as f64) * (img.height() as f64);
        let (mut r, mut g, mut b) = (0.0, 0.0, 0.0);
        for px in img.pixels() {
            r += px.0[0] as f64;
            g += px.0[1] as f64;
            b += px.0[2] as f64;
        }
        (r / n, g / n, b / n)
    }

    #[test]
    fn test_solid_white_image_heavily_penalized() {
        let white = RgbImage::from_pixel(32, 32, Rgb([255, 255, 255]));
        let metrics = analyze_exposure(&white);
        assert!((metrics.highlight_clip_ratio - 1.0).abs() < 1e-6);
        assert_eq!(metrics.shadow_clip_ratio, 0.0);
        assert!((metrics.mean_luma - 255.0).abs() < 1e-3);
        assert!(metrics.exposure_score <= 40.0);
    }

    #[test]
    fn test_solid_black_image_heavily_penalized() {
        let black = RgbImage::from_pixel(32, 32, Rgb([0, 0, 0]));
        let metrics = analyze_exposure(&black);
        assert!((metrics.shadow_clip_ratio - 1.0).abs() < 1e-6);
        assert_eq!(metrics.highlight_clip_ratio, 0.0);
        assert!(metrics.mean_luma.abs() < 1e-3);
        assert!(metrics.exposure_score <= 60.0);
    }

    #[test]
    fn test_neutral_mid_gray_minimal_change() {
        let gray = RgbImage::from_pixel(32, 32, Rgb([122, 122, 122]));
        let metrics = analyze_exposure(&gray);
        assert_eq!(metrics.highlight_clip_ratio, 0.0);
        assert_eq!(metrics.shadow_clip_ratio, 0.0);
        assert!((metrics.mean_luma - 122.0).abs() < 1e-3);
        assert!(metrics.exposure_score >= 99.0);

        let graded = auto_neutral_grade(&gray);
        let px = graded.get_pixel(0, 0).0;
        for c in px {
            assert!(
                (c as i32 - 122).abs() <= 2,
                "Expected minimal change for neutral mid-gray, got {px:?}"
            );
        }
    }

    #[test]
    fn test_warm_color_cast_pulled_closer_without_exceeding_bounds() {
        // Strong warm orange cast: R=200, G=120, B=60
        let warm = RgbImage::from_pixel(32, 32, Rgb([200, 120, 60]));
        let (r0, _g0, b0) = mean_channels(&warm);
        let spread_before = r0 - b0;

        let graded = auto_neutral_grade(&warm);
        let (r1, g1, b1) = mean_channels(&graded);
        let spread_after = r1 - b1;

        assert!(
            spread_after < spread_before,
            "Expected channel spread to shrink: before={spread_before:.2}, after={spread_after:.2}"
        );
        // Because gains are clamped to [0.75, 1.35], strong warm cast should not be completely flattened
        assert!(
            r1 > g1 && g1 > b1,
            "Clamped gains should preserve relative warm tone ordering: ({r1:.1}, {g1:.1}, {b1:.1})"
        );
    }

    #[test]
    fn test_graded_thumb_path_suffix() {
        let orig = Path::new("/tmp/cache/thumbs/abcd1234.jpg");
        let graded = graded_thumb_path(orig);
        assert_eq!(graded, PathBuf::from("/tmp/cache/thumbs/abcd1234_graded.jpg"));
    }
}
