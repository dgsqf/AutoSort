//! Pure-Rust RGBA8 visualization & scope engine for the Loupe viewer.
//!
//! All functions operate purely on [`image::RgbaImage`] and
//! [`culler_core::EyeLandmarksResult`] with no Slint dependency, so the module
//! is 100% unit-testable headless and safe to execute on background worker
//! threads.

use culler_core::EyeLandmarksResult;
use image::{imageops, Rgba, RgbaImage};

/// Eye Aspect Ratio threshold below which an eye is highlighted as closed.
pub const EAR_CLOSED_THRESHOLD: f32 = 0.18;

/// Mutually exclusive base rendering mode for the Loupe canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoupeBaseMode {
    #[default]
    Normal,
    FalseColor,
    SharpnessHeatmap,
    BeforeAfterSplit,
}

/// Composition guide overlay mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GuideMode {
    #[default]
    Off,
    RuleOfThirds,
    GoldenRatio,
    CenterCross,
    Diagonals,
}

impl GuideMode {
    /// Cycles through the available composition guides in order.
    pub fn next(self) -> Self {
        match self {
            Self::Off => Self::RuleOfThirds,
            Self::RuleOfThirds => Self::GoldenRatio,
            Self::GoldenRatio => Self::CenterCross,
            Self::CenterCross => Self::Diagonals,
            Self::Diagonals => Self::Off,
        }
    }

    /// Short display label suitable for compact inspector controls.
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::RuleOfThirds => "Thirds",
            Self::GoldenRatio => "Golden",
            Self::CenterCross => "Cross",
            Self::Diagonals => "Diag",
        }
    }
}

/// Edge-magnitude sensitivity for Focus Peaking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PeakingSensitivity {
    Low,
    #[default]
    Medium,
    High,
}

impl PeakingSensitivity {
    /// Laplacian magnitude threshold for this sensitivity level.
    pub fn threshold(self) -> f32 {
        match self {
            Self::Low => 55.0,
            Self::Medium => 32.0,
            Self::High => 18.0,
        }
    }
}

/// Histogram rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HistogramMode {
    #[default]
    Luma,
    Rgb,
}

/// Waveform scope rendering mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WaveformMode {
    #[default]
    LumaWaveform,
    RgbParade,
}

/// Complete visualization configuration for the Loupe viewer and scopes.
#[derive(Debug, Clone, PartialEq)]
pub struct LoupeVizConfig {
    pub base_mode: LoupeBaseMode,
    pub zebras_enabled: bool,
    pub zebra_highlight_thresh: u8,
    pub zebra_shadow_thresh: u8,
    pub peaking_enabled: bool,
    pub peaking_sensitivity: PeakingSensitivity,
    pub face_mesh_enabled: bool,
    pub guide_mode: GuideMode,
    /// Horizontal divider position in `0.0..=1.0` for `BeforeAfterSplit`.
    pub split_ratio: f32,
    pub histogram_mode: HistogramMode,
    pub waveform_mode: WaveformMode,
}

impl Default for LoupeVizConfig {
    fn default() -> Self {
        Self {
            base_mode: LoupeBaseMode::Normal,
            zebras_enabled: false,
            zebra_highlight_thresh: 250,
            zebra_shadow_thresh: 5,
            peaking_enabled: false,
            peaking_sensitivity: PeakingSensitivity::Medium,
            face_mesh_enabled: false,
            guide_mode: GuideMode::Off,
            split_ratio: 0.5,
            histogram_mode: HistogramMode::Luma,
            waveform_mode: WaveformMode::LumaWaveform,
        }
    }
}

/// Clipping percentages computed alongside the histogram.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HistogramStats {
    pub highlight_clip_pct: f32,
    pub shadow_clip_pct: f32,
}

/// Builds a split RGBA8 buffer using `original` on the left of `split_ratio`
/// and `graded` on the right, so both the Loupe canvas and scope generators
/// analyze the exact same pixels.
pub fn build_split_source(original: &RgbaImage, graded: &RgbaImage, split_ratio: f32) -> RgbaImage {
    let w = original.width();
    let h = original.height();
    if w == 0 || h == 0 {
        return RgbaImage::new(w, h);
    }

    let ratio = split_ratio.clamp(0.0, 1.0);
    let split_x = (w as f32 * ratio).round() as u32;

    let resized_graded;
    let graded_ref = if graded.dimensions() == (w, h) {
        graded
    } else if graded.width() > 0 && graded.height() > 0 {
        resized_graded = imageops::resize(graded, w, h, imageops::FilterType::Triangle);
        &resized_graded
    } else {
        original
    };

    let mut out = RgbaImage::new(w, h);
    let orig_raw = original.as_raw();
    let grad_raw = graded_ref.as_raw();
    let out_raw = out.as_mut();
    let row_bytes = (w as usize) * 4;
    let split_bytes = (split_x.min(w) as usize) * 4;

    for y in 0..h as usize {
        let row_start = y * row_bytes;
        let split_pos = row_start + split_bytes;
        let row_end = row_start + row_bytes;
        if split_bytes > 0 {
            out_raw[row_start..split_pos].copy_from_slice(&orig_raw[row_start..split_pos]);
        }
        if split_bytes < row_bytes {
            out_raw[split_pos..row_end].copy_from_slice(&grad_raw[split_pos..row_end]);
        }
    }
    out
}

/// Composites the Loupe display frame with the active base mode and all enabled
/// additive overlays in order:
/// 1. Base mode (`Normal`, `FalseColor`, `SharpnessHeatmap`, or `BeforeAfterSplit`)
/// 2. Clipping Zebras (diagonal highlight/shadow stripes)
/// 3. Focus Peaking (3x3 Laplacian edge highlight)
/// 4. Face Mesh & Eye Overlay (landmarks + face/eye bounding boxes)
/// 5. Composition Guides
pub fn render_loupe_frame(
    original: &RgbaImage,
    graded: &RgbaImage,
    use_graded: bool,
    face_mesh: Option<&EyeLandmarksResult>,
    cfg: &LoupeVizConfig,
) -> RgbaImage {
    let mut canvas = match cfg.base_mode {
        LoupeBaseMode::BeforeAfterSplit => {
            let split_buf = build_split_source(original, graded, cfg.split_ratio);
            let w = split_buf.width();
            let h = split_buf.height();
            if w == 0 || h == 0 {
                return split_buf;
            }
            if cfg.zebras_enabled || cfg.peaking_enabled {
                let mut out = split_buf.clone();
                if cfg.zebras_enabled {
                    apply_zebras(
                        &mut out,
                        &split_buf,
                        cfg.zebra_highlight_thresh,
                        cfg.zebra_shadow_thresh,
                    );
                }
                if cfg.peaking_enabled {
                    apply_focus_peaking(&mut out, &split_buf, cfg.peaking_sensitivity);
                }
                out
            } else {
                split_buf
            }
        }
        base => {
            let source: &RgbaImage = if use_graded && graded.width() > 0 && graded.height() > 0 {
                graded
            } else {
                original
            };
            let w = source.width();
            let h = source.height();
            if w == 0 || h == 0 {
                return RgbaImage::new(w, h);
            }
            let mut out = match base {
                LoupeBaseMode::FalseColor => render_false_color(source),
                LoupeBaseMode::SharpnessHeatmap => render_sharpness_heatmap(source),
                _ => source.clone(),
            };
            if cfg.zebras_enabled {
                apply_zebras(
                    &mut out,
                    source,
                    cfg.zebra_highlight_thresh,
                    cfg.zebra_shadow_thresh,
                );
            }
            if cfg.peaking_enabled {
                apply_focus_peaking(&mut out, source, cfg.peaking_sensitivity);
            }
            out
        }
    };

    // Subtle vertical divider line for Before/After Split (drawn after pixel analysis).
    if cfg.base_mode == LoupeBaseMode::BeforeAfterSplit {
        let split_x = ((canvas.width() as f32) * cfg.split_ratio.clamp(0.0, 1.0)).round() as i32;
        draw_split_divider(&mut canvas, split_x);
    }

    // 4. Face Mesh & Eye Overlay.
    if cfg.face_mesh_enabled {
        if let Some(mesh) = face_mesh {
            if mesh.face_detected {
                apply_face_mesh_overlay(&mut canvas, mesh);
            }
        }
    }

    // 5. Composition Guides.
    if cfg.guide_mode != GuideMode::Off {
        apply_composition_guides(&mut canvas, cfg.guide_mode);
    }

    canvas
}

/// Renders a fixed-size Luma or RGB histogram and returns highlight/shadow
/// clipping percentages computed against `hi_thresh` and `lo_thresh`.
pub fn render_histogram(
    img: &RgbaImage,
    mode: HistogramMode,
    width: u32,
    height: u32,
    hi_thresh: u8,
    lo_thresh: u8,
) -> (RgbaImage, HistogramStats) {
    let mut out = create_scope_canvas(width, height);
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;
    let raw_total = src_w * src_h;
    if raw_total == 0 || width == 0 || height == 0 {
        return (out, HistogramStats::default());
    }

    // Subsample large buffers (~400k samples max) so scope updates stay under ~1 ms.
    let step = if raw_total > 450_000 {
        ((raw_total as f64 / 400_000.0).sqrt().ceil() as usize).max(1)
    } else {
        1
    };

    let mut bins_l = [0u32; 256];
    let mut bins_r = [0u32; 256];
    let mut bins_g = [0u32; 256];
    let mut bins_b = [0u32; 256];
    let mut hi_count = 0usize;
    let mut lo_count = 0usize;
    let mut total_pixels = 0usize;
    let raw = img.as_raw();

    for sy in (0..src_h).step_by(step) {
        let row_off = sy * src_w * 4;
        for sx in (0..src_w).step_by(step) {
            let i = row_off + sx * 4;
            let r = raw[i];
            let g = raw[i + 1];
            let b = raw[i + 2];
            let y = luma_u8(r, g, b);
            bins_l[y as usize] += 1;
            bins_r[r as usize] += 1;
            bins_g[g as usize] += 1;
            bins_b[b as usize] += 1;
            if y >= hi_thresh {
                hi_count += 1;
            }
            if y <= lo_thresh {
                lo_count += 1;
            }
            total_pixels += 1;
        }
    }

    let stats = HistogramStats {
        highlight_clip_pct: (hi_count as f32 / total_pixels as f32) * 100.0,
        shadow_clip_pct: (lo_count as f32 / total_pixels as f32) * 100.0,
    };

    draw_scope_grid(&mut out, 4, 3);

    match mode {
        HistogramMode::Luma => {
            let max_val = bins_l.iter().copied().max().unwrap_or(1).max(1) as f32;
            draw_histogram_channel(&mut out, &bins_l, max_val, [220, 224, 230], 0.55);
        }
        HistogramMode::Rgb => {
            let max_val = bins_r
                .iter()
                .chain(bins_g.iter())
                .chain(bins_b.iter())
                .copied()
                .max()
                .unwrap_or(1)
                .max(1) as f32;
            draw_histogram_channel(&mut out, &bins_r, max_val, [245, 76, 76], 0.38);
            draw_histogram_channel(&mut out, &bins_g, max_val, [76, 225, 110], 0.38);
            draw_histogram_channel(&mut out, &bins_b, max_val, [76, 155, 250], 0.38);
        }
    }

    // Subtle threshold ticks at bottom edge for shadow/highlight clip points.
    let lo_x = ((lo_thresh as f32 / 255.0) * (width.saturating_sub(1) as f32)).round() as u32;
    let hi_x = ((hi_thresh as f32 / 255.0) * (width.saturating_sub(1) as f32)).round() as u32;
    for y in height.saturating_sub(4)..height {
        blend_pixel(&mut out, lo_x, y, [56, 190, 255], 0.85);
        blend_pixel(&mut out, hi_x, y, [255, 76, 62], 0.85);
    }

    (out, stats)
}

/// Renders a fixed-size Luma Waveform or RGB Parade scope.
pub fn render_waveform(
    img: &RgbaImage,
    mode: WaveformMode,
    width: u32,
    height: u32,
) -> RgbaImage {
    let mut out = create_scope_canvas(width, height);
    let src_w = img.width();
    let src_h = img.height();
    if src_w == 0 || src_h == 0 || width == 0 || height == 0 {
        return out;
    }

    let raw = img.as_raw();
    let w_usize = width as usize;
    let h_usize = height as usize;

    // Sample up to ~256 rows and every column mapped into output width for speed.
    let y_step = (src_h / 256).max(1) as usize;
    let x_step = (src_w / (width.max(1) * 2)).max(1) as usize;

    match mode {
        WaveformMode::LumaWaveform => {
            draw_scope_grid(&mut out, 4, 4);
            let mut accum = vec![0u32; w_usize * h_usize];
            let mut max_hit = 1u32;

            for sy in (0..src_h as usize).step_by(y_step) {
                let row_off = sy * (src_w as usize) * 4;
                for sx in (0..src_w as usize).step_by(x_step) {
                    let i = row_off + sx * 4;
                    let y_val = luma_u8(raw[i], raw[i + 1], raw[i + 2]);
                    let ox = (sx * w_usize) / (src_w as usize);
                    let oy = (h_usize - 1) - ((y_val as usize * (h_usize - 1)) / 255);
                    let idx = oy * w_usize + ox.min(w_usize - 1);
                    accum[idx] += 1;
                    if accum[idx] > max_hit {
                        max_hit = accum[idx];
                    }
                }
            }

            let inv_log = 1.0 / (1.0 + max_hit as f32).ln().max(0.001);
            for oy in 0..h_usize {
                for ox in 0..w_usize {
                    let hits = accum[oy * w_usize + ox];
                    if hits > 0 {
                        let intensity = ((1.0 + hits as f32).ln() * inv_log).clamp(0.0, 1.0);
                        let alpha = (0.25 + 0.75 * intensity).min(1.0);
                        let g = (145.0 + 110.0 * intensity).min(255.0) as u8;
                        let r = (70.0 + 165.0 * intensity * intensity).min(255.0) as u8;
                        let b = (95.0 + 140.0 * intensity * intensity).min(255.0) as u8;
                        blend_pixel(&mut out, ox as u32, oy as u32, [r, g, b], alpha);
                    }
                }
            }
        }
        WaveformMode::RgbParade => {
            draw_scope_grid(&mut out, 3, 4);
            let panel_w = (w_usize / 3).max(1);
            let mut accum_r = vec![0u32; panel_w * h_usize];
            let mut accum_g = vec![0u32; panel_w * h_usize];
            let mut accum_b = vec![0u32; panel_w * h_usize];
            let mut max_hit = 1u32;

            for sy in (0..src_h as usize).step_by(y_step) {
                let row_off = sy * (src_w as usize) * 4;
                for sx in (0..src_w as usize).step_by(x_step) {
                    let i = row_off + sx * 4;
                    let px = ((sx * panel_w) / (src_w as usize)).min(panel_w - 1);
                    let ry = (h_usize - 1) - ((raw[i] as usize * (h_usize - 1)) / 255);
                    let gy = (h_usize - 1) - ((raw[i + 1] as usize * (h_usize - 1)) / 255);
                    let by = (h_usize - 1) - ((raw[i + 2] as usize * (h_usize - 1)) / 255);

                    let ri = ry * panel_w + px;
                    let gi = gy * panel_w + px;
                    let bi = by * panel_w + px;
                    accum_r[ri] += 1;
                    accum_g[gi] += 1;
                    accum_b[bi] += 1;
                    max_hit = max_hit.max(accum_r[ri]).max(accum_g[gi]).max(accum_b[bi]);
                }
            }

            let inv_log = 1.0 / (1.0 + max_hit as f32).ln().max(0.001);
            let panels: [(&[u32], usize, [u8; 3]); 3] = [
                (&accum_r, 0, [255, 72, 72]),
                (&accum_g, panel_w, [72, 240, 112]),
                (&accum_b, panel_w * 2, [76, 156, 255]),
            ];
            for (acc, x_off, color) in panels {
                for oy in 0..h_usize {
                    for px in 0..panel_w {
                        let ox = x_off + px;
                        if ox >= w_usize {
                            continue;
                        }
                        let hits = acc[oy * panel_w + px];
                        if hits > 0 {
                            let intensity = ((1.0 + hits as f32).ln() * inv_log).clamp(0.0, 1.0);
                            let alpha = (0.28 + 0.72 * intensity).min(1.0);
                            let boost = (intensity * intensity * 90.0) as u8;
                            let rgb = [
                                color[0].saturating_add(boost),
                                color[1].saturating_add(boost),
                                color[2].saturating_add(boost),
                            ];
                            blend_pixel(&mut out, ox as u32, oy as u32, rgb, alpha);
                        }
                    }
                }
            }
        }
    }

    out
}

/// Crops and scales tightly around the detected eyes (falling back to the face
/// bounding box if eye boxes are absent) to produce the inspector Eye PiP.
pub fn render_eye_pip(
    img: &RgbaImage,
    face_mesh: Option<&EyeLandmarksResult>,
    width: u32,
    height: u32,
) -> Option<RgbaImage> {
    let mesh = face_mesh?;
    if !mesh.face_detected || img.width() == 0 || img.height() == 0 || width == 0 || height == 0 {
        return None;
    }

    let w = img.width() as f32;
    let h = img.height() as f32;

    let left_px = resolve_bbox_px(mesh.left_eye_bbox_norm, mesh.left_eye_bbox, w, h);
    let right_px = resolve_bbox_px(mesh.right_eye_bbox_norm, mesh.right_eye_bbox, w, h);

    let raw_box = match (left_px, right_px) {
        (Some(l), Some(r)) => Some([l[0].min(r[0]), l[1].min(r[1]), l[2].max(r[2]), l[3].max(r[3])]),
        (Some(l), None) => Some(l),
        (None, Some(r)) => Some(r),
        (None, None) => mesh
            .face_bbox_norm
            .map(|b| [b[0] * w, b[1] * h, b[2] * w, b[3] * h]),
    }?;

    let cx = 0.5 * (raw_box[0] + raw_box[2]);
    let cy = 0.5 * (raw_box[1] + raw_box[3]);
    let bw = (raw_box[2] - raw_box[0]).max(16.0);
    let bh = (raw_box[3] - raw_box[1]).max(12.0);

    // Comfortable framing margin while matching target PiP aspect ratio.
    let target_aspect = width as f32 / height as f32;
    let mut crop_w = bw * 1.35;
    let mut crop_h = bh * 1.6;
    if crop_w / crop_h < target_aspect {
        crop_w = crop_h * target_aspect;
    } else {
        crop_h = crop_w / target_aspect;
    }

    crop_w = crop_w.min(w).max(8.0);
    crop_h = crop_h.min(h).max(8.0);

    let x0 = (cx - 0.5 * crop_w).clamp(0.0, (w - crop_w).max(0.0)).floor() as u32;
    let y0 = (cy - 0.5 * crop_h).clamp(0.0, (h - crop_h).max(0.0)).floor() as u32;
    let cw = (crop_w.round() as u32).min(img.width().saturating_sub(x0)).max(1);
    let ch = (crop_h.round() as u32).min(img.height().saturating_sub(y0)).max(1);

    let cropped = imageops::crop_imm(img, x0, y0, cw, ch).to_image();
    Some(imageops::resize(&cropped, width, height, imageops::FilterType::Triangle))
}

// ============================================================================
// Internal helpers
// ============================================================================

#[inline]
fn luma_u8(r: u8, g: u8, b: u8) -> u8 {
    // Rec.709 integer approximation: 0.2126 R + 0.7152 G + 0.0722 B
    let v = (54u32 * r as u32 + 183u32 * g as u32 + 19u32 * b as u32) >> 8;
    v.min(255) as u8
}

#[inline]
fn blend_pixel(img: &mut RgbaImage, x: u32, y: u32, rgb: [u8; 3], alpha: f32) {
    if x >= img.width() || y >= img.height() {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let p = img.get_pixel_mut(x, y);
    p[0] = (p[0] as f32 * inv + rgb[0] as f32 * a).round() as u8;
    p[1] = (p[1] as f32 * inv + rgb[1] as f32 * a).round() as u8;
    p[2] = (p[2] as f32 * inv + rgb[2] as f32 * a).round() as u8;
    p[3] = 255;
}

fn render_false_color(src: &RgbaImage) -> RgbaImage {
    let mut out = RgbaImage::new(src.width(), src.height());
    let src_raw = src.as_raw();
    let dst_raw = out.as_mut();
    for (s, d) in src_raw.chunks_exact(4).zip(dst_raw.chunks_exact_mut(4)) {
        let y = luma_u8(s[0], s[1], s[2]);
        let rgb = false_color_lut(y);
        d[0] = rgb[0];
        d[1] = rgb[1];
        d[2] = rgb[2];
        d[3] = 255;
    }
    out
}

#[inline]
fn false_color_lut(luma: u8) -> [u8; 3] {
    match luma {
        0..=8 => [74, 0, 128],     // crushed shadow (purple)
        9..=25 => [0, 64, 210],    // deep shadow (blue)
        26..=60 => [0, 150, 190],  // lower mid / cool (cyan)
        61..=105 => [45, 110, 75], // low-mid tone (muted green)
        106..=128 => [40, 185, 65],// ~18% middle grey (green)
        129..=168 => [230, 120, 175], // skin-tone highlight (pink)
        169..=210 => [240, 215, 40],  // bright highlight (yellow)
        211..=242 => [245, 125, 25],  // near clip (orange)
        243..=255 => [235, 30, 30],   // clipped highlight (red)
    }
}

fn compute_luma_plane(src: &RgbaImage) -> Vec<i16> {
    let mut luma = Vec::with_capacity((src.width() as usize) * (src.height() as usize));
    for px in src.as_raw().chunks_exact(4) {
        luma.push(luma_u8(px[0], px[1], px[2]) as i16);
    }
    luma
}

#[inline]
fn laplacian_at(luma: &[i16], w: usize, x: usize, y: usize) -> f32 {
    let idx = y * w + x;
    let center = luma[idx] * 4;
    let sum = luma[idx - 1] + luma[idx + 1] + luma[idx - w] + luma[idx + w];
    (center - sum).unsigned_abs() as f32
}

fn render_sharpness_heatmap(src: &RgbaImage) -> RgbaImage {
    let w = src.width() as usize;
    let h = src.height() as usize;
    let mut out = RgbaImage::new(src.width(), src.height());
    if w < 3 || h < 3 {
        for d in out.as_mut().chunks_exact_mut(4) {
            d.copy_from_slice(&[12, 18, 64, 255]);
        }
        return out;
    }

    let luma = compute_luma_plane(src);
    let dst = out.as_mut();

    for y in 0..h {
        for x in 0..w {
            let mag = if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                0.0
            } else {
                laplacian_at(&luma, w, x, y)
            };
            // Map Laplacian magnitude 0..=80 smoothly into a cool-to-warm ramp.
            let t = (mag / 80.0).clamp(0.0, 1.0);
            let rgb = heatmap_color(t);
            let di = (y * w + x) * 4;
            dst[di] = rgb[0];
            dst[di + 1] = rgb[1];
            dst[di + 2] = rgb[2];
            dst[di + 3] = 255;
        }
    }
    out
}

#[inline]
fn heatmap_color(t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    if t < 0.25 {
        let u = t / 0.25;
        lerp_rgb([12, 18, 68], [0, 96, 220], u)
    } else if t < 0.5 {
        let u = (t - 0.25) / 0.25;
        lerp_rgb([0, 96, 220], [20, 210, 190], u)
    } else if t < 0.75 {
        let u = (t - 0.5) / 0.25;
        lerp_rgb([20, 210, 190], [250, 220, 40], u)
    } else {
        let u = (t - 0.75) / 0.25;
        lerp_rgb([250, 220, 40], [255, 52, 42], u)
    }
}

#[inline]
fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    [
        (a[0] as f32 + (b[0] as f32 - a[0] as f32) * t).round() as u8,
        (a[1] as f32 + (b[1] as f32 - a[1] as f32) * t).round() as u8,
        (a[2] as f32 + (b[2] as f32 - a[2] as f32) * t).round() as u8,
    ]
}

fn apply_zebras(canvas: &mut RgbaImage, source: &RgbaImage, hi_thresh: u8, lo_thresh: u8) {
    let w = canvas.width() as usize;
    let h = canvas.height() as usize;
    let src_raw = source.as_raw();
    let dst_raw = canvas.as_mut();

    for y in 0..h {
        let row = y * w * 4;
        for x in 0..w {
            if ((x + y) / 4) % 2 != 0 {
                continue;
            }
            let i = row + x * 4;
            let y_val = luma_u8(src_raw[i], src_raw[i + 1], src_raw[i + 2]);
            let tint = if y_val >= hi_thresh {
                Some([255u8, 68, 42]) // highlight red/amber
            } else if y_val <= lo_thresh {
                Some([36u8, 178, 255]) // shadow cyan/blue
            } else {
                None
            };
            if let Some(rgb) = tint {
                dst_raw[i] = ((dst_raw[i] as u16 * 3 + rgb[0] as u16 * 5) >> 3) as u8;
                dst_raw[i + 1] = ((dst_raw[i + 1] as u16 * 3 + rgb[1] as u16 * 5) >> 3) as u8;
                dst_raw[i + 2] = ((dst_raw[i + 2] as u16 * 3 + rgb[2] as u16 * 5) >> 3) as u8;
            }
        }
    }
}

fn apply_focus_peaking(
    canvas: &mut RgbaImage,
    source: &RgbaImage,
    sensitivity: PeakingSensitivity,
) {
    let w = canvas.width() as usize;
    let h = canvas.height() as usize;
    if w < 3 || h < 3 {
        return;
    }

    let thresh = sensitivity.threshold();
    let luma = compute_luma_plane(source);
    let dst = canvas.as_mut();

    for y in 1..h - 1 {
        let row = y * w * 4;
        for x in 1..w - 1 {
            let mag = laplacian_at(&luma, w, x, y);
            if mag >= thresh {
                let i = row + x * 4;
                // Bright green peaking highlight.
                dst[i] = ((dst[i] as u16 * 2 + 64 * 6) >> 3) as u8;
                dst[i + 1] = ((dst[i + 1] as u16 * 2 + 255 * 6) >> 3) as u8;
                dst[i + 2] = ((dst[i + 2] as u16 * 2 + 96 * 6) >> 3) as u8;
            }
        }
    }
}

fn resolve_bbox_px(
    norm: Option<[f32; 4]>,
    px: Option<(u32, u32, u32, u32)>,
    img_w: f32,
    img_h: f32,
) -> Option<[f32; 4]> {
    if let Some(b) = norm {
        return Some([b[0] * img_w, b[1] * img_h, b[2] * img_w, b[3] * img_h]);
    }
    px.map(|(x1, y1, x2, y2)| [x1 as f32, y1 as f32, x2 as f32, y2 as f32])
}

// Canonical MediaPipe Face Mesh (468-landmark) anatomical contour index loops.
const MP_FACE_OVAL: &[usize] = &[
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
];
const MP_LEFT_EYE: &[usize] = &[
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
];
const MP_RIGHT_EYE: &[usize] = &[
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
];
const MP_LEFT_EYEBROW: &[usize] = &[70, 63, 105, 66, 107];
const MP_RIGHT_EYEBROW: &[usize] = &[336, 296, 334, 293, 300];
const MP_LIPS_OUTER: &[usize] = &[
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];
const MP_LIPS_INNER: &[usize] = &[
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
];
const MP_NOSE_BRIDGE: &[usize] = &[168, 6, 197, 195, 5, 4, 1];
const MP_NOSE_LOWER: &[usize] = &[98, 97, 2, 326, 327];

fn draw_contour_indices(
    canvas: &mut RgbaImage,
    pts: &[(i32, i32)],
    indices: &[usize],
    closed: bool,
    rgb: [u8; 3],
    line_alpha: f32,
    dot_rgb: [u8; 3],
    dot_alpha: f32,
) {
    if indices.len() < 2 {
        return;
    }
    for win in indices.windows(2) {
        let (ax, ay) = pts[win[0]];
        let (bx, by) = pts[win[1]];
        draw_line(canvas, ax, ay, bx, by, rgb, line_alpha);
    }
    if closed {
        let (ax, ay) = pts[*indices.last().unwrap()];
        let (bx, by) = pts[indices[0]];
        draw_line(canvas, ax, ay, bx, by, rgb, line_alpha);
    }
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;
    for &idx in indices {
        let (px, py) = pts[idx];
        if px >= 0 && py >= 0 && px < w && py < h {
            blend_pixel(canvas, px as u32, py as u32, dot_rgb, dot_alpha);
        }
    }
}

fn draw_contour_range(
    canvas: &mut RgbaImage,
    pts: &[(i32, i32)],
    start: usize,
    end: usize,
    closed: bool,
    rgb: [u8; 3],
    line_alpha: f32,
    dot_rgb: [u8; 3],
    dot_alpha: f32,
) {
    if end <= start + 1 || end > pts.len() {
        return;
    }
    for i in start..(end - 1) {
        let (ax, ay) = pts[i];
        let (bx, by) = pts[i + 1];
        draw_line(canvas, ax, ay, bx, by, rgb, line_alpha);
    }
    if closed {
        let (ax, ay) = pts[end - 1];
        let (bx, by) = pts[start];
        draw_line(canvas, ax, ay, bx, by, rgb, line_alpha);
    }
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;
    for &(px, py) in &pts[start..end] {
        if px >= 0 && py >= 0 && px < w && py < h {
            blend_pixel(canvas, px as u32, py as u32, dot_rgb, dot_alpha);
        }
    }
}

fn draw_dashed_rect_outline(
    canvas: &mut RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgb: [u8; 3],
    alpha: f32,
    dash: i32,
) {
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;
    let period = (dash * 2).max(2);
    let min_x = x0.min(x1);
    let max_x = x0.max(x1);
    let min_y = y0.min(y1);
    let max_y = y0.max(y1);

    for x in min_x..=max_x {
        if ((x - min_x).rem_euclid(period)) < dash && x >= 0 && x < w {
            if min_y >= 0 && min_y < h {
                blend_pixel(canvas, x as u32, min_y as u32, rgb, alpha);
            }
            if max_y >= 0 && max_y < h {
                blend_pixel(canvas, x as u32, max_y as u32, rgb, alpha);
            }
        }
    }
    for y in min_y..=max_y {
        if ((y - min_y).rem_euclid(period)) < dash && y >= 0 && y < h {
            if min_x >= 0 && min_x < w {
                blend_pixel(canvas, min_x as u32, y as u32, rgb, alpha);
            }
            if max_x >= 0 && max_x < w {
                blend_pixel(canvas, max_x as u32, y as u32, rgb, alpha);
            }
        }
    }
}

fn apply_face_mesh_overlay(canvas: &mut RgbaImage, mesh: &EyeLandmarksResult) {
    let w = canvas.width() as f32;
    let h = canvas.height() as f32;

    // 1. Subtle dashed 1px face bounding box.
    if let Some(fb) = mesh.face_bbox_norm {
        let x0 = (fb[0] * w).round() as i32;
        let y0 = (fb[1] * h).round() as i32;
        let x1 = (fb[2] * w).round() as i32;
        let y1 = (fb[3] * h).round() as i32;
        draw_dashed_rect_outline(canvas, x0, y0, x1, y1, [140, 210, 255], 0.42, 6);
    }

    // 2. Anatomical contour polylines and subtle 1px vertex dots (never spiderweb i -> i+1).
    let n = mesh.landmarks_norm.len();
    if n > 0 {
        let pts: Vec<(i32, i32)> = mesh
            .landmarks_norm
            .iter()
            .map(|p| ((p[0] * w).round() as i32, (p[1] * h).round() as i32))
            .collect();

        let contour_rgb = [195, 232, 255];
        let contour_dot = [235, 248, 255];
        let eye_rgb = [120, 245, 195];
        let eye_dot = [220, 255, 238];

        if n >= 468 {
            // Real MediaPipe Face Mesh canonical contours.
            draw_contour_indices(canvas, &pts, MP_FACE_OVAL, true, contour_rgb, 0.48, contour_dot, 0.72);
            draw_contour_indices(canvas, &pts, MP_LEFT_EYE, true, eye_rgb, 0.65, eye_dot, 0.85);
            draw_contour_indices(canvas, &pts, MP_RIGHT_EYE, true, eye_rgb, 0.65, eye_dot, 0.85);
            draw_contour_indices(canvas, &pts, MP_LEFT_EYEBROW, false, contour_rgb, 0.50, contour_dot, 0.72);
            draw_contour_indices(canvas, &pts, MP_RIGHT_EYEBROW, false, contour_rgb, 0.50, contour_dot, 0.72);
            draw_contour_indices(canvas, &pts, MP_LIPS_OUTER, true, contour_rgb, 0.50, contour_dot, 0.72);
            draw_contour_indices(canvas, &pts, MP_LIPS_INNER, true, contour_rgb, 0.42, contour_dot, 0.65);
            draw_contour_indices(canvas, &pts, MP_NOSE_BRIDGE, false, contour_rgb, 0.48, contour_dot, 0.70);
            draw_contour_indices(canvas, &pts, MP_NOSE_LOWER, false, contour_rgb, 0.48, contour_dot, 0.70);
        } else if n == 65 {
            // Deterministic mock_analyze_eyes layout from culler-models.
            draw_contour_range(canvas, &pts, 0, 24, true, contour_rgb, 0.48, contour_dot, 0.72);
            draw_contour_range(canvas, &pts, 24, 32, true, eye_rgb, 0.65, eye_dot, 0.85);
            draw_contour_range(canvas, &pts, 32, 40, true, eye_rgb, 0.65, eye_dot, 0.85);
            draw_contour_range(canvas, &pts, 40, 45, false, contour_rgb, 0.50, contour_dot, 0.72);
            draw_contour_range(canvas, &pts, 45, 50, false, contour_rgb, 0.50, contour_dot, 0.72);
            draw_contour_range(canvas, &pts, 50, 55, false, contour_rgb, 0.48, contour_dot, 0.70);
            draw_contour_range(canvas, &pts, 55, 65, true, contour_rgb, 0.50, contour_dot, 0.72);
        } else {
            // Unexpected landmark count: subtle 1px dots only, never connect arbitrary indices.
            let cw = canvas.width() as i32;
            let ch = canvas.height() as i32;
            for &(px, py) in &pts {
                if px >= 0 && py >= 0 && px < cw && py < ch {
                    blend_pixel(canvas, px as u32, py as u32, contour_dot, 0.65);
                }
            }
        }
    }

    // 3. Crisp left / right eye bboxes colored green (open) or red (EAR < 0.18).
    let left_color = if mesh.left_ear.unwrap_or(1.0) < EAR_CLOSED_THRESHOLD {
        [255, 68, 68]
    } else {
        [64, 235, 110]
    };
    let right_color = if mesh.right_ear.unwrap_or(1.0) < EAR_CLOSED_THRESHOLD {
        [255, 68, 68]
    } else {
        [64, 235, 110]
    };

    if let Some(lb) = resolve_bbox_px(mesh.left_eye_bbox_norm, mesh.left_eye_bbox, w, h) {
        draw_rect_outline(
            canvas,
            lb[0].round() as i32,
            lb[1].round() as i32,
            lb[2].round() as i32,
            lb[3].round() as i32,
            left_color,
            0.90,
            2,
        );
    }
    if let Some(rb) = resolve_bbox_px(mesh.right_eye_bbox_norm, mesh.right_eye_bbox, w, h) {
        draw_rect_outline(
            canvas,
            rb[0].round() as i32,
            rb[1].round() as i32,
            rb[2].round() as i32,
            rb[3].round() as i32,
            right_color,
            0.90,
            2,
        );
    }
}

fn draw_split_divider(canvas: &mut RgbaImage, split_x: i32) {
    let h = canvas.height() as i32;
    for y in 0..h {
        if split_x > 0 {
            blend_pixel(canvas, (split_x - 1) as u32, y as u32, [0, 0, 0], 0.45);
        }
        if split_x >= 0 && split_x < canvas.width() as i32 {
            blend_pixel(canvas, split_x as u32, y as u32, [255, 255, 255], 0.85);
        }
        if split_x + 1 >= 0 && split_x + 1 < canvas.width() as i32 {
            blend_pixel(canvas, (split_x + 1) as u32, y as u32, [0, 0, 0], 0.45);
        }
    }
}

fn apply_composition_guides(canvas: &mut RgbaImage, mode: GuideMode) {
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;
    if w < 2 || h < 2 {
        return;
    }
    let white = [255, 255, 255];
    let shadow = [0, 0, 0];

    let draw_guide = |img: &mut RgbaImage, x0: i32, y0: i32, x1: i32, y1: i32| {
        draw_line(img, x0 + 1, y0 + 1, x1 + 1, y1 + 1, shadow, 0.25);
        draw_line(img, x0, y0, x1, y1, white, 0.58);
    };

    match mode {
        GuideMode::Off => {}
        GuideMode::RuleOfThirds => {
            let x1 = w / 3;
            let x2 = (w * 2) / 3;
            let y1 = h / 3;
            let y2 = (h * 2) / 3;
            draw_guide(canvas, x1, 0, x1, h - 1);
            draw_guide(canvas, x2, 0, x2, h - 1);
            draw_guide(canvas, 0, y1, w - 1, y1);
            draw_guide(canvas, 0, y2, w - 1, y2);
        }
        GuideMode::GoldenRatio => {
            let x1 = (w as f32 * 0.382).round() as i32;
            let x2 = (w as f32 * 0.618).round() as i32;
            let y1 = (h as f32 * 0.382).round() as i32;
            let y2 = (h as f32 * 0.618).round() as i32;
            draw_guide(canvas, x1, 0, x1, h - 1);
            draw_guide(canvas, x2, 0, x2, h - 1);
            draw_guide(canvas, 0, y1, w - 1, y1);
            draw_guide(canvas, 0, y2, w - 1, y2);
        }
        GuideMode::CenterCross => {
            let cx = w / 2;
            let cy = h / 2;
            draw_guide(canvas, cx, 0, cx, h - 1);
            draw_guide(canvas, 0, cy, w - 1, cy);
            let tick = (w.min(h) / 24).max(6);
            draw_guide(canvas, cx - tick, cy, cx + tick, cy);
            draw_guide(canvas, cx, cy - tick, cx, cy + tick);
        }
        GuideMode::Diagonals => {
            draw_guide(canvas, 0, 0, w - 1, h - 1);
            draw_guide(canvas, w - 1, 0, 0, h - 1);
        }
    }
}

fn draw_line(
    canvas: &mut RgbaImage,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    rgb: [u8; 3],
    alpha: f32,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;

    loop {
        if x0 >= 0 && y0 >= 0 && x0 < w && y0 < h {
            blend_pixel(canvas, x0 as u32, y0 as u32, rgb, alpha);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

fn draw_rect_outline(
    canvas: &mut RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    rgb: [u8; 3],
    alpha: f32,
    thickness: i32,
) {
    for t in 0..thickness.max(1) {
        draw_line(canvas, x0 - t, y0 - t, x1 + t, y0 - t, rgb, alpha);
        draw_line(canvas, x0 - t, y1 + t, x1 + t, y1 + t, rgb, alpha);
        draw_line(canvas, x0 - t, y0 - t, x0 - t, y1 + t, rgb, alpha);
        draw_line(canvas, x1 + t, y0 - t, x1 + t, y1 + t, rgb, alpha);
    }
}

fn create_scope_canvas(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_pixel(width, height, Rgba([16, 16, 18, 255]))
}

fn draw_scope_grid(canvas: &mut RgbaImage, cols: u32, rows: u32) {
    let w = canvas.width();
    let h = canvas.height();
    let grid = [56, 56, 62];
    for c in 1..cols {
        let x = (w * c) / cols;
        for y in 0..h {
            blend_pixel(canvas, x, y, grid, 0.55);
        }
    }
    for r in 1..rows {
        let y = (h * r) / rows;
        for x in 0..w {
            blend_pixel(canvas, x, y, grid, 0.55);
        }
    }
}

fn draw_histogram_channel(
    canvas: &mut RgbaImage,
    bins: &[u32; 256],
    max_val: f32,
    rgb: [u8; 3],
    fill_alpha: f32,
) {
    let w = canvas.width();
    let h = canvas.height();
    if w == 0 || h == 0 {
        return;
    }

    for x in 0..w {
        let b0 = ((x as usize) * 256) / (w as usize);
        let b1 = (((x + 1) as usize) * 256) / (w as usize);
        let mut peak = 0u32;
        for b in b0..b1.max(b0 + 1).min(256) {
            peak = peak.max(bins[b]);
        }
        let norm = (peak as f32 / max_val).sqrt().clamp(0.0, 1.0);
        let bar_h = (norm * (h.saturating_sub(2) as f32)).round() as u32;
        let top_y = h.saturating_sub(1).saturating_sub(bar_h);
        for y in top_y..h {
            let a = if y == top_y { 0.9 } else { fill_alpha };
            blend_pixel(canvas, x, y, rgb, a);
        }
    }
}

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_img(w: u32, h: u32, r: u8, g: u8, b: u8) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba([r, g, b, 255]))
    }

    fn checkerboard_img(w: u32, h: u32, cell: u32) -> RgbaImage {
        let mut img = RgbaImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let on = ((x / cell) + (y / cell)) % 2 == 0;
                let v = if on { 235 } else { 20 };
                img.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        img
    }

    fn sample_face_mesh(left_ear: f32, right_ear: f32) -> EyeLandmarksResult {
        EyeLandmarksResult {
            face_detected: true,
            left_eye_bbox: Some((20, 20, 44, 34)),
            right_eye_bbox: Some((56, 20, 80, 34)),
            left_ear: Some(left_ear),
            right_ear: Some(right_ear),
            mean_ear: Some(0.5 * (left_ear + right_ear)),
            landmarks_norm: vec![
                [0.25, 0.27],
                [0.35, 0.25],
                [0.44, 0.27],
                [0.56, 0.27],
                [0.66, 0.25],
                [0.76, 0.27],
            ],
            face_bbox_norm: Some([0.15, 0.10, 0.85, 0.90]),
            left_eye_bbox_norm: Some([0.20, 0.20, 0.44, 0.34]),
            right_eye_bbox_norm: Some([0.56, 0.20, 0.80, 0.34]),
        }
    }

    #[test]
    fn normal_mode_returns_selected_buffer() {
        let orig = solid_img(16, 16, 10, 20, 30);
        let grad = solid_img(16, 16, 200, 100, 50);
        let cfg = LoupeVizConfig::default();

        let out_orig = render_loupe_frame(&orig, &grad, false, None, &cfg);
        assert_eq!(*out_orig.get_pixel(4, 4), Rgba([10, 20, 30, 255]));

        let out_grad = render_loupe_frame(&orig, &grad, true, None, &cfg);
        assert_eq!(*out_grad.get_pixel(4, 4), Rgba([200, 100, 50, 255]));
    }

    #[test]
    fn false_color_maps_shadows_midtones_highlights() {
        let mut img = RgbaImage::new(3, 1);
        img.put_pixel(0, 0, Rgba([2, 2, 2, 255]));
        img.put_pixel(1, 0, Rgba([118, 118, 118, 255]));
        img.put_pixel(2, 0, Rgba([252, 252, 252, 255]));

        let cfg = LoupeVizConfig {
            base_mode: LoupeBaseMode::FalseColor,
            ..Default::default()
        };
        let out = render_loupe_frame(&img, &img, false, None, &cfg);

        assert_eq!(*out.get_pixel(0, 0), Rgba([74, 0, 128, 255]));
        assert_eq!(*out.get_pixel(1, 0), Rgba([40, 185, 65, 255]));
        assert_eq!(*out.get_pixel(2, 0), Rgba([235, 30, 30, 255]));
    }

    #[test]
    fn sharpness_heatmap_distinguishes_flat_and_edge_pixels() {
        let flat = solid_img(32, 32, 120, 120, 120);
        let sharp = checkerboard_img(32, 32, 2);
        let cfg = LoupeVizConfig {
            base_mode: LoupeBaseMode::SharpnessHeatmap,
            ..Default::default()
        };

        let out_flat = render_loupe_frame(&flat, &flat, false, None, &cfg);
        let out_sharp = render_loupe_frame(&sharp, &sharp, false, None, &cfg);

        // Flat center stays cool navy/blue; sharp corners glow warmer (much higher red channel).
        assert!(out_sharp.get_pixel(16, 16)[0] > out_flat.get_pixel(16, 16)[0]);
        assert_eq!(out_flat.get_pixel(16, 16)[0], 12);
    }

    #[test]
    fn before_after_split_combines_sides_and_draws_divider() {
        let orig = solid_img(40, 20, 20, 40, 60);
        let grad = solid_img(40, 20, 220, 180, 140);

        let split = build_split_source(&orig, &grad, 0.5);
        assert_eq!(*split.get_pixel(5, 10), Rgba([20, 40, 60, 255]));
        assert_eq!(*split.get_pixel(35, 10), Rgba([220, 180, 140, 255]));

        let cfg = LoupeVizConfig {
            base_mode: LoupeBaseMode::BeforeAfterSplit,
            split_ratio: 0.5,
            ..Default::default()
        };
        let out = render_loupe_frame(&orig, &grad, true, None, &cfg);
        assert_eq!(*out.get_pixel(5, 10), Rgba([20, 40, 60, 255]));
        assert_eq!(*out.get_pixel(35, 10), Rgba([220, 180, 140, 255]));
        // Divider line at x=20 is blended toward white.
        assert!(out.get_pixel(20, 10)[0] > 230);
    }

    #[test]
    fn zebras_highlight_and_shadow_apply_diagonal_stripes() {
        let mut img = solid_img(16, 16, 255, 255, 255);
        let cfg = LoupeVizConfig {
            zebras_enabled: true,
            zebra_highlight_thresh: 250,
            zebra_shadow_thresh: 5,
            ..Default::default()
        };
        let out_hi = render_loupe_frame(&img, &img, false, None, &cfg);
        // Stripe at (0,0) is tinted red/amber (G & B drop below 255).
        assert!(out_hi.get_pixel(0, 0)[1] < 200);
        // Non-stripe pixel at (4,0) stays untouched.
        assert_eq!(*out_hi.get_pixel(4, 0), Rgba([255, 255, 255, 255]));

        img = solid_img(16, 16, 0, 0, 0);
        let out_lo = render_loupe_frame(&img, &img, false, None, &cfg);
        // Shadow stripe at (0,0) tinted cyan/blue (B rises clearly).
        assert!(out_lo.get_pixel(0, 0)[2] > 100);
        assert_eq!(*out_lo.get_pixel(4, 0), Rgba([0, 0, 0, 255]));
    }

    #[test]
    fn peaking_highlights_strong_edges_and_skips_flat_areas() {
        let sharp = checkerboard_img(32, 32, 4);
        let flat = solid_img(32, 32, 128, 128, 128);
        let cfg = LoupeVizConfig {
            peaking_enabled: true,
            peaking_sensitivity: PeakingSensitivity::Medium,
            ..Default::default()
        };

        let out_sharp = render_loupe_frame(&sharp, &sharp, false, None, &cfg);
        let out_flat = render_loupe_frame(&flat, &flat, false, None, &cfg);

        // Edge pixel at (3,3) should be tinted green (G > R and G > B).
        let px = out_sharp.get_pixel(3, 3);
        assert!(px[1] > px[0] && px[1] > px[2]);
        // Flat image stays completely unchanged.
        assert_eq!(*out_flat.get_pixel(16, 16), Rgba([128, 128, 128, 255]));
    }

    #[test]
    fn face_mesh_colors_eyes_by_ear_threshold() {
        let bg = solid_img(100, 100, 20, 20, 20);
        let mesh = sample_face_mesh(0.12, 0.29); // left closed, right open
        let cfg = LoupeVizConfig {
            face_mesh_enabled: true,
            ..Default::default()
        };

        let out = render_loupe_frame(&bg, &bg, false, Some(&mesh), &cfg);

        // Top border of left eye bbox (x=30, y=20) should be red.
        let left_px = out.get_pixel(30, 20);
        assert!(left_px[0] > left_px[1] && left_px[0] > 180);

        // Top border of right eye bbox (x=66, y=20) should be green.
        let right_px = out.get_pixel(66, 20);
        assert!(right_px[1] > right_px[0] && right_px[1] > 180);
    }

    #[test]
    fn face_mesh_unexpected_count_draws_dots_only_no_spiderweb() {
        let bg = solid_img(100, 100, 10, 10, 10);
        let mesh = EyeLandmarksResult {
            face_detected: true,
            landmarks_norm: vec![[0.10, 0.50], [0.90, 0.50]],
            face_bbox_norm: None,
            left_eye_bbox_norm: None,
            right_eye_bbox_norm: None,
            left_eye_bbox: None,
            right_eye_bbox: None,
            left_ear: Some(0.3),
            right_ear: Some(0.3),
            mean_ear: Some(0.3),
        };
        let cfg = LoupeVizConfig {
            face_mesh_enabled: true,
            ..Default::default()
        };
        let out = render_loupe_frame(&bg, &bg, false, Some(&mesh), &cfg);
        // Endpoints have 1px dots.
        assert!(out.get_pixel(10, 50)[0] > 20);
        assert!(out.get_pixel(90, 50)[0] > 20);
        // Midpoint between them stays untouched (no connecting line).
        assert_eq!(*out.get_pixel(50, 50), Rgba([10, 10, 10, 255]));
    }

    #[test]
    fn face_mesh_mock_65_and_mediapipe_468_render_contours() {
        let bg = solid_img(120, 120, 10, 10, 10);
        let cfg = LoupeVizConfig {
            face_mesh_enabled: true,
            ..Default::default()
        };

        // 65-point mock layout
        let mut pts65 = Vec::with_capacity(65);
        for i in 0..65 {
            let a = (i as f32 / 65.0) * std::f32::consts::TAU;
            pts65.push([0.5 + 0.25 * a.cos(), 0.5 + 0.25 * a.sin()]);
        }
        let mesh65 = EyeLandmarksResult {
            face_detected: true,
            landmarks_norm: pts65,
            ..Default::default()
        };
        let out65 = render_loupe_frame(&bg, &bg, false, Some(&mesh65), &cfg);
        let drawn65 = out65.as_raw().chunks_exact(4).filter(|p| p[0] > 20).count();
        assert!(drawn65 > 65);

        // 468-point MediaPipe layout
        let mut pts468 = vec![[0.5, 0.5]; 468];
        for (i, &idx) in MP_FACE_OVAL.iter().enumerate() {
            let a = (i as f32 / MP_FACE_OVAL.len() as f32) * std::f32::consts::TAU;
            pts468[idx] = [0.5 + 0.30 * a.cos(), 0.5 + 0.35 * a.sin()];
        }
        let mesh468 = EyeLandmarksResult {
            face_detected: true,
            landmarks_norm: pts468,
            ..Default::default()
        };
        let out468 = render_loupe_frame(&bg, &bg, false, Some(&mesh468), &cfg);
        let drawn468 = out468.as_raw().chunks_exact(4).filter(|p| p[0] > 20).count();
        assert!(drawn468 > MP_FACE_OVAL.len());
    }

    #[test]
    fn composition_guides_draw_expected_lines() {
        let bg = solid_img(90, 90, 10, 10, 10);
        for mode in [
            GuideMode::RuleOfThirds,
            GuideMode::GoldenRatio,
            GuideMode::CenterCross,
            GuideMode::Diagonals,
        ] {
            let cfg = LoupeVizConfig {
                guide_mode: mode,
                ..Default::default()
            };
            let out = render_loupe_frame(&bg, &bg, false, None, &cfg);
            let changed = out
                .as_raw()
                .chunks_exact(4)
                .filter(|p| p[0] > 20)
                .count();
            assert!(changed > 80, "guide {:?} should draw visible lines", mode);
        }
        assert_eq!(GuideMode::Off.next(), GuideMode::RuleOfThirds);
        assert_eq!(GuideMode::Diagonals.next(), GuideMode::Off);
    }

    #[test]
    fn histogram_reports_accurate_clip_percentages() {
        let mut img = RgbaImage::new(100, 1);
        for x in 0..10 {
            img.put_pixel(x, 0, Rgba([0, 0, 0, 255]));
        }
        for x in 10..80 {
            img.put_pixel(x, 0, Rgba([128, 128, 128, 255]));
        }
        for x in 80..100 {
            img.put_pixel(x, 0, Rgba([255, 255, 255, 255]));
        }

        let (hist_l, stats) = render_histogram(&img, HistogramMode::Luma, 160, 64, 250, 5);
        assert_eq!(hist_l.dimensions(), (160, 64));
        assert!((stats.shadow_clip_pct - 10.0).abs() < 0.01);
        assert!((stats.highlight_clip_pct - 20.0).abs() < 0.01);

        let (hist_rgb, _) = render_histogram(&img, HistogramMode::Rgb, 160, 64, 250, 5);
        assert_eq!(hist_rgb.dimensions(), (160, 64));
    }

    #[test]
    fn waveform_and_eye_pip_produce_expected_dimensions() {
        let img = checkerboard_img(120, 80, 10);
        let luma_wf = render_waveform(&img, WaveformMode::LumaWaveform, 180, 72);
        assert_eq!(luma_wf.dimensions(), (180, 72));

        let parade = render_waveform(&img, WaveformMode::RgbParade, 180, 72);
        assert_eq!(parade.dimensions(), (180, 72));

        // No face mesh -> None.
        assert!(render_eye_pip(&img, None, 160, 90).is_none());

        // Detected face -> cropped & resized PiP.
        let mesh = sample_face_mesh(0.28, 0.28);
        let pip = render_eye_pip(&img, Some(&mesh), 160, 90).expect("should render PiP");
        assert_eq!(pip.dimensions(), (160, 90));
    }
}
