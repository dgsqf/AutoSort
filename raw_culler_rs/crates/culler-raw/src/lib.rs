//! Fast non-destructive RAW thumbnail extraction (dynamically linked LibRaw `unpack_thumb()`
//! with embedded JPEG stream fallback — zero RAW demosaicing) + EXIF reader (`kamadak-exif`)
//! + O(1) fast BLAKE2 file hashing.

pub mod exif_reader;
pub mod libraw_dyn;

use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use culler_core::{AppConfig, CullerError, Result};
use image::{codecs::jpeg::JpegEncoder, imageops::FilterType, DynamicImage, GenericImageView};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use tracing::debug;

pub use exif_reader::{
    apply_exif_orientation, extract_exif_metadata, read_exif_orientation,
    read_exif_orientation_from_bytes,
};
pub use libraw_dyn::LibRawDynamic;

/// Recursively (or shallowly) discovers supported camera RAW files across explicit files & folders.
pub fn discover_raw_inputs(
    explicit_files: &[PathBuf],
    folders: &[PathBuf],
    recursive: bool,
) -> Vec<PathBuf> {
    let mut found = Vec::new();

    for f in explicit_files {
        if f.is_file() && AppConfig::is_supported_raw_path(f) {
            if let Ok(canon) = std::fs::canonicalize(f) {
                found.push(canon);
            } else {
                found.push(f.clone());
            }
        }
    }

    for dir in folders {
        if dir.is_dir() {
            collect_dir_raws(dir, recursive, &mut found);
        }
    }

    found.sort();
    found.dedup();
    found
}

fn collect_dir_raws(dir: &Path, recursive: bool, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        if path.is_dir() {
            if recursive {
                collect_dir_raws(&path, true, out);
            }
        } else if path.is_file() && AppConfig::is_supported_raw_path(&path) {
            if let Ok(canon) = std::fs::canonicalize(&path) {
                out.push(canon);
            } else {
                out.push(path);
            }
        }
    }
}

/// Computes a fast 128-bit BLAKE2b hex fingerprint of a RAW file by combining its exact byte size
/// with up to three 64 KiB windows (head, midpoint, tail), avoiding multi-GB sequential reads.
pub fn compute_fast_file_hash(filepath: &Path, chunk_size: usize) -> Result<String> {
    let mut file = File::open(filepath)?;
    let size = file.metadata()?.len();
    let chunk_u64 = chunk_size.max(4096) as u64;

    let mut hasher = Blake2bVar::new(16).expect("valid 16-byte BLAKE2b output size");
    hasher.update(&size.to_le_bytes());

    if size <= chunk_u64 * 3 {
        let mut all = Vec::with_capacity(size as usize);
        file.read_to_end(&mut all)?;
        hasher.update(&all);
    } else {
        let mut buf = vec![0u8; chunk_u64 as usize];

        file.read_exact(&mut buf)?;
        hasher.update(&buf);

        let mid_offset = (size / 2).saturating_sub(chunk_u64 / 2);
        file.seek(SeekFrom::Start(mid_offset))?;
        file.read_exact(&mut buf)?;
        hasher.update(&buf);

        let tail_offset = size.saturating_sub(chunk_u64);
        file.seek(SeekFrom::Start(tail_offset))?;
        file.read_exact(&mut buf)?;
        hasher.update(&buf);
    }

    let mut digest = [0u8; 16];
    hasher
        .finalize_variable(&mut digest)
        .expect("16-byte digest buffer");
    Ok(hex::encode(digest))
}

/// Maps a cached thumbnail path (`{hash}.jpg`) to its companion high-resolution render path
/// (`{hash}_highres.jpg`) in the same directory.
pub fn highres_cache_path(thumb_path: &Path) -> PathBuf {
    let stem = thumb_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("preview");
    let file_name = if stem.ends_with("_highres") {
        format!("{stem}.jpg")
    } else {
        format!("{stem}_highres.jpg")
    };
    match thumb_path.parent() {
        Some(parent) => parent.join(file_name),
        None => PathBuf::from(file_name),
    }
}

/// Renders a high-resolution JPEG for AI & scoring pipelines.
///
/// 1. Attempts full sensor demosaicing via dynamically linked LibRaw (`libraw_unpack` ->
///    `libraw_dcraw_process` -> `libraw_dcraw_make_mem_image`), oriented by RAW EXIF and
///    written at JPEG quality 95 (downscaled only if `max_dim > 0 && longest > max_dim`).
/// 2. Falls back to the largest embedded camera JPEG preview via
///    `extract_raw_thumbnail_with_quality(..., 95)` without downscaling when `max_dim == 0`.
pub fn extract_raw_highres_render(
    raw_path: &Path,
    dest_jpeg_path: &Path,
    max_dim: u32,
) -> Result<PathBuf> {
    if let Some(parent) = dest_jpeg_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let raw_orientation = read_exif_orientation(raw_path);

    // 1. Dynamically linked LibRaw full sensor demosaic
    if let Some((width, height, rgb_bytes)) = LibRawDynamic::global().and_then(|lr| {
        match lr.render_demosaiced_rgb(raw_path) {
            Ok(data) => Some(data),
            Err(e) => {
                debug!(
                    "Dynamic LibRaw demosaic fallback on {}: {}",
                    raw_path.display(),
                    e
                );
                None
            }
        }
    }) {
        if let Some(rgb) = image::RgbImage::from_raw(width, height, rgb_bytes) {
            let dyn_img = DynamicImage::ImageRgb8(rgb);
            let oriented = orient_preview_image(dyn_img, None, raw_orientation);
            write_resized_jpeg_quality(&oriented, dest_jpeg_path, max_dim, 95)?;
            return Ok(dest_jpeg_path.to_path_buf());
        }
    }

    // 2. Fallback to full-res embedded camera JPEG preview at quality 95
    extract_raw_thumbnail_with_quality(raw_path, dest_jpeg_path, max_dim, 95)
}

/// Extracts the embedded JPEG preview from a RAW file without demosaicing, optionally resizes
/// to `max_dim` (longest edge) for fast disk caching & UI rendering, and writes to `dest_jpeg_path`.
///
/// Order of extraction backends:
/// 1. Dynamically linked LibRaw C API (`libraw_unpack_thumb` + `libraw_dcraw_make_mem_thumb`) — LGPL compliant.
/// 2. Optional `libraw-rs` crate when compiled with `--features libraw-rs-static`.
/// 3. Zero-demosaic embedded JPEG SOI/EOI container scanner (supports `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.DNG`, `.RAF`, `.ORF`, `.RW2`, or direct JPEG test fixtures).
pub fn extract_raw_thumbnail(
    raw_path: &Path,
    dest_jpeg_path: &Path,
    max_dim: u32,
) -> Result<PathBuf> {
    extract_raw_thumbnail_with_quality(raw_path, dest_jpeg_path, max_dim, 92)
}

fn extract_raw_thumbnail_with_quality(
    raw_path: &Path,
    dest_jpeg_path: &Path,
    max_dim: u32,
    quality: u8,
) -> Result<PathBuf> {
    if let Some(parent) = dest_jpeg_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let raw_orientation = read_exif_orientation(raw_path);

    // 1. Dynamically linked LibRaw (`unpack_thumb`)
    if let Some(libraw) = LibRawDynamic::global() {
        match libraw.extract_thumbnail_bytes(raw_path) {
            Ok(libraw_dyn::ExtractedThumb::Jpeg(jpeg_bytes)) => {
                if let Ok(img) = image::load_from_memory(&jpeg_bytes) {
                    let oriented = orient_preview_image(img, Some(&jpeg_bytes), raw_orientation);
                    write_resized_jpeg_quality(&oriented, dest_jpeg_path, max_dim, quality)?;
                    return Ok(dest_jpeg_path.to_path_buf());
                }
            }
            Ok(libraw_dyn::ExtractedThumb::RgbBitmap {
                width,
                height,
                rgb_bytes,
            }) => {
                if let Some(rgb) = image::RgbImage::from_raw(width, height, rgb_bytes) {
                    let dyn_img = DynamicImage::ImageRgb8(rgb);
                    let oriented = orient_preview_image(dyn_img, None, raw_orientation);
                    write_resized_jpeg_quality(&oriented, dest_jpeg_path, max_dim, quality)?;
                    return Ok(dest_jpeg_path.to_path_buf());
                }
            }
            Err(e) => {
                debug!(
                    "Dynamic LibRaw unpack_thumb fallback on {}: {}",
                    raw_path.display(),
                    e
                );
            }
        }
    }

    // 2. Embedded JPEG preview scanner (zero demosaicing, pure Rust)
    let raw_bytes = std::fs::read(raw_path).map_err(|e| CullerError::RawExtraction {
        path: raw_path.to_path_buf(),
        reason: e.to_string(),
    })?;

    if raw_bytes.len() < 32 {
        return Err(CullerError::RawExtraction {
            path: raw_path.to_path_buf(),
            reason: "RAW file is truncated or empty (< 32 bytes)".into(),
        });
    }

    if let Some((img, jpeg_slice)) = extract_largest_embedded_jpeg_with_slice(&raw_bytes) {
        let oriented = orient_preview_image(img, Some(jpeg_slice), raw_orientation);
        write_resized_jpeg_quality(&oriented, dest_jpeg_path, max_dim, quality)?;
        return Ok(dest_jpeg_path.to_path_buf());
    }

    // 3. Direct image decode fallback (e.g. uncompressed TIFF-based DNG preview)
    if let Ok(img) = image::load_from_memory(&raw_bytes) {
        let oriented = orient_preview_image(img, Some(&raw_bytes), raw_orientation);
        write_resized_jpeg_quality(&oriented, dest_jpeg_path, max_dim, quality)?;
        return Ok(dest_jpeg_path.to_path_buf());
    }

    Err(CullerError::RawExtraction {
        path: raw_path.to_path_buf(),
        reason: "Unable to unpack embedded JPEG thumbnail via LibRaw or container scan".into(),
    })
}

/// Applies the correct EXIF orientation to a decoded preview while avoiding double-rotation.
///
/// If the embedded JPEG stream carries an explicit non-normal Orientation tag (2..=8), that tag
/// is applied directly. Otherwise, if the RAW container specifies Orientation (2..=8), we apply
/// it—except we skip 90°/270° transforms (5..=8) if the decoded preview is already portrait
/// (`height > width`), which prevents rotating an already-upright camera preview sideways.
fn orient_preview_image(
    img: DynamicImage,
    embedded_jpeg_bytes: Option<&[u8]>,
    raw_orientation: u16,
) -> DynamicImage {
    if let Some(bytes) = embedded_jpeg_bytes {
        let jpeg_orientation = read_exif_orientation_from_bytes(bytes);
        if jpeg_orientation != 1 {
            return apply_exif_orientation(img, jpeg_orientation);
        }
    }

    if raw_orientation != 1 {
        let (w, h) = img.dimensions();
        let swaps_axes = matches!(raw_orientation, 5..=8);
        if swaps_axes && h > w {
            return img;
        }
        return apply_exif_orientation(img, raw_orientation);
    }

    img
}

fn write_resized_jpeg_quality(
    img: &DynamicImage,
    dest_jpeg_path: &Path,
    max_dim: u32,
    quality: u8,
) -> Result<()> {
    let (w, h) = img.dimensions();
    let longest = w.max(h);
    let target_img = if max_dim > 0 && longest > max_dim {
        img.resize(max_dim, max_dim, FilterType::Triangle)
    } else {
        img.clone()
    };

    let rgb = target_img.to_rgb8();
    let mut out_file = File::create(dest_jpeg_path)?;
    let mut encoder = JpegEncoder::new_with_quality(&mut out_file, quality);
    encoder
        .encode(
            rgb.as_raw(),
            rgb.width(),
            rgb.height(),
            image::ExtendedColorType::Rgb8,
        )
        .map_err(|e| CullerError::RawExtraction {
            path: dest_jpeg_path.to_path_buf(),
            reason: e.to_string(),
        })?;
    Ok(())
}

/// Scans a RAW container byte slice for embedded JPEG streams (`FF D8 FF ... FF D9`)
/// and decodes the largest valid preview (`>= 32x32`), handling nested EXIF thumbnails cleanly.
fn extract_largest_embedded_jpeg_with_slice(raw_bytes: &[u8]) -> Option<(DynamicImage, &[u8])> {
    let mut soi_positions = Vec::new();
    let mut i = 0usize;
    while i + 3 < raw_bytes.len() {
        // Valid JPEG SOI followed by a standard JPEG marker (FFE0/FFE1/FFDB/FFC0/FFC4/FFFE)
        if raw_bytes[i] == 0xFF
            && raw_bytes[i + 1] == 0xD8
            && raw_bytes[i + 2] == 0xFF
            && matches!(
                raw_bytes[i + 3],
                0xDB | 0xE0 | 0xE1 | 0xE2 | 0xEC | 0xED | 0xEE | 0xC0 | 0xC2 | 0xC4 | 0xFE
            )
        {
            soi_positions.push(i);
            i += 4;
        } else {
            i += 1;
        }
    }

    if soi_positions.is_empty() {
        return None;
    }

    let mut eoi_positions = Vec::new();
    let mut j = 2usize;
    while j + 1 < raw_bytes.len() {
        if raw_bytes[j] == 0xFF && raw_bytes[j + 1] == 0xD9 {
            eoi_positions.push(j + 2);
            j += 2;
        } else {
            j += 1;
        }
    }

    // Evaluate candidate slices prioritizing larger byte spans first so full-size camera previews
    // (typically 1616x1080 or 2048x1365 inside Sony ARW / Canon CR3 / Nikon NEF) win immediately.
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    for &start in &soi_positions {
        // Check up to 6 EOI markers after `start` (skipping inner EXIF thumbnail EOI if present)
        let mut count = 0usize;
        for &end in eoi_positions.iter().filter(|&&e| e > start + 128) {
            let span = end - start;
            if span <= 25 * 1024 * 1024 {
                candidates.push((start, end));
                count += 1;
                if count >= 6 {
                    break;
                }
            }
        }
    }

    candidates.sort_by_key(|&(s, e)| std::cmp::Reverse(e - s));

    let mut best_img: Option<(u64, DynamicImage, &[u8])> = None;
    for (start, end) in candidates.into_iter().take(24) {
        if let Some((best_area, _, _)) = &best_img {
            // Heuristic early exit if already found a large >= 640px preview
            if *best_area >= 640 * 480 && (end - start) < 64 * 1024 {
                break;
            }
        }
        let slice = &raw_bytes[start..end];
        if let Ok(decoded) = image::load_from_memory_with_format(slice, image::ImageFormat::Jpeg) {
            let (w, h) = decoded.dimensions();
            if w >= 32 && h >= 32 {
                let area = (w as u64) * (h as u64);
                if best_img.as_ref().map(|(a, _, _)| area > *a).unwrap_or(true) {
                    best_img = Some((area, decoded, slice));
                    if area >= 1024 * 680 {
                        break;
                    }
                }
            }
        }
    }

    best_img.map(|(_, img, slice)| (img, slice))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use tempfile::tempdir;

    #[test]
    fn test_fast_file_hash_and_embedded_jpeg_extraction() {
        let dir = tempdir().unwrap();
        let fake_raw = dir.path().join("DSC_0001.ARW");

        // Build a synthetic RAW container with TIFF header + embedded 320x240 JPEG preview
        let mut img = RgbImage::new(320, 240);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x % 255) as u8, (y % 255) as u8, 128]);
        }
        let mut jpeg_buf = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_buf, 90)
            .encode(
                img.as_raw(),
                320,
                240,
                image::ExtendedColorType::Rgb8,
            )
            .unwrap();

        let mut container = vec![0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00];
        container.extend_from_slice(&[0u8; 512]);
        container.extend_from_slice(&jpeg_buf);
        container.extend_from_slice(&[0xAA; 1024]);
        std::fs::write(&fake_raw, &container).unwrap();

        let h1 = compute_fast_file_hash(&fake_raw, 65536).unwrap();
        let h2 = compute_fast_file_hash(&fake_raw, 65536).unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 32);

        let out_thumb = dir.path().join("thumb.jpg");
        extract_raw_thumbnail(&fake_raw, &out_thumb, 256).unwrap();
        let decoded = image::open(&out_thumb).unwrap();
        assert_eq!(decoded.width(), 256);
    }

    #[test]
    fn test_apply_exif_orientation_all_tags() {
        // 4x2 asymmetric image with distinct corner pixels
        let mut img = RgbImage::new(4, 2);
        img.put_pixel(0, 0, Rgb([255, 0, 0])); // top-left = red
        img.put_pixel(3, 0, Rgb([0, 255, 0])); // top-right = green
        img.put_pixel(0, 1, Rgb([0, 0, 255])); // bottom-left = blue
        img.put_pixel(3, 1, Rgb([255, 255, 0])); // bottom-right = yellow
        let dyn_img = DynamicImage::ImageRgb8(img);

        assert_eq!(apply_exif_orientation(dyn_img.clone(), 1).dimensions(), (4, 2));
        assert_eq!(apply_exif_orientation(dyn_img.clone(), 2).dimensions(), (4, 2));
        assert_eq!(apply_exif_orientation(dyn_img.clone(), 3).dimensions(), (4, 2));
        assert_eq!(apply_exif_orientation(dyn_img.clone(), 4).dimensions(), (4, 2));

        let o5 = apply_exif_orientation(dyn_img.clone(), 5).to_rgb8();
        assert_eq!(o5.dimensions(), (2, 4));
        assert_eq!(*o5.get_pixel(0, 0), Rgb([255, 0, 0])); // transpose: (0,0)->(0,0)
        assert_eq!(*o5.get_pixel(1, 0), Rgb([0, 0, 255])); // transpose: (0,1)->(1,0)

        let o6 = apply_exif_orientation(dyn_img.clone(), 6).to_rgb8();
        assert_eq!(o6.dimensions(), (2, 4));
        assert_eq!(*o6.get_pixel(1, 0), Rgb([255, 0, 0])); // 90 CW: (0,0)->(1,0)
        assert_eq!(*o6.get_pixel(0, 0), Rgb([0, 0, 255])); // 90 CW: (0,1)->(0,0)

        let o7 = apply_exif_orientation(dyn_img.clone(), 7).to_rgb8();
        assert_eq!(o7.dimensions(), (2, 4));
        assert_eq!(*o7.get_pixel(0, 0), Rgb([255, 255, 0])); // transverse: (3,1)->(0,0)

        let o8 = apply_exif_orientation(dyn_img, 8).to_rgb8();
        assert_eq!(o8.dimensions(), (2, 4));
        assert_eq!(*o8.get_pixel(0, 3), Rgb([255, 0, 0])); // 270 CW: (0,0)->(0,3)
    }

    #[test]
    fn test_orient_preview_avoids_double_rotation() {
        // Already portrait preview (100x200) with RAW tag 6 must NOT rotate back to landscape
        let portrait = DynamicImage::ImageRgb8(RgbImage::new(100, 200));
        let res = orient_preview_image(portrait, None, 6);
        assert_eq!(res.dimensions(), (100, 200));

        // Landscape preview (200x100) with RAW tag 6 MUST rotate to portrait (100x200)
        let landscape = DynamicImage::ImageRgb8(RgbImage::new(200, 100));
        let res = orient_preview_image(landscape, None, 6);
        assert_eq!(res.dimensions(), (100, 200));
    }

    #[test]
    fn test_extract_raw_thumbnail_applies_tiff_orientation_6() {
        let dir = tempdir().unwrap();
        let fake_raw = dir.path().join("DSC02077.ARW");

        // Build a landscape 320x240 embedded JPEG preview
        let img = RgbImage::from_pixel(320, 240, Rgb([100, 150, 200]));
        let mut jpeg_buf = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_buf, 90)
            .encode(img.as_raw(), 320, 240, image::ExtendedColorType::Rgb8)
            .unwrap();

        // Little-endian TIFF header + IFD0 with 1 entry: Orientation (0x0112) = 6 (SHORT)
        let mut container = vec![
            0x49, 0x49, // "II" little-endian
            0x2A, 0x00, // TIFF magic 42
            0x08, 0x00, 0x00, 0x00, // IFD0 offset = 8
            0x01, 0x00, // 1 IFD entry
            0x12, 0x01, // Tag = 0x0112 (Orientation)
            0x03, 0x00, // Type = SHORT
            0x01, 0x00, 0x00, 0x00, // Count = 1
            0x06, 0x00, 0x00, 0x00, // Value = 6 (Rotate 90 CW)
            0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
        ];
        container.extend_from_slice(&[0u8; 256]);
        container.extend_from_slice(&jpeg_buf);
        std::fs::write(&fake_raw, &container).unwrap();

        assert_eq!(read_exif_orientation(&fake_raw), 6);

        let out_thumb = dir.path().join("thumb_oriented.jpg");
        extract_raw_thumbnail(&fake_raw, &out_thumb, 256).unwrap();
        let decoded = image::open(&out_thumb).unwrap();
        // Original 320x240 rotated 90 CW -> 240x320, resized to max_dim=256 -> 192x256
        assert!(
            decoded.height() > decoded.width(),
            "expected portrait output, got {}x{}",
            decoded.width(),
            decoded.height()
        );
        assert_eq!(decoded.height(), 256);
    }

    #[test]
    fn test_highres_cache_path() {
        let thumb = Path::new("/tmp/cache/abc123.jpg");
        assert_eq!(
            highres_cache_path(thumb),
            PathBuf::from("/tmp/cache/abc123_highres.jpg")
        );

        let already = Path::new("/tmp/cache/abc123_highres.jpg");
        assert_eq!(
            highres_cache_path(already),
            PathBuf::from("/tmp/cache/abc123_highres.jpg")
        );
    }

    #[test]
    fn test_extract_raw_highres_render_fallback() {
        let dir = tempdir().unwrap();
        let fake_raw = dir.path().join("DSC_0042.ARW");

        // Synthetic container with TIFF header + embedded 480x320 JPEG preview
        let mut img = RgbImage::new(480, 320);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = Rgb([(x % 255) as u8, (y % 255) as u8, 200]);
        }
        let mut jpeg_buf = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_buf, 95)
            .encode(img.as_raw(), 480, 320, image::ExtendedColorType::Rgb8)
            .unwrap();

        let mut container = vec![0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00];
        container.extend_from_slice(&[0u8; 256]);
        container.extend_from_slice(&jpeg_buf);
        std::fs::write(&fake_raw, &container).unwrap();

        let thumb_path = dir.path().join("deadbeef.jpg");
        let highres_dest = highres_cache_path(&thumb_path);
        assert_eq!(highres_dest, dir.path().join("deadbeef_highres.jpg"));

        // max_dim = 0 preserves full embedded preview dimensions via fallback
        extract_raw_highres_render(&fake_raw, &highres_dest, 0).unwrap();
        let full = image::open(&highres_dest).unwrap();
        assert_eq!(full.dimensions(), (480, 320));

        // max_dim > 0 downscales when longest edge exceeds max_dim
        let highres_capped = dir.path().join("deadbeef_capped_highres.jpg");
        extract_raw_highres_render(&fake_raw, &highres_capped, 300).unwrap();
        let capped = image::open(&highres_capped).unwrap();
        assert_eq!(capped.dimensions(), (300, 200));
    }
}
