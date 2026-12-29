//! Pure-Rust EXIF metadata extraction from RAW TIFF/JPEG/ISOBMFF containers via `kamadak-exif`.

use chrono::{DateTime, NaiveDateTime, Utc};
use culler_core::ExifMetadata;
use exif::{In, Reader, Tag, Value};
use image::DynamicImage;
use std::fs::File;
use std::io::{BufReader, Cursor};
use std::path::Path;
use std::time::UNIX_EPOCH;

/// Reads the EXIF Orientation tag (1..=8) from a file on disk (RAW or JPEG).
/// Returns `1` (normal / upright) if the tag is absent or unreadable.
pub fn read_exif_orientation(filepath: &Path) -> u16 {
    let Ok(file) = File::open(filepath) else {
        return 1;
    };
    let mut buf_reader = BufReader::new(file);
    read_orientation_from_reader(&mut buf_reader)
}

/// Reads the EXIF Orientation tag (1..=8) from an in-memory JPEG/RAW byte slice.
/// Returns `1` (normal / upright) if the tag is absent or unreadable.
pub fn read_exif_orientation_from_bytes(bytes: &[u8]) -> u16 {
    let mut cursor = Cursor::new(bytes);
    read_orientation_from_reader(&mut cursor)
}

fn read_orientation_from_reader<R: std::io::BufRead + std::io::Seek>(reader: &mut R) -> u16 {
    let Ok(exif) = Reader::new().read_from_container(reader) else {
        return 1;
    };
    let Some(field) = exif.get_field(Tag::Orientation, In::PRIMARY) else {
        return 1;
    };
    match field.value.get_uint(0) {
        Some(v) if (1..=8).contains(&v) => v as u16,
        _ => 1,
    }
}

/// Applies an EXIF Orientation transformation (1..=8) to a `DynamicImage` so that
/// the resulting pixel buffer is upright.
pub fn apply_exif_orientation(img: DynamicImage, orientation: u16) -> DynamicImage {
    match orientation {
        2 => img.fliph(),
        3 => img.rotate180(),
        4 => img.flipv(),
        5 => img.rotate90().fliph(),
        6 => img.rotate90(),
        7 => img.rotate270().fliph(),
        8 => img.rotate270(),
        _ => img,
    }
}

/// Extracts `(captured_at_unix_seconds, ExifMetadata)` from a camera RAW file, falling back
/// gracefully to the file's modification timestamp if `DateTimeOriginal` is absent.
pub fn extract_exif_metadata(filepath: &Path) -> (Option<f64>, ExifMetadata) {
    let mut meta = ExifMetadata::default();
    let mut captured_ts: Option<f64> = None;

    if let Ok(file) = File::open(filepath) {
        let mut buf_reader = BufReader::new(file);
        if let Ok(exif) = Reader::new().read_from_container(&mut buf_reader) {
            // Capture timestamp
            for tag in [Tag::DateTimeOriginal, Tag::DateTimeDigitized, Tag::DateTime] {
                if let Some(field) = exif.get_field(tag, In::PRIMARY) {
                    let s = field.display_value().to_string();
                    if let Some(ts) = parse_exif_datetime(&s) {
                        captured_ts = Some(ts);
                        break;
                    }
                }
            }

            // Focal length (mm)
            if let Some(field) = exif.get_field(Tag::FocalLength, In::PRIMARY) {
                if let Some(v) = value_to_f32(&field.value) {
                    meta.focal_length = Some((v * 100.0).round() / 100.0);
                }
            }

            // ISO speed
            for tag in [Tag::PhotographicSensitivity, Tag::StandardOutputSensitivity] {
                if let Some(field) = exif.get_field(tag, In::PRIMARY) {
                    if let Some(v) = value_to_u32(&field.value) {
                        meta.iso = Some(v);
                        break;
                    }
                }
            }

            // Shutter speed (e.g. "1/500" or "0.4")
            if let Some(field) = exif.get_field(Tag::ExposureTime, In::PRIMARY) {
                meta.shutter_speed = format_shutter_speed(&field.value);
            }

            // Aperture (f-number)
            if let Some(field) = exif.get_field(Tag::FNumber, In::PRIMARY) {
                if let Some(v) = value_to_f32(&field.value) {
                    meta.aperture = Some((v * 100.0).round() / 100.0);
                }
            }

            // Camera model
            if let Some(field) = exif.get_field(Tag::Model, In::PRIMARY) {
                let model = field
                    .display_value()
                    .to_string()
                    .trim_matches('"')
                    .trim()
                    .to_string();
                if !model.is_empty() {
                    meta.camera_model = Some(model);
                }
            }
        }
    }

    // Filesystem mtime fallback
    if captured_ts.is_none() {
        if let Ok(md) = std::fs::metadata(filepath) {
            if let Ok(modified) = md.modified() {
                if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                    captured_ts = Some(dur.as_secs_f64());
                }
            }
        }
    }

    if let Some(ts) = captured_ts {
        if let Some(dt) = DateTime::<Utc>::from_timestamp(ts as i64, 0) {
            meta.captured_at_iso = Some(dt.format("%Y-%m-%dT%H:%M:%S").to_string());
        }
    }

    (captured_ts, meta)
}

fn parse_exif_datetime(raw: &str) -> Option<f64> {
    let cleaned = raw.trim().trim_matches('"').trim_end_matches('\0');
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    ] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(cleaned, fmt) {
            return Some(ndt.and_utc().timestamp() as f64);
        }
    }
    None
}

fn value_to_f32(val: &Value) -> Option<f32> {
    match val {
        Value::Rational(v) if !v.is_empty() => {
            let r = v[0];
            if r.denom != 0 {
                Some(r.num as f32 / r.denom as f32)
            } else {
                None
            }
        }
        Value::SRational(v) if !v.is_empty() => {
            let r = v[0];
            if r.denom != 0 {
                Some(r.num as f32 / r.denom as f32)
            } else {
                None
            }
        }
        Value::Short(v) if !v.is_empty() => Some(v[0] as f32),
        Value::Long(v) if !v.is_empty() => Some(v[0] as f32),
        Value::Float(v) if !v.is_empty() => Some(v[0]),
        Value::Double(v) if !v.is_empty() => Some(v[0] as f32),
        _ => None,
    }
}

fn value_to_u32(val: &Value) -> Option<u32> {
    match val {
        Value::Short(v) if !v.is_empty() => Some(v[0] as u32),
        Value::Long(v) if !v.is_empty() => Some(v[0]),
        Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => Some(v[0].num / v[0].denom),
        _ => None,
    }
}

fn format_shutter_speed(val: &Value) -> Option<String> {
    match val {
        Value::Rational(v) if !v.is_empty() && v[0].denom != 0 => {
            let num = v[0].num;
            let den = v[0].denom;
            if num == 0 {
                return None;
            }
            if den >= num && den % num == 0 {
                Some(format!("1/{}", den / num))
            } else {
                let secs = num as f64 / den as f64;
                if secs < 1.0 {
                    Some(format!("1/{}", (1.0 / secs).round() as u32))
                } else {
                    Some(format!("{secs:.2}"))
                }
            }
        }
        _ => value_to_f32(val).map(|v| format!("{v:.3}")),
    }
}
