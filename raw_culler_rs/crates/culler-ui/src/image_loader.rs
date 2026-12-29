//! Thread-safe RGBA8 thumbnail cache converting disk-cached JPEG thumbnails into `slint::Image`.

use image::{imageops::FilterType, GenericImageView};
use slint::{Image as SlintImage, Rgba8Pixel, SharedPixelBuffer};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub struct ThumbnailMemoryCache {
    entries: Arc<Mutex<HashMap<(String, u32), Option<SharedPixelBuffer<Rgba8Pixel>>>>>,
}

impl ThumbnailMemoryCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads `thumb_path` (downscaled to `max_dim` longest edge) into a `slint::Image`,
    /// returning `(SlintImage, has_image)`.
    pub fn load_slint_image(&self, thumb_path: Option<&str>, max_dim: u32) -> (SlintImage, bool) {
        let Some(path_str) = thumb_path.filter(|s| !s.is_empty()) else {
            return (SlintImage::default(), false);
        };

        let key = (path_str.to_string(), max_dim);
        if let Ok(guard) = self.entries.lock() {
            if let Some(cached) = guard.get(&key) {
                return match cached {
                    Some(buf) => (SlintImage::from_rgba8(buf.clone()), true),
                    None => (SlintImage::default(), false),
                };
            }
        }

        let decoded = decode_rgba_buffer(Path::new(path_str), max_dim);
        if let Ok(mut guard) = self.entries.lock() {
            // Cap in-memory cache at 512 thumbnails to keep UI RAM footprint predictable
            if guard.len() >= 512 {
                guard.clear();
            }
            guard.insert(key, decoded.clone());
        }

        match decoded {
            Some(buf) => (SlintImage::from_rgba8(buf), true),
            None => (SlintImage::default(), false),
        }
    }
}

fn decode_rgba_buffer(path: &Path, max_dim: u32) -> Option<SharedPixelBuffer<Rgba8Pixel>> {
    if !path.is_file() {
        return None;
    }
    let orientation = culler_raw::read_exif_orientation(path);
    let img = culler_raw::apply_exif_orientation(image::open(path).ok()?, orientation);
    let (w, h) = img.dimensions();
    let resized = if max_dim > 0 && w.max(h) > max_dim {
        img.resize(max_dim, max_dim, FilterType::Triangle)
    } else {
        img
    };
    let rgba = resized.to_rgba8();
    Some(SharedPixelBuffer::<Rgba8Pixel>::clone_from_slice(
        rgba.as_raw(),
        rgba.width(),
        rgba.height(),
    ))
}
