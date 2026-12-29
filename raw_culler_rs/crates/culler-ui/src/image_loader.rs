//! Thread-safe RGBA8 thumbnail cache converting disk-cached JPEG thumbnails into `slint::Image`.

use image::{imageops::FilterType, GenericImageView};
use slint::{Image as SlintImage, Rgba8Pixel, SharedPixelBuffer};
use std::collections::{HashMap, VecDeque};
use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tracing::warn;

/// Maximum number of decoded RGBA8 buffers held in memory at once.
pub const DEFAULT_CACHE_CAPACITY: usize = 512;

/// Maximum total RGBA8 pixel bytes held in the in-memory image cache (256 MB).
/// Prevents multi-GB OOM spikes when caching high-resolution 2400px Loupe buffers.
pub const DEFAULT_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;

/// Default longest-edge resolution for on-demand high-res Loupe embedded JPEG previews.
pub const LOUPE_HIGHRES_MAX_DIM: u32 = 2400;

struct LruEntry<V> {
    value: V,
    bytes: usize,
    ts: u64,
}

/// Bounded LRU cache backed by a `HashMap` and an amortized-O(1) access-order queue,
/// enforcing both an entry-count cap and an optional total byte budget.
struct LruCache<K, V> {
    capacity: usize,
    max_bytes: usize,
    current_bytes: usize,
    tick: u64,
    map: HashMap<K, LruEntry<V>>,
    order: VecDeque<(K, u64)>,
}

impl<K, V> LruCache<K, V>
where
    K: Eq + Hash + Clone,
{
    fn new(capacity: usize) -> Self {
        Self::with_limits(capacity, usize::MAX)
    }

    fn with_limits(capacity: usize, max_bytes: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            max_bytes: max_bytes.max(1),
            current_bytes: 0,
            tick: 0,
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    /// Returns a cloned value for `key` and promotes it as most-recently-used on hit.
    fn get(&mut self, key: &K) -> Option<V>
    where
        V: Clone,
    {
        let ts = self.next_tick();
        let val = {
            let entry = self.map.get_mut(key)?;
            entry.ts = ts;
            entry.value.clone()
        };
        self.order.push_back((key.clone(), ts));
        self.compact_order_if_needed();
        Some(val)
    }

    /// Inserts `key -> value` with byte cost `bytes`, evicting least-recently-used entries
    /// until both count and byte budgets are satisfied.
    fn insert(&mut self, key: K, value: V) {
        self.insert_with_bytes(key, value, 0);
    }

    fn insert_with_bytes(&mut self, key: K, value: V, bytes: usize) {
        let ts = self.next_tick();
        if let Some(existing) = self.map.get_mut(&key) {
            self.current_bytes = self.current_bytes.saturating_sub(existing.bytes);
            self.current_bytes = self.current_bytes.saturating_add(bytes);
            *existing = LruEntry { value, bytes, ts };
            self.order.push_back((key, ts));
        } else {
            self.map.insert(
                key.clone(),
                LruEntry {
                    value,
                    bytes,
                    ts,
                },
            );
            self.current_bytes = self.current_bytes.saturating_add(bytes);
            self.order.push_back((key, ts));
        }

        while self.map.len() > 1
            && (self.map.len() > self.capacity || self.current_bytes > self.max_bytes)
        {
            if !self.evict_lru() {
                break;
            }
        }
        self.compact_order_if_needed();
    }

    fn evict_lru(&mut self) -> bool {
        while let Some((candidate_key, candidate_ts)) = self.order.pop_front() {
            let is_live = self
                .map
                .get(&candidate_key)
                .map(|e| e.ts == candidate_ts)
                .unwrap_or(false);
            if is_live {
                if let Some(removed) = self.map.remove(&candidate_key) {
                    self.current_bytes = self.current_bytes.saturating_sub(removed.bytes);
                }
                return true;
            }
        }
        false
    }

    fn compact_order_if_needed(&mut self) {
        let limit = self.map.len().saturating_mul(4).max(64);
        if self.order.len() > limit {
            let mut live: Vec<(K, u64)> = self
                .map
                .iter()
                .map(|(k, e)| (k.clone(), e.ts))
                .collect();
            live.sort_by_key(|(_, ts)| *ts);
            self.order = VecDeque::from(live);
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }
}

type CacheKey = (String, u32);
type CacheValue = Option<SharedPixelBuffer<Rgba8Pixel>>;

#[inline]
fn cache_value_bytes(val: &CacheValue) -> usize {
    val.as_ref().map(|b| b.as_bytes().len()).unwrap_or(0)
}

#[derive(Clone)]
pub struct ThumbnailMemoryCache {
    entries: Arc<Mutex<LruCache<CacheKey, CacheValue>>>,
}

impl Default for ThumbnailMemoryCache {
    fn default() -> Self {
        Self::with_limits(DEFAULT_CACHE_CAPACITY, DEFAULT_CACHE_MAX_BYTES)
    }
}

impl ThumbnailMemoryCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_limits(capacity, DEFAULT_CACHE_MAX_BYTES)
    }

    pub fn with_limits(capacity: usize, max_bytes: usize) -> Self {
        Self {
            entries: Arc::new(Mutex::new(LruCache::with_limits(capacity, max_bytes))),
        }
    }

    /// Loads `thumb_path` (downscaled to `max_dim` longest edge) into a `slint::Image`,
    /// returning `(SlintImage, has_image)`.
    pub fn load_slint_image(&self, thumb_path: Option<&str>, max_dim: u32) -> (SlintImage, bool) {
        let Some(path_str) = thumb_path.filter(|s| !s.is_empty()) else {
            return (SlintImage::default(), false);
        };

        let key = (path_str.to_string(), max_dim);
        if let Ok(mut guard) = self.entries.lock() {
            if let Some(cached) = guard.get(&key) {
                return match cached {
                    Some(buf) => (SlintImage::from_rgba8(buf), true),
                    None => (SlintImage::default(), false),
                };
            }
        }

        let decoded = decode_rgba_buffer(Path::new(path_str), max_dim);
        let entry_bytes = cache_value_bytes(&decoded);
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert_with_bytes(key, decoded.clone(), entry_bytes);
        }

        match decoded {
            Some(buf) => (SlintImage::from_rgba8(buf), true),
            None => (SlintImage::default(), false),
        }
    }

    /// Extracts (if not already present on disk at `cache_path`) and decodes a high-resolution
    /// embedded JPEG preview from `raw_path` without demosaicing, caching the resulting RGBA8
    /// buffer in memory under `(cache_path, max_dim)`.
    ///
    /// Pass `max_dim = LOUPE_HIGHRES_MAX_DIM` (2400) or `0` for the full embedded preview size.
    /// Returns a `Send` `SharedPixelBuffer<Rgba8Pixel>` suitable for background threads.
    pub fn load_highres_preview_buffer(
        &self,
        raw_path: &Path,
        cache_path: &Path,
        max_dim: u32,
    ) -> Option<SharedPixelBuffer<Rgba8Pixel>> {
        let key = (cache_path.to_string_lossy().into_owned(), max_dim);
        if let Ok(mut guard) = self.entries.lock() {
            if let Some(Some(buf)) = guard.get(&key) {
                return Some(buf);
            }
        }

        let needs_extract = !cache_path.is_file()
            || cache_path
                .metadata()
                .map(|m| m.len() == 0)
                .unwrap_or(true);

        if needs_extract {
            if let Err(e) = culler_raw::extract_raw_thumbnail(raw_path, cache_path, max_dim) {
                warn!(
                    "Failed to extract high-res Loupe preview for {}: {}",
                    raw_path.display(),
                    e
                );
                return None;
            }
        }

        let decoded = decode_rgba_buffer(cache_path, max_dim)?;
        let entry_bytes = decoded.as_bytes().len();
        if let Ok(mut guard) = self.entries.lock() {
            guard.insert_with_bytes(key, Some(decoded.clone()), entry_bytes);
        }
        Some(decoded)
    }

    /// UI-thread convenience wrapper around [`Self::load_highres_preview_buffer`] returning
    /// `(SlintImage, has_image)`.
    #[allow(dead_code)]
    pub fn load_highres_preview_image(
        &self,
        raw_path: &Path,
        cache_path: &Path,
        max_dim: u32,
    ) -> (SlintImage, bool) {
        match self.load_highres_preview_buffer(raw_path, cache_path, max_dim) {
            Some(buf) => (SlintImage::from_rgba8(buf), true),
            None => (SlintImage::default(), false),
        }
    }
}

fn decode_rgba_buffer(path: &Path, max_dim: u32) -> Option<SharedPixelBuffer<Rgba8Pixel>> {
    if !path.is_file() {
        return None;
    }
    let img = image::open(path).ok()?;
    let already_oriented = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(|n| n.ends_with("_highres.jpg") || n.ends_with("_graded.jpg"))
        .unwrap_or(false);
    let img = if already_oriented {
        img
    } else {
        let orientation = culler_raw::read_exif_orientation(path);
        culler_raw::apply_exif_orientation(img, orientation)
    };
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

#[cfg(test)]
mod tests {
    use super::*;
    use image::{codecs::jpeg::JpegEncoder, Rgb, RgbImage};

    #[test]
    fn test_lru_cache_promotes_on_hit_and_evicts_oldest() {
        let mut cache: LruCache<String, i32> = LruCache::new(3);
        cache.insert("a".into(), 1);
        cache.insert("b".into(), 2);
        cache.insert("c".into(), 3);
        assert_eq!(cache.len(), 3);

        // Hit "a" so "b" becomes least-recently-used.
        assert_eq!(cache.get(&"a".into()), Some(1));

        // Insert "d" -> should evict "b", keeping "a", "c", "d".
        cache.insert("d".into(), 4);
        assert_eq!(cache.len(), 3);
        assert!(cache.contains_key(&"a".into()));
        assert!(!cache.contains_key(&"b".into()));
        assert!(cache.contains_key(&"c".into()));
        assert!(cache.contains_key(&"d".into()));

        // Updating an existing key should not evict anything.
        cache.insert("c".into(), 30);
        assert_eq!(cache.len(), 3);
        assert_eq!(cache.get(&"c".into()), Some(30));
    }

    #[test]
    fn test_lru_cache_enforces_byte_budget() {
        let mut cache: LruCache<String, i32> = LruCache::with_limits(100, 250);
        cache.insert_with_bytes("a".into(), 1, 100);
        cache.insert_with_bytes("b".into(), 2, 100);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.current_bytes, 200);

        // Promote "a" so "b" is evicted when inserting a 100-byte entry.
        assert_eq!(cache.get(&"a".into()), Some(1));
        cache.insert_with_bytes("c".into(), 3, 100);
        assert_eq!(cache.len(), 2);
        assert!(cache.current_bytes <= 250);
        assert!(cache.contains_key(&"a".into()));
        assert!(!cache.contains_key(&"b".into()));
        assert!(cache.contains_key(&"c".into()));
    }

    #[test]
    fn test_highres_preview_buffer_extracts_and_caches() {
        let dir = std::env::temp_dir().join(format!(
            "autosort_loader_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fake_raw = dir.join("DSC_9999.ARW");
        let cache_jpg = dir.join("highres").join("DSC_9999_2400.jpg");

        let img = RgbImage::from_pixel(320, 200, Rgb([40, 120, 200]));
        let mut jpeg_buf = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_buf, 90)
            .encode(img.as_raw(), 320, 200, image::ExtendedColorType::Rgb8)
            .unwrap();

        let mut container = vec![0x49, 0x49, 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00];
        container.extend_from_slice(&[0u8; 256]);
        container.extend_from_slice(&jpeg_buf);
        std::fs::write(&fake_raw, &container).unwrap();

        let cache = ThumbnailMemoryCache::with_capacity(8);
        let buf1 = cache
            .load_highres_preview_buffer(&fake_raw, &cache_jpg, 256)
            .expect("should extract and decode preview");
        assert_eq!(buf1.width(), 256);
        assert!(cache_jpg.is_file());

        // Delete both files to prove the second call is served from the LRU memory cache.
        std::fs::remove_file(&fake_raw).unwrap();
        std::fs::remove_file(&cache_jpg).unwrap();
        let buf2 = cache
            .load_highres_preview_buffer(&fake_raw, &cache_jpg, 256)
            .expect("should serve from memory cache");
        assert_eq!(buf2.width(), 256);
        assert_eq!(buf2.height(), buf1.height());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
