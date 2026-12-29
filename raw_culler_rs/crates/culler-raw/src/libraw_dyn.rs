//! LGPLv2.1-compliant runtime dynamic FFI bindings to `libraw_r` / `libraw` (`.dylib` / `.dll` / `.so`).
//!
//! Always resolves `libraw_unpack_thumb()` + `libraw_dcraw_make_mem_thumb()` for fast embedded
//! preview unpacking (used by the UI grid), and optionally resolves `libraw_unpack()`,
//! `libraw_dcraw_process()`, and `libraw_dcraw_make_mem_image()` for high-resolution sensor
//! demosaicing of cached AI & scoring pipeline renders.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_ushort, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const LIBRAW_SUCCESS: c_int = 0;
const LIBRAW_IMAGE_JPEG: c_int = 1;
const LIBRAW_IMAGE_BITMAP: c_int = 2;

#[repr(C)]
struct LibRawProcessedImage {
    image_type: c_int,
    height: c_ushort,
    width: c_ushort,
    colors: c_ushort,
    bits: c_ushort,
    data_size: c_uint,
    data: [c_uchar; 1],
}

type FnLibRawInit = unsafe extern "C" fn(flags: c_uint) -> *mut c_void;
type FnLibRawOpenFile = unsafe extern "C" fn(lr: *mut c_void, filename: *const c_char) -> c_int;
#[cfg(windows)]
type FnLibRawOpenWFile = unsafe extern "C" fn(lr: *mut c_void, filename: *const u16) -> c_int;
type FnLibRawUnpackThumb = unsafe extern "C" fn(lr: *mut c_void) -> c_int;
type FnLibRawMakeMemThumb =
    unsafe extern "C" fn(lr: *mut c_void, errcode: *mut c_int) -> *mut LibRawProcessedImage;
type FnLibRawUnpack = unsafe extern "C" fn(lr: *mut c_void) -> c_int;
type FnLibRawDcrawProcess = unsafe extern "C" fn(lr: *mut c_void) -> c_int;
type FnLibRawMakeMemImage =
    unsafe extern "C" fn(lr: *mut c_void, errcode: *mut c_int) -> *mut LibRawProcessedImage;
type FnLibRawRecycle = unsafe extern "C" fn(lr: *mut c_void);
type FnLibRawClearMem = unsafe extern "C" fn(img: *mut LibRawProcessedImage);
type FnLibRawClose = unsafe extern "C" fn(lr: *mut c_void);

pub enum ExtractedThumb {
    Jpeg(Vec<u8>),
    RgbBitmap {
        width: u32,
        height: u32,
        rgb_bytes: Vec<u8>,
    },
}

pub struct LibRawDynamic {
    _lib: Library,
    fn_init: FnLibRawInit,
    fn_open_file: FnLibRawOpenFile,
    #[cfg(windows)]
    fn_open_wfile: Option<FnLibRawOpenWFile>,
    fn_unpack_thumb: FnLibRawUnpackThumb,
    fn_make_mem_thumb: FnLibRawMakeMemThumb,
    fn_unpack: Option<FnLibRawUnpack>,
    fn_dcraw_process: Option<FnLibRawDcrawProcess>,
    fn_make_mem_image: Option<FnLibRawMakeMemImage>,
    fn_recycle: Option<FnLibRawRecycle>,
    fn_clear_mem: FnLibRawClearMem,
    fn_close: FnLibRawClose,
}

unsafe impl Send for LibRawDynamic {}
unsafe impl Sync for LibRawDynamic {}

static GLOBAL_LIBRAW: OnceLock<Option<LibRawDynamic>> = OnceLock::new();

impl LibRawDynamic {
    /// Lazily resolves the dynamic LibRaw shared library if present on the host or inside the app bundle.
    pub fn global() -> Option<&'static Self> {
        GLOBAL_LIBRAW.get_or_init(Self::try_load_default).as_ref()
    }

    pub fn try_load_default() -> Option<Self> {
        let mut candidates: Vec<PathBuf> = Vec::new();

        if let Ok(explicit) = std::env::var("LIBRAW_DYLIB_PATH") {
            candidates.push(PathBuf::from(explicit));
        }

        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                #[cfg(target_os = "macos")]
                {
                    candidates.push(exe_dir.join("../Frameworks/libraw_r.dylib"));
                    candidates.push(exe_dir.join("../Frameworks/libraw.dylib"));
                    candidates.push(exe_dir.join("libraw_r.dylib"));
                }
                #[cfg(target_os = "windows")]
                {
                    candidates.push(exe_dir.join("libraw_r.dll"));
                    candidates.push(exe_dir.join("libraw.dll"));
                }
                #[cfg(target_os = "linux")]
                {
                    candidates.push(exe_dir.join("libraw_r.so"));
                }
            }
        }

        #[cfg(target_os = "macos")]
        {
            candidates.extend([
                PathBuf::from("/opt/homebrew/lib/libraw_r.dylib"),
                PathBuf::from("/opt/homebrew/opt/libraw/lib/libraw_r.dylib"),
                PathBuf::from("/usr/local/lib/libraw_r.dylib"),
                PathBuf::from("libraw_r.dylib"),
                PathBuf::from("libraw.dylib"),
            ]);
        }

        #[cfg(target_os = "windows")]
        {
            candidates.extend([PathBuf::from("libraw_r.dll"), PathBuf::from("libraw.dll")]);
        }

        #[cfg(target_os = "linux")]
        {
            candidates.extend([
                PathBuf::from("libraw_r.so.23"),
                PathBuf::from("libraw_r.so.20"),
                PathBuf::from("libraw_r.so"),
            ]);
        }

        for candidate in candidates {
            if let Ok(loaded) = Self::try_load_from(&candidate) {
                tracing::info!(
                    "Loaded dynamically linked LibRaw from {}",
                    candidate.display()
                );
                return Some(loaded);
            }
        }
        None
    }

    pub fn try_load_from(path: &Path) -> std::result::Result<Self, libloading::Error> {
        // SAFETY: Loading well-known LibRaw C ABI functions with matching signatures.
        unsafe {
            let lib = Library::new(path)?;
            let fn_init = *lib.get::<FnLibRawInit>(b"libraw_init\0")?;
            let fn_open_file = *lib.get::<FnLibRawOpenFile>(b"libraw_open_file\0")?;
            #[cfg(windows)]
            let fn_open_wfile = lib
                .get::<FnLibRawOpenWFile>(b"libraw_open_wfile\0")
                .ok()
                .map(|s| *s);
            let fn_unpack_thumb = *lib.get::<FnLibRawUnpackThumb>(b"libraw_unpack_thumb\0")?;
            let fn_make_mem_thumb =
                *lib.get::<FnLibRawMakeMemThumb>(b"libraw_dcraw_make_mem_thumb\0")?;
            let fn_unpack = lib
                .get::<FnLibRawUnpack>(b"libraw_unpack\0")
                .ok()
                .map(|s| *s);
            let fn_dcraw_process = lib
                .get::<FnLibRawDcrawProcess>(b"libraw_dcraw_process\0")
                .ok()
                .map(|s| *s);
            let fn_make_mem_image = lib
                .get::<FnLibRawMakeMemImage>(b"libraw_dcraw_make_mem_image\0")
                .ok()
                .map(|s| *s);
            let fn_recycle = lib
                .get::<FnLibRawRecycle>(b"libraw_recycle\0")
                .ok()
                .map(|s| *s);
            let fn_clear_mem = *lib.get::<FnLibRawClearMem>(b"libraw_dcraw_clear_mem\0")?;
            let fn_close = *lib.get::<FnLibRawClose>(b"libraw_close\0")?;

            Ok(Self {
                _lib: lib,
                fn_init,
                fn_open_file,
                #[cfg(windows)]
                fn_open_wfile,
                fn_unpack_thumb,
                fn_make_mem_thumb,
                fn_unpack,
                fn_dcraw_process,
                fn_make_mem_image,
                fn_recycle,
                fn_clear_mem,
                fn_close,
            })
        }
    }

    /// Calls `libraw_unpack_thumb` -> `libraw_dcraw_make_mem_thumb` on a thread-local `libraw_data_t`
    /// instance and immediately releases all LibRaw memory via `libraw_dcraw_clear_mem` & `libraw_close`.
    pub fn extract_thumbnail_bytes(&self, raw_path: &Path) -> std::result::Result<ExtractedThumb, String> {
        // SAFETY: Each invocation creates an isolated `libraw_data_t*` handle via `libraw_init(0)`
        // and guarantees cleanup in all control paths before returning.
        unsafe {
            let lr = (self.fn_init)(0);
            if lr.is_null() {
                return Err("libraw_init returned null".into());
            }

            let open_rc = self.open_path(lr, raw_path);
            if open_rc != LIBRAW_SUCCESS {
                (self.fn_close)(lr);
                return Err(format!("libraw_open_file failed (code {open_rc})"));
            }

            let unpack_rc = (self.fn_unpack_thumb)(lr);
            if unpack_rc != LIBRAW_SUCCESS {
                (self.fn_close)(lr);
                return Err(format!("libraw_unpack_thumb failed (code {unpack_rc})"));
            }

            let mut errcode: c_int = 0;
            let mem_thumb = (self.fn_make_mem_thumb)(lr, &mut errcode as *mut c_int);
            if mem_thumb.is_null() {
                (self.fn_close)(lr);
                return Err(format!(
                    "libraw_dcraw_make_mem_thumb returned null (code {errcode})"
                ));
            }

            let header = &*mem_thumb;
            let len = header.data_size as usize;
            let data_ptr = header.data.as_ptr();
            let payload = if len > 0 && !data_ptr.is_null() {
                std::slice::from_raw_parts(data_ptr, len).to_vec()
            } else {
                Vec::new()
            };

            let img_type = header.image_type;
            let width = header.width as u32;
            let height = header.height as u32;
            let colors = header.colors;
            let bits = header.bits;

            (self.fn_clear_mem)(mem_thumb);
            (self.fn_close)(lr);

            if payload.is_empty() {
                return Err("Empty thumbnail buffer returned by LibRaw".into());
            }

            if img_type == LIBRAW_IMAGE_JPEG {
                Ok(ExtractedThumb::Jpeg(payload))
            } else if img_type == LIBRAW_IMAGE_BITMAP && colors == 3 && bits == 8 {
                Ok(ExtractedThumb::RgbBitmap {
                    width,
                    height,
                    rgb_bytes: payload,
                })
            } else {
                Err(format!(
                    "Unsupported LibRaw thumbnail format type={img_type} colors={colors} bits={bits}"
                ))
            }
        }
    }

    /// Calls `libraw_unpack` -> `libraw_dcraw_process` -> `libraw_dcraw_make_mem_image` on an
    /// isolated `libraw_data_t` handle to produce a full-resolution 8-bit RGB demosaiced bitmap,
    /// and guarantees cleanup via `libraw_dcraw_clear_mem`, optional `libraw_recycle`, and
    /// `libraw_close` before returning.
    pub fn render_demosaiced_rgb(
        &self,
        raw_path: &Path,
    ) -> std::result::Result<(u32, u32, Vec<u8>), String> {
        let (Some(fn_unpack), Some(fn_dcraw_process), Some(fn_make_mem_image)) =
            (self.fn_unpack, self.fn_dcraw_process, self.fn_make_mem_image)
        else {
            return Err("LibRaw demosaicing symbols are not available in loaded library".into());
        };

        // SAFETY: Each invocation creates an isolated `libraw_data_t*` handle via `libraw_init(0)`
        // and guarantees cleanup in all control paths before returning.
        unsafe {
            let lr = (self.fn_init)(0);
            if lr.is_null() {
                return Err("libraw_init returned null".into());
            }

            let open_rc = self.open_path(lr, raw_path);
            if open_rc != LIBRAW_SUCCESS {
                if let Some(recycle) = self.fn_recycle {
                    recycle(lr);
                }
                (self.fn_close)(lr);
                return Err(format!("libraw_open_file failed (code {open_rc})"));
            }

            let unpack_rc = fn_unpack(lr);
            if unpack_rc != LIBRAW_SUCCESS {
                if let Some(recycle) = self.fn_recycle {
                    recycle(lr);
                }
                (self.fn_close)(lr);
                return Err(format!("libraw_unpack failed (code {unpack_rc})"));
            }

            let proc_rc = fn_dcraw_process(lr);
            if proc_rc != LIBRAW_SUCCESS {
                if let Some(recycle) = self.fn_recycle {
                    recycle(lr);
                }
                (self.fn_close)(lr);
                return Err(format!("libraw_dcraw_process failed (code {proc_rc})"));
            }

            let mut errcode: c_int = 0;
            let mem_img = fn_make_mem_image(lr, &mut errcode as *mut c_int);
            if mem_img.is_null() {
                if let Some(recycle) = self.fn_recycle {
                    recycle(lr);
                }
                (self.fn_close)(lr);
                return Err(format!(
                    "libraw_dcraw_make_mem_image returned null (code {errcode})"
                ));
            }

            let header = &*mem_img;
            let len = header.data_size as usize;
            let data_ptr = header.data.as_ptr();
            let payload = if len > 0 && !data_ptr.is_null() {
                std::slice::from_raw_parts(data_ptr, len).to_vec()
            } else {
                Vec::new()
            };

            let img_type = header.image_type;
            let width = header.width as u32;
            let height = header.height as u32;
            let colors = header.colors;
            let bits = header.bits;

            (self.fn_clear_mem)(mem_img);
            if let Some(recycle) = self.fn_recycle {
                recycle(lr);
            }
            (self.fn_close)(lr);

            if payload.is_empty() {
                return Err("Empty image buffer returned by LibRaw".into());
            }

            if img_type == LIBRAW_IMAGE_BITMAP && colors == 3 && bits == 8 {
                Ok((width, height, payload))
            } else {
                Err(format!(
                    "Unsupported LibRaw demosaiced image format type={img_type} colors={colors} bits={bits}"
                ))
            }
        }
    }

    unsafe fn open_path(&self, lr: *mut c_void, raw_path: &Path) -> c_int {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            if let Some(open_w) = self.fn_open_wfile {
                let mut wide: Vec<u16> = raw_path.as_os_str().encode_wide().collect();
                wide.push(0);
                return open_w(lr, wide.as_ptr());
            }
        }
        let Ok(c_str) = CString::new(raw_path.to_string_lossy().as_bytes()) else {
            return -1;
        };
        (self.fn_open_file)(lr, c_str.as_ptr())
    }
}
