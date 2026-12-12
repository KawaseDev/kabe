use std::ffi::{c_int, c_long, c_uint, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{Result, anyhow};
use glam::{Vec2, Vec3};
use glow::HasContext;
use libloading::Library;
use rusttype::{Font, Scale, point};
use tracing::{debug, warn};
use wpe_core::AssetResolver;

const GL_TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FE;
/// Wallpaper Engine renders text at 288 DPI (4.0 logical pixels per `pointsize` unit),
/// verified against `arcane-nine.otf`, `FreePixel.ttf`, and `Pixeltype.ttf` bounding boxes.
const WE_POINTSIZE_TO_PX: f32 = 4.0;

// ============================================================================
// Dynamic FreeType2 (`libfreetype.so.6`) FFI — supports OTF (CFF), TTF, TTC
// ============================================================================

type FtLibrary = *mut c_void;
type FtFace = *mut c_void;
type FtError = c_int;

#[repr(C)]
#[derive(Default)]
struct FtVector {
    x: c_long,
    y: c_long,
}

// Verified byte offsets on 64-bit Linux (`/usr/include/freetype2/freetype/freetype.h`)
#[cfg(target_pointer_width = "64")]
mod ft_abi {
    pub const FACE_FLAGS_OFF: usize = 16;
    pub const FACE_GLYPH_OFF: usize = 152;
    pub const FACE_SIZE_OFF: usize = 160;
    pub const SIZE_METRICS_OFF: usize = 24;
    pub const METRICS_ASCENDER_OFF: usize = SIZE_METRICS_OFF + 24;
    pub const METRICS_DESCENDER_OFF: usize = SIZE_METRICS_OFF + 32;
    pub const METRICS_HEIGHT_OFF: usize = SIZE_METRICS_OFF + 40;
    pub const SLOT_ADVANCE_X_OFF: usize = 128;
    pub const SLOT_BITMAP_OFF: usize = 152;
    pub const BITMAP_ROWS_OFF: usize = SLOT_BITMAP_OFF;
    pub const BITMAP_WIDTH_OFF: usize = SLOT_BITMAP_OFF + 4;
    pub const BITMAP_PITCH_OFF: usize = SLOT_BITMAP_OFF + 8;
    pub const BITMAP_BUFFER_OFF: usize = SLOT_BITMAP_OFF + 16;
    pub const BITMAP_PIXEL_MODE_OFF: usize = SLOT_BITMAP_OFF + 26;
    pub const SLOT_BITMAP_LEFT_OFF: usize = 192;
    pub const SLOT_BITMAP_TOP_OFF: usize = 196;
}

const FT_LOAD_RENDER: i32 = 0x4;
const FT_KERNING_DEFAULT: c_uint = 0;
const FT_PIXEL_MODE_MONO: u8 = 1;
const FT_PIXEL_MODE_GRAY: u8 = 2;
const FT_FACE_FLAG_KERNING: c_long = 0x40;

type FnFtInitFreeType = unsafe extern "C" fn(*mut FtLibrary) -> FtError;
type FnFtNewMemoryFace =
    unsafe extern "C" fn(FtLibrary, *const u8, c_long, c_long, *mut FtFace) -> FtError;
type FnFtDoneFace = unsafe extern "C" fn(FtFace) -> FtError;
type FnFtSetPixelSizes = unsafe extern "C" fn(FtFace, c_uint, c_uint) -> FtError;
type FnFtGetCharIndex = unsafe extern "C" fn(FtFace, c_ulong) -> c_uint;
type FnFtLoadGlyph = unsafe extern "C" fn(FtFace, c_uint, i32) -> FtError;
type FnFtGetKerning =
    unsafe extern "C" fn(FtFace, c_uint, c_uint, c_uint, *mut FtVector) -> FtError;

struct FtRuntime {
    _lib: Library,
    ft_lib: FtLibrary,
    new_memory_face: FnFtNewMemoryFace,
    done_face: FnFtDoneFace,
    set_pixel_sizes: FnFtSetPixelSizes,
    get_char_index: FnFtGetCharIndex,
    load_glyph: FnFtLoadGlyph,
    get_kerning: FnFtGetKerning,
}

// SAFETY: All calls into `FtRuntime` are serialized through the global `Mutex`.
unsafe impl Send for FtRuntime {}

static FT_RUNTIME: OnceLock<Option<Mutex<FtRuntime>>> = OnceLock::new();

#[cfg(target_pointer_width = "64")]
fn ft_runtime() -> Option<&'static Mutex<FtRuntime>> {
    FT_RUNTIME
        .get_or_init(|| unsafe {
            #[cfg(target_os = "macos")]
            let lib = Library::new("libfreetype.6.dylib")
                .or_else(|_| Library::new("/opt/homebrew/lib/libfreetype.6.dylib"))
                .or_else(|_| Library::new("/opt/homebrew/opt/freetype/lib/libfreetype.6.dylib"))
                .or_else(|_| Library::new("/usr/local/lib/libfreetype.6.dylib"))
                .or_else(|_| Library::new("libfreetype.dylib"))
                .ok()?;
            #[cfg(not(target_os = "macos"))]
            let lib = Library::new("libfreetype.so.6")
                .or_else(|_| Library::new("libfreetype.so"))
                .ok()?;
            let init: FnFtInitFreeType = *lib.get(b"FT_Init_FreeType\0").ok()?;
            let new_memory_face: FnFtNewMemoryFace = *lib.get(b"FT_New_Memory_Face\0").ok()?;
            let done_face: FnFtDoneFace = *lib.get(b"FT_Done_Face\0").ok()?;
            let set_pixel_sizes: FnFtSetPixelSizes = *lib.get(b"FT_Set_Pixel_Sizes\0").ok()?;
            let get_char_index: FnFtGetCharIndex = *lib.get(b"FT_Get_Char_Index\0").ok()?;
            let load_glyph: FnFtLoadGlyph = *lib.get(b"FT_Load_Glyph\0").ok()?;
            let get_kerning: FnFtGetKerning = *lib.get(b"FT_Get_Kerning\0").ok()?;

            let mut ft_lib: FtLibrary = std::ptr::null_mut();
            if init(&mut ft_lib) != 0 || ft_lib.is_null() {
                return None;
            }
            debug!("initialized system FreeType2 for OTF/TTF text rendering");
            Some(Mutex::new(FtRuntime {
                _lib: lib,
                ft_lib,
                new_memory_face,
                done_face,
                set_pixel_sizes,
                get_char_index,
                load_glyph,
                get_kerning,
            }))
        })
        .as_ref()
}

#[cfg(not(target_pointer_width = "64"))]
fn ft_runtime() -> Option<&'static Mutex<FtRuntime>> {
    None
}

/// Owned FreeType2 face handle backed by an `Arc<Vec<u8>>`.
/// Field order guarantees `face` is destroyed before `_bytes` is dropped.
struct FtFaceHandle {
    face: FtFace,
    _bytes: Arc<Vec<u8>>,
}

unsafe impl Send for FtFaceHandle {}

impl FtFaceHandle {
    fn from_bytes(bytes: Arc<Vec<u8>>) -> Option<Self> {
        if bytes.is_empty() {
            return None;
        }
        let rt_mutex = ft_runtime()?;
        let rt = rt_mutex.lock().ok()?;
        let mut face: FtFace = std::ptr::null_mut();
        let rc = unsafe {
            (rt.new_memory_face)(
                rt.ft_lib,
                bytes.as_ptr(),
                bytes.len() as c_long,
                0,
                &mut face,
            )
        };
        if rc != 0 || face.is_null() {
            return None;
        }
        Some(Self {
            face,
            _bytes: bytes,
        })
    }
}

impl Drop for FtFaceHandle {
    fn drop(&mut self) {
        if !self.face.is_null() {
            if let Some(rt_mutex) = ft_runtime() {
                if let Ok(rt) = rt_mutex.lock() {
                    unsafe {
                        (rt.done_face)(self.face);
                    }
                }
            }
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[inline]
unsafe fn read_unaligned_at<T: Copy>(base: *const u8, off: usize) -> T {
    unsafe { std::ptr::read_unaligned(base.add(off) as *const T) }
}

struct RenderedGlyph {
    x_pen: f32,
    bitmap_left: i32,
    bitmap_top: i32,
    width: usize,
    rows: usize,
    cov: Vec<u8>,
}

#[cfg(target_pointer_width = "64")]
struct FtMetrics {
    ascent: f32,
    descent: f32,
    line_height: f32,
}

#[cfg(target_pointer_width = "64")]
fn ft_face_metrics(face: FtFace, px_height: u32) -> FtMetrics {
    unsafe {
        let base = face as *const u8;
        let size_ptr: *const u8 = read_unaligned_at(base, ft_abi::FACE_SIZE_OFF);
        if size_ptr.is_null() {
            return FtMetrics {
                ascent: (px_height as f32) * 0.8,
                descent: -(px_height as f32) * 0.2,
                line_height: px_height as f32,
            };
        }
        let asc = (read_unaligned_at::<c_long>(size_ptr, ft_abi::METRICS_ASCENDER_OFF) as f32) / 64.0;
        let desc = (read_unaligned_at::<c_long>(size_ptr, ft_abi::METRICS_DESCENDER_OFF) as f32) / 64.0;
        let height = (read_unaligned_at::<c_long>(size_ptr, ft_abi::METRICS_HEIGHT_OFF) as f32) / 64.0;
        let asc_clamped = if asc.is_finite() && asc > 0.0 {
            asc
        } else {
            (px_height as f32) * 0.8
        };
        let desc_clamped = if desc.is_finite() { desc } else { -(px_height as f32) * 0.2 };
        let lh = if height.is_finite() && height >= asc_clamped - desc_clamped {
            height
        } else {
            (asc_clamped - desc_clamped).max(px_height as f32 * 0.65)
        };
        FtMetrics {
            ascent: asc_clamped,
            descent: desc_clamped,
            line_height: lh,
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[allow(clippy::too_many_arguments)]
fn ft_rasterize_text(
    primary: &FtFaceHandle,
    fallback_cjk: Option<&FtFaceHandle>,
    text: &str,
    px_height: u32,
    target_w: u32,
    target_h: u32,
    pad_x: f32,
    pad_y: f32,
    limit_width: bool,
    halign: &str,
    valign: &str,
    opaque_bg: bool,
    bg_color: Vec3,
) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
    let rt_mutex = ft_runtime()?;
    let rt = rt_mutex.lock().ok()?;
    let px = px_height.clamp(4, 1024);

    unsafe {
        if (rt.set_pixel_sizes)(primary.face, 0, px) != 0 {
            return None;
        }
        if let Some(fb) = fallback_cjk {
            let _ = (rt.set_pixel_sizes)(fb.face, 0, px);
        }
    }

    let metrics = ft_face_metrics(primary.face, px);
    let has_kerning = unsafe {
        let flags: c_long = read_unaligned_at(primary.face as *const u8, ft_abi::FACE_FLAGS_OFF);
        (flags & FT_FACE_FLAG_KERNING) != 0
    };

    let lines_raw: Vec<&str> = if text.is_empty() {
        vec![""]
    } else {
        text.split('\n').collect()
    };

    // (effective_line_w, left_shift, glyphs)
    let mut laid_lines: Vec<(f32, f32, Vec<RenderedGlyph>)> = Vec::with_capacity(lines_raw.len());
    let mut max_line_w = 0.0f32;

    for line in &lines_raw {
        let mut cursor_x = 0.0f32;
        let mut min_ink_x = 0.0f32;
        let mut max_ink_x = 0.0f32;
        let mut glyphs = Vec::with_capacity(line.len());
        let mut prev_primary_gid: c_uint = 0;

        for ch in line.chars() {
            if ch == '\r' {
                continue;
            }
            let primary_gid = unsafe { (rt.get_char_index)(primary.face, ch as c_ulong) };
            let (face_to_use, gid) = if primary_gid == 0 && !ch.is_whitespace() {
                if let Some(fb) = fallback_cjk {
                    let fb_gid = unsafe { (rt.get_char_index)(fb.face, ch as c_ulong) };
                    if fb_gid != 0 {
                        prev_primary_gid = 0;
                        (fb.face, fb_gid)
                    } else {
                        prev_primary_gid = 0;
                        (primary.face, primary_gid)
                    }
                } else {
                    prev_primary_gid = 0;
                    (primary.face, primary_gid)
                }
            } else {
                if has_kerning && prev_primary_gid != 0 && primary_gid != 0 {
                    let mut kern = FtVector::default();
                    let rc = unsafe {
                        (rt.get_kerning)(
                            primary.face,
                            prev_primary_gid,
                            primary_gid,
                            FT_KERNING_DEFAULT,
                            &mut kern,
                        )
                    };
                    if rc == 0 {
                        cursor_x += (kern.x as f32) / 64.0;
                    }
                }
                prev_primary_gid = primary_gid;
                (primary.face, primary_gid)
            };

            let rc = unsafe { (rt.load_glyph)(face_to_use, gid, FT_LOAD_RENDER) };
            if rc != 0 {
                continue;
            }

            unsafe {
                let slot_ptr: *const u8 =
                    read_unaligned_at(face_to_use as *const u8, ft_abi::FACE_GLYPH_OFF);
                if slot_ptr.is_null() {
                    continue;
                }
                let adv_x =
                    (read_unaligned_at::<c_long>(slot_ptr, ft_abi::SLOT_ADVANCE_X_OFF) as f32)
                        / 64.0;
                let rows = read_unaligned_at::<u32>(slot_ptr, ft_abi::BITMAP_ROWS_OFF) as usize;
                let width = read_unaligned_at::<u32>(slot_ptr, ft_abi::BITMAP_WIDTH_OFF) as usize;
                let pitch = read_unaligned_at::<i32>(slot_ptr, ft_abi::BITMAP_PITCH_OFF);
                let buf_ptr: *const u8 = read_unaligned_at(slot_ptr, ft_abi::BITMAP_BUFFER_OFF);
                let pixel_mode = read_unaligned_at::<u8>(slot_ptr, ft_abi::BITMAP_PIXEL_MODE_OFF);
                let bitmap_left = read_unaligned_at::<i32>(slot_ptr, ft_abi::SLOT_BITMAP_LEFT_OFF);
                let bitmap_top = read_unaligned_at::<i32>(slot_ptr, ft_abi::SLOT_BITMAP_TOP_OFF);

                if width > 0 && rows > 0 && !buf_ptr.is_null() {
                    let gx0_f = cursor_x + (bitmap_left as f32);
                    let gx1_f = gx0_f + (width as f32);
                    min_ink_x = min_ink_x.min(gx0_f);
                    max_ink_x = max_ink_x.max(gx1_f);

                    let mut cov = vec![0u8; width * rows];
                    let abs_pitch = pitch.unsigned_abs() as usize;
                    for y in 0..rows {
                        let row_idx = if pitch >= 0 { y } else { rows - 1 - y };
                        let row_ptr = buf_ptr.add(row_idx * abs_pitch);
                        match pixel_mode {
                            FT_PIXEL_MODE_GRAY => {
                                std::ptr::copy_nonoverlapping(
                                    row_ptr,
                                    cov.as_mut_ptr().add(y * width),
                                    width,
                                );
                            }
                            FT_PIXEL_MODE_MONO => {
                                for x in 0..width {
                                    let byte = *row_ptr.add(x >> 3);
                                    let bit = (byte >> (7 - (x & 7))) & 1;
                                    cov[y * width + x] = if bit != 0 { 255 } else { 0 };
                                }
                            }
                            _ => {
                                for x in 0..width {
                                    cov[y * width + x] = *row_ptr.add(x);
                                }
                            }
                        }
                    }
                    glyphs.push(RenderedGlyph {
                        x_pen: cursor_x,
                        bitmap_left,
                        bitmap_top,
                        width,
                        rows,
                        cov,
                    });
                }

                cursor_x += adv_x;
            }
        }
        let left_shift = (-min_ink_x).max(0.0);
        let eff_line_w = max_ink_x.max(cursor_x) + left_shift;
        max_line_w = max_line_w.max(eff_line_w);
        laid_lines.push((eff_line_w, left_shift, glyphs));
    }

    drop(rt);

    let text_block_h = if laid_lines.len() <= 1 {
        (metrics.ascent - metrics.descent).max(metrics.line_height)
    } else {
        (laid_lines.len() as f32) * metrics.line_height
    };
    let needed_w = ((max_line_w + pad_x * 2.0).ceil() as u32).max(2);
    let needed_h = ((text_block_h + pad_y * 2.0).ceil() as u32).max(2);

    let raw_w = if target_w > 0 {
        if limit_width {
            target_w
        } else {
            target_w.max(needed_w)
        }
    } else {
        needed_w
    };
    let raw_h = if target_h > 0 {
        target_h.max(needed_h)
    } else {
        needed_h
    };
    let tex_w = raw_w.clamp(2, 2048);
    let tex_h = raw_h.clamp(2, 2048);

    let mut pixels = vec![0u8; (tex_w as usize) * (tex_h as usize) * 4];
    if opaque_bg {
        let br = (bg_color.x.clamp(0.0, 1.0) * 255.0).round() as u8;
        let bg = (bg_color.y.clamp(0.0, 1.0) * 255.0).round() as u8;
        let bb = (bg_color.z.clamp(0.0, 1.0) * 255.0).round() as u8;
        for px in pixels.chunks_exact_mut(4) {
            px[0] = br;
            px[1] = bg;
            px[2] = bb;
            px[3] = 255;
        }
    }

    let start_y = match valign.to_ascii_lowercase().as_str() {
        "top" => pad_y,
        "bottom" => ((tex_h as f32) - pad_y - text_block_h).max(0.0),
        _ => (((tex_h as f32) - text_block_h) * 0.5).max(0.0),
    };

    for (line_idx, (line_w, left_shift, glyphs)) in laid_lines.into_iter().enumerate() {
        let start_x = match halign.to_ascii_lowercase().as_str() {
            "left" => pad_x + left_shift,
            "right" => ((tex_w as f32) - pad_x - line_w + left_shift).max(0.0),
            _ => (((tex_w as f32) - line_w) * 0.5 + left_shift).max(0.0),
        };
        let baseline_y = start_y + (line_idx as f32) * metrics.line_height + metrics.ascent;

        for g in glyphs {
            let gx0 = (start_x + g.x_pen).round() as i32 + g.bitmap_left;
            let gy0 = baseline_y.round() as i32 - g.bitmap_top;

            for dy in 0..g.rows {
                let py = gy0 + dy as i32;
                if py < 0 || py >= tex_h as i32 {
                    continue;
                }
                let row_off = (py as usize) * (tex_w as usize);
                let src_row = dy * g.width;
                for dx in 0..g.width {
                    let px_x = gx0 + dx as i32;
                    if px_x < 0 || px_x >= tex_w as i32 {
                        continue;
                    }
                    let a = g.cov[src_row + dx];
                    if a == 0 {
                        continue;
                    }
                    let off = (row_off + (px_x as usize)) * 4;
                    if opaque_bg {
                        let af = (a as f32) / 255.0;
                        let inv = 1.0 - af;
                        pixels[off] = (255.0 * af + (pixels[off] as f32) * inv).round() as u8;
                        pixels[off + 1] =
                            (255.0 * af + (pixels[off + 1] as f32) * inv).round() as u8;
                        pixels[off + 2] =
                            (255.0 * af + (pixels[off + 2] as f32) * inv).round() as u8;
                        pixels[off + 3] = 255;
                    } else {
                        pixels[off] = 255;
                        pixels[off + 1] = 255;
                        pixels[off + 2] = 255;
                        pixels[off + 3] = pixels[off + 3].max(a);
                    }
                }
            }
        }
    }

    Some((tex_w, tex_h, raw_w, raw_h, pixels))
}

// ============================================================================
// Font asset resolution (FreeType2 primary + rusttype fallback)
// ============================================================================

static SYSTEM_SANS_BYTES: OnceLock<Option<Arc<Vec<u8>>>> = OnceLock::new();
static SYSTEM_CJK_BYTES: OnceLock<Option<Arc<Vec<u8>>>> = OnceLock::new();

fn read_font_file_bytes(path: &Path) -> Option<Arc<Vec<u8>>> {
    std::fs::read(path).ok().filter(|b| !b.is_empty()).map(Arc::new)
}

fn load_rusttype_from_bytes(bytes: &[u8]) -> Option<Arc<Font<'static>>> {
    if let Some(f) = Font::try_from_vec(bytes.to_vec()) {
        return Some(Arc::new(f));
    }
    Font::try_from_vec_and_index(bytes.to_vec(), 0).map(Arc::new)
}

fn fc_match_path(pattern: &str) -> Option<PathBuf> {
    let output = Command::new("fc-match")
        .args(["-f", "%{file}", pattern])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if path_str.is_empty() {
        return None;
    }
    let p = PathBuf::from(path_str);
    p.is_file().then_some(p)
}

fn get_system_sans_bytes() -> Option<Arc<Vec<u8>>> {
    SYSTEM_SANS_BYTES
        .get_or_init(|| {
            #[cfg(target_os = "macos")]
            {
                const MAC_FALLBACKS: &[&str] = &[
                    "/System/Library/Fonts/Supplemental/Arial.ttf",
                    "/System/Library/Fonts/SFNS.ttf",
                    "/System/Library/Fonts/Helvetica.ttc",
                    "/System/Library/Fonts/HelveticaNeue.ttc",
                ];
                for cand in MAC_FALLBACKS {
                    if let Some(b) = read_font_file_bytes(Path::new(cand)) {
                        debug!(font = cand, "loaded macOS system sans-serif font");
                        return Some(b);
                    }
                }
            }
            if let Some(p) = fc_match_path("sans-serif") {
                if let Some(b) = read_font_file_bytes(&p) {
                    debug!(font = %p.display(), "loaded system sans-serif font via fc-match");
                    return Some(b);
                }
            }
            const FALLBACKS: &[&str] = &[
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/gnu-free/FreeSans.ttf",
            ];
            for cand in FALLBACKS {
                if let Some(b) = read_font_file_bytes(Path::new(cand)) {
                    return Some(b);
                }
            }
            None
        })
        .clone()
}

fn get_system_cjk_bytes() -> Option<Arc<Vec<u8>>> {
    SYSTEM_CJK_BYTES
        .get_or_init(|| {
            #[cfg(target_os = "macos")]
            {
                const MAC_CJK_FALLBACKS: &[&str] = &[
                    "/System/Library/Fonts/PingFang.ttc",
                    "/System/Library/Fonts/Hiragino Sans GB.ttc",
                    "/System/Library/Fonts/STHeiti Light.ttc",
                    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
                ];
                for cand in MAC_CJK_FALLBACKS {
                    if let Some(b) = read_font_file_bytes(Path::new(cand)) {
                        debug!(font = cand, "loaded macOS system CJK fallback font");
                        return Some(b);
                    }
                }
            }
            for pat in ["Noto Sans CJK SC", "Noto Sans CJK JP", "sans-serif:lang=zh"] {
                if let Some(p) = fc_match_path(pat) {
                    if let Some(b) = read_font_file_bytes(&p) {
                        debug!(font = %p.display(), "loaded system CJK fallback font");
                        return Some(b);
                    }
                }
            }
            const CJK_FALLBACKS: &[&str] = &[
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
            ];
            for cand in CJK_FALLBACKS {
                if let Some(b) = read_font_file_bytes(Path::new(cand)) {
                    return Some(b);
                }
            }
            None
        })
        .clone()
}

fn resolve_font_bytes(resolver: &AssetResolver, font_spec: &str) -> Option<Arc<Vec<u8>>> {
    let trimmed = font_spec.trim();
    if !trimmed.is_empty() {
        let norm = trimmed.replace('\\', "/");
        let candidates = [
            norm.clone(),
            format!("fonts/{norm}"),
            format!("materials/fonts/{norm}"),
            format!("{norm}.ttf"),
            format!("fonts/{norm}.ttf"),
            format!("materials/fonts/{norm}.ttf"),
            format!("{norm}.otf"),
            format!("fonts/{norm}.otf"),
            format!("materials/fonts/{norm}.otf"),
        ];
        for c in &candidates {
            if let Ok(bytes) = resolver.read_bytes(c) {
                if !bytes.is_empty() {
                    debug!(font = %c, bytes = bytes.len(), "loaded scene font asset");
                    return Some(Arc::new(bytes));
                }
            }
        }
        // Handle WE system font specs like `systemfont_arial` or family names via fc-match.
        if !norm.contains('/') && !norm.ends_with(".ttf") && !norm.ends_with(".otf") {
            let query = norm
                .strip_prefix("systemfont_")
                .unwrap_or(&norm)
                .replace('_', " ");
            if let Some(p) = fc_match_path(&query) {
                if let Some(b) = read_font_file_bytes(&p) {
                    return Some(b);
                }
            }
        }
    }
    get_system_sans_bytes()
}

/// Fast, change-cached UTF-8 / CJK / OTF(CFF) / TTF text rasterizer backed by system FreeType2
/// (`libfreetype.so.6`) with `rusttype` fallback, exact WE 288-DPI point sizing (`pt * 4.0`),
/// supersampled rasterization, and trilinear/anisotropic mipmaps.
pub struct TextRenderer {
    ft_primary: Option<FtFaceHandle>,
    ft_fallback_cjk: Option<FtFaceHandle>,
    rt_primary: Option<Arc<Font<'static>>>,
    rt_fallback_cjk: Option<Arc<Font<'static>>>,
    pub tex: glow::Texture,
    /// Logical text box dimensions (in WE scene pixels, prior to supersampling).
    pub width: u32,
    pub height: u32,
    /// Actual GPU texture dimensions (supersampled).
    pub tex_width: u32,
    pub tex_height: u32,
    last_text: String,
    last_pointsize: f32,
    last_supersample: f32,
    last_halign: String,
    last_valign: String,
    last_target_w: u32,
    last_target_h: u32,
    last_pad_x: f32,
    last_pad_y: f32,
    last_limit_width: bool,
    initialized: bool,
}

impl TextRenderer {
    pub fn new(gl: &glow::Context, resolver: &AssetResolver, font_spec: &str) -> Result<Self> {
        let primary_bytes = resolve_font_bytes(resolver, font_spec);
        let cjk_bytes = get_system_cjk_bytes();

        let mut ft_primary = primary_bytes
            .as_ref()
            .and_then(|b| FtFaceHandle::from_bytes(b.clone()));
        if ft_primary.is_none() && primary_bytes.is_some() {
            warn!(font = %font_spec, "FreeType failed to open primary font, falling back to system sans");
            if let Some(sys) = get_system_sans_bytes() {
                ft_primary = FtFaceHandle::from_bytes(sys);
            }
        }
        let ft_fallback_cjk = cjk_bytes
            .as_ref()
            .and_then(|b| FtFaceHandle::from_bytes(b.clone()));

        // Only construct rusttype fallback if FreeType is unavailable.
        let (rt_primary, rt_fallback_cjk) = if ft_primary.is_none() {
            let p = primary_bytes
                .as_deref()
                .and_then(|b| load_rusttype_from_bytes(b))
                .or_else(|| get_system_sans_bytes().and_then(|b| load_rusttype_from_bytes(&b)));
            let c = cjk_bytes
                .as_deref()
                .and_then(|b| load_rusttype_from_bytes(b));
            (p, c)
        } else {
            (None, None)
        };

        let tex = unsafe {
            let t = gl
                .create_texture()
                .map_err(|e| anyhow!("glCreateTexture failed for text: {e}"))?;
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            let empty = [0u8; 4];
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                1,
                1,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(&empty)),
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MIN_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_MAG_FILTER,
                glow::LINEAR as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_S,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.tex_parameter_i32(
                glow::TEXTURE_2D,
                glow::TEXTURE_WRAP_T,
                glow::CLAMP_TO_EDGE as i32,
            );
            gl.bind_texture(glow::TEXTURE_2D, None);
            t
        };

        Ok(Self {
            ft_primary,
            ft_fallback_cjk,
            rt_primary,
            rt_fallback_cjk,
            tex,
            width: 1,
            height: 1,
            tex_width: 1,
            tex_height: 1,
            last_text: String::new(),
            last_pointsize: -1.0,
            last_supersample: 1.0,
            last_halign: String::new(),
            last_valign: String::new(),
            last_target_w: 0,
            last_target_h: 0,
            last_pad_x: -1.0,
            last_pad_y: -1.0,
            last_limit_width: false,
            initialized: false,
        })
    }

    /// Rasterize and upload text pixels ONLY if text/pointsize/scale/alignment/size changed.
    /// `layer_scale` controls supersampling (`max(scale.x, scale.y).clamp(1.0, 4.0)`) so scaled
    /// text layers (e.g. clocks scaled 2.5x on 4K) stay razor sharp with trilinear mipmaps.
    /// When `limit_width` is `false`, canvas width automatically expands to fit all glyphs plus
    /// `padding` (`self.width` / `self.height` are updated to the resulting logical box size).
    /// Returns `true` if the GPU texture was updated.
    #[allow(clippy::too_many_arguments)]
    pub fn update_if_needed(
        &mut self,
        gl: &glow::Context,
        text: &str,
        pointsize: f32,
        target_size: Vec2,
        layer_scale: Vec2,
        halign: &str,
        valign: &str,
        padding: Vec2,
        limit_width: bool,
        opaque_bg: bool,
        bg_color: Vec3,
    ) -> bool {
        let pt = if pointsize.is_finite() && pointsize > 1.0 {
            pointsize.clamp(4.0, 512.0)
        } else {
            24.0
        };
        let target_w = if target_size.x.is_finite() && target_size.x > 1.0 {
            (target_size.x.round() as u32).clamp(1, 2048)
        } else {
            0
        };
        let target_h = if target_size.y.is_finite() && target_size.y > 1.0 {
            (target_size.y.round() as u32).clamp(1, 2048)
        } else {
            0
        };
        let pad_logical_x = if padding.x.is_finite() {
            padding.x.clamp(0.0, 256.0)
        } else {
            0.0
        };
        let pad_logical_y = if padding.y.is_finite() {
            padding.y.clamp(0.0, 256.0)
        } else {
            0.0
        };

        let raw_ss = if layer_scale.is_finite() {
            layer_scale.x.abs().max(layer_scale.y.abs()).clamp(1.0, 4.0)
        } else {
            1.0
        };
        // Quantize supersample factor to 0.25 increments so tiny animation jitter doesn't re-rasterize.
        let mut ss = (raw_ss * 4.0).round() / 4.0;
        // Cap supersampled texture dimensions at 2048px per axis.
        if target_w > 0 {
            ss = ss.min(2048.0 / (target_w as f32)).max(1.0);
        }
        if target_h > 0 {
            ss = ss.min(2048.0 / (target_h as f32)).max(1.0);
        }

        if self.initialized
            && self.last_text == text
            && (self.last_pointsize - pt).abs() < 0.05
            && (self.last_supersample - ss).abs() < 0.05
            && self.last_halign == halign
            && self.last_valign == valign
            && self.last_target_w == target_w
            && self.last_target_h == target_h
            && (self.last_pad_x - pad_logical_x).abs() < 0.05
            && (self.last_pad_y - pad_logical_y).abs() < 0.05
            && self.last_limit_width == limit_width
        {
            return false;
        }

        self.last_text.clear();
        self.last_text.push_str(text);
        self.last_pointsize = pt;
        self.last_supersample = ss;
        self.last_halign.clear();
        self.last_halign.push_str(halign);
        self.last_valign.clear();
        self.last_valign.push_str(valign);
        self.last_target_w = target_w;
        self.last_target_h = target_h;
        self.last_pad_x = pad_logical_x;
        self.last_pad_y = pad_logical_y;
        self.last_limit_width = limit_width;
        self.initialized = true;

        let base_px = (pt * WE_POINTSIZE_TO_PX).clamp(6.0, 1024.0);
        let mut ss_used = ss;

        let rasterize_at = |s: f32| -> Option<(u32, u32, u32, u32, u32, u32, Vec<u8>)> {
            let r_px = (base_px * s).clamp(6.0, 1024.0);
            let r_tw = if target_w > 0 {
                ((target_w as f32) * s).round().clamp(2.0, 2048.0) as u32
            } else {
                0
            };
            let r_th = if target_h > 0 {
                ((target_h as f32) * s).round().clamp(2.0, 2048.0) as u32
            } else {
                0
            };
            let r_px_x = pad_logical_x * s;
            let r_px_y = pad_logical_y * s;
            self.rasterize_freetype(
                text,
                r_px.round() as u32,
                r_tw,
                r_th,
                r_px_x,
                r_px_y,
                limit_width,
                halign,
                valign,
                opaque_bg,
                bg_color,
            )
            .or_else(|| {
                self.rasterize_rusttype(
                    text,
                    r_px,
                    r_tw,
                    r_th,
                    r_px_x,
                    r_px_y,
                    limit_width,
                    halign,
                    valign,
                    opaque_bg,
                    bg_color,
                )
            })
            .map(|(tw, th, rw, rh, px)| (tw, th, rw, rh, r_tw, r_th, px))
        };

        let Some((mut tex_w, mut tex_h, raw_w, raw_h, mut raster_target_w, mut raster_target_h, mut pixels)) =
            rasterize_at(ss_used)
        else {
            return false;
        };

        // If unclipped supersampled text exceeded the 2048px GPU cap, re-rasterize with a lower
        // supersample factor so every single glyph still fits inside 2048px with zero clipping!
        if !limit_width && ss_used > 1.0 && (raw_w > 2048 || raw_h > 2048) {
            let max_raw = raw_w.max(raw_h) as f32;
            let down = (ss_used * (2044.0 / max_raw)).clamp(1.0, ss_used);
            if down < ss_used - 0.01 {
                if let Some((tw2, th2, _, _, rtw2, rth2, px2)) = rasterize_at(down) {
                    ss_used = down;
                    tex_w = tw2;
                    tex_h = th2;
                    raster_target_w = rtw2;
                    raster_target_h = rth2;
                    pixels = px2;
                }
            }
        }

        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                glow::RGBA8 as i32,
                tex_w as i32,
                tex_h as i32,
                0,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(&pixels)),
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            if tex_w > 1 || tex_h > 1 {
                gl.generate_mipmap(glow::TEXTURE_2D);
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR_MIPMAP_LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MAG_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_f32(glow::TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0);
            } else {
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR as i32,
                );
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        self.tex_width = tex_w;
        self.tex_height = tex_h;
        self.width = if target_w > 0 && tex_w == raster_target_w {
            target_w
        } else {
            ((tex_w as f32) / ss_used).round().max(1.0) as u32
        };
        self.height = if target_h > 0 && tex_h == raster_target_h {
            target_h
        } else {
            ((tex_h as f32) / ss_used).round().max(1.0) as u32
        };
        true
    }

    #[cfg(target_pointer_width = "64")]
    #[allow(clippy::too_many_arguments)]
    fn rasterize_freetype(
        &self,
        text: &str,
        px_height: u32,
        target_w: u32,
        target_h: u32,
        pad_x: f32,
        pad_y: f32,
        limit_width: bool,
        halign: &str,
        valign: &str,
        opaque_bg: bool,
        bg_color: Vec3,
    ) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
        let primary = self.ft_primary.as_ref()?;
        ft_rasterize_text(
            primary,
            self.ft_fallback_cjk.as_ref(),
            text,
            px_height,
            target_w,
            target_h,
            pad_x,
            pad_y,
            limit_width,
            halign,
            valign,
            opaque_bg,
            bg_color,
        )
    }

    #[cfg(not(target_pointer_width = "64"))]
    #[allow(clippy::too_many_arguments)]
    fn rasterize_freetype(
        &self,
        _text: &str,
        _px_height: u32,
        _target_w: u32,
        _target_h: u32,
        _pad_x: f32,
        _pad_y: f32,
        _limit_width: bool,
        _halign: &str,
        _valign: &str,
        _opaque_bg: bool,
        _bg_color: Vec3,
    ) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn rasterize_rusttype(
        &self,
        text: &str,
        px_height: f32,
        target_w: u32,
        target_h: u32,
        pad_x: f32,
        pad_y: f32,
        limit_width: bool,
        halign: &str,
        valign: &str,
        opaque_bg: bool,
        bg_color: Vec3,
    ) -> Option<(u32, u32, u32, u32, Vec<u8>)> {
        let primary = self.rt_primary.as_ref()?;
        let scale = Scale::uniform(px_height);
        let v_metrics = primary.v_metrics(scale);
        let line_height = (v_metrics.ascent - v_metrics.descent + v_metrics.line_gap).max(px_height);

        let lines_raw: Vec<&str> = if text.is_empty() {
            vec![""]
        } else {
            text.split('\n').collect()
        };

        let mut laid_lines: Vec<(f32, f32, Vec<rusttype::PositionedGlyph<'_>>)> =
            Vec::with_capacity(lines_raw.len());
        let mut max_line_w = 0.0f32;

        for line in &lines_raw {
            let mut cursor_x = 0.0f32;
            let mut min_ink_x = 0.0f32;
            let mut max_ink_x = 0.0f32;
            let mut glyphs = Vec::with_capacity(line.len());
            let mut prev_primary_id = None;
            for ch in line.chars() {
                if ch == '\r' {
                    continue;
                }
                let primary_g = primary.glyph(ch);
                let use_fallback = primary_g.id().0 == 0 && !ch.is_whitespace();
                let base_g = if use_fallback {
                    if let Some(ref cjk) = self.rt_fallback_cjk {
                        prev_primary_id = None;
                        cjk.glyph(ch)
                    } else {
                        primary_g
                    }
                } else {
                    if let Some(prev) = prev_primary_id {
                        cursor_x += primary.pair_kerning(scale, prev, primary_g.id());
                    }
                    prev_primary_id = Some(primary_g.id());
                    primary_g
                };
                let scaled = base_g.scaled(scale);
                let h_metrics = scaled.h_metrics();
                let positioned = scaled.positioned(point(cursor_x, v_metrics.ascent));
                if let Some(bb) = positioned.pixel_bounding_box() {
                    min_ink_x = min_ink_x.min(bb.min.x as f32);
                    max_ink_x = max_ink_x.max(bb.max.x as f32);
                }
                cursor_x += h_metrics.advance_width;
                glyphs.push(positioned);
            }
            let left_shift = (-min_ink_x).max(0.0);
            let eff_line_w = max_ink_x.max(cursor_x) + left_shift;
            max_line_w = max_line_w.max(eff_line_w);
            laid_lines.push((eff_line_w, left_shift, glyphs));
        }

        let total_text_h = (laid_lines.len() as f32) * line_height;
        let needed_w = ((max_line_w + pad_x * 2.0).ceil() as u32).max(2);
        let needed_h = ((total_text_h + pad_y * 2.0).ceil() as u32).max(2);

        let raw_w = if target_w > 0 {
            if limit_width {
                target_w
            } else {
                target_w.max(needed_w)
            }
        } else {
            needed_w
        };
        let raw_h = if target_h > 0 {
            target_h.max(needed_h)
        } else {
            needed_h
        };
        let tex_w = raw_w.clamp(2, 2048);
        let tex_h = raw_h.clamp(2, 2048);

        let mut pixels = vec![0u8; (tex_w as usize) * (tex_h as usize) * 4];
        if opaque_bg {
            let br = (bg_color.x.clamp(0.0, 1.0) * 255.0).round() as u8;
            let bg = (bg_color.y.clamp(0.0, 1.0) * 255.0).round() as u8;
            let bb = (bg_color.z.clamp(0.0, 1.0) * 255.0).round() as u8;
            for px in pixels.chunks_exact_mut(4) {
                px[0] = br;
                px[1] = bg;
                px[2] = bb;
                px[3] = 255;
            }
        }

        let start_y = match valign.to_ascii_lowercase().as_str() {
            "top" => pad_y,
            "bottom" => ((tex_h as f32) - pad_y - total_text_h).max(0.0),
            _ => (((tex_h as f32) - total_text_h) * 0.5).max(0.0),
        };

        for (line_idx, (line_w, left_shift, glyphs)) in laid_lines.into_iter().enumerate() {
            let start_x = match halign.to_ascii_lowercase().as_str() {
                "left" => pad_x + left_shift,
                "right" => ((tex_w as f32) - pad_x - line_w + left_shift).max(0.0),
                _ => (((tex_w as f32) - line_w) * 0.5 + left_shift).max(0.0),
            };
            let line_y = start_y + (line_idx as f32) * line_height;

            for item in glyphs {
                let Some(bb) = item.pixel_bounding_box() else {
                    continue;
                };
                let gx0 = (start_x.round() as i32) + bb.min.x;
                let gy0 = (line_y.round() as i32) + bb.min.y;

                item.draw(|dx, dy, cov| {
                    let px_x = gx0 + dx as i32;
                    let px_y = gy0 + dy as i32;
                    if px_x < 0 || px_y < 0 || px_x >= tex_w as i32 || px_y >= tex_h as i32 {
                        return;
                    }
                    let a = (cov.clamp(0.0, 1.0) * 255.0).round() as u8;
                    if a == 0 {
                        return;
                    }
                    let off = ((px_y as usize) * (tex_w as usize) + (px_x as usize)) * 4;
                    if opaque_bg {
                        let af = cov.clamp(0.0, 1.0);
                        let inv = 1.0 - af;
                        pixels[off] = (255.0 * af + (pixels[off] as f32) * inv).round() as u8;
                        pixels[off + 1] =
                            (255.0 * af + (pixels[off + 1] as f32) * inv).round() as u8;
                        pixels[off + 2] =
                            (255.0 * af + (pixels[off + 2] as f32) * inv).round() as u8;
                        pixels[off + 3] = 255;
                    } else {
                        pixels[off] = 255;
                        pixels[off + 1] = 255;
                        pixels[off + 2] = 255;
                        pixels[off + 3] = pixels[off + 3].max(a);
                    }
                });
            }
        }

        Some((tex_w, tex_h, raw_w, raw_h, pixels))
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.tex);
        }
    }
}
