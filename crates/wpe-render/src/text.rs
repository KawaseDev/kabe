use std::ffi::{c_int, c_long, c_uint, c_ulong, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use anyhow::{Result, anyhow};
use glam::{Vec2, Vec3};
use glow::HasContext;
use libloading::Library;
use tracing::{debug, warn};
use wpe_core::AssetResolver;

const GL_TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FE;
const MAX_TEXT_TEXTURE: u32 = 8192;

/// One visual line after wrapping. `wrapped` lines continue in the next one.
#[derive(Debug, PartialEq)]
struct TextLine {
    text: String,
    wrapped: bool,
}

/// Word-wraps `text` when `max_width` is `Some(w)` (`w > 0.0`), clamps to `max_rows` when
/// `max_rows > 0`, and optionally appends `"..."` when `limit_use_ellipsis` truncates lines.
fn wrap_and_truncate_lines<F>(
    text: &str,
    max_width: Option<f32>,
    max_rows: u32,
    limit_use_ellipsis: bool,
    mut measure_char: F,
) -> Vec<TextLine>
where
    F: FnMut(char) -> f32,
{
    let raw_paragraphs: Vec<&str> = if text.is_empty() {
        vec![""]
    } else {
        text.split('\n').collect()
    };

    let mut lines = Vec::with_capacity(raw_paragraphs.len());
    let mut truncated = false;

    let wrap_w = max_width.filter(|w| w.is_finite() && *w > 0.0);

    for para in raw_paragraphs {
        let cleaned: String = para.chars().filter(|&c| c != '\r').collect();
        let Some(limit) = wrap_w else {
            lines.push(TextLine { text: cleaned, wrapped: false });
            continue;
        };

        if cleaned.is_empty() {
            lines.push(TextLine { text: String::new(), wrapped: false });
            continue;
        }

        // Tokenize preserving whitespace runs so inter-word spacing stays accurate.
        let mut cur = String::new();
        let mut cur_w = 0.0f32;
        let mut chars = cleaned.chars().peekable();

        while let Some(&ch) = chars.peek() {
            if ch.is_whitespace() {
                let mut ws = String::new();
                let mut ws_w = 0.0f32;
                while let Some(&c) = chars.peek() {
                    if !c.is_whitespace() {
                        break;
                    }
                    ws.push(c);
                    ws_w += measure_char(c);
                    chars.next();
                }
                if !cur.is_empty() && cur_w + ws_w <= limit {
                    cur.push_str(&ws);
                    cur_w += ws_w;
                } else if !cur.is_empty() {
                    lines.push(TextLine { text: std::mem::take(&mut cur), wrapped: true });
                    cur_w = 0.0;
                }
            } else {
                let mut word = String::new();
                let mut word_w = 0.0f32;
                while let Some(&c) = chars.peek() {
                    if c.is_whitespace() {
                        break;
                    }
                    word.push(c);
                    word_w += measure_char(c);
                    chars.next();
                }

                if cur.is_empty() && word_w <= limit {
                    cur = word;
                    cur_w = word_w;
                } else if cur_w + word_w <= limit {
                    cur.push_str(&word);
                    cur_w += word_w;
                } else {
                    if !cur.is_empty() {
                        let trimmed = cur.trim_end().to_string();
                        if !trimmed.is_empty() {
                            lines.push(TextLine { text: trimmed, wrapped: true });
                        }
                        cur.clear();
                        cur_w = 0.0;
                    }
                    if word_w <= limit {
                        cur = word;
                        cur_w = word_w;
                    } else {
                        // Break overlong words / CJK runs cleanly at character boundaries.
                        for c in word.chars() {
                            let cw = measure_char(c);
                            if !cur.is_empty() && cur_w + cw > limit {
                                lines.push(TextLine { text: std::mem::take(&mut cur), wrapped: true });
                                cur_w = 0.0;
                            }
                            cur.push(c);
                            cur_w += cw;
                        }
                    }
                }
            }
        }

        if !cur.is_empty() {
            lines.push(TextLine { text: cur.trim_end().to_string(), wrapped: false });
        }
    }

    if lines.is_empty() {
        lines.push(TextLine { text: String::new(), wrapped: false });
    }

    if max_rows > 0 && lines.len() > max_rows as usize {
        lines.truncate(max_rows as usize);
        truncated = true;
    }

    if truncated && limit_use_ellipsis {
        if let Some(last) = lines.last_mut() {
            let mut measure_str = |s: &str| -> f32 { s.chars().map(&mut measure_char).sum() };
            let mut trimmed = last.text.trim_end().to_string();
            let ell = "...";
            let ell_w = measure_str(ell);
            if let Some(limit) = wrap_w {
                while !trimmed.is_empty() && measure_str(&trimmed) + ell_w > limit {
                    trimmed.pop();
                }
                trimmed = trimmed.trim_end().to_string();
            }
            trimmed.push_str(ell);
            last.text = trimmed;
        }
    }

    lines
}

// ============================================================================
// Dynamic FreeType2 (`libfreetype.so.6`) FFI — supports OTF (CFF), TTF, TTC
// ============================================================================

type FtLibrary = *mut c_void;
type FtFace = *mut c_void;
type FtError = c_int;

// Verified byte offsets on 64-bit Linux (`/usr/include/freetype2/freetype/freetype.h`)
#[cfg(target_pointer_width = "64")]
mod ft_abi {
    pub const FACE_GLYPH_OFF: usize = 152;
    pub const FACE_SIZE_OFF: usize = 160;
    pub const SIZE_METRICS_OFF: usize = 24;
    pub const METRICS_ASCENDER_OFF: usize = SIZE_METRICS_OFF + 24;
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
const FT_LOAD_NO_HINTING: i32 = 0x2;
const FT_PIXEL_MODE_MONO: u8 = 1;

type FnFtInitFreeType = unsafe extern "C" fn(*mut FtLibrary) -> FtError;
type FnFtNewMemoryFace =
    unsafe extern "C" fn(FtLibrary, *const u8, c_long, c_long, *mut FtFace) -> FtError;
type FnFtDoneFace = unsafe extern "C" fn(FtFace) -> FtError;
type FnFtSetCharSize = unsafe extern "C" fn(FtFace, c_long, c_long, c_uint, c_uint) -> FtError;
type FnFtGetCharIndex = unsafe extern "C" fn(FtFace, c_ulong) -> c_uint;
type FnFtLoadGlyph = unsafe extern "C" fn(FtFace, c_uint, i32) -> FtError;

struct FtRuntime {
    _lib: Library,
    ft_lib: FtLibrary,
    new_memory_face: FnFtNewMemoryFace,
    done_face: FnFtDoneFace,
    set_char_size: FnFtSetCharSize,
    get_char_index: FnFtGetCharIndex,
    load_glyph: FnFtLoadGlyph,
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
            let set_char_size: FnFtSetCharSize = *lib.get(b"FT_Set_Char_Size\0").ok()?;
            let get_char_index: FnFtGetCharIndex = *lib.get(b"FT_Get_Char_Index\0").ok()?;
            let load_glyph: FnFtLoadGlyph = *lib.get(b"FT_Load_Glyph\0").ok()?;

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
                set_char_size,
                get_char_index,
                load_glyph,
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
    x: i32,
    top: i32,
    width: usize,
    rows: usize,
    cov: Vec<u8>,
}

/// Rasterized text box. `cov` is the glyph coverage, `width * height` bytes.
struct TextBitmap {
    width: u32,
    height: u32,
    /// Size of the text itself without padding, in unscaled pixels.
    inner: Vec2,
    cov: Vec<u8>,
}

/// Line metrics at the current size of a face: ascender and line height in pixels.
#[cfg(target_pointer_width = "64")]
fn line_metrics(face: FtFace) -> (f32, f32) {
    // SAFETY: a face with a selected size has a valid FT_Size.
    unsafe {
        let size: *const u8 = read_unaligned_at(face as *const u8, ft_abi::FACE_SIZE_OFF);
        let ascender = read_unaligned_at::<c_long>(size, ft_abi::METRICS_ASCENDER_OFF);
        let height = read_unaligned_at::<c_long>(size, ft_abi::METRICS_HEIGHT_OFF);
        (ascender as f32 / 64.0, height as f32 / 64.0)
    }
}

/// One glyph of a shaped line, positions in raster pixels.
struct Placed {
    face: usize,
    gid: c_uint,
    x: f32,
    dy: f32,
}

/// Faces of one text layer at one size. WE measures text at the authored size with unhinted advances cut to whole
/// pixels, so everything is laid out in those units and multiplied by the supersampling factor.
#[cfg(target_pointer_width = "64")]
struct Shaper<'a> {
    rt: &'a FtRuntime,
    hb: Option<&'a HbRuntime>,
    faces: Vec<FtFace>,
    scale: f32,
}

#[cfg(target_pointer_width = "64")]
impl Shaper<'_> {
    fn face_of(&self, ch: char) -> (usize, c_uint) {
        for (i, &face) in self.faces.iter().enumerate() {
            // SAFETY: faces outlive the shaper and calls are serialized by the runtime lock.
            let gid = unsafe { (self.rt.get_char_index)(face, ch as c_ulong) };
            if gid != 0 {
                return (i, gid);
            }
        }
        (0, 0)
    }

    fn cut(&self, units: f32) -> f32 {
        (units / 64.0 / self.scale + 0.01).floor()
    }

    fn advance(&self, face: usize, gid: c_uint) -> f32 {
        // SAFETY: as above, the glyph slot stays valid until the next load.
        unsafe {
            if (self.rt.load_glyph)(self.faces[face], gid, FT_LOAD_NO_HINTING) != 0 {
                return 0.0;
            }
            let slot: *const u8 = read_unaligned_at(self.faces[face] as *const u8, ft_abi::FACE_GLYPH_OFF);
            self.cut(read_unaligned_at::<c_long>(slot, ft_abi::SLOT_ADVANCE_X_OFF) as f32)
        }
    }

    /// Lay out one line, returns its glyphs and width in unscaled pixels.
    fn shape(&self, line: &str, spacing: f32, extra_per_space: f32) -> (Vec<Placed>, f32) {
        let mut out = Vec::with_capacity(line.len());
        let mut pen = 0.0f32;
        let mut run_start = 0usize;
        let mut run_face = None;
        let mut runs = Vec::new();
        for (at, ch) in line.char_indices() {
            // spaces stay in the run they are in
            let face = if ch.is_whitespace() { run_face.unwrap_or(0) } else { self.face_of(ch).0 };
            if run_face.is_some_and(|f| f != face) {
                runs.push((run_face.unwrap_or(0), &line[run_start..at]));
                run_start = at;
            }
            run_face = Some(face);
        }
        runs.push((run_face.unwrap_or(0), &line[run_start..]));

        for (face, run) in runs {
            let shaped = self.hb.and_then(|hb| hb.shape(self.faces[face], run));
            match shaped {
                Some(glyphs) => {
                    for g in glyphs {
                        out.push(Placed { face, gid: g.gid, x: pen + self.cut(g.dx), dy: self.cut(g.dy) });
                        pen += self.cut(g.advance) + spacing;
                        if run.as_bytes().get(g.cluster) == Some(&b' ') {
                            pen += extra_per_space;
                        }
                    }
                }
                None => {
                    for ch in run.chars() {
                        // SAFETY: as above.
                        let gid = unsafe { (self.rt.get_char_index)(self.faces[face], ch as c_ulong) };
                        out.push(Placed { face, gid, x: pen, dy: 0.0 });
                        pen += self.advance(face, gid) + spacing;
                        if ch == ' ' {
                            pen += extra_per_space;
                        }
                    }
                }
            }
        }
        (out, (pen - spacing).max(0.0))
    }

    fn render(&self, face: usize, gid: c_uint) -> Option<RenderedGlyph> {
        // SAFETY: as above, the bitmap is copied before the slot is reused.
        unsafe {
            if (self.rt.load_glyph)(self.faces[face], gid, FT_LOAD_RENDER | FT_LOAD_NO_HINTING) != 0 {
                return None;
            }
            let slot: *const u8 = read_unaligned_at(self.faces[face] as *const u8, ft_abi::FACE_GLYPH_OFF);
            let rows = read_unaligned_at::<u32>(slot, ft_abi::BITMAP_ROWS_OFF) as usize;
            let width = read_unaligned_at::<u32>(slot, ft_abi::BITMAP_WIDTH_OFF) as usize;
            let pitch = read_unaligned_at::<i32>(slot, ft_abi::BITMAP_PITCH_OFF) as isize;
            let buffer: *const u8 = read_unaligned_at(slot, ft_abi::BITMAP_BUFFER_OFF);
            let mode = read_unaligned_at::<u8>(slot, ft_abi::BITMAP_PIXEL_MODE_OFF);
            if width == 0 || rows == 0 || buffer.is_null() {
                return None;
            }
            let mut cov = vec![0u8; width * rows];
            for (y, out) in cov.chunks_exact_mut(width).enumerate() {
                let row = if pitch >= 0 { y } else { rows - 1 - y };
                let src = buffer.offset(row as isize * pitch.abs());
                if mode == FT_PIXEL_MODE_MONO {
                    for (x, o) in out.iter_mut().enumerate() {
                        *o = if *src.add(x >> 3) >> (7 - (x & 7)) & 1 != 0 { 255 } else { 0 };
                    }
                } else {
                    std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), width);
                }
            }
            Some(RenderedGlyph {
                x: read_unaligned_at::<i32>(slot, ft_abi::SLOT_BITMAP_LEFT_OFF),
                top: read_unaligned_at::<i32>(slot, ft_abi::SLOT_BITMAP_TOP_OFF),
                width,
                rows,
                cov,
            })
        }
    }
}

#[cfg(target_pointer_width = "64")]
fn rasterize_text(faces: &[&FtFaceHandle], text: &str, style: &TextStyle, scale: f32) -> Option<TextBitmap> {
    let rt = ft_runtime()?.lock().ok()?;
    let point_units = (style.pointsize * scale * 64.0).round().max(64.0) as c_long;
    for f in faces {
        // SAFETY: the face is alive and calls are serialized by the lock.
        if unsafe { (rt.set_char_size)(f.face, 0, point_units, 300, 300) } != 0 {
            return None;
        }
    }
    let shaper = Shaper { rt: &rt, hb: hb_runtime(), faces: faces.iter().map(|f| f.face).collect(), scale };
    let (ascender, line_height) = line_metrics(faces[0].face);
    let ascender = ascender / scale;
    let line_height = (line_height / scale + 0.01).floor() + style.spacing.y;

    let mut advances = std::collections::HashMap::<char, f32>::new();
    let lines = wrap_and_truncate_lines(text, style.max_width, style.max_rows, style.ellipsis, |ch| {
        *advances.entry(ch).or_insert_with(|| {
            let (face, gid) = shaper.face_of(ch);
            shaper.advance(face, gid) + style.spacing.x
        })
    });

    let mut shaped = Vec::with_capacity(lines.len());
    let mut text_w = 0.0f32;
    for line in &lines {
        let (mut glyphs, mut width) = shaper.shape(&line.text, style.spacing.x, 0.0);
        if let (true, true, Some(limit)) = (style.justify, line.wrapped, style.max_width) {
            let spaces = line.text.matches(' ').count();
            if spaces > 0 && width < limit {
                (glyphs, width) = shaper.shape(&line.text, style.spacing.x, (limit - width) / spaces as f32);
            }
        }
        text_w = text_w.max(width);
        shaped.push((glyphs, width));
    }

    let inner = Vec2::new(text_w.max(2.0), (line_height * lines.len() as f32).max(2.0));
    // WE aligns the block from the first ascender to the last baseline and leaves out what hangs below
    let below = inner.y - line_height * (lines.len() - 1) as f32 - ascender;
    let first_baseline = ascender
        + match style.valign {
            VAlign::Top => 0.0,
            VAlign::Center => below * 0.5,
            VAlign::Bottom => below,
        };
    let mut glyph_bitmaps = Vec::new();
    // ink that hangs out of the line box, like descenders and italics
    let mut bleed = Vec2::ZERO;
    for (row, (glyphs, line_w)) in shaped.into_iter().enumerate() {
        let start = match style.halign {
            HAlign::Left => 0.0,
            HAlign::Center => ((inner.x - line_w) * 0.5).floor(),
            HAlign::Right => inner.x - line_w,
        };
        let baseline = first_baseline + line_height * row as f32;
        for g in glyphs {
            let Some(bitmap) = shaper.render(g.face, g.gid) else {
                continue;
            };
            let x = ((start + g.x) * scale).round() as i32 + bitmap.x;
            let y = ((baseline - g.dy) * scale).round() as i32 - bitmap.top;
            let low = Vec2::new(x as f32, y as f32);
            let high = low + Vec2::new(bitmap.width as f32, bitmap.rows as f32);
            bleed = bleed.max(-low).max(high - inner * scale);
            glyph_bitmaps.push((x, y, bitmap));
        }
    }

    let border = (style.padding * scale).max(bleed).ceil();
    let full = inner * scale + border * 2.0;
    let width = (full.x.ceil() as u32).clamp(2, MAX_TEXT_TEXTURE);
    let height = (full.y.ceil() as u32).clamp(2, MAX_TEXT_TEXTURE);
    let mut cov = vec![0u8; width as usize * height as usize];
    for (x0, y0, bitmap) in glyph_bitmaps {
        let (x0, y0) = (x0 + border.x as i32, y0 + border.y as i32);
        for (dy, src) in bitmap.cov.chunks_exact(bitmap.width).enumerate().take(bitmap.rows) {
            let y = y0 + dy as i32;
            if y < 0 || y >= height as i32 {
                continue;
            }
            let row = &mut cov[y as usize * width as usize..][..width as usize];
            for (dx, &c) in src.iter().enumerate() {
                let x = x0 + dx as i32;
                if c != 0 && x >= 0 && x < width as i32 {
                    let out = &mut row[x as usize];
                    *out = (*out).max(c);
                }
            }
        }
    }
    Some(TextBitmap { width, height, inner, cov })
}

#[cfg(not(target_pointer_width = "64"))]
fn rasterize_text(_: &[&FtFaceHandle], _: &str, _: &TextStyle, _: f32) -> Option<TextBitmap> {
    None
}

// ============================================================================
// Dynamic HarfBuzz (`libharfbuzz.so.0`), for the kerning and ligatures of OpenType fonts
// ============================================================================

#[repr(C)]
struct HbGlyphInfo {
    codepoint: u32,
    mask: u32,
    cluster: u32,
    var1: u32,
    var2: u32,
}

#[repr(C)]
struct HbGlyphPosition {
    x_advance: i32,
    y_advance: i32,
    x_offset: i32,
    y_offset: i32,
    var: u32,
}

struct HbGlyph {
    gid: c_uint,
    cluster: usize,
    advance: f32,
    dx: f32,
    dy: f32,
}

struct HbRuntime {
    _lib: Library,
    font_create: unsafe extern "C" fn(FtFace) -> *mut c_void,
    font_set_load_flags: unsafe extern "C" fn(*mut c_void, c_int),
    font_destroy: unsafe extern "C" fn(*mut c_void),
    buffer_create: unsafe extern "C" fn() -> *mut c_void,
    buffer_add_utf8: unsafe extern "C" fn(*mut c_void, *const u8, c_int, c_uint, c_int),
    buffer_guess: unsafe extern "C" fn(*mut c_void),
    buffer_destroy: unsafe extern "C" fn(*mut c_void),
    shape: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, c_uint),
    glyph_infos: unsafe extern "C" fn(*mut c_void, *mut c_uint) -> *const HbGlyphInfo,
    glyph_positions: unsafe extern "C" fn(*mut c_void, *mut c_uint) -> *const HbGlyphPosition,
}

static HB_RUNTIME: OnceLock<Option<HbRuntime>> = OnceLock::new();

fn hb_runtime() -> Option<&'static HbRuntime> {
    HB_RUNTIME
        .get_or_init(|| unsafe {
            let lib = Library::new("libharfbuzz.so.0").ok()?;
            Some(HbRuntime {
                font_create: *lib.get(b"hb_ft_font_create_referenced\0").ok()?,
                font_set_load_flags: *lib.get(b"hb_ft_font_set_load_flags\0").ok()?,
                font_destroy: *lib.get(b"hb_font_destroy\0").ok()?,
                buffer_create: *lib.get(b"hb_buffer_create\0").ok()?,
                buffer_add_utf8: *lib.get(b"hb_buffer_add_utf8\0").ok()?,
                buffer_guess: *lib.get(b"hb_buffer_guess_segment_properties\0").ok()?,
                buffer_destroy: *lib.get(b"hb_buffer_destroy\0").ok()?,
                shape: *lib.get(b"hb_shape\0").ok()?,
                glyph_infos: *lib.get(b"hb_buffer_get_glyph_infos\0").ok()?,
                glyph_positions: *lib.get(b"hb_buffer_get_glyph_positions\0").ok()?,
                _lib: lib,
            })
        })
        .as_ref()
}

impl HbRuntime {
    /// Shape one run at the size selected on `face`, values in 1/64 pixels.
    fn shape(&self, face: FtFace, run: &str) -> Option<Vec<HbGlyph>> {
        // SAFETY: HarfBuzz objects are created and destroyed here, the arrays are read before that.
        unsafe {
            let font = (self.font_create)(face);
            let buffer = (self.buffer_create)();
            (self.font_set_load_flags)(font, FT_LOAD_NO_HINTING);
            (self.buffer_add_utf8)(buffer, run.as_ptr(), run.len() as c_int, 0, run.len() as c_int);
            (self.buffer_guess)(buffer);
            (self.shape)(font, buffer, std::ptr::null(), 0);
            let mut count: c_uint = 0;
            let infos = (self.glyph_infos)(buffer, &mut count);
            let positions = (self.glyph_positions)(buffer, &mut count);
            let glyphs = (!infos.is_null() && !positions.is_null()).then(|| {
                (0..count as usize)
                    .map(|i| {
                        let (info, pos) = (&*infos.add(i), &*positions.add(i));
                        HbGlyph {
                            gid: info.codepoint,
                            cluster: info.cluster as usize,
                            advance: pos.x_advance as f32,
                            dx: pos.x_offset as f32,
                            dy: pos.y_offset as f32,
                        }
                    })
                    .collect()
            });
            (self.buffer_destroy)(buffer);
            (self.font_destroy)(font);
            glyphs
        }
    }
}

// ============================================================================
// Font asset resolution
// ============================================================================

static SYSTEM_SANS_BYTES: OnceLock<Option<Arc<Vec<u8>>>> = OnceLock::new();
static SYSTEM_CJK_BYTES: OnceLock<Option<Arc<Vec<u8>>>> = OnceLock::new();
/// Fonts in use by wallpaper directory and font name, a scene often has 100 texts in the same one.
static SCENE_FONTS: Mutex<Vec<(PathBuf, String, Weak<Vec<u8>>)>> = Mutex::new(Vec::new());

fn read_font_file_bytes(path: &Path) -> Option<Arc<Vec<u8>>> {
    std::fs::read(path).ok().filter(|b| !b.is_empty()).map(Arc::new)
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
    let mut fonts = SCENE_FONTS.lock().ok()?;
    fonts.retain(|(_, _, bytes)| bytes.strong_count() > 0);
    let loaded = fonts.iter().find(|(dir, spec, _)| *dir == resolver.root_dir && spec == font_spec);
    if let Some(bytes) = loaded.and_then(|(_, _, bytes)| bytes.upgrade()) {
        return Some(bytes);
    }
    let bytes = find_font_bytes(resolver, font_spec)?;
    fonts.push((resolver.root_dir.clone(), font_spec.to_string(), Arc::downgrade(&bytes)));
    Some(bytes)
}

fn find_font_bytes(resolver: &AssetResolver, font_spec: &str) -> Option<Arc<Vec<u8>>> {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HAlign {
    Left,
    #[default]
    Center,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VAlign {
    Top,
    #[default]
    Center,
    Bottom,
}

impl HAlign {
    pub fn parse(s: &str) -> Self {
        match s {
            "left" => Self::Left,
            "right" => Self::Right,
            _ => Self::Center,
        }
    }
}

impl VAlign {
    pub fn parse(s: &str) -> Self {
        match s {
            "top" => Self::Top,
            "bottom" => Self::Bottom,
            _ => Self::Center,
        }
    }
}

/// Everything that decides how a text layer is laid out, lengths in scene pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct TextStyle {
    pub pointsize: f32,
    pub halign: HAlign,
    pub valign: VAlign,
    /// Empty border around the text. It never moves the text itself.
    pub padding: Vec2,
    /// Added to every character advance and line height.
    pub spacing: Vec2,
    /// Wrap lines at this width.
    pub max_width: Option<f32>,
    /// `0` is unlimited.
    pub max_rows: u32,
    pub ellipsis: bool,
    /// Stretch wrapped lines to `max_width`.
    pub justify: bool,
    /// Background colour, multiplied with its brightness already.
    pub background: Option<Vec3>,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            pointsize: 32.0,
            halign: HAlign::Center,
            valign: VAlign::Center,
            padding: Vec2::ZERO,
            spacing: Vec2::ZERO,
            max_width: None,
            max_rows: 0,
            ellipsis: false,
            justify: false,
            background: None,
        }
    }
}

/// Text layer texture, rasterized with the system FreeType and HarfBuzz whenever text or style change.
pub struct TextRenderer {
    primary: Option<FtFaceHandle>,
    fallback: Option<FtFaceHandle>,
    pub tex: glow::Texture,
    /// Size of the textured quad in scene pixels, with room for ink outside of the line boxes.
    pub quad: Vec2,
    /// Size of the text with its padding, what scripts see as the layer size.
    pub size: Vec2,
    /// Size of the text alone, in scene pixels. Alignment works on this.
    pub inner: Vec2,
    pub tex_width: u32,
    pub tex_height: u32,
    last: Option<(String, TextStyle, f32)>,
}

impl TextRenderer {
    pub fn new(gl: &glow::Context, resolver: &AssetResolver, font_spec: &str) -> Result<Self> {
        let open = |b: Arc<Vec<u8>>| FtFaceHandle::from_bytes(b);
        let primary = resolve_font_bytes(resolver, font_spec).and_then(open).or_else(|| {
            warn!(font = %font_spec, "could not open font, using the system sans");
            get_system_sans_bytes().and_then(open)
        });
        let tex = unsafe {
            let t = gl
                .create_texture()
                .map_err(|e| anyhow!("glCreateTexture failed for text: {e}"))?;
            gl.bind_texture(glow::TEXTURE_2D, Some(t));
            for (name, value) in [
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR),
                (glow::TEXTURE_MAG_FILTER, glow::LINEAR),
                (glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE),
                (glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, name, value as i32);
            }
            gl.bind_texture(glow::TEXTURE_2D, None);
            t
        };
        Ok(Self {
            primary,
            fallback: get_system_cjk_bytes().and_then(open),
            tex,
            quad: Vec2::ONE,
            size: Vec2::ONE,
            inner: Vec2::ONE,
            tex_width: 1,
            tex_height: 1,
            last: None,
        })
    }

    /// Rasterize and upload when something changed, returns whether it did.
    /// `layer_scale` raises the raster resolution so enlarged layers stay sharp.
    pub fn update(&mut self, gl: &glow::Context, text: &str, style: &TextStyle, layer_scale: Vec2) -> bool {
        // steps of a quarter, so a pulsing layer does not rasterize every frame
        let scale = (layer_scale.abs().max_element().clamp(1.0, 4.0) * 4.0).round() / 4.0;
        let scale = if scale.is_finite() { scale } else { 1.0 };
        if self.last.as_ref().is_some_and(|(t, s, c)| t == text && s == style && *c == scale) {
            return false;
        }
        self.last = Some((text.to_string(), style.clone(), scale));

        let faces: Vec<&FtFaceHandle> = self.primary.iter().chain(&self.fallback).collect();
        if faces.is_empty() {
            return false;
        }
        let Some(mut bitmap) = rasterize_text(&faces, text, style, scale) else {
            return false;
        };
        let mut used = scale;
        let widest = bitmap.width.max(bitmap.height);
        if widest >= MAX_TEXT_TEXTURE && scale > 1.0 {
            used = 1.0;
            match rasterize_text(&faces, text, style, used) {
                Some(b) => bitmap = b,
                None => return false,
            }
        }
        self.upload(gl, &bitmap, style.background);
        self.tex_width = bitmap.width;
        self.tex_height = bitmap.height;
        self.inner = bitmap.inner;
        self.quad = Vec2::new(bitmap.width as f32, bitmap.height as f32) / used;
        self.size = (bitmap.inner + style.padding * 2.0).round();
        true
    }

    fn upload(&self, gl: &glow::Context, bitmap: &TextBitmap, background: Option<Vec3>) {
        // plain text is white with the coverage as alpha, one byte per pixel is enough for that
        let (internal, format, swizzle) = match background {
            None => (glow::R8, glow::RED, [glow::ONE, glow::ONE, glow::ONE, glow::RED]),
            Some(_) => (glow::RGB8, glow::RGB, [glow::RED, glow::GREEN, glow::BLUE, glow::ONE]),
        };
        let blended;
        let pixels: &[u8] = match background {
            None => &bitmap.cov,
            Some(bg) => {
                let bg = bg.clamp(Vec3::ZERO, Vec3::ONE) * 255.0;
                blended = bitmap
                    .cov
                    .iter()
                    .flat_map(|&c| bg.lerp(Vec3::splat(255.0), f32::from(c) / 255.0).to_array())
                    .map(|v| v.round() as u8)
                    .collect::<Vec<_>>();
                &blended
            }
        };
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_image_2d(
                glow::TEXTURE_2D,
                0,
                internal as i32,
                bitmap.width as i32,
                bitmap.height as i32,
                0,
                format,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(pixels)),
            );
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            for (name, value) in [
                (glow::TEXTURE_SWIZZLE_R, swizzle[0]),
                (glow::TEXTURE_SWIZZLE_G, swizzle[1]),
                (glow::TEXTURE_SWIZZLE_B, swizzle[2]),
                (glow::TEXTURE_SWIZZLE_A, swizzle[3]),
                (glow::TEXTURE_MIN_FILTER, glow::LINEAR_MIPMAP_LINEAR),
            ] {
                gl.tex_parameter_i32(glow::TEXTURE_2D, name, value as i32);
            }
            gl.generate_mipmap(glow::TEXTURE_2D);
            gl.tex_parameter_f32(glow::TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0);
            gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.tex);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap(text: &str, width: Option<f32>, rows: u32, ellipsis: bool) -> Vec<String> {
        wrap_and_truncate_lines(text, width, rows, ellipsis, |_| 1.0).into_iter().map(|l| l.text).collect()
    }

    #[test]
    fn word_wrapping_respects_max_width_and_breaks_long_words() {
        assert_eq!(wrap("hello world foo", Some(11.0), 0, false), ["hello world", "foo"]);
        assert_eq!(wrap("abcdefghij", Some(4.0), 0, false), ["abcd", "efgh", "ij"]);
    }

    #[test]
    fn max_rows_and_ellipsis_truncate_cleanly() {
        let lines = wrap("one two three four five", Some(9.0), 2, true);
        assert_eq!(lines.len(), 2);
        assert!(lines[1].ends_with("...") && lines[1].len() <= 9);
        assert_eq!(wrap("a\nb\nc\nd", None, 2, false), ["a", "b"]);
    }

    /// Box sizes the WE editor saved for these fonts and texts.
    #[test]
    fn text_boxes_match_the_editor() {
        let fonts = std::env::home_dir()
            .unwrap()
            .join(".local/share/Steam/steamapps/common/wallpaper_engine/assets/fonts");
        for (font, text, pointsize, expected) in [
            ("RobotoMono-Regular.ttf", "12:34", 32.0, (400.0, 175.0)),
            ("Alcubierre.otf", "12:34", 32.0, (266.0, 156.0)),
            ("Alcubierre.otf", "12:34", 80.0, (668.0, 390.0)),
            ("CursedTimerUlil-Aznm.ttf", "12:34", 32.0, (415.0, 145.0)),
        ] {
            let Ok(bytes) = std::fs::read(fonts.join(font)) else {
                continue;
            };
            let face = FtFaceHandle::from_bytes(Arc::new(bytes)).unwrap();
            for scale in [1.0, 2.0] {
                let style = TextStyle { pointsize, ..Default::default() };
                let b = rasterize_text(&[&face], text, &style, scale).unwrap();
                let off = (b.inner - Vec2::from(expected)).abs();
                assert!(off.x <= 1.0 && off.y <= 1.0, "{font} {text} x{scale}: {} expected {expected:?}", b.inner);
            }
        }
    }
}
