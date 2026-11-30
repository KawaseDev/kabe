use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, OnceLock};

use anyhow::{Result, anyhow};
use glam::{Vec2, Vec3};
use glow::HasContext;
use rusttype::{Font, Scale, point};
use tracing::debug;
use wpe_core::AssetResolver;

static SYSTEM_SANS_FONT: OnceLock<Option<Arc<Font<'static>>>> = OnceLock::new();
static SYSTEM_CJK_FONT: OnceLock<Option<Arc<Font<'static>>>> = OnceLock::new();

fn load_font_file(path: &Path) -> Option<Arc<Font<'static>>> {
    let bytes = std::fs::read(path).ok()?;
    load_font_bytes(bytes)
}

fn load_font_bytes(bytes: Vec<u8>) -> Option<Arc<Font<'static>>> {
    if let Some(f) = Font::try_from_vec(bytes.clone()) {
        return Some(Arc::new(f));
    }
    // Support `.ttc` TrueType Collections via index 0
    Font::try_from_vec_and_index(bytes, 0).map(Arc::new)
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

fn get_system_sans_font() -> Option<Arc<Font<'static>>> {
    SYSTEM_SANS_FONT
        .get_or_init(|| {
            if let Some(p) = fc_match_path("sans-serif") {
                if let Some(f) = load_font_file(&p) {
                    debug!(font = %p.display(), "loaded system sans-serif font via fc-match");
                    return Some(f);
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
                if let Some(f) = load_font_file(Path::new(cand)) {
                    return Some(f);
                }
            }
            None
        })
        .clone()
}

fn get_system_cjk_font() -> Option<Arc<Font<'static>>> {
    SYSTEM_CJK_FONT
        .get_or_init(|| {
            for pat in ["Noto Sans CJK SC", "Noto Sans CJK JP", "sans-serif:lang=zh"] {
                if let Some(p) = fc_match_path(pat) {
                    if let Some(f) = load_font_file(&p) {
                        debug!(font = %p.display(), "loaded system CJK fallback font");
                        return Some(f);
                    }
                }
            }
            const CJK_FALLBACKS: &[&str] = &[
                "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
            ];
            for cand in CJK_FALLBACKS {
                if let Some(f) = load_font_file(Path::new(cand)) {
                    return Some(f);
                }
            }
            None
        })
        .clone()
}

fn resolve_font(resolver: &AssetResolver, font_spec: &str) -> Option<Arc<Font<'static>>> {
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
            format!("fonts/{norm}.otf"),
        ];
        for c in &candidates {
            if let Ok(bytes) = resolver.read_bytes(c) {
                if let Some(f) = load_font_bytes(bytes) {
                    return Some(f);
                }
            }
        }
        // Try matching family name via fc-match only if it doesn't look like a missing file path.
        if !norm.contains('/') && !norm.ends_with(".ttf") && !norm.ends_with(".otf") {
            if let Some(p) = fc_match_path(&norm) {
                if let Some(f) = load_font_file(&p) {
                    return Some(f);
                }
            }
        }
    }
    get_system_sans_font()
}

/// Fast, change-cached UTF-8 text rasterizer backed by `rusttype` + `fontconfig`.
/// Only re-rasterizes & uploads GPU pixels when the rendered string, pointsize, or layout changes.
pub struct TextRenderer {
    primary: Option<Arc<Font<'static>>>,
    fallback_cjk: Option<Arc<Font<'static>>>,
    pub tex: glow::Texture,
    pub width: u32,
    pub height: u32,
    last_text: String,
    last_pointsize: f32,
    last_halign: String,
    last_valign: String,
    last_target_w: u32,
    last_target_h: u32,
    initialized: bool,
}

impl TextRenderer {
    pub fn new(gl: &glow::Context, resolver: &AssetResolver, font_spec: &str) -> Result<Self> {
        let primary = resolve_font(resolver, font_spec);
        let fallback_cjk = get_system_cjk_font();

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
            primary,
            fallback_cjk,
            tex,
            width: 1,
            height: 1,
            last_text: String::new(),
            last_pointsize: -1.0,
            last_halign: String::new(),
            last_valign: String::new(),
            last_target_w: 0,
            last_target_h: 0,
            initialized: false,
        })
    }

    /// Rasterize and upload text pixels ONLY if text/pointsize/alignment/size changed.
    /// Returns `true` if the GPU texture was updated.
    #[allow(clippy::too_many_arguments)]
    pub fn update_if_needed(
        &mut self,
        gl: &glow::Context,
        text: &str,
        pointsize: f32,
        target_size: Vec2,
        halign: &str,
        valign: &str,
        padding: f32,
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

        if self.initialized
            && self.last_text == text
            && (self.last_pointsize - pt).abs() < 0.05
            && self.last_halign == halign
            && self.last_valign == valign
            && self.last_target_w == target_w
            && self.last_target_h == target_h
        {
            return false;
        }

        self.last_text.clear();
        self.last_text.push_str(text);
        self.last_pointsize = pt;
        self.last_halign.clear();
        self.last_halign.push_str(halign);
        self.last_valign.clear();
        self.last_valign.push_str(valign);
        self.last_target_w = target_w;
        self.last_target_h = target_h;
        self.initialized = true;

        let Some(ref primary) = self.primary else {
            return false;
        };

        // Wallpaper Engine pointsize maps roughly to pixel height (~1.333x pt, tuned to match WE).
        let px_height = (pt * 1.333_333).clamp(6.0, 512.0);
        let scale = Scale::uniform(px_height);
        let v_metrics = primary.v_metrics(scale);
        let line_height = (v_metrics.ascent - v_metrics.descent + v_metrics.line_gap).max(px_height);
        let pad = padding.clamp(0.0, 256.0);

        // Layout each line with primary + CJK fallback glyph selection.
        let lines_raw: Vec<&str> = if text.is_empty() {
            vec![""]
        } else {
            text.split('\n').collect()
        };

        struct LaidOutGlyph<'a> {
            glyph: rusttype::PositionedGlyph<'a>,
        }
        let mut laid_lines: Vec<(f32, Vec<LaidOutGlyph<'_>>)> = Vec::with_capacity(lines_raw.len());
        let mut max_line_w = 0.0f32;

        for line in &lines_raw {
            let mut cursor_x = 0.0f32;
            let mut glyphs = Vec::with_capacity(line.len());
            let mut prev_primary_id = None;
            for ch in line.chars() {
                if ch == '\r' {
                    continue;
                }
                let primary_g = primary.glyph(ch);
                let use_fallback = primary_g.id().0 == 0 && !ch.is_whitespace();
                let (font_ref, base_g) = if use_fallback {
                    if let Some(ref cjk) = self.fallback_cjk {
                        prev_primary_id = None;
                        (cjk.as_ref(), cjk.glyph(ch))
                    } else {
                        (primary.as_ref(), primary_g)
                    }
                } else {
                    if let Some(prev) = prev_primary_id {
                        cursor_x += primary.pair_kerning(scale, prev, primary_g.id());
                    }
                    prev_primary_id = Some(primary_g.id());
                    (primary.as_ref(), primary_g)
                };
                let _ = font_ref;
                let scaled = base_g.scaled(scale);
                let h_metrics = scaled.h_metrics();
                let positioned = scaled.positioned(point(cursor_x, v_metrics.ascent));
                cursor_x += h_metrics.advance_width;
                glyphs.push(LaidOutGlyph { glyph: positioned });
            }
            max_line_w = max_line_w.max(cursor_x);
            laid_lines.push((cursor_x, glyphs));
        }

        let total_text_h = (laid_lines.len() as f32) * line_height;
        let tex_w = if target_w > 0 {
            target_w
        } else {
            ((max_line_w + pad * 2.0).ceil() as u32).clamp(2, 2048)
        };
        let tex_h = if target_h > 0 {
            target_h
        } else {
            ((total_text_h + pad * 2.0).ceil() as u32).clamp(2, 2048)
        };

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

        // In Wallpaper Engine, `padding` is external canvas padding around `size` for glow/shadow
        // effects; when an explicit `target_w`/`target_h` box is given, do NOT inset text inside it
        // (otherwise e.g. a 56px wide left-aligned header with padding=32 loses 32px and clips!).
        let inner_pad_x = if target_w > 0 { 0.0 } else { pad };
        let inner_pad_y = if target_h > 0 { 0.0 } else { pad };

        let start_y = match valign.to_ascii_lowercase().as_str() {
            "top" => inner_pad_y,
            "bottom" => ((tex_h as f32) - inner_pad_y - total_text_h).max(0.0),
            _ => (((tex_h as f32) - total_text_h) * 0.5).max(0.0),
        };

        for (line_idx, (line_w, glyphs)) in laid_lines.into_iter().enumerate() {
            let start_x = match halign.to_ascii_lowercase().as_str() {
                "left" => inner_pad_x,
                "right" => ((tex_w as f32) - inner_pad_x - line_w).max(0.0),
                _ => (((tex_w as f32) - line_w) * 0.5).max(0.0),
            };
            let line_y = start_y + (line_idx as f32) * line_height;

            for item in glyphs {
                let Some(bb) = item.glyph.pixel_bounding_box() else {
                    continue;
                };
                let gx0 = (start_x.round() as i32) + bb.min.x;
                let gy0 = (line_y.round() as i32) + bb.min.y;

                item.glyph.draw(|dx, dy, cov| {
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
            gl.bind_texture(glow::TEXTURE_2D, None);
        }

        self.width = tex_w;
        self.height = tex_h;
        true
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.tex);
        }
    }
}
