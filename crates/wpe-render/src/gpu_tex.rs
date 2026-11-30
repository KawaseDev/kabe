use std::path::Path;

use anyhow::{Context, Result, anyhow, bail};
use glam::{Vec2, Vec4};
use glow::HasContext;
use tracing::{debug, warn};
use wpe_formats::{SpriteFrame, TexFile, TexFlags, TexFormat, TexMipmap, TexPayload};
use wpe_video::{AnimatedImage, VideoDecoder, VideoInfo};

// OpenGL compressed texture format constants (guaranteed on GL 4.5+ / Mesa / RADV / RadeonSI)
const GL_COMPRESSED_RGBA_S3TC_DXT1_EXT: u32 = 0x83F1;
const GL_COMPRESSED_RGBA_S3TC_DXT3_EXT: u32 = 0x83F2;
const GL_COMPRESSED_RGBA_S3TC_DXT5_EXT: u32 = 0x83F3;
const GL_COMPRESSED_RGBA_BPTC_UNORM: u32 = 0x8E8C;
const GL_ETC1_RGB8_OES: u32 = 0x8D64;
const GL_COMPRESSED_RGBA8_ETC2_EAC: u32 = 0x9278;
const GL_TEXTURE_MAX_ANISOTROPY_EXT: u32 = 0x84FE;

/// Dynamic/animated backing source for a [`GpuTexture`].
pub enum AnimatedTexSource {
    Static,
    Video {
        decoder: VideoDecoder,
        info: VideoInfo,
        accum_sec: f64,
        frame_interval_sec: f64,
    },
    Gif {
        image: AnimatedImage,
        elapsed_sec: f64,
        last_frame_idx: usize,
        total_duration_sec: f64,
    },
}

/// GPU-resident OpenGL texture with Wallpaper Engine metadata, sprite frames,
/// and optional PTS-paced video / animated GIF decoding.
pub struct GpuTexture {
    pub tex: glow::Texture,
    pub tex_width: u32,
    pub tex_height: u32,
    pub img_width: u32,
    pub img_height: u32,
    pub format: TexFormat,
    pub flags: TexFlags,
    pub sprite_frames: Vec<SpriteFrame>,
    pub gif_width: u32,
    pub gif_height: u32,
    pub animated: AnimatedTexSource,
}

impl GpuTexture {
    /// Upload a parsed Wallpaper Engine `.tex` file directly to OpenGL without CPU
    /// decompression of DXT1/DXT3/DXT5/BC7 blocks.
    pub fn upload_tex_file(
        gl: &glow::Context,
        tex_file: &TexFile,
        prefer_vaapi: bool,
    ) -> Result<Self> {
        match &tex_file.payload {
            TexPayload::VideoMp4(mp4_bytes) => {
                Self::upload_video_memory(gl, mp4_bytes.clone(), tex_file.flags, prefer_vaapi)
            }
            TexPayload::Rgba8 {
                width,
                height,
                data,
            } => {
                let expected = (*width as usize)
                    .saturating_mul(*height as usize)
                    .saturating_mul(4);
                if *width == 0 || *height == 0 || data.len() < expected {
                    bail!(
                        "invalid RGBA8 tex payload ({width}x{height}, {} bytes)",
                        data.len()
                    );
                }
                let tex = upload_rgba8_texture(gl, *width, *height, &data[..expected], tex_file.flags)?;
                Ok(Self {
                    tex,
                    tex_width: *width,
                    tex_height: *height,
                    img_width: if tex_file.img_width > 0 {
                        tex_file.img_width
                    } else {
                        *width
                    },
                    img_height: if tex_file.img_height > 0 {
                        tex_file.img_height
                    } else {
                        *height
                    },
                    format: TexFormat::Rgba8888,
                    flags: tex_file.flags,
                    sprite_frames: tex_file.sprite_frames.clone(),
                    gif_width: tex_file.gif_width,
                    gif_height: tex_file.gif_height,
                    animated: AnimatedTexSource::Static,
                })
            }
            TexPayload::Raw { format, mipmaps } => {
                let (tex, mip0_w, mip0_h) = upload_raw_mipmaps(gl, *format, mipmaps, tex_file.flags)?;
                let tex_w = if tex_file.tex_width > 0 {
                    tex_file.tex_width
                } else {
                    mip0_w
                };
                let tex_h = if tex_file.tex_height > 0 {
                    tex_file.tex_height
                } else {
                    mip0_h
                };
                let img_w = if tex_file.img_width > 0 {
                    tex_file.img_width
                } else {
                    mip0_w
                };
                let img_h = if tex_file.img_height > 0 {
                    tex_file.img_height
                } else {
                    mip0_h
                };
                Ok(Self {
                    tex,
                    tex_width: tex_w,
                    tex_height: tex_h,
                    img_width: img_w,
                    img_height: img_h,
                    format: *format,
                    flags: tex_file.flags,
                    sprite_frames: tex_file.sprite_frames.clone(),
                    gif_width: tex_file.gif_width,
                    gif_height: tex_file.gif_height,
                    animated: AnimatedTexSource::Static,
                })
            }
        }
    }

    /// Load an external user/preset texture file (`.mp4`, `.webm`, `.mkv`, `.gif`, `.png`, `.jpg`, `.webp`).
    pub fn load_external_file(
        gl: &glow::Context,
        path: &Path,
        prefer_vaapi: bool,
    ) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if matches!(ext.as_str(), "mp4" | "webm" | "mkv" | "mov" | "avi" | "m4v") {
            let mut decoder = VideoDecoder::open_file(path, prefer_vaapi)
                .with_context(|| format!("failed to open external video {}", path.display()))?;
            let info = decoder.info();
            let (w, h, rgba, _) = decoder
                .next_frame_rgba()
                .with_context(|| format!("failed to decode first frame of {}", path.display()))?;
            let tex = upload_rgba8_texture(gl, w, h, &rgba, TexFlags::CLAMP_UVS)?;
            let fps = if info.fps.is_finite() && info.fps > 1.0 {
                info.fps.min(60.0)
            } else {
                30.0
            };
            debug!(
                path = %path.display(),
                width = w,
                height = h,
                fps,
                "loaded external video texture"
            );
            return Ok(Self {
                tex,
                tex_width: w,
                tex_height: h,
                img_width: w,
                img_height: h,
                format: TexFormat::Rgba8888,
                flags: TexFlags::CLAMP_UVS,
                sprite_frames: Vec::new(),
                gif_width: w,
                gif_height: h,
                animated: AnimatedTexSource::Video {
                    decoder,
                    info,
                    accum_sec: 0.0,
                    frame_interval_sec: 1.0 / fps,
                },
            });
        }

        let img = AnimatedImage::open(path)
            .with_context(|| format!("failed to load external image {}", path.display()))?;
        let w = img.width;
        let h = img.height;
        let tex = upload_rgba8_texture(gl, w, h, &img.frames[0].rgba, TexFlags::CLAMP_UVS)?;
        let animated = if img.is_animated() {
            let total = img.total_duration_sec().max(0.01);
            AnimatedTexSource::Gif {
                image: img,
                elapsed_sec: 0.0,
                last_frame_idx: 0,
                total_duration_sec: total,
            }
        } else {
            AnimatedTexSource::Static
        };

        Ok(Self {
            tex,
            tex_width: w,
            tex_height: h,
            img_width: w,
            img_height: h,
            format: TexFormat::Rgba8888,
            flags: TexFlags::CLAMP_UVS,
            sprite_frames: Vec::new(),
            gif_width: w,
            gif_height: h,
            animated,
        })
    }

    fn upload_video_memory(
        gl: &glow::Context,
        mp4_bytes: Vec<u8>,
        flags: TexFlags,
        prefer_vaapi: bool,
    ) -> Result<Self> {
        let mut decoder = VideoDecoder::open_memory(mp4_bytes, prefer_vaapi)
            .context("failed to open embedded .tex MP4 video")?;
        let info = decoder.info();
        let (w, h, rgba, _) = decoder
            .next_frame_rgba()
            .context("failed to decode initial frame of embedded .tex MP4")?;
        let tex = upload_rgba8_texture(gl, w, h, &rgba, flags)?;
        let fps = if info.fps.is_finite() && info.fps > 1.0 {
            info.fps.min(60.0)
        } else {
            30.0
        };
        Ok(Self {
            tex,
            tex_width: w,
            tex_height: h,
            img_width: w,
            img_height: h,
            format: TexFormat::Rgba8888,
            flags,
            sprite_frames: Vec::new(),
            gif_width: w,
            gif_height: h,
            animated: AnimatedTexSource::Video {
                decoder,
                info,
                accum_sec: 0.0,
                frame_interval_sec: 1.0 / fps,
            },
        })
    }

    /// Create a 1x1 solid RGBA8 fallback texture (white, transparent black, flat normal, etc.).
    pub fn create_solid_rgba(gl: &glow::Context, rgba: [u8; 4]) -> Result<Self> {
        let tex = upload_rgba8_texture(gl, 1, 1, &rgba, TexFlags::CLAMP_UVS)?;
        Ok(Self {
            tex,
            tex_width: 1,
            tex_height: 1,
            img_width: 1,
            img_height: 1,
            format: TexFormat::Rgba8888,
            flags: TexFlags::CLAMP_UVS,
            sprite_frames: Vec::new(),
            gif_width: 1,
            gif_height: 1,
            animated: AnimatedTexSource::Static,
        })
    }

    /// Returns `true` if this texture is backed by a video, animated GIF, or sprite sheet.
    pub fn is_animated(&self) -> bool {
        !matches!(self.animated, AnimatedTexSource::Static) || !self.sprite_frames.is_empty()
    }

    /// Advance animated video/GIF textures ONLY when their next frame PTS/duration is due.
    /// Returns `true` if new pixel data was uploaded to the GPU this frame.
    pub fn update(&mut self, gl: &glow::Context, dt: f32) -> bool {
        if dt <= 0.0 || !dt.is_finite() {
            return false;
        }
        match &mut self.animated {
            AnimatedTexSource::Static => false,
            AnimatedTexSource::Video {
                decoder,
                accum_sec,
                frame_interval_sec,
                ..
            } => {
                *accum_sec += dt as f64;
                if *accum_sec < *frame_interval_sec {
                    return false;
                }
                // Consume one interval (cap catch-up so stalls never decode bursts)
                *accum_sec = (*accum_sec - *frame_interval_sec).min(*frame_interval_sec);
                match decoder.next_frame_rgba() {
                    Ok((w, h, rgba, _)) => {
                        unsafe {
                            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
                            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                            if w == self.tex_width && h == self.tex_height {
                                gl.tex_sub_image_2d(
                                    glow::TEXTURE_2D,
                                    0,
                                    0,
                                    0,
                                    w as i32,
                                    h as i32,
                                    glow::RGBA,
                                    glow::UNSIGNED_BYTE,
                                    glow::PixelUnpackData::Slice(Some(&rgba)),
                                );
                            } else {
                                gl.tex_image_2d(
                                    glow::TEXTURE_2D,
                                    0,
                                    glow::RGBA8 as i32,
                                    w as i32,
                                    h as i32,
                                    0,
                                    glow::RGBA,
                                    glow::UNSIGNED_BYTE,
                                    glow::PixelUnpackData::Slice(Some(&rgba)),
                                );
                                self.tex_width = w;
                                self.tex_height = h;
                                self.img_width = w;
                                self.img_height = h;
                            }
                            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                            if !self.flags.contains(TexFlags::NO_INTERPOLATION)
                                && (self.tex_width > 1 || self.tex_height > 1)
                            {
                                gl.generate_mipmap(glow::TEXTURE_2D);
                            }
                            gl.bind_texture(glow::TEXTURE_2D, None);
                        }
                        true
                    }
                    Err(e) => {
                        warn!(error = %e, "failed decoding next video texture frame");
                        false
                    }
                }
            }
            AnimatedTexSource::Gif {
                image,
                elapsed_sec,
                last_frame_idx,
                total_duration_sec,
            } => {
                if image.frames.len() <= 1 || *total_duration_sec <= 0.0 {
                    return false;
                }
                *elapsed_sec = (*elapsed_sec + dt as f64).rem_euclid(*total_duration_sec);
                let mut t = *elapsed_sec;
                let mut target_idx = image.frames.len() - 1;
                for (i, f) in image.frames.iter().enumerate() {
                    if t < f.duration_sec {
                        target_idx = i;
                        break;
                    }
                    t -= f.duration_sec;
                }
                if target_idx == *last_frame_idx {
                    return false;
                }
                *last_frame_idx = target_idx;
                let frame = &image.frames[target_idx];
                unsafe {
                    gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
                    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                    gl.tex_sub_image_2d(
                        glow::TEXTURE_2D,
                        0,
                        0,
                        0,
                        image.width as i32,
                        image.height as i32,
                        glow::RGBA,
                        glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(Some(&frame.rgba)),
                    );
                    gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                    if !self.flags.contains(TexFlags::NO_INTERPOLATION)
                        && (self.tex_width > 1 || self.tex_height > 1)
                    {
                        gl.generate_mipmap(glow::TEXTURE_2D);
                    }
                    gl.bind_texture(glow::TEXTURE_2D, None);
                }
                true
            }
        }
    }

    /// `g_TextureNResolution` (`tex_w, tex_h, img_w, img_h`).
    #[inline]
    pub fn resolution_vec4(&self) -> Vec4 {
        Vec4::new(
            self.tex_width.max(1) as f32,
            self.tex_height.max(1) as f32,
            self.img_width.max(1) as f32,
            self.img_height.max(1) as f32,
        )
    }

    /// `g_TextureNTexel` (`1/tex_w, 1/tex_h, tex_w, tex_h`).
    #[inline]
    pub fn texel_vec4(&self) -> Vec4 {
        let w = self.tex_width.max(1) as f32;
        let h = self.tex_height.max(1) as f32;
        Vec4::new(1.0 / w, 1.0 / h, w, h)
    }

    /// Compute `g_Texture0Translation` and `g_Texture0Rotation` for a sprite-sheet frame index.
    pub fn sprite_frame_transform(&self, frame_idx: usize) -> (Vec2, Vec4) {
        let Some(f) = self.sprite_frames.get(frame_idx) else {
            return (Vec2::ZERO, Vec4::new(1.0, 0.0, 0.0, 1.0));
        };
        let tw = self.tex_width.max(1) as f32;
        let th = self.tex_height.max(1) as f32;
        let trans = Vec2::new(f.x / tw, f.y / th);
        let rot = Vec4::new(
            f.width1 / tw,
            f.height2 / th,
            f.width2 / tw,
            f.height1 / th,
        );
        (trans, rot)
    }

    /// Normalized `(u0, v0, u1, v1)` rectangles for each sprite frame (used by `wpe-particles`).
    pub fn sprite_uv_rects(&self) -> Vec<(f32, f32, f32, f32)> {
        if self.sprite_frames.is_empty() {
            return Vec::new();
        }
        let tw = self.tex_width.max(1) as f32;
        let th = self.tex_height.max(1) as f32;
        self.sprite_frames
            .iter()
            .map(|f| {
                let u0 = f.x / tw;
                let v0 = f.y / th;
                let u1 = (f.x + f.width1 + f.width2) / tw;
                let v1 = (f.y + f.height1 + f.height2) / th;
                (u0.min(u1), v0.min(v1), u0.max(u1), v0.max(v1))
            })
            .collect()
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.tex);
        }
    }
}

fn apply_sampler_params(gl: &glow::Context, flags: TexFlags, has_mipmaps: bool) {
    let wrap = if flags.contains(TexFlags::CLAMP_UVS_BORDER) {
        glow::CLAMP_TO_BORDER as i32
    } else if flags.contains(TexFlags::CLAMP_UVS) {
        glow::CLAMP_TO_EDGE as i32
    } else {
        glow::REPEAT as i32
    };

    let (min_filter, mag_filter) = if flags.contains(TexFlags::NO_INTERPOLATION) {
        let min_f = if has_mipmaps {
            glow::NEAREST_MIPMAP_NEAREST as i32
        } else {
            glow::NEAREST as i32
        };
        (min_f, glow::NEAREST as i32)
    } else {
        let min_f = if has_mipmaps {
            glow::LINEAR_MIPMAP_LINEAR as i32
        } else {
            glow::LINEAR as i32
        };
        (min_f, glow::LINEAR as i32)
    };

    unsafe {
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, wrap);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, wrap);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, min_filter);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, mag_filter);
        if !flags.contains(TexFlags::NO_INTERPOLATION) {
            gl.tex_parameter_f32(glow::TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.0);
        }
    }
}

fn upload_rgba8_texture(
    gl: &glow::Context,
    width: u32,
    height: u32,
    rgba: &[u8],
    flags: TexFlags,
) -> Result<glow::Texture> {
    let w = width.max(1);
    let h = height.max(1);
    let expected = (w as usize) * (h as usize) * 4;
    if rgba.len() < expected {
        bail!("RGBA8 upload buffer too small ({} < {expected})", rgba.len());
    }
    unsafe {
        let tex = gl
            .create_texture()
            .map_err(|e| anyhow!("glCreateTexture failed: {e}"))?;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            w as i32,
            h as i32,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(Some(&rgba[..expected])),
        );
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        let gen_mips = !flags.contains(TexFlags::NO_INTERPOLATION) && (w > 1 || h > 1);
        if gen_mips {
            gl.generate_mipmap(glow::TEXTURE_2D);
        } else {
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
        }
        apply_sampler_params(gl, flags, gen_mips);
        gl.bind_texture(glow::TEXTURE_2D, None);
        Ok(tex)
    }
}

fn compressed_block_bytes(format: TexFormat) -> Option<(u32, usize)> {
    match format {
        TexFormat::Dxt1 => Some((GL_COMPRESSED_RGBA_S3TC_DXT1_EXT, 8)),
        TexFormat::Dxt3 => Some((GL_COMPRESSED_RGBA_S3TC_DXT3_EXT, 16)),
        TexFormat::Dxt5 => Some((GL_COMPRESSED_RGBA_S3TC_DXT5_EXT, 16)),
        TexFormat::Bc7 => Some((GL_COMPRESSED_RGBA_BPTC_UNORM, 16)),
        TexFormat::Etc1Rgb8 => Some((GL_ETC1_RGB8_OES, 8)),
        TexFormat::Etc2Rgba8 => Some((GL_COMPRESSED_RGBA8_ETC2_EAC, 16)),
        _ => None,
    }
}

fn uncompressed_gl_spec(format: TexFormat) -> Option<(i32, u32, u32, usize)> {
    // Returns (internal_format, pixel_format, pixel_type, bytes_per_pixel)
    match format {
        TexFormat::Rgba8888 => Some((glow::RGBA8 as i32, glow::RGBA, glow::UNSIGNED_BYTE, 4)),
        TexFormat::Rgb888 => Some((glow::RGB8 as i32, glow::RGB, glow::UNSIGNED_BYTE, 3)),
        TexFormat::Rgb565 => Some((
            glow::RGB565 as i32,
            glow::RGB,
            glow::UNSIGNED_SHORT_5_6_5,
            2,
        )),
        TexFormat::Rg88 => Some((glow::RG8 as i32, glow::RG, glow::UNSIGNED_BYTE, 2)),
        TexFormat::R8 => Some((glow::R8 as i32, glow::RED, glow::UNSIGNED_BYTE, 1)),
        TexFormat::Rg16f => Some((glow::RG16F as i32, glow::RG, glow::HALF_FLOAT, 4)),
        TexFormat::R16f => Some((glow::R16F as i32, glow::RED, glow::HALF_FLOAT, 2)),
        TexFormat::Rgba16f => Some((glow::RGBA16F as i32, glow::RGBA, glow::HALF_FLOAT, 8)),
        TexFormat::Rgb16f => Some((glow::RGB16F as i32, glow::RGB, glow::HALF_FLOAT, 6)),
        TexFormat::Rgb10a2 => Some((
            glow::RGB10_A2 as i32,
            glow::RGBA,
            glow::UNSIGNED_INT_2_10_10_10_REV,
            4,
        )),
        _ => None,
    }
}

fn upload_raw_mipmaps(
    gl: &glow::Context,
    format: TexFormat,
    mipmaps: &[TexMipmap],
    flags: TexFlags,
) -> Result<(glow::Texture, u32, u32)> {
    if mipmaps.is_empty() {
        bail!("raw TEX has 0 mipmaps");
    }

    let mip0_w = mipmaps[0].width.max(1);
    let mip0_h = mipmaps[0].height.max(1);

    unsafe {
        let tex = gl
            .create_texture()
            .map_err(|e| anyhow!("glCreateTexture failed: {e}"))?;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);

        let mut uploaded_levels = 0i32;

        if let Some((gl_internal, block_bytes)) = compressed_block_bytes(format) {
            for (level, mip) in mipmaps.iter().enumerate() {
                if mip.width == 0 || mip.height == 0 || mip.data.is_empty() {
                    break;
                }
                let bw = (mip.width as usize).div_ceil(4).max(1);
                let bh = (mip.height as usize).div_ceil(4).max(1);
                let expected = bw.saturating_mul(bh).saturating_mul(block_bytes);
                if mip.data.len() < expected {
                    if level == 0 {
                        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                        gl.bind_texture(glow::TEXTURE_2D, None);
                        gl.delete_texture(tex);
                        bail!(
                            "compressed {format:?} mip0 too small ({} < {expected} for {}x{})",
                            mip.data.len(),
                            mip.width,
                            mip.height
                        );
                    }
                    break;
                }
                gl.compressed_tex_image_2d(
                    glow::TEXTURE_2D,
                    level as i32,
                    gl_internal as i32,
                    mip.width as i32,
                    mip.height as i32,
                    0,
                    expected as i32,
                    &mip.data[..expected],
                );
                uploaded_levels += 1;
            }
        } else if let Some((internal, px_fmt, px_type, bpp)) = uncompressed_gl_spec(format) {
            for (level, mip) in mipmaps.iter().enumerate() {
                if mip.width == 0 || mip.height == 0 || mip.data.is_empty() {
                    break;
                }
                let expected = (mip.width as usize)
                    .saturating_mul(mip.height as usize)
                    .saturating_mul(bpp);
                if mip.data.len() < expected {
                    if level == 0 {
                        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                        gl.bind_texture(glow::TEXTURE_2D, None);
                        gl.delete_texture(tex);
                        bail!(
                            "uncompressed {format:?} mip0 too small ({} < {expected} for {}x{})",
                            mip.data.len(),
                            mip.width,
                            mip.height
                        );
                    }
                    break;
                }
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    level as i32,
                    internal,
                    mip.width as i32,
                    mip.height as i32,
                    0,
                    px_fmt,
                    px_type,
                    glow::PixelUnpackData::Slice(Some(&mip.data[..expected])),
                );
                uploaded_levels += 1;
            }
        } else {
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.bind_texture(glow::TEXTURE_2D, None);
            gl.delete_texture(tex);
            bail!("unsupported TEX format for OpenGL upload: {format:?}");
        }

        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        let is_compressed = compressed_block_bytes(format).is_some();
        let can_gen_mips = !is_compressed
            && uploaded_levels == 1
            && !flags.contains(TexFlags::NO_INTERPOLATION)
            && (mip0_w > 1 || mip0_h > 1);
        let has_mipmaps = if can_gen_mips {
            gl.generate_mipmap(glow::TEXTURE_2D);
            true
        } else {
            let max_level = (uploaded_levels - 1).max(0);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, max_level);
            uploaded_levels > 1
        };
        apply_sampler_params(gl, flags, has_mipmaps);
        gl.bind_texture(glow::TEXTURE_2D, None);

        Ok((tex, mip0_w, mip0_h))
    }
}
