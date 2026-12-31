use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use glam::{Vec2, Vec4};
use glow::HasContext;
use tracing::{debug, warn};
use wpe_core::AssetBytes;
use wpe_formats::{SpriteFrame, TexFile, TexFlags, TexFormat, TexLayout, TexMipmap, TexPayload};
use wpe_video::{AnimatedImage, DecodedFrame, DmaBufFrame};

use crate::egl_ctx::EglDmaBufImporter;
use crate::media_art::MediaCover;
use crate::video_worker::{VideoSource, VideoWorker};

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
    /// Video texture not yet opened on VA-API/FFmpeg; opened lazily on first visible frame.
    LazyVideo {
        source: VideoSource,
        prefer_vaapi: bool,
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
        /// Decoder thread that is opening the video, set by [`GpuTexture::prepare`].
        opening: Option<VideoWorker>,
        failed: bool,
    },
    Video {
        worker: VideoWorker,
        accum_sec: f64,
        frame_interval_sec: f64,
        inactive_sec: f64,
        prefer_vaapi: bool,
        max_video_size: Option<(u32, u32)>,
        source: VideoSource,
        dmabuf_importer: Option<EglDmaBufImporter>,
        current_egl_image: *mut c_void,
        _current_dmabuf: Option<DmaBufFrame>,
    },
    Gif {
        image: AnimatedImage,
        elapsed_sec: f64,
        last_frame_idx: usize,
        total_duration_sec: f64,
    },
}

/// GPU-resident OpenGL texture with Wallpaper Engine metadata, sprite frames,
/// and optional PTS-paced video (zero-copy VA-API DMABUF -> EGLImage) / animated GIF decoding.
pub struct GpuTexture {
    pub tex: glow::Texture,
    pub tex_width: u32,
    pub tex_height: u32,
    pub img_width: u32,
    pub img_height: u32,
    /// Native/authored pixel size (before VA-API VPP downscaling for video textures).
    pub native_width: u32,
    pub native_height: u32,
    pub format: TexFormat,
    pub flags: TexFlags,
    pub sprite_frames: Vec<SpriteFrame>,
    pub gif_width: u32,
    pub gif_height: u32,
    pub animated: AnimatedTexSource,
}

impl GpuTexture {
    /// Video texture of a `.tex` file, streamed from disk when it is stored uncompressed.
    pub fn from_video_layout(
        gl: &glow::Context,
        layout: &TexLayout,
        bytes: &AssetBytes,
        prefer_vaapi: bool,
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
    ) -> Result<Self> {
        let mip0 = &layout.pages[0][0];
        let source = if mip0.lz4_size.is_none() {
            let start = bytes.range.start as u64;
            VideoSource::FileRange {
                path: bytes.file.clone(),
                start: start + mip0.range.start as u64,
                end: start + mip0.range.end as u64,
            }
        } else {
            VideoSource::Memory(Arc::new(mip0.read(bytes)?.into_owned()))
        };
        Self::create_lazy_video(
            gl,
            source,
            layout.img_width,
            layout.img_height,
            layout.flags,
            prefer_vaapi,
            dmabuf_importer,
            max_video_size,
        )
    }

    /// Stand-in with the final sizes and frames while the pixels are still being decoded.
    /// `tex` stays owned by the caller, the whole value is replaced after the upload.
    pub fn pending(tex: glow::Texture, layout: &TexLayout) -> Self {
        let (mip0_w, mip0_h) = (layout.pages[0][0].width, layout.pages[0][0].height);
        let encoded = layout.free_image_format >= 0;
        let or_mip0 = |v: u32, mip: u32| if v > 0 { v } else { mip };
        let img_width = or_mip0(layout.img_width, mip0_w);
        let img_height = or_mip0(layout.img_height, mip0_h);
        // same rule as the padding crop in `upload_tex_file`
        let cropped = !encoded
            && layout.sprite_frames.is_empty()
            && img_width <= mip0_w
            && img_height <= mip0_h
            && (img_width < mip0_w || img_height < mip0_h);
        let (tex_width, tex_height) = if encoded {
            (mip0_w, mip0_h)
        } else if cropped {
            (img_width, img_height)
        } else {
            (or_mip0(layout.tex_width, mip0_w), or_mip0(layout.tex_height, mip0_h))
        };
        Self {
            tex,
            tex_width,
            tex_height,
            img_width,
            img_height,
            native_width: img_width,
            native_height: img_height,
            format: if encoded { TexFormat::Rgba8888 } else { layout.format },
            flags: layout.flags,
            sprite_frames: layout.sprite_frames.clone(),
            gif_width: layout.gif_width,
            gif_height: layout.gif_height,
            animated: AnimatedTexSource::Static,
        }
    }

    /// Upload a parsed Wallpaper Engine `.tex` file directly to OpenGL without CPU
    /// decompression of DXT1/DXT3/DXT5/BC7 blocks.
    pub fn upload_tex_file(
        gl: &glow::Context,
        tex_file: &TexFile,
        prefer_vaapi: bool,
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
    ) -> Result<Self> {
        match &tex_file.payload {
            TexPayload::VideoMp4(mp4_bytes) => Self::create_lazy_video(
                gl,
                VideoSource::Memory(Arc::new(mp4_bytes.clone())),
                tex_file.img_width,
                tex_file.img_height,
                tex_file.flags,
                prefer_vaapi,
                dmabuf_importer,
                max_video_size,
            ),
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
                let img_w = if tex_file.img_width > 0 {
                    tex_file.img_width
                } else {
                    *width
                };
                let img_h = if tex_file.img_height > 0 {
                    tex_file.img_height
                } else {
                    *height
                };
                Ok(Self {
                    tex,
                    tex_width: *width,
                    tex_height: *height,
                    img_width: img_w,
                    img_height: img_h,
                    native_width: img_w,
                    native_height: img_h,
                    format: TexFormat::Rgba8888,
                    flags: tex_file.flags,
                    sprite_frames: tex_file.sprite_frames.clone(),
                    gif_width: tex_file.gif_width,
                    gif_height: tex_file.gif_height,
                    animated: AnimatedTexSource::Static,
                })
            }
            TexPayload::Raw { format, mipmaps } => {
                let (mut tex, mip0_w, mip0_h) =
                    upload_raw_mipmaps(gl, *format, mipmaps, tex_file.flags)?;
                let mut tex_w = if tex_file.tex_width > 0 {
                    tex_file.tex_width
                } else {
                    mip0_w
                };
                let mut tex_h = if tex_file.tex_height > 0 {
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

                // Wallpaper Engine pads non-POT / non-block-aligned DXT textures to larger
                // `tex_w x tex_h` while storing the logical artwork in the top-left `img_w x img_h`
                // and authoring quad/puppet UVs in `[0..1]` of `img_w x img_h`. Crop padded
                // non-spritesheet textures on the GPU once at load so every shader, puppet,
                // mask, and repeating texture samples exact unshifted artwork pixels!
                if tex_file.sprite_frames.is_empty()
                    && img_w > 0
                    && img_h > 0
                    && img_w <= mip0_w
                    && img_h <= mip0_h
                    && (img_w < mip0_w || img_h < mip0_h)
                {
                    if let Ok(cropped) = crop_padded_texture_gpu(
                        gl,
                        tex,
                        mip0_w,
                        mip0_h,
                        img_w,
                        img_h,
                        *format,
                        tex_file.flags,
                    ) {
                        unsafe {
                            gl.delete_texture(tex);
                        }
                        tex = cropped;
                        tex_w = img_w;
                        tex_h = img_h;
                    }
                }

                Ok(Self {
                    tex,
                    tex_width: tex_w,
                    tex_height: tex_h,
                    img_width: img_w,
                    img_height: img_h,
                    native_width: img_w,
                    native_height: img_h,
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
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
    ) -> Result<Self> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if matches!(ext.as_str(), "mp4" | "webm" | "mkv" | "mov" | "avi" | "m4v") {
            return Self::create_lazy_video(
                gl,
                VideoSource::File(path.to_path_buf()),
                0,
                0,
                TexFlags::CLAMP_UVS,
                prefer_vaapi,
                dmabuf_importer,
                max_video_size,
            );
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
            native_width: w,
            native_height: h,
            format: TexFormat::Rgba8888,
            flags: TexFlags::CLAMP_UVS,
            sprite_frames: Vec::new(),
            gif_width: w,
            gif_height: h,
            animated,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn create_lazy_video(
        gl: &glow::Context,
        source: VideoSource,
        hint_width: u32,
        hint_height: u32,
        flags: TexFlags,
        prefer_vaapi: bool,
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
    ) -> Result<Self> {
        let tex = upload_video_rgba8_texture(gl, 1, 1, &[0, 0, 0, 255], flags)?;
        let nat_w = hint_width.max(1);
        let nat_h = hint_height.max(1);
        Ok(Self {
            tex,
            tex_width: 1,
            tex_height: 1,
            img_width: 1,
            img_height: 1,
            native_width: nat_w,
            native_height: nat_h,
            format: TexFormat::Rgba8888,
            flags,
            sprite_frames: Vec::new(),
            gif_width: nat_w,
            gif_height: nat_h,
            animated: AnimatedTexSource::LazyVideo {
                source,
                prefer_vaapi,
                dmabuf_importer,
                max_video_size,
                opening: None,
                failed: false,
            },
        })
    }

    /// Start opening a `LazyVideo` in the background. [`Self::update`] waits for it, so several
    /// videos that become visible in the same frame open in parallel.
    pub fn prepare(&mut self) {
        if let AnimatedTexSource::LazyVideo {
            source,
            prefer_vaapi,
            dmabuf_importer,
            max_video_size,
            opening,
            failed,
        } = &mut self.animated
            && opening.is_none()
            && !*failed
        {
            match VideoWorker::start(
                source.clone(),
                *prefer_vaapi,
                *max_video_size,
                dmabuf_importer.is_some(),
            ) {
                Ok(worker) => *opening = Some(worker),
                Err(e) => {
                    warn!(error = %e, "failed starting video texture thread");
                    *failed = true;
                }
            }
        }
    }

    /// Wait for the decoder of a `LazyVideo` and bind its first frame.
    fn materialize_lazy_video(&mut self, gl: &glow::Context) -> bool {
        self.prepare();
        let AnimatedTexSource::LazyVideo {
            source,
            prefer_vaapi,
            dmabuf_importer,
            max_video_size,
            opening,
            failed,
        } = &mut self.animated
        else {
            return false;
        };
        let Some(mut worker) = opening.take() else {
            return false;
        };
        let info = match worker.wait_opened() {
            Ok(info) => info,
            Err(e) => {
                warn!(error = %e, "failed lazily opening video texture decoder");
                *failed = true;
                return false;
            }
        };
        let fps = if info.fps.is_finite() && info.fps > 1.0 {
            info.fps.min(60.0)
        } else {
            30.0
        };
        if info.width > 0 && info.height > 0 {
            self.native_width = info.width;
            self.native_height = info.height;
        }

        self.tex_width = 0;
        self.tex_height = 0;
        self.animated = AnimatedTexSource::Video {
            worker,
            accum_sec: 0.0,
            frame_interval_sec: 1.0 / fps,
            inactive_sec: 0.0,
            prefer_vaapi: *prefer_vaapi,
            max_video_size: *max_video_size,
            source: source.clone(),
            dmabuf_importer: dmabuf_importer.take(),
            current_egl_image: std::ptr::null_mut(),
            _current_dmabuf: None,
        };
        // a frame that cant be imported switches the decoder to RGBA, at most one more DMABUF
        // frame is already on its way then
        (0..3).any(|_| self.show_next_video_frame(gl))
    }

    /// Show the frame at `seconds` of an open video.
    pub fn seek_video(&mut self, gl: &glow::Context, seconds: f32) -> bool {
        let AnimatedTexSource::Video { worker, accum_sec, .. } = &mut self.animated else {
            return false;
        };
        worker.seek(f64::from(seconds));
        *accum_sec = 0.0;
        self.show_next_video_frame(gl)
    }

    /// Take the next decoded frame and bind it to `self.tex`.
    fn show_next_video_frame(&mut self, gl: &glow::Context) -> bool {
        let AnimatedTexSource::Video {
            worker,
            dmabuf_importer,
            current_egl_image,
            _current_dmabuf,
            ..
        } = &mut self.animated
        else {
            return false;
        };
        let old_egl_image = *current_egl_image;
        match worker.next_frame() {
            Ok(DecodedFrame::DmaBuf(dmabuf)) => {
                let Some(importer) = dmabuf_importer.as_ref() else {
                    return false;
                };
                match importer.import_dmabuf_into_tex2d(gl, self.tex, &dmabuf, self.flags) {
                    Ok(new_egl_image) => {
                        self.tex_width = dmabuf.width.max(1);
                        self.tex_height = dmabuf.height.max(1);
                        self.img_width = self.tex_width;
                        self.img_height = self.tex_height;
                        // the old image may only go away after the new one is bound
                        *current_egl_image = new_egl_image;
                        *_current_dmabuf = Some(dmabuf);
                        importer.destroy_image(old_egl_image);
                        true
                    }
                    Err(e) => {
                        warn!(error = %e, "DMABUF EGLImage import failed; falling back to RGBA video upload");
                        worker.disable_dmabuf();
                        *current_egl_image = std::ptr::null_mut();
                        *_current_dmabuf = None;
                        importer.destroy_image(old_egl_image);
                        // the next RGBA upload has to reallocate the texture storage
                        self.tex_width = 0;
                        self.tex_height = 0;
                        false
                    }
                }
            }
            Ok(DecodedFrame::Rgba {
                width,
                height,
                data,
                ..
            }) => {
                if !old_egl_image.is_null() {
                    *current_egl_image = std::ptr::null_mut();
                    *_current_dmabuf = None;
                    if let Some(importer) = dmabuf_importer.as_ref() {
                        importer.destroy_image(old_egl_image);
                    }
                    self.tex_width = 0;
                    self.tex_height = 0;
                }
                upload_video_rgba8_update(
                    gl,
                    self.tex,
                    &mut self.tex_width,
                    &mut self.tex_height,
                    &mut self.img_width,
                    &mut self.img_height,
                    width,
                    height,
                    &data,
                    self.flags,
                );
                true
            }
            Err(e) => {
                warn!(error = %e, "failed decoding next video texture frame");
                false
            }
        }
    }

    /// Release hardware VA-API decoder resources if this video texture has been hidden
    /// for more than 2 seconds (e.g., after a day/night transition), transitioning back
    /// to `LazyVideo` so it can cleanly reopen if it becomes visible again later.
    pub fn tick_inactive(&mut self, gl: &glow::Context, dt: f32) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let should_release = match &mut self.animated {
            AnimatedTexSource::Video {
                inactive_sec,
                ..
            } => {
                *inactive_sec += dt as f64;
                *inactive_sec >= 2.0
            }
            _ => false,
        };
        if !should_release {
            return;
        }
        let prev = std::mem::replace(&mut self.animated, AnimatedTexSource::Static);
        if let AnimatedTexSource::Video {
            prefer_vaapi,
            max_video_size,
            source,
            dmabuf_importer,
            current_egl_image,
            _current_dmabuf,
            worker,
            ..
        } = prev
        {
            // Rebind a tiny 1x1 black image onto `self.tex` before destroying the EGLImage
            // so `self.tex` never dangles if anything samples it before re-materialization.
            self.tex_width = 0;
            self.tex_height = 0;
            upload_video_rgba8_update(
                gl,
                self.tex,
                &mut self.tex_width,
                &mut self.tex_height,
                &mut self.img_width,
                &mut self.img_height,
                1,
                1,
                &[0, 0, 0, 255],
                self.flags,
            );
            if !current_egl_image.is_null() {
                if let Some(ref importer) = dmabuf_importer {
                    importer.destroy_image(current_egl_image);
                }
            }
            drop(_current_dmabuf);
            worker.detach();
            debug!("released idle hidden video decoder back to LazyVideo");
            self.animated = AnimatedTexSource::LazyVideo {
                source,
                prefer_vaapi,
                dmabuf_importer,
                max_video_size,
                opening: None,
                failed: false,
            };
        }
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
            native_width: 1,
            native_height: 1,
            format: TexFormat::Rgba8888,
            flags: TexFlags::CLAMP_UVS,
            sprite_frames: Vec::new(),
            gif_width: 1,
            gif_height: 1,
            animated: AnimatedTexSource::Static,
        })
    }

    /// Upload a square RGBA8 album cover.
    pub fn from_cover(gl: &glow::Context, cover: &MediaCover) -> Result<Self> {
        let side = cover.side;
        Ok(Self {
            tex: upload_rgba8_texture(gl, side, side, &cover.rgba, TexFlags::CLAMP_UVS)?,
            tex_width: side,
            tex_height: side,
            img_width: side,
            img_height: side,
            native_width: side,
            native_height: side,
            format: TexFormat::Rgba8888,
            flags: TexFlags::CLAMP_UVS,
            sprite_frames: Vec::new(),
            gif_width: side,
            gif_height: side,
            animated: AnimatedTexSource::Static,
        })
    }

    /// Returns `true` if this texture is backed by a video, animated GIF, or sprite sheet.
    pub fn is_animated(&self) -> bool {
        !matches!(self.animated, AnimatedTexSource::Static) || !self.sprite_frames.is_empty()
    }

    /// Returns `true` if this texture is currently receiving zero-copy VA-API DMABUF EGLImages.
    pub fn is_dmabuf_active(&self) -> bool {
        matches!(
            self.animated,
            AnimatedTexSource::Video {
                current_egl_image,
                ..
            } if !current_egl_image.is_null()
        )
    }

    /// Advance animated video/GIF textures ONLY when their next frame PTS/duration is due.
    /// Lazily opens `LazyVideo` decoders on first visible frame.
    /// Returns `true` if new pixel/DMABUF data was bound to the GPU this frame.
    pub fn update(&mut self, gl: &glow::Context, dt: f32) -> bool {
        if matches!(self.animated, AnimatedTexSource::LazyVideo { .. }) {
            return self.materialize_lazy_video(gl);
        }
        if dt <= 0.0 || !dt.is_finite() {
            return false;
        }
        match &mut self.animated {
            AnimatedTexSource::Static | AnimatedTexSource::LazyVideo { .. } => false,
            AnimatedTexSource::Video {
                accum_sec,
                frame_interval_sec,
                inactive_sec,
                ..
            } => {
                *inactive_sec = 0.0;
                *accum_sec += dt as f64;
                if *accum_sec < *frame_interval_sec {
                    return false;
                }
                // Consume one interval (cap catch-up so stalls never decode bursts)
                *accum_sec = (*accum_sec - *frame_interval_sec).min(*frame_interval_sec);
                self.show_next_video_frame(gl)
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

    pub fn destroy(&mut self, gl: &glow::Context) {
        unsafe {
            gl.delete_texture(self.tex);
        }
        if let AnimatedTexSource::Video {
            dmabuf_importer,
            current_egl_image,
            _current_dmabuf,
            ..
        } = &mut self.animated
        {
            if !current_egl_image.is_null() {
                if let Some(importer) = dmabuf_importer.as_ref() {
                    importer.destroy_image(*current_egl_image);
                }
                *current_egl_image = std::ptr::null_mut();
            }
            *_current_dmabuf = None;
        }
    }
}

fn upload_video_rgba8_texture(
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
        bail!("RGBA8 video upload buffer too small ({} < {expected})", rgba.len());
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
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
        apply_sampler_params(gl, flags, false);
        gl.bind_texture(glow::TEXTURE_2D, None);
        Ok(tex)
    }
}

#[allow(clippy::too_many_arguments)]
fn upload_video_rgba8_update(
    gl: &glow::Context,
    tex: glow::Texture,
    tex_w: &mut u32,
    tex_h: &mut u32,
    img_w: &mut u32,
    img_h: &mut u32,
    w: u32,
    h: u32,
    rgba: &[u8],
    flags: TexFlags,
) {
    unsafe {
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
        if w == *tex_w && h == *tex_h {
            gl.tex_sub_image_2d(
                glow::TEXTURE_2D,
                0,
                0,
                0,
                w as i32,
                h as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelUnpackData::Slice(Some(rgba)),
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
                glow::PixelUnpackData::Slice(Some(rgba)),
            );
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
            apply_sampler_params(gl, flags, false);
            *tex_w = w;
            *tex_h = h;
            *img_w = w;
            *img_h = h;
        }
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
        gl.bind_texture(glow::TEXTURE_2D, None);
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

#[derive(Debug, Clone, Copy)]
struct GlTexCaps {
    has_bptc: bool,
    has_etc1: bool,
    has_etc2: bool,
}

static GL_TEX_CAPS: OnceLock<GlTexCaps> = OnceLock::new();

fn gl_tex_caps(gl: &glow::Context) -> GlTexCaps {
    *GL_TEX_CAPS.get_or_init(|| {
        let exts = gl.supported_extensions();
        let has_bptc = exts.contains("GL_ARB_texture_compression_bptc")
            || exts.contains("GL_EXT_texture_compression_bptc");
        let has_etc2 = exts.contains("GL_ARB_ES3_compatibility");
        let has_etc1 = has_etc2 || exts.contains("GL_OES_compressed_ETC1_RGB8_texture");
        debug!(has_bptc, has_etc1, has_etc2, "probed OpenGL compressed texture capabilities");
        GlTexCaps {
            has_bptc,
            has_etc1,
            has_etc2,
        }
    })
}

/// Software-decode BC7 / ETC1 / ETC2 mipmap data into RGBA8 when the active OpenGL driver
/// (such as macOS OpenGL 4.1 Core) does not expose hardware compressed upload extensions.
fn decode_compressed_to_rgba8(
    format: TexFormat,
    width: usize,
    height: usize,
    data: &[u8],
) -> Result<Vec<u8>> {
    let px_count = width
        .checked_mul(height)
        .ok_or_else(|| anyhow!("texture dimensions overflow ({width}x{height})"))?;
    let mut argb = vec![0u32; px_count];
    let res = match format {
        TexFormat::Bc7 => texture2ddecoder::decode_bc7(data, width, height, &mut argb),
        TexFormat::Etc1Rgb8 => texture2ddecoder::decode_etc1(data, width, height, &mut argb),
        TexFormat::Etc2Rgba8 => {
            texture2ddecoder::decode_etc2_rgba8(data, width, height, &mut argb)
        }
        other => return Err(anyhow!("no CPU fallback decoder for {other:?}")),
    };
    res.map_err(|e| anyhow!("CPU decode of {format:?} ({width}x{height}) failed: {e}"))?;

    // texture2ddecoder outputs packed 0xAARRGGBB u32s -> unpack to [R, G, B, A] bytes.
    let mut rgba = Vec::with_capacity(px_count * 4);
    for px in argb {
        rgba.push(((px >> 16) & 0xFF) as u8);
        rgba.push(((px >> 8) & 0xFF) as u8);
        rgba.push((px & 0xFF) as u8);
        rgba.push(((px >> 24) & 0xFF) as u8);
    }
    Ok(rgba)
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
        let mut uploaded_as_rgba_fallback = false;

        if let Some((gl_internal, block_bytes)) = compressed_block_bytes(format) {
            let caps = gl_tex_caps(gl);
            let hw_supported = match format {
                TexFormat::Bc7 => caps.has_bptc,
                TexFormat::Etc1Rgb8 => caps.has_etc1,
                TexFormat::Etc2Rgba8 => caps.has_etc2,
                _ => true,
            };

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
                if hw_supported {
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
                } else {
                    uploaded_as_rgba_fallback = true;
                    let rgba = decode_compressed_to_rgba8(
                        format,
                        mip.width as usize,
                        mip.height as usize,
                        &mip.data[..expected],
                    )?;
                    gl.tex_image_2d(
                        glow::TEXTURE_2D,
                        level as i32,
                        glow::RGBA8 as i32,
                        mip.width as i32,
                        mip.height as i32,
                        0,
                        glow::RGBA,
                        glow::UNSIGNED_BYTE,
                        glow::PixelUnpackData::Slice(Some(&rgba)),
                    );
                }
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
        let is_compressed = compressed_block_bytes(format).is_some() && !uploaded_as_rgba_fallback;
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

/// GPU-crop a padded `src_w x src_h` texture (e.g. DXT5 padded to 64px multiples) down to its
/// logical top-left `img_w x img_h` artwork region in a single fullscreen-triangle pass.
#[allow(clippy::too_many_arguments)]
fn crop_padded_texture_gpu(
    gl: &glow::Context,
    src_tex: glow::Texture,
    src_w: u32,
    src_h: u32,
    img_w: u32,
    img_h: u32,
    format: TexFormat,
    flags: TexFlags,
) -> Result<glow::Texture> {
    #[cfg(target_os = "macos")]
    const VERT: &str = r#"#version 410 core
uniform vec2 u_UvScale;
out vec2 v_Uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_Uv = (p * 0.5 + 0.5) * u_UvScale;
}
"#;
    #[cfg(not(target_os = "macos"))]
    const VERT: &str = r#"#version 450 core
uniform vec2 u_UvScale;
out vec2 v_Uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_Uv = (p * 0.5 + 0.5) * u_UvScale;
}
"#;
    #[cfg(target_os = "macos")]
    const FRAG: &str = r#"#version 410 core
uniform sampler2D u_Src;
in vec2 v_Uv;
out vec4 o_Color;
void main() {
    o_Color = textureLod(u_Src, v_Uv, 0.0);
}
"#;
    #[cfg(not(target_os = "macos"))]
    const FRAG: &str = r#"#version 450 core
uniform sampler2D u_Src;
in vec2 v_Uv;
out vec4 o_Color;
void main() {
    o_Color = textureLod(u_Src, v_Uv, 0.0);
}
"#;

    let (internal, px_fmt, px_type) = match format {
        TexFormat::R8 => (glow::R8 as i32, glow::RED, glow::UNSIGNED_BYTE),
        TexFormat::Rg88 => (glow::RG8 as i32, glow::RG, glow::UNSIGNED_BYTE),
        TexFormat::R16f => (glow::R16F as i32, glow::RED, glow::HALF_FLOAT),
        TexFormat::Rg16f => (glow::RG16F as i32, glow::RG, glow::HALF_FLOAT),
        TexFormat::Rgba16f | TexFormat::Rgb16f => {
            (glow::RGBA16F as i32, glow::RGBA, glow::HALF_FLOAT)
        }
        _ => (glow::RGBA8 as i32, glow::RGBA, glow::UNSIGNED_BYTE),
    };

    unsafe {
        let dst_tex = gl
            .create_texture()
            .map_err(|e| anyhow!("crop create_texture failed: {e}"))?;
        gl.bind_texture(glow::TEXTURE_2D, Some(dst_tex));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            internal,
            img_w as i32,
            img_h as i32,
            0,
            px_fmt,
            px_type,
            glow::PixelUnpackData::Slice(None),
        );

        let fbo = gl
            .create_framebuffer()
            .map_err(|e| anyhow!("crop create_framebuffer failed: {e}"))?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(dst_tex),
            0,
        );
        if gl.check_framebuffer_status(glow::FRAMEBUFFER) != glow::FRAMEBUFFER_COMPLETE {
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.delete_framebuffer(fbo);
            gl.delete_texture(dst_tex);
            bail!("crop framebuffer incomplete");
        }

        let prog = gl
            .create_program()
            .map_err(|e| anyhow!("crop create_program failed: {e}"))?;
        let vs = gl.create_shader(glow::VERTEX_SHADER).map_err(|e| anyhow!("{e}"))?;
        let fs = gl.create_shader(glow::FRAGMENT_SHADER).map_err(|e| anyhow!("{e}"))?;
        gl.shader_source(vs, VERT);
        gl.compile_shader(vs);
        gl.shader_source(fs, FRAG);
        gl.compile_shader(fs);
        gl.attach_shader(prog, vs);
        gl.attach_shader(prog, fs);
        gl.link_program(prog);
        gl.delete_shader(vs);
        gl.delete_shader(fs);

        if !gl.get_program_link_status(prog) {
            gl.delete_program(prog);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.delete_framebuffer(fbo);
            gl.delete_texture(dst_tex);
            bail!("crop shader link failed");
        }

        let vao = gl
            .create_vertex_array()
            .map_err(|e| anyhow!("crop create_vertex_array failed: {e}"))?;

        gl.viewport(0, 0, img_w as i32, img_h as i32);
        gl.disable(glow::BLEND);
        gl.disable(glow::DEPTH_TEST);
        gl.disable(glow::SCISSOR_TEST);
        gl.disable(glow::CULL_FACE);

        gl.use_program(Some(prog));
        gl.active_texture(glow::TEXTURE0);
        gl.bind_texture(glow::TEXTURE_2D, Some(src_tex));
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::NEAREST as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::NEAREST as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);

        if let Some(loc) = gl.get_uniform_location(prog, "u_Src") {
            gl.uniform_1_i32(Some(&loc), 0);
        }
        if let Some(loc) = gl.get_uniform_location(prog, "u_UvScale") {
            gl.uniform_2_f32(
                Some(&loc),
                (img_w as f32) / (src_w.max(1) as f32),
                (img_h as f32) / (src_h.max(1) as f32),
            );
        }

        gl.bind_vertex_array(Some(vao));
        gl.draw_arrays(glow::TRIANGLES, 0, 3);
        gl.bind_vertex_array(None);
        gl.use_program(None);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);

        gl.delete_vertex_array(vao);
        gl.delete_program(prog);
        gl.delete_framebuffer(fbo);

        gl.bind_texture(glow::TEXTURE_2D, Some(dst_tex));
        let gen_mips = !flags.contains(TexFlags::NO_INTERPOLATION) && (img_w > 1 || img_h > 1);
        if gen_mips {
            gl.generate_mipmap(glow::TEXTURE_2D);
        } else {
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, 0);
        }
        apply_sampler_params(gl, flags, gen_mips);
        gl.bind_texture(glow::TEXTURE_2D, None);

        Ok(dst_tex)
    }
}
