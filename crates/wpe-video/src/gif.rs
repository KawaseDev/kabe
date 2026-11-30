use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result, bail};
use image::codecs::gif::GifDecoder;
use image::codecs::webp::WebPDecoder;
use image::{AnimationDecoder, Delay, ImageFormat};

/// A single composited RGBA8 frame inside an [`AnimatedImage`].
#[derive(Debug, Clone)]
pub struct ImageFrame {
    /// Tightly-packed RGBA8 pixel data (`width * height * 4` bytes).
    pub rgba: Vec<u8>,
    /// Display duration of this frame in seconds (`0.0` for static single-frame images).
    pub duration_sec: f64,
}

/// Decoded animated GIF/WebP or static PNG/JPEG/WebP/BMP image stored as
/// composited RGBA8 frames ready for GPU texture upload.
#[derive(Debug, Clone)]
pub struct AnimatedImage {
    pub width: u32,
    pub height: u32,
    pub frames: Vec<ImageFrame>,
}

fn delay_to_secs(delay: Delay) -> f64 {
    let (numer, denom) = delay.numer_denom_ms();
    if numer == 0 {
        // GIF/browser convention: 0ms delay defaults to 100ms.
        return 0.1;
    }
    let ms = (numer as f64) / (denom.max(1) as f64);
    if ms < 10.0 {
        0.1
    } else {
        ms / 1000.0
    }
}

impl AnimatedImage {
    /// Load and decode an animated GIF/WebP or static PNG/JPEG/WebP/BMP from disk.
    pub fn open(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read image file `{}`", path.display()))?;
        let hint = ImageFormat::from_path(path).ok();
        Self::from_bytes_with_hint(&bytes, hint)
            .with_context(|| format!("failed to decode image `{}`", path.display()))
    }

    /// Decode an animated GIF/WebP or static PNG/JPEG/WebP/BMP from memory.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_bytes_with_hint(bytes, None)
    }

    fn from_bytes_with_hint(bytes: &[u8], hint: Option<ImageFormat>) -> Result<Self> {
        if bytes.is_empty() {
            bail!("cannot decode image from empty buffer");
        }

        let format = image::guess_format(bytes).ok().or(hint);

        match format {
            Some(ImageFormat::Gif) => Self::decode_gif(bytes),
            Some(ImageFormat::WebP) => Self::decode_webp(bytes),
            Some(fmt) => Self::decode_static_with_format(bytes, fmt),
            None => Self::decode_static_auto(bytes),
        }
    }

    fn decode_gif(bytes: &[u8]) -> Result<Self> {
        let decoder = GifDecoder::new(Cursor::new(bytes))
            .context("failed to initialize GIF decoder")?;

        let raw_frames = decoder
            .into_frames()
            .collect_frames()
            .context("failed to decode GIF frames")?;

        if raw_frames.is_empty() {
            bail!("GIF contained zero frames");
        }

        let mut width = 0u32;
        let mut height = 0u32;
        let mut frames = Vec::with_capacity(raw_frames.len());

        for frame in raw_frames {
            let duration_sec = delay_to_secs(frame.delay());
            let rgba_img = frame.into_buffer();
            if width == 0 && height == 0 {
                width = rgba_img.width();
                height = rgba_img.height();
            }
            frames.push(ImageFrame {
                rgba: rgba_img.into_raw(),
                duration_sec,
            });
        }

        if width == 0 || height == 0 {
            bail!("decoded GIF has zero dimensions");
        }

        Ok(Self {
            width,
            height,
            frames,
        })
    }

    fn decode_webp(bytes: &[u8]) -> Result<Self> {
        let decoder = WebPDecoder::new(Cursor::new(bytes))
            .context("failed to initialize WebP decoder")?;

        if decoder.has_animation() {
            let raw_frames = decoder
                .into_frames()
                .collect_frames()
                .context("failed to decode animated WebP frames")?;
            if !raw_frames.is_empty() {
                let mut width = 0u32;
                let mut height = 0u32;
                let mut frames = Vec::with_capacity(raw_frames.len());
                for frame in raw_frames {
                    let duration_sec = delay_to_secs(frame.delay());
                    let rgba_img = frame.into_buffer();
                    if width == 0 && height == 0 {
                        width = rgba_img.width();
                        height = rgba_img.height();
                    }
                    frames.push(ImageFrame {
                        rgba: rgba_img.into_raw(),
                        duration_sec,
                    });
                }
                if width > 0 && height > 0 {
                    return Ok(Self {
                        width,
                        height,
                        frames,
                    });
                }
            }
        }

        Self::decode_static_with_format(bytes, ImageFormat::WebP)
    }

    fn decode_static_with_format(bytes: &[u8], fmt: ImageFormat) -> Result<Self> {
        let img = image::load_from_memory_with_format(bytes, fmt)
            .with_context(|| format!("failed to decode static {fmt:?} image"))?;
        Self::from_dynamic_image(img)
    }

    fn decode_static_auto(bytes: &[u8]) -> Result<Self> {
        let img = image::load_from_memory(bytes).context("failed to decode static image")?;
        Self::from_dynamic_image(img)
    }

    fn from_dynamic_image(img: image::DynamicImage) -> Result<Self> {
        let rgba = img.to_rgba8();
        let width = rgba.width();
        let height = rgba.height();
        if width == 0 || height == 0 {
            bail!("decoded image has zero dimensions");
        }
        Ok(Self {
            width,
            height,
            frames: vec![ImageFrame {
                rgba: rgba.into_raw(),
                duration_sec: 0.0,
            }],
        })
    }

    /// Returns `true` when the image contains more than one animation frame.
    pub fn is_animated(&self) -> bool {
        self.frames.len() > 1
    }

    /// Total loop duration in seconds across all frames.
    pub fn total_duration_sec(&self) -> f64 {
        self.frames.iter().map(|f| f.duration_sec).sum()
    }

    /// Select the active frame for an elapsed playback time in seconds (looping).
    pub fn frame_at_time(&self, time_sec: f64) -> &ImageFrame {
        if self.frames.len() <= 1 {
            return &self.frames[0];
        }
        let total = self.total_duration_sec();
        if total <= 0.0 {
            return &self.frames[0];
        }
        let mut t = time_sec.rem_euclid(total);
        for frame in &self.frames {
            if t < frame.duration_sec {
                return frame;
            }
            t -= frame.duration_sec;
        }
        self.frames.last().unwrap_or(&self.frames[0])
    }
}
