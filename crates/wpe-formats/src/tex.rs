use std::borrow::Cow;
use std::ops::Range;

use anyhow::{Context, Result, bail};

/// Texture pixel / block compression format stored in `.tex` files.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum TexFormat {
    Rgba8888 = 0,
    Rgb888 = 1,
    Rgb565 = 2,
    Etc1Rgb8 = 3,
    Dxt5 = 4,
    Etc2Rgba8 = 5,
    Dxt3 = 6,
    Dxt1 = 7,
    Rg88 = 8,
    R8 = 9,
    Rg16f = 10,
    R16f = 11,
    Bc7 = 12,
    Rgb10a2 = 13,
    Rgba16f = 14,
    Rgb16f = 15,
}

impl TexFormat {
    pub fn from_u32(v: u32) -> Result<Self> {
        match v {
            0 => Ok(Self::Rgba8888),
            1 => Ok(Self::Rgb888),
            2 => Ok(Self::Rgb565),
            3 => Ok(Self::Etc1Rgb8),
            4 => Ok(Self::Dxt5),
            5 => Ok(Self::Etc2Rgba8),
            6 => Ok(Self::Dxt3),
            7 => Ok(Self::Dxt1),
            8 => Ok(Self::Rg88),
            9 => Ok(Self::R8),
            10 => Ok(Self::Rg16f),
            11 => Ok(Self::R16f),
            12 => Ok(Self::Bc7),
            13 => Ok(Self::Rgb10a2),
            14 => Ok(Self::Rgba16f),
            15 => Ok(Self::Rgb16f),
            other => bail!("unknown TEX format id: {other}"),
        }
    }

    pub fn is_compressed(self) -> bool {
        matches!(
            self,
            Self::Etc1Rgb8 | Self::Dxt5 | Self::Etc2Rgba8 | Self::Dxt3 | Self::Dxt1 | Self::Bc7
        )
    }
}

/// Bitflags for Wallpaper Engine `.tex` textures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct TexFlags(pub u32);

impl TexFlags {
    pub const NONE: Self = Self(0);
    pub const NO_INTERPOLATION: Self = Self(1);
    pub const CLAMP_UVS: Self = Self(2);
    pub const IS_GIF: Self = Self(4);
    pub const CLAMP_UVS_BORDER: Self = Self(8);
    pub const VIDEO: Self = Self(0x20);
    pub const ALPHA_CHANNEL_PRIORITY: Self = Self(0x80000);

    /// Channel `n` of a component mask (metallic, roughness, reflection, emissive) is painted.
    pub const fn component(n: usize) -> Self {
        Self(0x100000 << n)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl std::ops::BitOr for TexFlags {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitAnd for TexFlags {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

/// A single decompressed mipmap level (GPU-ready raw/compressed bytes).
#[derive(Debug, Clone)]
pub struct TexMipmap {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// Decoded payload of a `.tex` file.
#[derive(Debug, Clone)]
pub enum TexPayload {
    /// Raw MP4 video container bytes (for video textures).
    VideoMp4(Vec<u8>),
    /// CPU-decoded RGBA8 image (when stored as FreeImage PNG/JPEG/BMP/GIF/WEBP).
    Rgba8 {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    /// GPU-native raw or block-compressed mipmap chain (zero CPU decompression).
    Raw {
        format: TexFormat,
        mipmaps: Vec<TexMipmap>,
    },
}

/// Animated sprite-sheet frame entry from trailing `TEXS0001..0003` chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteFrame {
    pub image_id: u32,
    pub frametime: f32,
    pub x: f32,
    pub y: f32,
    pub width1: f32,
    pub width2: f32,
    pub height2: f32,
    pub height1: f32,
}

/// Fully parsed Wallpaper Engine `.tex` file.
#[derive(Debug, Clone)]
pub struct TexFile {
    pub format: TexFormat,
    pub flags: TexFlags,
    pub tex_width: u32,
    pub tex_height: u32,
    pub img_width: u32,
    pub img_height: u32,
    pub unk0: u32,
    pub container_version: u32,
    pub free_image_format: i32,
    /// Primary texture page (`image_id == 0`).
    pub payload: TexPayload,
    /// Additional texture pages (`image_id >= 1`) when `image_count > 1`.
    pub extra_pages: Vec<TexPayload>,
    pub sprite_frames: Vec<SpriteFrame>,
    pub gif_width: u32,
    pub gif_height: u32,
}

/// One mipmap level as stored in the file.
#[derive(Debug, Clone)]
pub struct MipLayout {
    pub width: u32,
    pub height: u32,
    /// Decompressed size when the level is LZ4 compressed.
    pub lz4_size: Option<usize>,
    /// Stored bytes inside the `.tex` file.
    pub range: Range<usize>,
}

/// Everything a `.tex` file says about itself, without touching the pixels.
#[derive(Debug, Clone)]
pub struct TexLayout {
    pub format: TexFormat,
    pub flags: TexFlags,
    pub tex_width: u32,
    pub tex_height: u32,
    pub img_width: u32,
    pub img_height: u32,
    pub unk0: u32,
    pub container_version: u32,
    pub free_image_format: i32,
    pub is_video: bool,
    pub pages: Vec<Vec<MipLayout>>,
    pub sprite_frames: Vec<SpriteFrame>,
    pub gif_width: u32,
    pub gif_height: u32,
}

struct BinReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("integer overflow reading bytes")?;
        if end > self.buf.len() {
            bail!(
                "unexpected EOF reading {len} bytes at offset {} (len={})",
                self.pos,
                self.buf.len()
            );
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn skip_cstring(&mut self) -> Result<()> {
        let rem = &self.buf[self.pos..];
        let nul = rem
            .iter()
            .position(|&b| b == 0)
            .context("unterminated cstring in TEX")?;
        self.pos += nul + 1;
        Ok(())
    }
}

impl TexLayout {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 46 {
            bail!("TEX file too small ({} bytes)", bytes.len());
        }
        let mut r = BinReader::new(bytes);

        let magic1 = r.read_bytes(9)?;
        if magic1 != b"TEXV0005\0" {
            bail!(
                "invalid TEX magic1: {:?}",
                String::from_utf8_lossy(magic1)
            );
        }
        let magic2 = r.read_bytes(9)?;
        if magic2 != b"TEXI0001\0" {
            bail!(
                "invalid TEX magic2: {:?}",
                String::from_utf8_lossy(magic2)
            );
        }

        let format_raw = r.read_u32()?;
        let format = TexFormat::from_u32(format_raw)?;
        let flags = TexFlags(r.read_u32()?);
        let tex_width = r.read_u32()?;
        let tex_height = r.read_u32()?;
        let img_width = r.read_u32()?;
        let img_height = r.read_u32()?;
        let unk0 = r.read_u32()?;

        // Container magic: TEXB0001..0004
        let texb = r.read_bytes(9)?;
        let container_version = match texb {
            b"TEXB0001\0" => 1u32,
            b"TEXB0002\0" => 2u32,
            b"TEXB0003\0" => 3u32,
            b"TEXB0004\0" => 4u32,
            other => bail!(
                "unsupported TEXB container magic: {:?}",
                String::from_utf8_lossy(other)
            ),
        };

        let image_count = r.read_u32()?;
        if image_count == 0 {
            bail!("TEX container has image_count == 0");
        }

        let free_image_format = if container_version >= 3 {
            r.read_i32()?
        } else {
            -1
        };
        let is_video_mp4 = if container_version >= 4 {
            r.read_u32()?
        } else {
            0
        };

        let is_video = is_video_mp4 != 0 || flags.contains(TexFlags::VIDEO);

        let mut pages: Vec<Vec<MipLayout>> = Vec::with_capacity(image_count.min(64) as usize);

        for _img_idx in 0..image_count {
            let mipmap_count = r.read_u32()?;
            let mut mips = Vec::with_capacity(mipmap_count.min(32) as usize);

            for _ in 0..mipmap_count {
                if container_version == 4 && free_image_format == 35 {
                    let _u0 = r.read_u32()?;
                    let _u1 = r.read_u32()?;
                    r.skip_cstring()?;
                    let _u2 = r.read_u32()?;
                }

                let width = r.read_u32()?;
                let height = r.read_u32()?;
                let (compression, uncompressed_size) = if container_version >= 2 {
                    (r.read_u32()?, r.read_i32()?)
                } else {
                    (0u32, 0i32)
                };
                let compressed_size = r.read_i32()?;
                if compressed_size < 0 {
                    bail!("negative TEX mipmap compressed_size: {compressed_size}");
                }
                let start = r.pos;
                r.read_bytes(compressed_size as usize)?;
                let lz4_size = match compression {
                    0 => None,
                    1 if uncompressed_size < 0 => {
                        bail!("negative TEX LZ4 uncompressed_size: {uncompressed_size}")
                    }
                    1 => Some(uncompressed_size as usize),
                    other => bail!("unsupported TEX mipmap compression mode: {other}"),
                };
                mips.push(MipLayout {
                    width,
                    height,
                    lz4_size,
                    range: start..r.pos,
                });
            }

            if mips.is_empty() {
                bail!("TEX image {_img_idx} has no mipmaps");
            }

            pages.push(mips);
        }

        // Optional trailing sprite-sheet chunk (TEXS0001..0003) — parse whenever bytes start with TEXS.
        let mut sprite_frames = Vec::new();
        let mut gif_width = img_width;
        let mut gif_height = img_height;

        if r.remaining() >= 9 && r.buf[r.pos..].starts_with(b"TEXS") {
            let texs = r.read_bytes(9)?;
            let texs_ver = match texs {
                b"TEXS0001\0" => Some(1u32),
                b"TEXS0002\0" => Some(2u32),
                b"TEXS0003\0" => Some(3u32),
                _ => None,
            };
            if let Some(ver) = texs_ver {
                let frame_count = r.read_u32()?;
                if ver >= 3 {
                    gif_width = r.read_u32()?;
                    gif_height = r.read_u32()?;
                }
                sprite_frames.reserve(frame_count.min(4096) as usize);
                for _ in 0..frame_count {
                    let image_id = r.read_u32()?;
                    let frametime = r.read_f32()?;
                    let (x, y, width1, width2, height2, height1) = if ver == 1 {
                        (
                            r.read_i32()? as f32,
                            r.read_i32()? as f32,
                            r.read_i32()? as f32,
                            r.read_i32()? as f32,
                            r.read_i32()? as f32,
                            r.read_i32()? as f32,
                        )
                    } else {
                        (
                            r.read_f32()?,
                            r.read_f32()?,
                            r.read_f32()?,
                            r.read_f32()?,
                            r.read_f32()?,
                            r.read_f32()?,
                        )
                    };
                    sprite_frames.push(SpriteFrame {
                        image_id,
                        frametime,
                        x,
                        y,
                        width1,
                        width2,
                        height2,
                        height1,
                    });
                }
            }
        }

        Ok(Self {
            format,
            flags,
            tex_width,
            tex_height,
            img_width,
            img_height,
            unk0,
            container_version,
            free_image_format,
            is_video,
            pages,
            sprite_frames,
            gif_width,
            gif_height,
        })
    }

    /// Decode the pixels. `bytes` has to be the file this layout was parsed from.
    pub fn decode(self, bytes: &[u8]) -> Result<TexFile> {
        let mut pages = Vec::with_capacity(self.pages.len());
        for mips in &self.pages {
            pages.push(self.decode_page(mips, bytes)?);
        }
        let mut pages = pages.into_iter();
        let payload = pages.next().context("TEX container produced zero pages")?;
        Ok(TexFile {
            format: self.format,
            flags: self.flags,
            tex_width: self.tex_width,
            tex_height: self.tex_height,
            img_width: self.img_width,
            img_height: self.img_height,
            unk0: self.unk0,
            container_version: self.container_version,
            free_image_format: self.free_image_format,
            payload,
            extra_pages: pages.collect(),
            sprite_frames: self.sprite_frames,
            gif_width: self.gif_width,
            gif_height: self.gif_height,
        })
    }

    fn decode_page(&self, mips: &[MipLayout], bytes: &[u8]) -> Result<TexPayload> {
        let free_image_format = self.free_image_format;
        let mip0 = mips[0].read(bytes)?;
        if self.is_video {
            return Ok(TexPayload::VideoMp4(mip0.into_owned()));
        }
        if free_image_format >= 0 || looks_like_encoded_image(&mip0) {
            let rgba = image::load_from_memory(&mip0)
                .or_else(|first_err| {
                    // TGA (FIF_TARGA = 17) has no magic header so needs an explicit format hint.
                    if free_image_format == 17 {
                        image::load_from_memory_with_format(&mip0, image::ImageFormat::Tga)
                    } else {
                        Err(first_err)
                    }
                })
                .with_context(|| {
                    format!(
                        "failed to decode FreeImage payload (format={free_image_format}, {} bytes)",
                        mip0.len()
                    )
                })?
                .into_rgba8();
            let (width, height) = rgba.dimensions();
            return Ok(TexPayload::Rgba8 {
                width,
                height,
                data: rgba.into_raw(),
            });
        }

        let mut mipmaps = Vec::with_capacity(mips.len());
        mipmaps.push(TexMipmap {
            width: mips[0].width,
            height: mips[0].height,
            data: mip0.into_owned(),
        });
        for mip in &mips[1..] {
            mipmaps.push(TexMipmap {
                width: mip.width,
                height: mip.height,
                data: mip.read(bytes)?.into_owned(),
            });
        }
        Ok(TexPayload::Raw {
            format: self.format,
            mipmaps,
        })
    }
}

impl MipLayout {
    /// The level's bytes with LZ4 undone.
    pub fn read<'a>(&self, bytes: &'a [u8]) -> Result<Cow<'a, [u8]>> {
        let stored = bytes
            .get(self.range.clone())
            .context("TEX mipmap outside of the file")?;
        let Some(size) = self.lz4_size else {
            return Ok(Cow::Borrowed(stored));
        };
        lz4_flex::block::decompress(stored, size)
            .map(Cow::Owned)
            .with_context(|| format!("LZ4 decompress failed (in={}, out={size})", stored.len()))
    }
}

impl TexFile {
    /// Parse a `.tex` file from its raw bytes.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        TexLayout::parse(bytes)?.decode(bytes)
    }

    /// Returns page `index` (`0` = primary `payload`, `>= 1` = `extra_pages[index - 1]`).
    pub fn page(&self, index: usize) -> Option<&TexPayload> {
        if index == 0 {
            Some(&self.payload)
        } else {
            self.extra_pages.get(index - 1)
        }
    }

    /// Total number of image pages stored in this `.tex` file.
    pub fn page_count(&self) -> usize {
        1 + self.extra_pages.len()
    }

    pub fn is_video(&self) -> bool {
        matches!(self.payload, TexPayload::VideoMp4(_))
    }

    pub fn is_gif(&self) -> bool {
        self.flags.contains(TexFlags::IS_GIF) && !self.sprite_frames.is_empty()
    }

    pub fn mip0_dimensions(&self) -> (u32, u32) {
        match &self.payload {
            TexPayload::Rgba8 { width, height, .. } => (*width, *height),
            TexPayload::Raw { mipmaps, .. } => mipmaps
                .first()
                .map(|m| (m.width, m.height))
                .unwrap_or((self.tex_width, self.tex_height)),
            TexPayload::VideoMp4(_) => (self.img_width, self.img_height),
        }
    }
}

fn looks_like_encoded_image(bytes: &[u8]) -> bool {
    bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(&[0xFF, 0xD8, 0xFF])
        || bytes.starts_with(b"GIF87a")
        || bytes.starts_with(b"GIF89a")
        || (bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP")
        || bytes.starts_with(b"BM")
        || bytes.starts_with(b"II*\x00")
        || bytes.starts_with(b"MM\x00*")
        || bytes.starts_with(b"#?RADIANCE")
        || bytes.starts_with(b"#?RGBE")
}
