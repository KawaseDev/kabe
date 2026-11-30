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
    pub payload: TexPayload,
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

impl TexFile {
    /// Parse a `.tex` file from its raw bytes.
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

        let mut first_image_mipmaps: Vec<TexMipmap> = Vec::new();

        for img_idx in 0..image_count {
            let mipmap_count = r.read_u32()?;
            let mut mips = if img_idx == 0 {
                Vec::with_capacity(mipmap_count.min(32) as usize)
            } else {
                Vec::new()
            };

            for mip_idx in 0..mipmap_count {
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
                let raw_payload = r.read_bytes(compressed_size as usize)?;

                // Only decompress/store image 0 (or skip extra images cleanly so cursor lands on TEXS).
                if img_idx == 0 {
                    let data = if compression == 1 {
                        if uncompressed_size < 0 {
                            bail!("negative TEX LZ4 uncompressed_size: {uncompressed_size}");
                        }
                        lz4_flex::block::decompress(raw_payload, uncompressed_size as usize)
                            .with_context(|| {
                                format!(
                                    "LZ4 decompress failed on mip {mip_idx} (in={}, out={})",
                                    raw_payload.len(),
                                    uncompressed_size
                                )
                            })?
                    } else if compression == 0 {
                        raw_payload.to_vec()
                    } else {
                        bail!("unsupported TEX mipmap compression mode: {compression}");
                    };
                    mips.push(TexMipmap {
                        width,
                        height,
                        data,
                    });
                }
            }

            if img_idx == 0 {
                first_image_mipmaps = mips;
            }
        }

        if first_image_mipmaps.is_empty() {
            bail!("TEX image 0 has no mipmaps");
        }

        let payload = if is_video {
            let mip0 = first_image_mipmaps.into_iter().next().unwrap();
            TexPayload::VideoMp4(mip0.data)
        } else if free_image_format >= 0 {
            let mip0 = &first_image_mipmaps[0];
            let dyn_img = image::load_from_memory(&mip0.data).with_context(|| {
                format!(
                    "failed to decode FreeImage payload (format={free_image_format}, {} bytes)",
                    mip0.data.len()
                )
            })?;
            let rgba = dyn_img.to_rgba8();
            let (width, height) = rgba.dimensions();
            TexPayload::Rgba8 {
                width,
                height,
                data: rgba.into_raw(),
            }
        } else {
            TexPayload::Raw {
                format,
                mipmaps: first_image_mipmaps,
            }
        };

        // Optional trailing sprite-sheet chunk (TEXS0001..0003)
        let mut sprite_frames = Vec::new();
        let mut gif_width = img_width;
        let mut gif_height = img_height;

        if flags.contains(TexFlags::IS_GIF) && r.remaining() >= 9 {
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
            payload,
            sprite_frames,
            gif_width,
            gif_height,
        })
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
