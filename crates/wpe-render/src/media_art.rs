//! Album cover loading for the media integration: fetch, square crop, downscale and palette.

use std::io::{Cursor, Read};
use std::path::PathBuf;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{ImageReader, Limits, RgbaImage};

const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_IMAGE_SIDE: u32 = 8192;
const FETCH_TIMEOUT_SEC: u32 = 10;
/// WE hands scenes a small thumbnail as well, covers are drawn at 100 to 500 px.
const COVER_SIDE: u32 = 512;

/// Colours of `MediaThumbnailEvent`, normalized rgb. All black when there is no cover.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CoverColors {
    pub primary: [f32; 3],
    pub secondary: [f32; 3],
    pub tertiary: [f32; 3],
    pub text: [f32; 3],
    pub high_contrast: [f32; 3],
}

/// Decoded square album cover, ready for upload.
pub struct MediaCover {
    pub side: u32,
    pub rgba: Vec<u8>,
    pub colors: CoverColors,
}

impl MediaCover {
    /// Loads the cover behind an MPRIS `artUrl` (`file://`, `http://` or `https://`). Blocking.
    pub fn load(url: &str) -> Result<Self> {
        Self::decode(&fetch(url)?)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
        let mut limits = Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_SIDE);
        limits.max_image_height = Some(MAX_IMAGE_SIDE);
        reader.limits(limits);
        let img = reader.decode().context("decode album cover")?;

        // covers are cropped, never squashed, so 16:9 video thumbnails lose their sides
        let side = img.width().min(img.height());
        let square = img.crop_imm((img.width() - side) / 2, (img.height() - side) / 2, side, side);
        let square = if side > COVER_SIDE {
            square.resize_exact(COVER_SIDE, COVER_SIDE, FilterType::Triangle)
        } else {
            square
        };
        Ok(Self::from_rgba(square.to_rgba8()))
    }

    fn from_rgba(img: RgbaImage) -> Self {
        Self {
            side: img.width(),
            colors: extract_colors(&img),
            rgba: img.into_raw(),
        }
    }

    /// Built-in covers for `WPE_FAKE_MEDIA`: four quadrants, so crops and flips are visible.
    pub fn test_pattern(inverted: bool) -> Self {
        let img = RgbaImage::from_fn(256, 256, |x, y| {
            let c = match (x < 128, y < 128) {
                (true, true) => [214, 64, 48],
                (false, true) => [240, 190, 60],
                (true, false) => [40, 110, 160],
                (false, false) => [30, 40, 70],
            };
            let c = if inverted { c.map(|v| 255 - v) } else { c };
            image::Rgba([c[0], c[1], c[2], 255])
        });
        Self::from_rgba(img)
    }
}

fn fetch(url: &str) -> Result<Vec<u8>> {
    if let Some(path) = file_url_path(url) {
        // is_file also keeps us from blocking on a fifo or device
        let meta = std::fs::metadata(&path).with_context(|| format!("stat {}", path.display()))?;
        if !meta.is_file() || meta.len() > MAX_FILE_BYTES {
            bail!("not a regular file or too large: {}", path.display());
        }
        return Ok(std::fs::read(&path)?);
    }
    if !url.starts_with("http://") && !url.starts_with("https://") {
        bail!("unsupported art url scheme");
    }

    // -q ignores the user's curlrc, no -L: only the url the player gave is requested
    let mut child = Command::new("curl")
        .args(["-q", "-gsSf", "--proto", "=http,https"])
        .args(["--max-time", &FETCH_TIMEOUT_SEC.to_string()])
        .args(["--max-filesize", &MAX_FILE_BYTES.to_string()])
        .args(["--url", url])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("run curl")?;
    let mut body = Vec::new();
    let read = match child.stdout.take() {
        Some(out) => out.take(MAX_FILE_BYTES + 1).read_to_end(&mut body),
        None => Ok(0),
    };
    if body.len() as u64 > MAX_FILE_BYTES {
        let _ = child.kill();
    }
    let status = child.wait()?;
    read?;
    if !status.success() {
        bail!("curl failed: {status}");
    }
    Ok(body)
}

fn file_url_path(url: &str) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStringExt;

    let rest = url.strip_prefix("file://")?;
    let raw = rest.strip_prefix("localhost").unwrap_or(rest).as_bytes();
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0;
    while i < raw.len() {
        let hex = (raw[i] == b'%')
            .then(|| raw.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(b) => {
                out.push(b);
                i += 3;
            }
            None => {
                out.push(raw[i]);
                i += 1;
            }
        }
    }
    Some(PathBuf::from(std::ffi::OsString::from_vec(out)))
}

/// Picks the three most common, clearly different colours of the cover.
fn extract_colors(img: &RgbaImage) -> CoverColors {
    let small = image::imageops::thumbnail(img, 48, 48);
    let mut bins = vec![(0u32, [0u32; 3]); 4096];
    for p in small.pixels().filter(|p| p[3] >= 128) {
        let idx = (p[0] as usize >> 4) << 8 | (p[1] as usize >> 4) << 4 | p[2] as usize >> 4;
        let bin = &mut bins[idx];
        bin.0 += 1;
        for c in 0..3 {
            bin.1[c] += p[c] as u32;
        }
    }
    bins.retain(|b| b.0 > 0);
    bins.sort_by_key(|b| std::cmp::Reverse(b.0));
    let ranked: Vec<[f32; 3]> = bins
        .iter()
        .map(|(n, sum)| sum.map(|s| s as f32 / (*n as f32 * 255.0)))
        .collect();

    let Some(&primary) = ranked.first() else {
        return CoverColors::default();
    };
    let distinct = |c: &[f32; 3], from: &[f32; 3]| {
        (0..3).map(|i| (c[i] - from[i]).powi(2)).sum::<f32>() > 0.06
    };
    let secondary = ranked.iter().copied().find(|c| distinct(c, &primary)).unwrap_or(primary);
    let tertiary = ranked
        .iter()
        .copied()
        .find(|c| distinct(c, &primary) && distinct(c, &secondary))
        .unwrap_or(secondary);

    let high_contrast = if contrast(&primary, &[1.0; 3]) >= contrast(&primary, &[0.0; 3]) {
        [1.0; 3]
    } else {
        [0.0; 3]
    };
    let text = [secondary, tertiary]
        .into_iter()
        .find(|c| contrast(&primary, c) >= 4.5)
        .unwrap_or(high_contrast);
    CoverColors { primary, secondary, tertiary, text, high_contrast }
}

/// WCAG contrast ratio.
fn contrast(a: &[f32; 3], b: &[f32; 3]) -> f32 {
    let lum = |c: &[f32; 3]| {
        let l = c.map(|v| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) });
        0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2]
    };
    let (la, lb) = (lum(a), lum(b));
    (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_urls_are_percent_decoded() {
        assert_eq!(file_url_path("file:///tmp/a%20b%C3%A9.png"), Some(PathBuf::from("/tmp/a bé.png")));
        assert_eq!(file_url_path("file:///tmp/100%.png"), Some(PathBuf::from("/tmp/100%.png")));
        assert_eq!(file_url_path("https://x/y.png"), None);
    }

    #[test]
    fn rejects_other_schemes_and_non_files() {
        assert!(MediaCover::load("ftp://x/y.png").is_err());
        assert!(MediaCover::load("-o/tmp/x").is_err());
        assert!(MediaCover::load("file:///dev/zero").is_err());
    }

    #[test]
    fn wide_covers_are_cropped_to_a_square() {
        let img = RgbaImage::from_fn(1600, 900, |x, _| {
            image::Rgba(if (350..1250).contains(&x) { [255, 0, 0, 255] } else { [0, 0, 255, 255] })
        });
        let mut png = Vec::new();
        img.write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png).unwrap();
        let cover = MediaCover::decode(&png).unwrap();
        assert_eq!(cover.side, COVER_SIDE);
        assert_eq!(cover.rgba.len(), (COVER_SIDE * COVER_SIDE * 4) as usize);
        assert_eq!(cover.colors.primary, [1.0, 0.0, 0.0]);
        assert_eq!(cover.colors.secondary, cover.colors.primary);
    }

    #[test]
    fn text_colour_always_contrasts_with_primary() {
        let c = MediaCover::test_pattern(false).colors;
        assert_ne!(c.primary, c.secondary);
        assert!(contrast(&c.primary, &c.text) >= 4.5);
        assert!(c.high_contrast == [0.0; 3] || c.high_contrast == [1.0; 3]);
    }
}
