//! Visual parity comparison utilities (PSNR, SSIM, MAE, RMSE, 99th-percentile per-channel
//! error, and 4x amplified diff heatmap PNG generation).

use std::path::Path;

use anyhow::{Context, Result, bail};

/// Quantitative image difference metrics comparing two RGBA8 frames of identical size.
#[derive(Debug, Clone)]
pub struct CompareMetrics {
    pub width: u32,
    pub height: u32,
    /// Mean absolute RGB channel error (`0.0..=255.0`).
    pub mae: f64,
    /// Root mean squared RGB channel error (`0.0..=255.0`).
    pub rmse: f64,
    /// Peak Signal-to-Noise Ratio in dB (`f64::INFINITY` when identical).
    pub psnr_db: f64,
    /// Mean Structural Similarity Index (`<= 1.0`, `1.0` when identical).
    pub ssim: f64,
    /// 99th-percentile per-channel absolute difference (`0..=255`).
    pub p99_channel_error: u8,
    /// Maximum per-channel absolute difference (`0..=255`).
    pub max_channel_error: u8,
}

/// Compares two tightly packed RGBA8 buffers of equal dimensions `(width, height)`.
///
/// If `diff_rgba_out` is `Some`, writes a 4x amplified RGB diff heatmap buffer.
pub fn compare_rgba_images(
    width: u32,
    height: u32,
    reference: &[u8],
    candidate: &[u8],
    mut diff_rgba_out: Option<&mut Vec<u8>>,
) -> Result<CompareMetrics> {
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .context("image dimensions overflow")?;
    if reference.len() != expected || candidate.len() != expected {
        bail!("RGBA buffer size mismatch: expected {expected} bytes for {width}x{height}");
    }
    if expected == 0 {
        bail!("cannot compare zero-sized images");
    }

    let pixel_count = (width as usize) * (height as usize);
    let mut sum_abs: u64 = 0;
    let mut sum_sq: u64 = 0;
    let mut max_err: u8 = 0;
    let mut hist = [0u64; 256];

    if let Some(buf) = diff_rgba_out.as_deref_mut() {
        buf.clear();
        buf.reserve(expected);
    }

    for px in 0..pixel_count {
        let base = px * 4;
        let dr = reference[base].abs_diff(candidate[base]);
        let dg = reference[base + 1].abs_diff(candidate[base + 1]);
        let db = reference[base + 2].abs_diff(candidate[base + 2]);
        for d in [dr, dg, db] {
            let d64 = u64::from(d);
            sum_abs += d64;
            sum_sq += d64 * d64;
            hist[usize::from(d)] += 1;
            if d > max_err {
                max_err = d;
            }
        }
        if let Some(buf) = diff_rgba_out.as_deref_mut() {
            buf.push(dr.saturating_mul(4));
            buf.push(dg.saturating_mul(4));
            buf.push(db.saturating_mul(4));
            buf.push(255);
        }
    }

    let total_channels = (pixel_count * 3) as f64;
    let mae = sum_abs as f64 / total_channels;
    let mse = sum_sq as f64 / total_channels;
    let rmse = mse.sqrt();
    let psnr_db = if mse == 0.0 {
        f64::INFINITY
    } else {
        20.0 * (255.0 / rmse).log10()
    };

    // O(256) exact 99th-percentile calculation via histogram.
    let target_rank = ((pixel_count as u64) * 3 * 99).div_ceil(100);
    let mut running = 0u64;
    let mut p99_channel_error = 0u8;
    for (val, &count) in hist.iter().enumerate() {
        running += count;
        if running >= target_rank {
            p99_channel_error = val as u8;
            break;
        }
    }

    let ssim = compute_luma_ssim(width as usize, height as usize, reference, candidate);

    Ok(CompareMetrics {
        width,
        height,
        mae,
        rmse,
        psnr_db,
        ssim,
        p99_channel_error,
        max_channel_error: max_err,
    })
}

/// Loads two image files from disk, compares them, and optionally writes a 4x diff heatmap PNG.
pub fn compare_images(
    ref_path: &Path,
    cand_path: &Path,
    diff_out: Option<&Path>,
) -> Result<CompareMetrics> {
    let ref_img = image::open(ref_path)
        .with_context(|| format!("open reference `{}`", ref_path.display()))?
        .to_rgba8();
    let cand_img = image::open(cand_path)
        .with_context(|| format!("open candidate `{}`", cand_path.display()))?
        .to_rgba8();

    if ref_img.dimensions() != cand_img.dimensions() {
        bail!(
            "image dimensions differ: reference={}x{}, candidate={}x{}",
            ref_img.width(),
            ref_img.height(),
            cand_img.width(),
            cand_img.height()
        );
    }

    let (w, h) = ref_img.dimensions();
    let mut diff_buf = Vec::new();
    let metrics = compare_rgba_images(
        w,
        h,
        ref_img.as_raw(),
        cand_img.as_raw(),
        diff_out.map(|_| &mut diff_buf),
    )?;

    if let Some(out_path) = diff_out {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create diff dir `{}`", parent.display()))?;
        }
        let img = image::RgbaImage::from_raw(w, h, diff_buf)
            .context("diff buffer size mismatch")?;
        img.save(out_path)
            .with_context(|| format!("save diff PNG `{}`", out_path.display()))?;
    }

    Ok(metrics)
}

/// Computes mean luminance SSIM over 8x8 blocks using Rec.709 luma (`C1 = 6.5025, C2 = 58.5225`).
fn compute_luma_ssim(width: usize, height: usize, a: &[u8], b: &[u8]) -> f64 {
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    const BLOCK: usize = 8;

    let mut ssim_sum = 0.0f64;
    let mut block_count = 0u64;

    let mut by = 0;
    while by < height {
        let y_end = (by + BLOCK).min(height);
        let mut bx = 0;
        while bx < width {
            let x_end = (bx + BLOCK).min(width);
            let n = ((y_end - by) * (x_end - bx)) as f64;
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            let mut sum_aa = 0.0;
            let mut sum_bb = 0.0;
            let mut sum_ab = 0.0;

            for y in by..y_end {
                for x in bx..x_end {
                    let idx = (y * width + x) * 4;
                    let la = 0.2126 * f64::from(a[idx])
                        + 0.7152 * f64::from(a[idx + 1])
                        + 0.0722 * f64::from(a[idx + 2]);
                    let lb = 0.2126 * f64::from(b[idx])
                        + 0.7152 * f64::from(b[idx + 1])
                        + 0.0722 * f64::from(b[idx + 2]);
                    sum_a += la;
                    sum_b += lb;
                    sum_aa += la * la;
                    sum_bb += lb * lb;
                    sum_ab += la * lb;
                }
            }

            let mu_a = sum_a / n;
            let mu_b = sum_b / n;
            let var_a = (sum_aa / n - mu_a * mu_a).max(0.0);
            let var_b = (sum_bb / n - mu_b * mu_b).max(0.0);
            let cov_ab = sum_ab / n - mu_a * mu_b;

            let num = (2.0 * mu_a * mu_b + C1) * (2.0 * cov_ab + C2);
            let den = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2);
            ssim_sum += num / den;
            block_count += 1;

            bx += BLOCK;
        }
        by += BLOCK;
    }

    if block_count == 0 {
        1.0
    } else {
        ssim_sum / block_count as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_images_report_infinite_psnr_and_unit_ssim() {
        let img = [40u8, 120, 200, 255].repeat(16 * 16);
        let metrics = compare_rgba_images(16, 16, &img, &img, None).unwrap();
        assert!(metrics.psnr_db.is_infinite());
        assert!((metrics.ssim - 1.0).abs() < 1e-9);
        assert_eq!(metrics.mae, 0.0);
        assert_eq!(metrics.rmse, 0.0);
        assert_eq!(metrics.p99_channel_error, 0);
        assert_eq!(metrics.max_channel_error, 0);
    }

    #[test]
    fn modified_image_reports_bounded_metrics_and_amplified_diff() {
        let a = [100u8, 100, 100, 255].repeat(16 * 16);
        let mut b = a.clone();
        for px in 0..4 {
            b[px * 4] = 110;
        }
        let mut diff = Vec::new();
        let metrics = compare_rgba_images(16, 16, &a, &b, Some(&mut diff)).unwrap();
        assert!(metrics.psnr_db > 35.0 && metrics.psnr_db.is_finite());
        assert!(metrics.ssim > 0.99);
        assert_eq!(metrics.max_channel_error, 10);
        assert_eq!(diff[0], 40);
        assert_eq!(diff[3], 255);
    }

    #[test]
    fn compare_images_writes_diff_png_heatmap() {
        let dir = std::env::temp_dir().join(format!("kabe-compare-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ref_p = dir.join("ref.png");
        let cand_p = dir.join("cand.png");
        let diff_p = dir.join("diff.png");

        let img_a = image::RgbaImage::from_pixel(16, 16, image::Rgba([64, 64, 64, 255]));
        let mut img_b = img_a.clone();
        img_b.put_pixel(0, 0, image::Rgba([84, 64, 64, 255]));
        img_a.save(&ref_p).unwrap();
        img_b.save(&cand_p).unwrap();

        let metrics = compare_images(&ref_p, &cand_p, Some(&diff_p)).unwrap();
        assert_eq!(metrics.max_channel_error, 20);
        assert!(diff_p.is_file());
        let diff_img = image::open(&diff_p).unwrap().to_rgba8();
        assert_eq!(diff_img.get_pixel(0, 0).0, [80, 0, 0, 255]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
