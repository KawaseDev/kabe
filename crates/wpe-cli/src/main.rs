#[cfg(target_os = "macos")]
mod macos_runtime;
#[cfg(target_os = "linux")]
mod pacing;
#[cfg(target_os = "linux")]
mod wayland_runtime;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
#[cfg(target_os = "linux")]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use image::{ImageBuffer, Rgba};
use tracing::error;
use tracing_subscriber::EnvFilter;
use wpe_core::{
    AssetResolver, ClampMode, CliArgs, PerfConfig, ProjectInfo, PropertyType, ScalingMode, Vec2,
    WallpaperKind, default_assets_dir, default_workshop_dir,
};
use wpe_render::{
    EglContext, Live2dRenderer, RenderOptions, RenderStats, SceneRenderer, compare_images,
};
use wpe_video::{DecodedFrame, VideoDecoder};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "linux")]
static WAKE_FD: AtomicI32 = AtomicI32::new(-1);

extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
    #[cfg(target_os = "linux")]
    {
        let fd = WAKE_FD.load(Ordering::SeqCst);
        if fd >= 0 {
            wpe_wayland::wake_fd(fd);
        }
    }
}

fn install_signal_handlers() {
    unsafe {
        let handler = handle_termination_signal as *const () as libc::sighandler_t;
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
    }
}

fn init_logging() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .compact()
        .try_init();
}

fn main() -> ExitCode {
    init_logging();

    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            error!("{err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let args = CliArgs::parse_from_env()?;
    let workshop_dir = args
        .workshop_dir
        .clone()
        .unwrap_or_else(default_workshop_dir);
    let assets_dir = args.assets_dir.clone().unwrap_or_else(default_assets_dir);

    if let Some((ref ref_path, ref cand_path, ref diff_out)) = args.compare {
        let m = compare_images(ref_path, cand_path, diff_out.as_deref())?;
        println!(
            "Compare {} vs {} ({}x{}): MAE={:.3} RMSE={:.3} PSNR={:.2}dB SSIM={:.4} p99={} max={}",
            ref_path.display(),
            cand_path.display(),
            m.width,
            m.height,
            m.mae,
            m.rmse,
            m.psnr_db,
            m.ssim,
            m.p99_channel_error,
            m.max_channel_error
        );
        if let Some(d) = diff_out {
            println!("Saved 4x amplified diff heatmap -> {}", d.display());
        }
        return Ok(());
    }

    if args.list_displays {
        #[cfg(target_os = "macos")]
        return macos_runtime::cmd_list_displays();
        #[cfg(target_os = "linux")]
        {
            for o in wpe_wayland::discover_wayland_globals()?.outputs {
                println!(
                    "{} | {}x{} ({},{}) scale={} dpms={}",
                    o.name, o.width, o.height, o.x, o.y, o.scale, o.dpms_on
                );
            }
            return Ok(());
        }
    }

    if let Some(ref id) = args.list_properties {
        return cmd_list_properties(id, &workshop_dir);
    }

    if let Some((ref id, ref out_path, frames)) = args.headless_render {
        let cli_props = extract_global_set_properties();
        return cmd_headless_render(
            id,
            out_path,
            frames,
            &workshop_dir,
            &assets_dir,
            &args,
            &cli_props,
        );
    }

    if args.verify_all {
        return cmd_verify_all(&workshop_dir, &assets_dir, &args);
    }

    #[cfg(target_os = "macos")]
    {
        install_signal_handlers();
        macos_runtime::run_macos_daemon(&args, &workshop_dir, &assets_dir, &STOP_REQUESTED)
    }
    #[cfg(target_os = "linux")]
    wayland_runtime::run_wayland_daemon(&args, &workshop_dir, &assets_dir)
}

/// Extract global `--set-property`, `--scaling`, `--clamp` when `--screen-root` was not used.
fn extract_global_set_properties() -> Vec<(String, String)> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut props = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--set-property" {
            if let Some(kv) = raw.get(i + 1) {
                if let Some((k, v)) = kv.split_once('=') {
                    props.push((k.to_string(), v.to_string()));
                }
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    props
}

fn extract_global_scaling_and_clamp() -> (ScalingMode, ClampMode) {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut scaling = ScalingMode::Fill;
    let mut clamp = ClampMode::Clamp;
    let mut i = 0;
    while i < raw.len() {
        match raw[i].as_str() {
            "--scaling" => {
                if let Some(val) = raw.get(i + 1) {
                    scaling = ScalingMode::parse(val);
                }
                i += 2;
            }
            "--clamp" => {
                if let Some(val) = raw.get(i + 1) {
                    clamp = ClampMode::parse(val);
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    (scaling, clamp)
}

// ============================================================================
// 1. --list-properties <ID>
// ============================================================================

fn property_type_label(kind: &PropertyType) -> &str {
    match kind {
        PropertyType::Bool => "boolean",
        PropertyType::Slider => "slider",
        PropertyType::Color => "color",
        PropertyType::Combo => "combolist",
        PropertyType::Text => "text",
        PropertyType::TextInput => "textinput",
        PropertyType::File => "file",
        PropertyType::Group => "group",
        PropertyType::Unknown(s) if !s.is_empty() => s.as_str(),
        PropertyType::Unknown(_) => "unknown",
    }
}

fn format_properties_listing(project: &ProjectInfo) -> String {
    let mut keys: Vec<&String> = project.properties.defs.keys().collect();
    keys.sort();

    let mut out = String::new();
    for key in keys {
        let Some(def) = project.properties.defs.get(key) else {
            continue;
        };
        let value = project
            .properties
            .values
            .get(key)
            .unwrap_or(&def.default_value)
            .as_string();
        let kind_str = property_type_label(&def.kind);

        out.push_str(&format!("{key} - {kind_str}\n"));
        out.push_str(&format!("\tDescription: {}\n", def.text));
        out.push_str(&format!("\tValue: {value}\n"));
        if let (Some(min), Some(max)) = (def.min, def.max) {
            out.push_str(&format!("\tMin: {min}\n\tMax: {max}\n"));
        }
    }
    out
}

fn cmd_list_properties(id: &str, workshop_dir: &Path) -> Result<()> {
    let project = ProjectInfo::load(id, workshop_dir, &[])?;
    let listing = format_properties_listing(&project);
    if listing.is_empty() {
        println!(
            "# No properties defined for {} ({})",
            project.id, project.title
        );
    } else {
        print!("{listing}");
    }
    Ok(())
}

// ============================================================================
// Image diagnostics & PNG saving helpers
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ImageMetrics {
    mean_brightness: f32,
    non_black_pct: f32,
}

fn analyze_rgba(rgba: &[u8]) -> ImageMetrics {
    let pixel_count = rgba.len() / 4;
    if pixel_count == 0 {
        return ImageMetrics {
            mean_brightness: 0.0,
            non_black_pct: 0.0,
        };
    }

    let mut sum_luma = 0.0f64;
    let mut non_black = 0usize;
    for px in rgba.chunks_exact(4) {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        if r > 2 || g > 2 || b > 2 {
            non_black += 1;
        }
        sum_luma += 0.2126 * (r as f64) + 0.7152 * (g as f64) + 0.0722 * (b as f64);
    }

    ImageMetrics {
        mean_brightness: (sum_luma / pixel_count as f64) as f32,
        non_black_pct: (non_black as f64 * 100.0 / pixel_count as f64) as f32,
    }
}

fn save_rgba_png(path: &Path, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgba)
        .ok_or_else(|| anyhow!("RGBA buffer length mismatch for {width}x{height}"))?;
    img.save(path)
        .with_context(|| format!("failed to save PNG to {}", path.display()))?;
    Ok(())
}

fn save_rgba_thumbnail(path: &Path, width: u32, height: u32, rgba: Vec<u8>) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
    }
    let img: ImageBuffer<Rgba<u8>, Vec<u8>> = ImageBuffer::from_raw(width, height, rgba)
        .ok_or_else(|| anyhow!("RGBA buffer length mismatch for {width}x{height}"))?;
    let thumb = if width > 640 || height > 360 {
        let s = (640.0 / width as f32).min(360.0 / height as f32);
        image::imageops::thumbnail(
            &img,
            ((width as f32 * s).round() as u32).max(1),
            ((height as f32 * s).round() as u32).max(1),
        )
    } else {
        img
    };
    thumb
        .save(path)
        .with_context(|| format!("failed to save thumbnail PNG to {}", path.display()))?;
    Ok(())
}

fn resolve_video_path(project: &ProjectInfo) -> Result<PathBuf> {
    if let Some(p) = project.resolve_external_file(&project.file) {
        return Ok(p);
    }
    if let Ok(rd) = std::fs::read_dir(&project.root_dir) {
        for ent in rd.flatten() {
            let p = ent.path();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if matches!(lower.as_str(), "mp4" | "webm" | "mkv" | "mov" | "avi") {
                    return Ok(p);
                }
            }
        }
    }
    bail!(
        "video file `{}` not found in {}",
        project.file,
        project.root_dir.display()
    )
}

// ============================================================================
// 2. --headless-render <ID> <OUT.png> [FRAMES]
// ============================================================================

fn cmd_headless_render(
    id: &str,
    out_path: &Path,
    frames: u32,
    workshop_dir: &Path,
    assets_dir: &Path,
    args: &CliArgs,
    cli_props: &[(String, String)],
) -> Result<()> {
    let frames = frames.max(1);
    let project = ProjectInfo::load(id, workshop_dir, cli_props)?;
    let kind_label = if project.is_live2d {
        "live2d"
    } else if project.is_image {
        "image"
    } else if project.preset_dir.is_some() {
        "preset"
    } else {
        match project.kind {
            WallpaperKind::Scene => "scene",
            WallpaperKind::Video => "video",
            WallpaperKind::Web => "web",
            WallpaperKind::Application => "application",
        }
    };

    if project.is_live2d {
        let egl = EglContext::new_headless().context("create headless EGL context for live2d")?;
        let gl = egl.gl().clone();
        let target_path = if project.file.to_ascii_lowercase().ends_with(".model3.json") {
            project.root_dir.join(&project.file)
        } else {
            project.root_dir.clone()
        };
        let mut l2d = Live2dRenderer::load(gl, &target_path, 1280, 720)?;
        l2d.set_speed(args.perf.playback_speed);
        let rgba = l2d.render_to_rgba(1280, 720, frames, 1.0 / 30.0)?;
        let metrics = analyze_rgba(&rgba);
        save_rgba_png(out_path, 1280, 720, rgba)?;
        l2d.destroy();
        println!(
            "Rendered live2d {} ({}) -> {} | 1280x720 frames={} brightness={:.1} non_black={:.1}%",
            project.id,
            project.title,
            out_path.display(),
            frames,
            metrics.mean_brightness,
            metrics.non_black_pct
        );
        return Ok(());
    }

    if project.is_image {
        let img_path = project.root_dir.join(&project.file);
        let dyn_img = image::open(&img_path)
            .with_context(|| format!("failed to open image {}", img_path.display()))?;
        let rgba_img = dyn_img.to_rgba8();
        let (w, h) = rgba_img.dimensions();
        let rgba = rgba_img.into_raw();
        let metrics = analyze_rgba(&rgba);
        save_rgba_png(out_path, w, h, rgba)?;
        println!(
            "Rendered image {} ({}) -> {} | {}x{} brightness={:.1} non_black={:.1}%",
            project.id,
            project.title,
            out_path.display(),
            w,
            h,
            metrics.mean_brightness,
            metrics.non_black_pct
        );
        return Ok(());
    }

    match project.kind {
        WallpaperKind::Video => {
            let video_path = resolve_video_path(&project)?;
            let mut dec = VideoDecoder::open_file(&video_path, true)?;

            let mut last_frame: Option<(u32, u32, Vec<u8>, f64)> = None;
            for _ in 0..frames {
                last_frame = Some(dec.next_frame_rgba()?);
            }
            let (w, h, rgba, pts_sec) =
                last_frame.ok_or_else(|| anyhow!("no video frames decoded"))?;
            let metrics = analyze_rgba(&rgba);
            save_rgba_png(out_path, w, h, rgba)?;

            let final_info = dec.info();
            println!(
                "Rendered video {} ({}) -> {} | {}x{} codec={} hw={} frames={} pts={:.3}s brightness={:.1} non_black={:.1}%",
                project.id,
                project.title,
                out_path.display(),
                w,
                h,
                final_info.codec_name,
                final_info.hw_backend,
                frames,
                pts_sec,
                metrics.mean_brightness,
                metrics.non_black_pct
            );
            Ok(())
        }
        WallpaperKind::Scene => {
            let egl = EglContext::new_headless().context("create headless EGL context")?;
            let resolver = AssetResolver::with_primary_pkg(
                project.root_dir.clone(),
                project.preset_dir.clone(),
                assets_dir.to_path_buf(),
                Some(&project.file),
            )?;

            let opts = RenderOptions {
                silent: true,
                volume: (args.volume as f32 / 100.0).clamp(0.0, 1.0),
                disable_particles: args.disable_particles,
                disable_mouse: args.disable_mouse,
                disable_parallax: args.disable_parallax,
                prefer_vaapi: true,
                dmabuf_importer: egl.dmabuf_importer(),
            };

            let mut renderer = SceneRenderer::load(
                egl.gl().clone(),
                &project,
                &resolver,
                args.perf.clone(),
                1280,
                720,
                opts,
            )?;

            let dt = 1.0 / 30.0;
            for _ in 0..frames {
                renderer.update_and_render(dt, Vec2::splat(0.5))?;
            }

            let stats: RenderStats = renderer.stats();
            let (rw, rh) = renderer.render_size();
            let rgba = renderer.read_master_rgba();
            let metrics = analyze_rgba(&rgba);
            save_rgba_png(out_path, rw, rh, rgba)?;

            // Ensure SceneRenderer drops before EglContext.
            drop(renderer);

            println!(
                "Rendered {} {} ({}) -> {} | {}x{} frames={} brightness={:.1} non_black={:.1}%",
                kind_label,
                project.id,
                project.title,
                out_path.display(),
                rw,
                rh,
                frames,
                metrics.mean_brightness,
                metrics.non_black_pct
            );
            println!(
                "RenderStats: draw_calls={} effect_passes={} baked_static_layers={} active_particles={} shader_errors={} gpu_time_ms={:.2} fbo_pool={} layers={}/{} effect_scale={:.2}",
                stats.draw_calls,
                stats.effect_passes,
                stats.baked_static_layers,
                stats.active_particles,
                stats.shader_errors,
                stats.gpu_time_ms,
                stats.fbo_pool_count,
                stats.visible_layers,
                stats.total_layers,
                stats.dynamic_effect_scale
            );
            Ok(())
        }
        WallpaperKind::Web | WallpaperKind::Application => {
            bail!(
                "wallpaper {} ({}) has unsupported kind `{:?}`",
                project.id,
                project.title,
                project.kind
            )
        }
    }
}

// ============================================================================
// 3. --verify-all
// ============================================================================

struct VerifyEntry {
    id: String,
    kind: &'static str,
    status: &'static str,
    details: String,
    failure_reason: Option<String>,
}

fn cmd_verify_all(workshop_dir: &Path, assets_dir: &Path, args: &CliArgs) -> Result<()> {
    let mut dirs: Vec<(String, PathBuf)> = std::fs::read_dir(workshop_dir)
        .with_context(|| format!("failed to read workshop dir {}", workshop_dir.display()))?
        .flatten()
        .filter_map(|ent| {
            let p = ent.path();
            if p.is_dir() && p.join("project.json").is_file() {
                let id = p.file_name()?.to_str()?.to_string();
                Some((id, p))
            } else {
                None
            }
        })
        .collect();
    dirs.sort_by(|a, b| a.0.cmp(&b.0));

    // WPE_VERIFY_IDS=id,id,... restricts the sweep, WPE_VERIFY_SHARD=i/n splits it across processes
    if let Ok(ids) = std::env::var("WPE_VERIFY_IDS") {
        let wanted: Vec<&str> = ids.split([',', ' ', '\n']).filter(|s| !s.is_empty()).collect();
        dirs.retain(|(id, _)| wanted.contains(&id.as_str()));
    }
    if let Some((i, n)) = std::env::var("WPE_VERIFY_SHARD").ok().and_then(|s| {
        let (i, n) = s.split_once('/')?;
        Some((i.parse::<usize>().ok()?, n.parse::<usize>().ok()?.max(1)))
    }) {
        let mut idx = 0usize;
        dirs.retain(|_| {
            idx += 1;
            (idx - 1) % n == i
        });
    }

    let thumb_dir = std::env::var("WPE_VERIFY_OUT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    if let Some(ref td) = thumb_dir {
        std::fs::create_dir_all(td)
            .with_context(|| format!("failed to create WPE_VERIFY_OUT dir {}", td.display()))?;
    }

    let egl = EglContext::new_headless().context("create shared headless EGL context")?;

    let mut verify_perf = args.perf.clone();
    verify_perf.max_render_height = verify_perf.max_render_height.min(verify_env_u32("WPE_VERIFY_HEIGHT", 720));

    let mut results: Vec<VerifyEntry> = Vec::with_capacity(dirs.len());
    let mut passed = 0usize;
    let mut failed = 0usize;
    let mut skipped = 0usize;
    let total_start = Instant::now();

    println!(
        "{:<12} {:<7} {:<5} {}",
        "ID", "KIND", "STAT", "DETAILS"
    );
    println!("{}", "-".repeat(100));

    for (id, _path) in &dirs {
        let project = match ProjectInfo::load(id, workshop_dir, &[]) {
            Ok(p) => p,
            Err(err) => {
                let reason = format!("project load failed: {err:#}");
                let entry = VerifyEntry {
                    id: id.clone(),
                    kind: "error",
                    status: "FAIL",
                    details: reason.clone(),
                    failure_reason: Some(reason),
                };
                println!(
                    "{:<12} {:<7} {:<5} {}",
                    entry.id, entry.kind, entry.status, entry.details
                );
                failed += 1;
                results.push(entry);
                continue;
            }
        };

        let entry = match project.kind {
            WallpaperKind::Video => verify_single_video(&project, thumb_dir.as_deref()),
            WallpaperKind::Scene => {
                verify_single_scene(&egl, &project, assets_dir, &verify_perf, args, thumb_dir.as_deref())
            }
            WallpaperKind::Web => VerifyEntry {
                id: project.id.clone(),
                kind: "web",
                status: "SKIP",
                details: format!("unsupported web wallpaper ({})", project.title),
                failure_reason: None,
            },
            WallpaperKind::Application => VerifyEntry {
                id: project.id.clone(),
                kind: "app",
                status: "SKIP",
                details: format!("unsupported application wallpaper ({})", project.title),
                failure_reason: None,
            },
        };

        match entry.status {
            "PASS" => passed += 1,
            "FAIL" => failed += 1,
            _ => skipped += 1,
        }
        println!(
            "{:<12} {:<7} {:<5} {}",
            entry.id, entry.kind, entry.status, entry.details
        );
        results.push(entry);
    }

    println!("{}", "-".repeat(100));
    println!(
        "Summary: total={} passed={} failed={} skipped={} elapsed={:.2}s",
        results.len(),
        passed,
        failed,
        skipped,
        total_start.elapsed().as_secs_f32()
    );

    if failed > 0 {
        println!("\nFailures ({failed}):");
        for r in results.iter().filter(|r| r.status == "FAIL") {
            if let Some(ref reason) = r.failure_reason {
                println!("  - {} ({}): {}", r.id, r.kind, reason);
            }
        }
        bail!("{failed} of {} wallpapers failed verification", results.len());
    }

    Ok(())
}

fn verify_single_video(project: &ProjectInfo, thumb_dir: Option<&Path>) -> VerifyEntry {
    let run_check = || -> Result<(String, Option<String>)> {
        let video_path = resolve_video_path(project)?;
        let mut dec = VideoDecoder::open_file(&video_path, true)?;

        let mut dmabuf_ok = false;
        let mut sw_fallback_ok = false;
        let mut fourcc_str = String::from("-");
        for _ in 0..2 {
            match dec.next_frame_dmabuf()? {
                DecodedFrame::DmaBuf(f) => {
                    if !f.fds.is_empty() && !f.planes.is_empty() {
                        dmabuf_ok = true;
                        fourcc_str = f.fourcc_str();
                    }
                }
                DecodedFrame::Rgba {
                    width,
                    height,
                    data,
                    ..
                } => {
                    let expected = (width as usize)
                        .checked_mul(height as usize)
                        .and_then(|px| px.checked_mul(4));
                    if width > 0 && height > 0 && expected == Some(data.len()) {
                        sw_fallback_ok = true;
                    }
                }
            }
        }
        // Re-query decoder info after decoding frames so software fallback is reflected.
        let info = dec.info();

        let (mut w, mut h, mut rgba, _pts) = dec.next_frame_rgba()?;
        let mut metrics = analyze_rgba(&rgba);
        // Some videos start with a black second.
        if metrics.non_black_pct < 0.1 {
            for _ in 0..(info.fps * 3.0).min(360.0) as u32 {
                let (fw, fh, frgba, _) = dec.next_frame_rgba()?;
                let m = analyze_rgba(&frgba);
                w = fw;
                h = fh;
                rgba = frgba;
                metrics = m;
                if metrics.non_black_pct >= 0.1 {
                    break;
                }
            }
        }

        let rgba_len = rgba.len();
        let expected_rgba_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(4));
        let rgba_valid = w > 0 && h > 0 && expected_rgba_len == Some(rgba_len);

        if let Some(td) = thumb_dir {
            if rgba_valid {
                let out = td.join(format!("{}.png", project.id));
                save_rgba_thumbnail(&out, w, h, rgba)?;
            }
        }

        let dmabuf_label = if dmabuf_ok {
            format!("true({fourcc_str})")
        } else if sw_fallback_ok {
            "sw-fallback".to_string()
        } else {
            format!("false({fourcc_str})")
        };

        let details = format!(
            "{}x{} {:.1}fps codec={} vaapi={} dmabuf={} luma={:.1} non_black={:.1}%",
            info.width,
            info.height,
            info.fps,
            info.codec_name,
            info.hw_accel,
            dmabuf_label,
            metrics.mean_brightness,
            metrics.non_black_pct
        );

        let mut fail_reasons = Vec::new();
        if !rgba_valid {
            fail_reasons.push(format!(
                "invalid decoded RGBA frame ({w}x{h}, {rgba_len} bytes)"
            ));
        }
        if !dmabuf_ok && !sw_fallback_ok {
            if !info.hw_accel {
                fail_reasons.push("VA-API hardware acceleration inactive".to_string());
            }
            fail_reasons.push("DMABUF export failed".to_string());
        }
        if metrics.non_black_pct < 0.1 {
            fail_reasons.push(format!(
                "frame appears black (non_black={:.2}%)",
                metrics.non_black_pct
            ));
        }

        let failure = if fail_reasons.is_empty() {
            None
        } else {
            Some(fail_reasons.join("; "))
        };
        Ok((details, failure))
    };

    match run_check() {
        Ok((details, None)) => VerifyEntry {
            id: project.id.clone(),
            kind: "video",
            status: "PASS",
            details,
            failure_reason: None,
        },
        Ok((details, Some(reason))) => VerifyEntry {
            id: project.id.clone(),
            kind: "video",
            status: "FAIL",
            details,
            failure_reason: Some(reason),
        },
        Err(err) => {
            let reason = format!("{err:#}");
            VerifyEntry {
                id: project.id.clone(),
                kind: "video",
                status: "FAIL",
                details: reason.clone(),
                failure_reason: Some(reason),
            }
        }
    }
}

fn verify_env_u32(name: &str, default: u32) -> u32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|v| *v > 0)
        .unwrap_or(default)
}

/// Draws every frame and checks that the picture only changes in frames the renderer would draw.
fn verify_scene_motion(renderer: &mut SceneRenderer) -> Result<(String, Option<String>)> {
    renderer.set_draw_always(true);
    let frames = verify_env_u32("WPE_VERIFY_FRAMES", 90);
    let (mut last, mut last_drawn) = (Vec::new(), 0);
    let (mut drawn, mut changed, mut frozen, mut still) = (0u32, 0u32, 0u32, 0u32);
    let mut worst = 0u8;
    for i in 0..frames {
        // hold the pointer still, move it for a second, then let everything settle again
        let t = i.saturating_sub(frames / 3).min(30) as f32 / 30.0;
        renderer.update_and_render(1.0 / 30.0, Vec2::new(0.5 + 0.3 * t, 0.5 - 0.2 * t))?;
        let motion = renderer.motion();
        let rgba = renderer.read_master_rgba();
        let differs = rgba != last;
        let would_draw = motion.drawn_frames != last_drawn;
        if differs && !would_draw {
            frozen += 1;
            let delta = rgba.iter().zip(&last).map(|(a, b)| a.abs_diff(*b)).max();
            worst = worst.max(delta.unwrap_or(0));
        }
        drawn += u32::from(would_draw);
        changed += u32::from(differs);
        still += u32::from(!motion.ticks);
        (last, last_drawn) = (rgba, motion.drawn_frames);
    }
    let details = format!("frames={frames} drawn={drawn} changed={changed} still={still} pointer={}", renderer.motion().uses_pointer);
    let failure = (frozen > 0).then(|| format!("{frozen} changed frames would have been skipped, max delta {worst}"));
    Ok((details, failure))
}

fn verify_single_scene(
    egl: &EglContext,
    project: &ProjectInfo,
    assets_dir: &Path,
    perf: &PerfConfig,
    args: &CliArgs,
    thumb_dir: Option<&Path>,
) -> VerifyEntry {
    let kind = if project.preset_dir.is_some() {
        "preset"
    } else {
        "scene"
    };

    let run_check = || -> Result<(String, Option<String>)> {
        egl.make_current(None)?;
        let resolver = AssetResolver::with_primary_pkg(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets_dir.to_path_buf(),
            Some(&project.file),
        )?;
        let opts = RenderOptions {
            silent: true,
            volume: 0.0,
            disable_particles: args.disable_particles,
            disable_mouse: args.disable_mouse,
            disable_parallax: args.disable_parallax,
            prefer_vaapi: true,
            dmabuf_importer: egl.dmabuf_importer(),
        };

        let mut renderer =
            SceneRenderer::load(
                egl.gl().clone(),
                project,
                &resolver,
                perf.clone(),
                perf.max_render_height * 16 / 9,
                perf.max_render_height,
                opts,
            )?;

        if verify_env_u32("WPE_VERIFY_MOTION", 0) != 0 {
            return Ok(verify_scene_motion(&mut renderer)?);
        }

        // glFinish every frame so the timer query result is ready and cpu/gpu cost are both real
        let frames = verify_env_u32("WPE_VERIFY_FRAMES", 90);
        let paced = std::env::var_os("WPE_VERIFY_PACED").is_some();
        let mut cpu_ms = 0.0f32;
        let mut wall_ms = 0.0f32;
        for i in 0..frames {
            let t = Instant::now();
            renderer.update_and_render(1.0 / 30.0, Vec2::splat(0.5))?;
            let submit = t.elapsed().as_secs_f32() * 1000.0;
            egl.finish();
            if i >= frames / 2 {
                let n = (frames - frames / 2) as f32;
                cpu_ms += submit / n;
                wall_ms += t.elapsed().as_secs_f32() * 1000.0 / n;
            }
            // real time pacing, otherwise the wait for background video decoding counts as render
            // time. Spins because a sleeping core clocks down and makes every scene look slower.
            while paced && t.elapsed() < Duration::from_secs_f32(1.0 / 30.0) {
                std::hint::spin_loop();
            }
        }

        let (rw, rh) = renderer.render_size();
        let mut rgba = renderer.read_master_rgba();
        let mut metrics = analyze_rgba(&rgba);
        // Handle scenes with a black intro fade-in curve (e.g. 5s–16s timeline alpha fade).
        if metrics.non_black_pct < 0.1 {
            for _ in 0..200 {
                renderer.update_and_render(0.1, Vec2::splat(0.5))?;
            }
            rgba = renderer.read_master_rgba();
            metrics = analyze_rgba(&rgba);
        }
        let stats = renderer.stats();

        if let Some(td) = thumb_dir {
            let out = td.join(format!("{}.png", project.id));
            save_rgba_thumbnail(&out, rw, rh, rgba)?;
        }

        drop(renderer);

        let details = format!(
            "{}x{} layers={}/{} draws={} baked={} gpu={:.2}ms cpu={cpu_ms:.2}ms wall={wall_ms:.2}ms sh_err={} luma={:.1} non_black={:.1}%",
            rw,
            rh,
            stats.visible_layers,
            stats.total_layers,
            stats.draw_calls,
            stats.baked_static_layers,
            stats.gpu_time_ms,
            stats.shader_errors,
            metrics.mean_brightness,
            metrics.non_black_pct
        );

        let mut fail_reasons = Vec::new();
        if stats.shader_errors > 0 {
            fail_reasons.push(format!("{} shader error(s)", stats.shader_errors));
        }
        if metrics.non_black_pct < 0.1 {
            fail_reasons.push(format!(
                "rendered frame appears black (non_black={:.2}%)",
                metrics.non_black_pct
            ));
        }
        let failure = if fail_reasons.is_empty() {
            None
        } else {
            Some(fail_reasons.join("; "))
        };
        Ok((details, failure))
    };

    match run_check() {
        Ok((details, None)) => VerifyEntry {
            id: project.id.clone(),
            kind,
            status: "PASS",
            details,
            failure_reason: None,
        },
        Ok((details, Some(reason))) => VerifyEntry {
            id: project.id.clone(),
            kind,
            status: "FAIL",
            details,
            failure_reason: Some(reason),
        },
        Err(err) => {
            let reason = format!("{err:#}");
            VerifyEntry {
                id: project.id.clone(),
                kind,
                status: "FAIL",
                details: reason.clone(),
                failure_reason: Some(reason),
            }
        }
    }
}

/// Map top-down normalized monitor UV `(u_mon, v_mon)` (`(0,0)` top-left, `(1,1)` bottom-right)
/// into exact top-down normalized scene/master-FBO UV accounting for `SceneRenderer::blit_to_screen`
/// aspect-ratio cropping/letterboxing (`ScalingMode::Fill` / `Default` / `Fit` / `Stretch`).
///
/// Matches Wallpaper Engine's `g_PointerPosition` convention (`(0,0)` top-left, `(1,1)` bottom-right)
/// verified against `cursorripple_apply_force.vert` and `SceneRenderer::update_and_render`.
fn map_monitor_uv_to_scene_uv(
    u_mon: f32,
    v_mon: f32,
    mon_w: f32,
    mon_h: f32,
    scene_w: u32,
    scene_h: u32,
    scaling: ScalingMode,
) -> Vec2 {
    if !mon_w.is_finite() || !mon_h.is_finite() || mon_w <= 0.0 || mon_h <= 0.0 {
        return Vec2::new(u_mon.clamp(0.0, 1.0), v_mon.clamp(0.0, 1.0));
    }
    let src_aspect = (scene_w.max(1) as f32) / (scene_h.max(1) as f32);
    let dst_aspect = mon_w / mon_h;

    let uv_scale = match scaling {
        ScalingMode::Stretch => Vec2::ONE,
        ScalingMode::Fit => {
            if dst_aspect > src_aspect {
                Vec2::new(dst_aspect / src_aspect, 1.0)
            } else {
                Vec2::new(1.0, src_aspect / dst_aspect)
            }
        }
        ScalingMode::Fill | ScalingMode::Default => {
            if dst_aspect > src_aspect {
                Vec2::new(1.0, src_aspect / dst_aspect)
            } else {
                Vec2::new(dst_aspect / src_aspect, 1.0)
            }
        }
    };

    let u = ((u_mon - 0.5) * uv_scale.x + 0.5).clamp(0.0, 1.0);
    let v = ((v_mon - 0.5) * uv_scale.y + 0.5).clamp(0.0, 1.0);
    Vec2::new(u, v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyze_rgba_metrics_accurate() {
        // 2 black pixels + 2 white pixels => 50% non-black, mean brightness ~127.5
        let buf = vec![
            0, 0, 0, 255, // black
            0, 0, 0, 255, // black
            255, 255, 255, 255, // white
            255, 255, 255, 255, // white
        ];
        let m = analyze_rgba(&buf);
        assert!((m.non_black_pct - 50.0).abs() < 0.01);
        assert!((m.mean_brightness - 127.5).abs() < 0.1);
    }

    #[test]
    fn list_properties_real_workshop_item() {
        let workshop = default_workshop_dir();
        let proj_dir = workshop.join("3470764447");
        if !proj_dir.is_dir() {
            return;
        }
        let proj = ProjectInfo::load("3470764447", &workshop, &[]).expect("load 3470764447");
        let text = format_properties_listing(&proj);
        assert!(!text.is_empty(), "expected non-empty property listing");
        assert!(text.contains("Description:"));
        assert!(text.contains("Value:"));
    }

    #[test]
    fn verify_single_video_passes_sw_fallback_on_3839018419() {
        let workshop = default_workshop_dir();
        if !workshop.join("3839018419").is_dir() {
            return;
        }
        let proj = ProjectInfo::load("3839018419", &workshop, &[]).expect("load 3839018419");
        let entry = verify_single_video(&proj, None);
        assert_eq!(
            entry.status, "PASS",
            "expected 3839018419 video to pass, got: {} ({:?})",
            entry.details, entry.failure_reason
        );
        assert!(
            entry.details.contains("dmabuf=sw-fallback") || entry.details.contains("dmabuf=true("),
            "unexpected dmabuf status in details: {}",
            entry.details
        );
    }

    #[test]
    fn monitor_uv_to_scene_uv_accounts_for_fill_and_fit_cropping() {
        // Same aspect (16:9 -> 16:9): exact identity across all modes
        for mode in [
            ScalingMode::Fill,
            ScalingMode::Default,
            ScalingMode::Fit,
            ScalingMode::Stretch,
        ] {
            let p = map_monitor_uv_to_scene_uv(0.25, 0.75, 2560.0, 1440.0, 1920, 1080, mode);
            assert!((p.x - 0.25).abs() < 1e-5 && (p.y - 0.75).abs() < 1e-5);
        }

        // Ultrawide scene (3440x1440) Fill-cropped onto 16:9 monitor (2560x1440):
        // left & right margins of scene are cropped off (uv_scale.x = 2560 / 3440).
        let scale_x = 2560.0_f32 / 3440.0_f32;
        let left_edge = map_monitor_uv_to_scene_uv(
            0.0,
            0.0,
            2560.0,
            1440.0,
            3440,
            1440,
            ScalingMode::Fill,
        );
        let expected_left_x = 0.5 - 0.5 * scale_x;
        assert!(
            (left_edge.x - expected_left_x).abs() < 1e-5 && left_edge.y.abs() < 1e-5,
            "left_edge={left_edge:?}, expected_x={expected_left_x}"
        );
        let center = map_monitor_uv_to_scene_uv(
            0.5,
            0.5,
            2560.0,
            1440.0,
            3440,
            1440,
            ScalingMode::Fill,
        );
        assert!((center.x - 0.5).abs() < 1e-5 && (center.y - 0.5).abs() < 1e-5);

        // 4:3 scene (1600x1200) Fill-cropped onto 16:9 monitor (2560x1440):
        // top & bottom of scene are cropped off (uv_scale.y = (4/3) / (16/9) = 0.75).
        let top_edge = map_monitor_uv_to_scene_uv(
            0.5,
            0.0,
            2560.0,
            1440.0,
            1600,
            1200,
            ScalingMode::Fill,
        );
        assert!(
            (top_edge.x - 0.5).abs() < 1e-5 && (top_edge.y - 0.125).abs() < 1e-5,
            "top_edge={top_edge:?}"
        );

        // 4:3 scene Fit-pillarboxed onto 16:9 monitor: image starts at u_mon=0.125, ends at 0.875.
        let fit_left = map_monitor_uv_to_scene_uv(
            0.125,
            0.5,
            2560.0,
            1440.0,
            1600,
            1200,
            ScalingMode::Fit,
        );
        assert!(
            fit_left.x.abs() < 1e-5 && (fit_left.y - 0.5).abs() < 1e-5,
            "fit_left={fit_left:?}"
        );
    }
}
