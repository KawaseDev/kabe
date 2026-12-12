#[cfg(target_os = "macos")]
mod macos_runtime;

#[cfg(target_os = "linux")]
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
#[cfg(target_os = "linux")]
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use image::{ImageBuffer, Rgba};
#[cfg(target_os = "linux")]
use khronos_egl as egl;
#[cfg(target_os = "linux")]
use tracing::{debug, info, trace, warn};
use tracing::error;
use tracing_subscriber::EnvFilter;
#[cfg(target_os = "linux")]
use wpe_core::MonitorBg;
use wpe_core::{
    AssetResolver, ClampMode, CliArgs, PerfConfig, ProjectInfo, PropertyType, ScalingMode, Vec2,
    WallpaperKind, default_assets_dir, default_workshop_dir,
};
#[cfg(target_os = "linux")]
use wpe_render::CursorEventKind;
use wpe_render::{EglContext, RenderOptions, RenderStats, SceneRenderer};
use wpe_video::{DecodedFrame, VideoDecoder};
#[cfg(target_os = "linux")]
use wpe_wayland::{
    BTN_LEFT, HyprlandTracker, MonitorRequest, OutputSurfaceInfo, SurfaceMode, WaylandApp,
    WaylandPointerEvent,
};

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_termination_signal(_sig: libc::c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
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

    if args.list_displays {
        #[cfg(target_os = "macos")]
        return macos_runtime::cmd_list_displays();
        #[cfg(target_os = "linux")]
        {
            let globals = wpe_wayland::discover_wayland_globals()?;
            for o in globals.outputs {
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
        return macos_runtime::run_macos_daemon(&args, &workshop_dir, &assets_dir, &STOP_REQUESTED);
    }

    #[cfg(target_os = "linux")]
    wayland_runtime::run_wayland_daemon(&args, &workshop_dir, &assets_dir)
}

/// Extract global `--set-property`, `--scaling`, `--clamp` when `--screen-root` was not used.
pub(crate) fn extract_global_set_properties() -> Vec<(String, String)> {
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

pub(crate) fn extract_global_scaling_and_clamp() -> (ScalingMode, ClampMode) {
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
        image::imageops::thumbnail(&img, 640, 360)
    } else {
        img
    };
    thumb
        .save(path)
        .with_context(|| format!("failed to save thumbnail PNG to {}", path.display()))?;
    Ok(())
}

pub(crate) fn resolve_video_path(project: &ProjectInfo) -> Result<PathBuf> {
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
    let kind_label = if project.preset_dir.is_some() {
        "preset"
    } else {
        match project.kind {
            WallpaperKind::Scene => "scene",
            WallpaperKind::Video => "video",
            WallpaperKind::Web => "web",
            WallpaperKind::Application => "application",
        }
    };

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
            let resolver = AssetResolver::new(
                project.root_dir.clone(),
                project.preset_dir.clone(),
                assets_dir.to_path_buf(),
            )?;

            let opts = RenderOptions {
                silent: true,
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
    verify_perf.max_render_height = verify_perf.max_render_height.min(720);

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
        // Handle videos with a brief black fade-in at frame 1..3.
        if metrics.non_black_pct < 0.1 {
            for _ in 0..10 {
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
        let resolver = AssetResolver::new(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets_dir.to_path_buf(),
        )?;
        let opts = RenderOptions {
            silent: true,
            disable_particles: args.disable_particles,
            disable_mouse: args.disable_mouse,
            disable_parallax: args.disable_parallax,
            prefer_vaapi: true,
            dmabuf_importer: egl.dmabuf_importer(),
        };

        let mut renderer =
            SceneRenderer::load(egl.gl().clone(), project, &resolver, perf.clone(), 1280, 720, opts)?;

        for _ in 0..5 {
            renderer.update_and_render(1.0 / 30.0, Vec2::splat(0.5))?;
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
            "{}x{} layers={}/{} draws={} baked={} gpu={:.2}ms sh_err={} luma={:.1} non_black={:.1}%",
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

// ============================================================================
// 4. Shared UV Mapping Helper
// ============================================================================

/// Map top-down normalized monitor UV `(u_mon, v_mon)` (`(0,0)` top-left, `(1,1)` bottom-right)
/// into exact top-down normalized scene/master-FBO UV accounting for `SceneRenderer::blit_to_screen`
/// aspect-ratio cropping/letterboxing (`ScalingMode::Fill` / `Default` / `Fit` / `Stretch`).
///
/// Matches Wallpaper Engine's `g_PointerPosition` convention (`(0,0)` top-left, `(1,1)` bottom-right)
/// verified against `cursorripple_apply_force.vert` and `SceneRenderer::update_and_render`.
pub(crate) fn map_monitor_uv_to_scene_uv(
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

// ============================================================================
// 5. Live Wayland Runtime Loop (Linux)
// ============================================================================

#[cfg(target_os = "linux")]
mod wayland_runtime {
    use super::*;

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    pub(super) struct WallpaperKey {
    id: String,
    sorted_props: Vec<(String, String)>,
}

    impl WallpaperKey {
        pub(super) fn new(id: &str, props: &[(String, String)]) -> Self {
        // Last override wins for duplicate keys, stored sorted for canonical dedup.
        let mut map = BTreeMap::new();
        for (k, v) in props {
            map.insert(k.clone(), v.clone());
        }
        Self {
            id: id.to_string(),
            sorted_props: map.into_iter().collect(),
        }
    }
}

    pub(super) struct MonitorTarget {
        pub(super) output_idx: usize,
        pub(super) output_name: String,
        pub(super) scaling: ScalingMode,
        pub(super) clamp: ClampMode,
        pub(super) egl_surface: Option<egl::Surface>,
        pub(super) surface_generation: u64,
    }

struct VideoRuntime {
    decoder: VideoDecoder,
    video_fps: f64,
    use_dmabuf: bool,
    dmabuf_warned: bool,
    frames_presented: u64,
}

struct SceneRuntime {
    renderer: SceneRenderer,
    frames_rendered: u64,
}

enum WallpaperRuntime {
    Video(VideoRuntime),
    Scene(SceneRuntime),
}

struct WallpaperInstance {
    project: ProjectInfo,
    targets: Vec<MonitorTarget>,
    runtime: WallpaperRuntime,
    next_frame_at: Instant,
    last_tick_at: Instant,
    last_present_at: Instant,
    paused: bool,
}

struct ResolvedAssignment {
    output_name: String,
    scaling: ScalingMode,
    clamp: ClampMode,
    key: WallpaperKey,
    project: ProjectInfo,
    mode: SurfaceMode,
}

fn build_monitor_assignments(
    args: &CliArgs,
    workshop_dir: &Path,
) -> Result<Vec<ResolvedAssignment>> {
    let monitor_bgs: Vec<MonitorBg> = if !args.monitors.is_empty() {
        args.monitors.clone()
    } else if let Some(ref default_bg) = args.default_bg {
        let (scaling, clamp) = extract_global_scaling_and_clamp();
        let props = extract_global_set_properties();
        vec![MonitorBg {
            output_name: "*".to_string(),
            background: default_bg.clone(),
            scaling,
            clamp,
            properties: props,
        }]
    } else {
        bail!("no wallpaper specified; pass --bg <ID|PATH> or --screen-root <OUTPUT> --bg <ID|PATH> (try --help)");
    };

    let mut assignments = Vec::with_capacity(monitor_bgs.len());
    for m in monitor_bgs {
        if m.background.is_empty() {
            bail!(
                "missing --bg wallpaper ID/path for monitor `{}`",
                m.output_name
            );
        }
        let project = ProjectInfo::load(&m.background, workshop_dir, &m.properties)
            .with_context(|| format!("failed to load wallpaper `{}`", m.background))?;
        let mode = match project.kind {
            WallpaperKind::Video => SurfaceMode::DirectVideo,
            WallpaperKind::Scene => SurfaceMode::EglScene,
            other => {
                bail!(
                    "wallpaper {} ({}) has unsupported type `{:?}`",
                    project.id,
                    project.title,
                    other
                );
            }
        };
        let key = WallpaperKey::new(&project.id, &m.properties);
        assignments.push(ResolvedAssignment {
            output_name: m.output_name,
            scaling: m.scaling,
            clamp: m.clamp,
            key,
            project,
            mode,
        });
    }

    Ok(assignments)
}

fn find_assignment_for_output<'a>(
    assignments: &'a [ResolvedAssignment],
    output_name: &str,
) -> Option<&'a ResolvedAssignment> {
    assignments
        .iter()
        .find(|a| a.output_name == output_name)
        .or_else(|| {
            assignments.iter().find(|a| {
                a.output_name.is_empty()
                    || a.output_name == "*"
                    || a.output_name.eq_ignore_ascii_case("all")
            })
        })
}

    pub(super) fn compute_scene_render_size(
    targets: &[MonitorTarget],
    outputs: &[OutputSurfaceInfo],
    max_render_height: u32,
) -> (u32, u32) {
    let mut best_w = 0u32;
    let mut best_h = 0u32;
    for t in targets {
        if let Some(info) = outputs.get(t.output_idx) {
            let w = if info.physical_width > 0 {
                info.physical_width
            } else {
                info.width
            };
            let h = if info.physical_height > 0 {
                info.physical_height
            } else {
                info.height
            };
            if h > best_h || (h == best_h && w > best_w) {
                best_w = w;
                best_h = h;
            }
        }
    }
    if best_w == 0 || best_h == 0 {
        best_w = 1920;
        best_h = 1080;
    }

    let max_h = max_render_height.max(360);
    if best_h > max_h {
        let scaled_w = ((best_w as f64) * (max_h as f64) / (best_h as f64)).round() as u32;
        (scaled_w.max(2), max_h)
    } else {
        (best_w, best_h)
    }
}

fn is_monitor_visible(
    info: &OutputSurfaceInfo,
    hypr: &HyprlandTracker,
    perf: &PerfConfig,
) -> bool {
    if !info.attached || info.closed || !info.configured {
        return false;
    }
    if perf.fullscreen_pause && hypr.is_occluded(&info.name) {
        return false;
    }
    if perf.dpms_pause && (!info.dpms_on || !hypr.is_dpms_on(&info.name)) {
        return false;
    }
    true
}

    /// Map surface-local Wayland `wl_pointer` logical coordinates `(sx, sy)` on `output_idx`
    /// into exact scene-normalized UV `(0..1, 0..1)` if `output_idx` belongs to `targets`.
    fn map_surface_pointer_to_scene_uv(
    output_idx: usize,
    sx: f64,
    sy: f64,
    targets: &[MonitorTarget],
    outputs: &[OutputSurfaceInfo],
    scene_size: (u32, u32),
) -> Option<Vec2> {
    let target = targets.iter().find(|t| t.output_idx == output_idx)?;
    let out = outputs.get(output_idx)?;
    let w = out.width.max(1) as f32;
    let h = out.height.max(1) as f32;
    let u_mon = (sx as f32 / w).clamp(0.0, 1.0);
    let v_mon = (sy as f32 / h).clamp(0.0, 1.0);
    Some(map_monitor_uv_to_scene_uv(
        u_mon,
        v_mon,
        w,
        h,
        scene_size.0,
        scene_size.1,
        target.scaling,
    ))
}

fn monitor_logical_rect(info: &OutputSurfaceInfo, hypr: &HyprlandTracker) -> (f32, f32, f32, f32) {
    if let Some(mon) = hypr.monitor_state(&info.name) {
        let (lw, lh) = mon.logical_size();
        if lw > 0.0 && lh > 0.0 {
            return (mon.x as f32, mon.y as f32, lw, lh);
        }
    }
    (
        info.x as f32,
        info.y as f32,
        info.width.max(1) as f32,
        info.height.max(1) as f32,
    )
}

    pub(super) fn compute_normalized_pointer(
    hovered: Option<(usize, f64, f64)>,
    cursor: (f32, f32),
    targets: &[MonitorTarget],
    visible_indices: &[usize],
    outputs: &[OutputSurfaceInfo],
    hypr: &HyprlandTracker,
    scene_size: (u32, u32),
) -> Vec2 {
    // 1. Prefer native `wl_pointer` surface-local coordinates when hovering one of our visible surfaces.
    if let Some((hovered_idx, sx, sy)) = hovered {
        if visible_indices.contains(&hovered_idx) {
            if let Some(uv) = map_surface_pointer_to_scene_uv(
                hovered_idx,
                sx,
                sy,
                targets,
                outputs,
                scene_size,
            ) {
                return uv;
            }
        }
    }

    // 2. Check visible monitors belonging to this wallpaper instance (strict half-open first, then inclusive).
    let find_in_visible = |inclusive: bool| -> Option<(usize, f32, f32, f32, f32)> {
        for &idx in visible_indices {
            let Some(m) = outputs.get(idx) else {
                continue;
            };
            let (x0, y0, mw, mh) = monitor_logical_rect(m, hypr);
            let inside = if inclusive {
                cursor.0 >= x0 && cursor.0 <= x0 + mw && cursor.1 >= y0 && cursor.1 <= y0 + mh
            } else {
                cursor.0 >= x0 && cursor.0 < x0 + mw && cursor.1 >= y0 && cursor.1 < y0 + mh
            };
            if inside {
                return Some((idx, x0, y0, mw, mh));
            }
        }
        None
    };

    if let Some((idx, x0, y0, mw, mh)) = find_in_visible(false).or_else(|| find_in_visible(true)) {
        let scaling = targets
            .iter()
            .find(|t| t.output_idx == idx)
            .map(|t| t.scaling)
            .unwrap_or(ScalingMode::Fill);
        let (u_mon, v_mon) = HyprlandTracker::normalized_cursor_for_rect_f32(cursor, x0, y0, mw, mh);
        return map_monitor_uv_to_scene_uv(u_mon, v_mon, mw, mh, scene_size.0, scene_size.1, scaling);
    }

    let fallback_scaling = visible_indices
        .first()
        .and_then(|&idx| targets.iter().find(|t| t.output_idx == idx))
        .map(|t| t.scaling)
        .unwrap_or(ScalingMode::Fill);

    // 3. Otherwise, find whichever compositor monitor contains `cursor` so multi-monitor setups
    //    never distort against total virtual desktop bounds.
    if let Some(mon) = hypr.monitor_at_cursor(cursor) {
        let (lw, lh) = mon.logical_size();
        let (u_mon, v_mon) = mon.normalized_cursor(cursor);
        return map_monitor_uv_to_scene_uv(
            u_mon,
            v_mon,
            lw,
            lh,
            scene_size.0,
            scene_size.1,
            fallback_scaling,
        );
    }

    for m in outputs {
        let (x0, y0, mw, mh) = monitor_logical_rect(m, hypr);
        if cursor.0 >= x0 && cursor.0 <= x0 + mw && cursor.1 >= y0 && cursor.1 <= y0 + mh {
            let (u_mon, v_mon) =
                HyprlandTracker::normalized_cursor_for_rect_f32(cursor, x0, y0, mw, mh);
            return map_monitor_uv_to_scene_uv(
                u_mon,
                v_mon,
                mw,
                mh,
                scene_size.0,
                scene_size.1,
                fallback_scaling,
            );
        }
    }

    // 4. Final fallback: clamp against the first visible monitor's rect.
    if let Some(&idx) = visible_indices.first() {
        if let Some(m) = outputs.get(idx) {
            let (x0, y0, mw, mh) = monitor_logical_rect(m, hypr);
            let (u_mon, v_mon) =
                HyprlandTracker::normalized_cursor_for_rect_f32(cursor, x0, y0, mw, mh);
            return map_monitor_uv_to_scene_uv(
                u_mon,
                v_mon,
                mw,
                mh,
                scene_size.0,
                scene_size.1,
                fallback_scaling,
            );
        }
    }
    Vec2::splat(0.5)
}

fn update_video_max_output_size(
    decoder: &mut VideoDecoder,
    targets: &[MonitorTarget],
    outputs: &[OutputSurfaceInfo],
    max_render_height: u32,
) {
    let (mut cap_w, mut cap_h) = (0u32, 0u32);
    for t in targets {
        if let Some(o) = outputs.get(t.output_idx) {
            if o.attached && o.configured {
                cap_w = cap_w.max(o.physical_width);
                cap_h = cap_h.max(o.physical_height);
            }
        }
    }
    if cap_w > 0 && cap_h > 0 {
        let max_h = cap_h.min(max_render_height);
        let max_w = if max_h < cap_h {
            ((cap_w as f64) * (max_h as f64 / cap_h as f64)).round() as u32
        } else {
            cap_w
        };
        decoder.set_max_output_size(max_w, max_h);
    }
}

    pub(super) fn run_wayland_daemon(args: &CliArgs, workshop_dir: &Path, assets_dir: &Path) -> Result<()> {
    install_signal_handlers();

    let assignments = build_monitor_assignments(args, workshop_dir)?;
    let requests: Vec<MonitorRequest> = assignments
        .iter()
        .map(|a| MonitorRequest {
            output_name: a.output_name.clone(),
            scaling: a.scaling,
            mode: a.mode,
        })
        .collect();

    let mut wayland = WaylandApp::connect(&requests, &args.layer)?;
    let outputs_snapshot = wayland.outputs().to_vec();
    if outputs_snapshot.is_empty() {
        bail!("no Wayland output surfaces were created");
    }

    // Group connected outputs by deduplicated (project.id, sorted_properties) key.
    let mut key_order: Vec<WallpaperKey> = Vec::new();
    let mut groups: std::collections::HashMap<WallpaperKey, (ProjectInfo, Vec<MonitorTarget>)> =
        std::collections::HashMap::new();

    for (output_idx, out_info) in outputs_snapshot.iter().enumerate() {
        let Some(assign) = find_assignment_for_output(&assignments, &out_info.name) else {
            warn!(output = %out_info.name, "no wallpaper assignment matched output; skipping");
            continue;
        };

        let entry = groups.entry(assign.key.clone()).or_insert_with(|| {
            key_order.push(assign.key.clone());
            (assign.project.clone(), Vec::new())
        });
        entry.1.push(MonitorTarget {
            output_idx,
            output_name: out_info.name.clone(),
            scaling: assign.scaling,
            clamp: assign.clamp,
            egl_surface: None,
            surface_generation: 0,
        });
    }

    let needs_egl = groups
        .values()
        .any(|(proj, _)| proj.kind == WallpaperKind::Scene);

    // Zero OpenGL context when ALL monitors play direct VA-API videos!
    let egl_ctx: Option<EglContext> = if needs_egl {
        Some(
            EglContext::new_wayland(wayland.wl_display_ptr())
                .context("initialize Wayland EGL context for scene wallpapers")?,
        )
    } else {
        info!("all monitors are direct video; running with ZERO OpenGL context (0% 3D GPU)");
        None
    };

    let render_opts = RenderOptions {
        silent: args.silent,
        disable_particles: args.disable_particles,
        disable_mouse: args.disable_mouse,
        disable_parallax: args.disable_parallax,
        prefer_vaapi: true,
        dmabuf_importer: egl_ctx.as_ref().and_then(|e| e.dmabuf_importer()),
    };

    let now = Instant::now();
    let mut instances: Vec<WallpaperInstance> = Vec::with_capacity(key_order.len());
    let has_dmabuf = wayland.has_dmabuf();

    for key in key_order {
        let Some((project, mut targets)) = groups.remove(&key) else {
            continue;
        };
        let target_names: Vec<String> = targets.iter().map(|t| t.output_name.clone()).collect();

        match project.kind {
            WallpaperKind::Video => {
                let video_path = resolve_video_path(&project)?;
                let mut decoder = VideoDecoder::open_file(&video_path, true)?;
                // Cap VA-API VPP output to the largest attached monitor displaying this video
                // (never push 4K DMABUFs to 1440p/1080p monitors!).
                for t in &mut targets {
                    if let Some(o) = outputs_snapshot.get(t.output_idx) {
                        if o.attached && o.configured {
                            t.surface_generation = o.generation;
                        } else {
                            info!(
                                output = %t.output_name,
                                "video monitor not yet attached at startup; will attach on hotplug"
                            );
                        }
                    }
                }
                update_video_max_output_size(
                    &mut decoder,
                    &targets,
                    &outputs_snapshot,
                    args.perf.max_render_height,
                );
                let vinfo = decoder.info();
                let video_fps = if vinfo.fps.is_finite() && vinfo.fps > 0.5 {
                    vinfo.fps.min(240.0)
                } else {
                    30.0
                };
                let is_vaapi = vinfo.hw_backend == wpe_video::HwBackend::Vaapi;
                info!(
                    id = %project.id,
                    monitors = ?target_names,
                    size = %format!("{}x{}", vinfo.width, vinfo.height),
                    fps = format_args!("{:.2}", video_fps),
                    codec = %vinfo.codec_name,
                    hw_backend = %vinfo.hw_backend,
                    dmabuf = has_dmabuf && is_vaapi,
                    "loaded deduplicated video wallpaper"
                );
                instances.push(WallpaperInstance {
                    project,
                    targets,
                    runtime: WallpaperRuntime::Video(VideoRuntime {
                        decoder,
                        video_fps,
                        use_dmabuf: has_dmabuf && is_vaapi,
                        dmabuf_warned: false,
                        frames_presented: 0,
                    }),
                    next_frame_at: now,
                    last_tick_at: now,
                    last_present_at: now,
                    paused: false,
                });
            }
            WallpaperKind::Scene => {
                let egl = egl_ctx
                    .as_ref()
                    .ok_or_else(|| anyhow!("internal error: missing EGL context for scene"))?;

                for target in &mut targets {
                    let Some(out_info) = outputs_snapshot.get(target.output_idx) else {
                        continue;
                    };
                    if out_info.attached && out_info.configured {
                        let Some(egl_win_ptr) = out_info.egl_window_ptr else {
                            warn!(
                                output = %target.output_name,
                                "missing wl_egl_window for scene monitor at startup; will retry on hotplug"
                            );
                            continue;
                        };
                        let surf = egl.create_window_surface(egl_win_ptr).with_context(|| {
                            format!(
                                "create EGL window surface for monitor `{}`",
                                target.output_name
                            )
                        })?;
                        target.egl_surface = Some(surf);
                        target.surface_generation = out_info.generation;
                    } else {
                        info!(
                            output = %target.output_name,
                            "scene monitor not yet attached at startup; will attach on hotplug"
                        );
                    }
                }

                let (rw, rh) = compute_scene_render_size(
                    &targets,
                    &outputs_snapshot,
                    args.perf.max_render_height,
                );
                egl.make_current(None)?;
                let resolver = AssetResolver::new(
                    project.root_dir.clone(),
                    project.preset_dir.clone(),
                    assets_dir.to_path_buf(),
                )?;
                let renderer = SceneRenderer::load(
                    egl.gl().clone(),
                    &project,
                    &resolver,
                    args.perf.clone(),
                    rw,
                    rh,
                    render_opts.clone(),
                )?;
                let (actual_w, actual_h) = renderer.render_size();
                info!(
                    id = %project.id,
                    monitors = ?target_names,
                    render_size = %format!("{actual_w}x{actual_h}"),
                    layers = renderer.stats().total_layers,
                    "loaded deduplicated scene wallpaper"
                );
                instances.push(WallpaperInstance {
                    project,
                    targets,
                    runtime: WallpaperRuntime::Scene(SceneRuntime {
                        renderer,
                        frames_rendered: 0,
                    }),
                    next_frame_at: now,
                    last_tick_at: now,
                    last_present_at: now,
                    paused: false,
                });
            }
            _ => unreachable!(),
        }
    }

    let hypr = HyprlandTracker::connect(args.perf.fullscreen_pause);
    debug!(
        hyprland_ipc = hypr.is_available(),
        fullscreen_pause = args.perf.fullscreen_pause,
        dpms_pause = args.perf.dpms_pause,
        fps_cap = args.perf.fps,
        "entering Wayland runtime loop"
    );

    let max_fps = args.perf.fps.max(1) as f64;
    let scene_frame_dur = Duration::from_secs_f64(1.0 / max_fps);
    let min_video_frame_dur = scene_frame_dur;
    let paused_poll_interval = Duration::from_millis(100);
    let callback_wait_cap = Duration::from_millis(50);
    let callback_stuck_timeout = Duration::from_millis(250);

    let stats_period = args.stats_interval.map(|s| Duration::from_secs(s.max(1) as u64));
    let mut last_stats_at = Instant::now();
    let mut interval_frames: u64 = 0;

    // Reusable per-tick scratch buffers to avoid allocations in the hot loop.
    let mut visible_indices: Vec<usize> = Vec::with_capacity(outputs_snapshot.len());
    let mut ready_targets: Vec<usize> = Vec::with_capacity(outputs_snapshot.len());

    let mut left_button_down = false;
    let mut press_uv: Option<Vec2> = None;

    while !STOP_REQUESTED.load(Ordering::Relaxed) {
        if let Err(err) = wayland.dispatch_pending() {
            warn!(error = %err, "Wayland dispatch error; exiting");
            break;
        }

        let tick_now = Instant::now();

        // Sync monitor hotplug detach / reattach state for every wallpaper instance.
        // Never shut down when a monitor drops: destroy stale EGL surfaces cleanly while
        // other monitors keep playing, and immediately recreate/re-present on reattach!
        {
            let outputs = wayland.outputs();
            for inst in &mut instances {
                let is_scene = matches!(inst.runtime, WallpaperRuntime::Scene(_));
                let mut video_reattached = false;
                let mut scene_reattached = false;

                for t in &mut inst.targets {
                    let Some(out) = outputs.get(t.output_idx) else {
                        continue;
                    };

                    if !out.attached {
                        if let Some(old_surf) = t.egl_surface.take() {
                            if let Some(ref egl) = egl_ctx {
                                let _ = egl.make_current(None);
                                if let Err(err) = egl.destroy_surface(old_surf) {
                                    warn!(
                                        output = %t.output_name,
                                        error = %err,
                                        "failed to destroy detached EGL window surface"
                                    );
                                }
                            }
                        }
                        continue;
                    }

                    if out.attached && out.configured && t.surface_generation != out.generation {
                        if is_scene {
                            if let Some(ref egl) = egl_ctx {
                                if let Some(old_surf) = t.egl_surface.take() {
                                    let _ = egl.make_current(None);
                                    let _ = egl.destroy_surface(old_surf);
                                }
                                if let Some(egl_win_ptr) = out.egl_window_ptr {
                                    match egl.create_window_surface(egl_win_ptr) {
                                        Ok(new_surf) => {
                                            t.egl_surface = Some(new_surf);
                                            t.surface_generation = out.generation;
                                            scene_reattached = true;
                                            info!(
                                                output = %t.output_name,
                                                generation = out.generation,
                                                width = out.physical_width,
                                                height = out.physical_height,
                                                "reattached scene surface after monitor hotplug"
                                            );
                                        }
                                        Err(err) => {
                                            warn!(
                                                output = %t.output_name,
                                                error = %err,
                                                "failed to recreate EGL window surface after monitor hotplug"
                                            );
                                        }
                                    }
                                }
                            }
                        } else {
                            t.surface_generation = out.generation;
                            video_reattached = true;
                            info!(
                                output = %t.output_name,
                                generation = out.generation,
                                width = out.physical_width,
                                height = out.physical_height,
                                "reattached video surface after monitor hotplug"
                            );
                        }
                    }
                }

                if video_reattached {
                    if let WallpaperRuntime::Video(ref mut video) = inst.runtime {
                        update_video_max_output_size(
                            &mut video.decoder,
                            &inst.targets,
                            outputs,
                            args.perf.max_render_height,
                        );
                    }
                    inst.next_frame_at = tick_now;
                }
                if scene_reattached {
                    inst.next_frame_at = tick_now;
                }
            }
        }

        // Drain native `wl_pointer` events (hover/motion/button click & drag on bare desktop).
        let pointer_events = wayland.drain_pointer_events();
        let hovered_pointer = wayland.hovered_pointer();

        let mut any_scene_visible = false;
        let mut active_monitors = 0usize;
        let mut paused_monitors = 0usize;

        // First quick pass: count visible monitors & check whether cursor polling is needed.
        {
            let outputs = wayland.outputs();
            for inst in &instances {
                let is_scene = matches!(inst.runtime, WallpaperRuntime::Scene(_));
                for t in &inst.targets {
                    if let Some(info) = outputs.get(t.output_idx) {
                        if is_monitor_visible(info, &hypr, &args.perf) {
                            active_monitors += 1;
                            if is_scene {
                                any_scene_visible = true;
                            }
                        } else {
                            paused_monitors += 1;
                        }
                    }
                }
            }
        }

        // Route native desktop `wl_pointer` events into owning scene instances
        // (enables dragging Pixels/MiSide windows and clicking interactive widgets).
        if !args.disable_mouse && !pointer_events.is_empty() {
            let outputs: Vec<OutputSurfaceInfo> = wayland.outputs().to_vec();
            for ev in &pointer_events {
                let ev_output = match *ev {
                    WaylandPointerEvent::Enter { output_idx, .. }
                    | WaylandPointerEvent::Leave { output_idx }
                    | WaylandPointerEvent::Motion { output_idx, .. }
                    | WaylandPointerEvent::Button { output_idx, .. } => output_idx,
                };
                if let WaylandPointerEvent::Button { button, pressed, .. } = *ev {
                    if button == BTN_LEFT {
                        left_button_down = pressed;
                    }
                } else if matches!(*ev, WaylandPointerEvent::Leave { .. }) {
                    left_button_down = false;
                    press_uv = None;
                }
                for inst in &mut instances {
                    if let WallpaperRuntime::Scene(ref mut scene) = inst.runtime {
                        let scene_size = scene.renderer.render_size();
                        let (ortho_w, ortho_h) = scene.renderer.ortho_size();
                        let to_world = |uv: Vec2| Vec2::new(uv.x * ortho_w, (1.0 - uv.y) * ortho_h);
                        match *ev {
                            WaylandPointerEvent::Enter { x, y, .. } => {
                                if let Some(uv) = map_surface_pointer_to_scene_uv(
                                    ev_output,
                                    x,
                                    y,
                                    &inst.targets,
                                    &outputs,
                                    scene_size,
                                ) {
                                    scene.renderer.set_pointer_state(uv, left_button_down);
                                    scene
                                        .renderer
                                        .dispatch_cursor_event(CursorEventKind::Enter, to_world(uv));
                                    trace!(id = %inst.project.id, output_idx = ev_output, u = uv.x, v = uv.y, "pointer enter");
                                }
                            }
                            WaylandPointerEvent::Leave { .. } => {
                                if inst.targets.iter().any(|t| t.output_idx == ev_output) {
                                    scene
                                        .renderer
                                        .dispatch_cursor_event(CursorEventKind::Leave, Vec2::ZERO);
                                    trace!(id = %inst.project.id, output_idx = ev_output, "pointer leave");
                                }
                            }
                            WaylandPointerEvent::Motion { x, y, .. } => {
                                if let Some(uv) = map_surface_pointer_to_scene_uv(
                                    ev_output,
                                    x,
                                    y,
                                    &inst.targets,
                                    &outputs,
                                    scene_size,
                                ) {
                                    scene.renderer.set_pointer_state(uv, left_button_down);
                                    scene
                                        .renderer
                                        .dispatch_cursor_event(CursorEventKind::Move, to_world(uv));
                                    trace!(id = %inst.project.id, output_idx = ev_output, u = uv.x, v = uv.y, "pointer motion");
                                }
                            }
                            WaylandPointerEvent::Button {
                                button,
                                pressed,
                                x,
                                y,
                                ..
                            } => {
                                if button == BTN_LEFT {
                                    if let Some(uv) = map_surface_pointer_to_scene_uv(
                                        ev_output,
                                        x,
                                        y,
                                        &inst.targets,
                                        &outputs,
                                        scene_size,
                                    ) {
                                        let wp = to_world(uv);
                                        scene.renderer.set_pointer_state(uv, pressed);
                                        if pressed {
                                            press_uv = Some(uv);
                                            scene
                                                .renderer
                                                .dispatch_cursor_event(CursorEventKind::Down, wp);
                                        } else {
                                            scene
                                                .renderer
                                                .dispatch_cursor_event(CursorEventKind::Up, wp);
                                            if press_uv
                                                .map(|p| (p - uv).length() < 0.02)
                                                .unwrap_or(true)
                                            {
                                                scene
                                                    .renderer
                                                    .dispatch_cursor_event(CursorEventKind::Click, wp);
                                            }
                                            press_uv = None;
                                        }
                                        trace!(
                                            id = %inst.project.id,
                                            output_idx = ev_output,
                                            button,
                                            pressed,
                                            u = uv.x,
                                            v = uv.y,
                                            "pointer button"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Poll Hyprland cursor once per tick (rate-limited to 30Hz) when a scene is visible
        // and not exclusively driven by native `wl_pointer` hover.
        let cursor_pos =
            if any_scene_visible && !args.disable_mouse && (hovered_pointer.is_none() || instances.len() > 1) {
                hypr.poll_cursor_pos()
            } else {
                hypr.cursor_pos()
            };

        let mut earliest_deadline = tick_now + paused_poll_interval;

        for inst in &mut instances {
            visible_indices.clear();
            ready_targets.clear();

            {
                let outputs = wayland.outputs();
                let stuck_elapsed = tick_now.duration_since(inst.last_present_at) >= callback_stuck_timeout;
                for (ti, target) in inst.targets.iter().enumerate() {
                    if let Some(info) = outputs.get(target.output_idx) {
                        if is_monitor_visible(info, &hypr, &args.perf) {
                            visible_indices.push(target.output_idx);
                            if info.frame_ready || stuck_elapsed {
                                ready_targets.push(ti);
                            }
                        }
                    }
                }
            }

            if visible_indices.is_empty() {
                if !inst.paused {
                    debug!(id = %inst.project.id, "all monitors occluded or DPMS off; pausing wallpaper");
                    inst.paused = true;
                }
                inst.last_tick_at = tick_now;
                inst.next_frame_at = tick_now + paused_poll_interval;
                continue;
            }

            if inst.paused {
                debug!(id = %inst.project.id, "monitor visible again; resuming wallpaper");
                inst.paused = false;
                inst.last_tick_at = tick_now;
                inst.next_frame_at = tick_now;
            }

            if tick_now < inst.next_frame_at {
                if inst.next_frame_at < earliest_deadline {
                    earliest_deadline = inst.next_frame_at;
                }
                continue;
            }

            if ready_targets.is_empty() {
                // Timer is due, waiting for compositor `wl_surface.frame` callback — DO NOT busy-spin.
                let wait_cap = tick_now + callback_wait_cap;
                if wait_cap < earliest_deadline {
                    earliest_deadline = wait_cap;
                }
                continue;
            }

            match &mut inst.runtime {
                WallpaperRuntime::Video(video) => {
                    let frame_duration_sec = if video.use_dmabuf {
                        match video.decoder.next_frame_dmabuf() {
                            Ok(DecodedFrame::DmaBuf(dmabuf)) => {
                                let dur = dmabuf.duration_sec;
                                let mut dmabuf_failed = false;
                                for &ti in &ready_targets {
                                    let t = &inst.targets[ti];
                                    if let Err(err) =
                                        wayland.present_dmabuf(t.output_idx, &dmabuf, t.scaling)
                                    {
                                        // If this monitor just detached mid-tick, skip it cleanly
                                        // without disabling zero-copy DMABUF for other monitors.
                                        if !wayland
                                            .outputs()
                                            .get(t.output_idx)
                                            .is_some_and(|o| o.attached)
                                        {
                                            continue;
                                        }
                                        if !video.dmabuf_warned {
                                            warn!(
                                                id = %inst.project.id,
                                                output = %t.output_name,
                                                error = %err,
                                                "DMABUF presentation failed; falling back to wl_shm RGBA"
                                            );
                                            video.dmabuf_warned = true;
                                        }
                                        dmabuf_failed = true;
                                        break;
                                    }
                                }
                                if dmabuf_failed {
                                    video.use_dmabuf = false;
                                }
                                dur
                            }
                            Ok(DecodedFrame::Rgba {
                                width,
                                height,
                                data,
                                duration_sec,
                                ..
                            }) => {
                                for &ti in &ready_targets {
                                    let t = &inst.targets[ti];
                                    if let Err(err) = wayland.present_shm_rgba(
                                        t.output_idx,
                                        width,
                                        height,
                                        &data,
                                        t.scaling,
                                    ) {
                                        warn!(
                                            output = %t.output_name,
                                            error = %err,
                                            "wl_shm present failed"
                                        );
                                    }
                                }
                                duration_sec
                            }
                            Err(err) => {
                                warn!(id = %inst.project.id, error = %err, "video decode error");
                                1.0 / video.video_fps.max(1.0)
                            }
                        }
                    } else {
                        match video.decoder.next_frame_rgba() {
                            Ok((w, h, rgba, _pts)) => {
                                for &ti in &ready_targets {
                                    let t = &inst.targets[ti];
                                    if let Err(err) = wayland.present_shm_rgba(
                                        t.output_idx,
                                        w,
                                        h,
                                        &rgba,
                                        t.scaling,
                                    ) {
                                        warn!(
                                            output = %t.output_name,
                                            error = %err,
                                            "wl_shm present failed"
                                        );
                                    }
                                }
                                1.0 / video.video_fps.max(1.0)
                            }
                            Err(err) => {
                                warn!(id = %inst.project.id, error = %err, "video RGBA decode error");
                                1.0 / video.video_fps.max(1.0)
                            }
                        }
                    };

                    video.frames_presented += 1;
                    interval_frames += 1;
                    inst.last_present_at = tick_now;
                    inst.last_tick_at = tick_now;

                    let raw_dur = if frame_duration_sec.is_finite()
                        && frame_duration_sec > 0.001
                        && frame_duration_sec < 1.0
                    {
                        Duration::from_secs_f64(frame_duration_sec)
                    } else {
                        Duration::from_secs_f64(1.0 / video.video_fps.max(1.0))
                    };
                    let step = raw_dur.max(min_video_frame_dur);
                    let candidate = inst.next_frame_at + step;
                    inst.next_frame_at = if candidate <= tick_now {
                        tick_now + step
                    } else {
                        candidate
                    };
                    if inst.next_frame_at < earliest_deadline {
                        earliest_deadline = inst.next_frame_at;
                    }
                }
                WallpaperRuntime::Scene(scene) => {
                    let Some(ref egl) = egl_ctx else {
                        continue;
                    };
                    let dt = tick_now
                        .duration_since(inst.last_tick_at)
                        .as_secs_f32()
                        .clamp(1.0 / 240.0, 0.1);
                    let ptr_norm = if args.disable_mouse {
                        Vec2::splat(0.5)
                    } else {
                        compute_normalized_pointer(
                            hovered_pointer,
                            cursor_pos,
                            &inst.targets,
                            &visible_indices,
                            wayland.outputs(),
                            &hypr,
                            scene.renderer.render_size(),
                        )
                    };

                    // Render ONCE into the scene's master FBO (surfaceless).
                    if let Err(err) = egl.make_current(None) {
                        warn!(error = %err, "eglMakeCurrent(surfaceless) failed");
                        continue;
                    }
                    if let Err(err) = scene.renderer.update_and_render(dt, ptr_norm) {
                        warn!(id = %inst.project.id, error = %err, "scene update_and_render failed");
                        continue;
                    }

                    // Skip blitting & compositor swaps when the scene was static/settled this frame!
                    if !scene.renderer.last_frame_skipped() {
                        // Blit the SAME master FBO texture onto every ready visible monitor!
                        for &ti in &ready_targets {
                            let t = &inst.targets[ti];
                            let Some(egl_surf) = t.egl_surface else {
                                continue;
                            };
                            let (phys_w, phys_h) = wayland
                                .outputs()
                                .get(t.output_idx)
                                .map(|o| (o.physical_width.max(1), o.physical_height.max(1)))
                                .unwrap_or((1920, 1080));

                            if let Err(err) = egl.make_current(Some(egl_surf)) {
                                warn!(output = %t.output_name, error = %err, "eglMakeCurrent(window) failed");
                                continue;
                            }
                            scene
                                .renderer
                                .blit_to_screen(phys_w, phys_h, t.scaling, t.clamp);
                            wayland.request_frame_callback(t.output_idx);
                            if let Err(err) = egl.swap_buffers(egl_surf) {
                                warn!(output = %t.output_name, error = %err, "eglSwapBuffers failed");
                            }
                        }

                        let _ = egl.make_current(None);

                        scene.frames_rendered += 1;
                        interval_frames += 1;
                        inst.last_present_at = tick_now;
                    }
                    inst.last_tick_at = tick_now;

                    let candidate = inst.next_frame_at + scene_frame_dur;
                    inst.next_frame_at = if candidate <= tick_now {
                        tick_now + scene_frame_dur
                    } else {
                        candidate
                    };
                    if inst.next_frame_at < earliest_deadline {
                        earliest_deadline = inst.next_frame_at;
                    }
                }
            }
        }

        // Periodic telemetry logging (`--stats <SEC>`)
        if let Some(period) = stats_period {
            let elapsed = tick_now.duration_since(last_stats_at);
            if elapsed >= period {
                let fps = (interval_frames as f64) / elapsed.as_secs_f64().max(0.001);
                let mut detail_parts = Vec::with_capacity(instances.len());
                for inst in &instances {
                    let state_str = if inst.paused { "paused" } else { "active" };
                    match &inst.runtime {
                        WallpaperRuntime::Video(v) => {
                            let path_str = if v.use_dmabuf { "dmabuf" } else { "shm" };
                            detail_parts.push(format!(
                                "video:{}({state_str},{path_str},frames={})",
                                inst.project.id, v.frames_presented
                            ));
                        }
                        WallpaperRuntime::Scene(s) => {
                            let st = s.renderer.stats();
                            detail_parts.push(format!(
                                "scene:{}({state_str},gpu={:.2}ms,draws={},fx={},baked={},ptcl={},scale={:.2})",
                                inst.project.id,
                                st.gpu_time_ms,
                                st.draw_calls,
                                st.effect_passes,
                                st.baked_static_layers,
                                st.active_particles,
                                st.dynamic_effect_scale
                            ));
                        }
                    }
                }
                info!(
                    "stats | fps={fps:.1} active_mons={active_monitors} paused_mons={paused_monitors} | {}",
                    detail_parts.join(" ; ")
                );
                interval_frames = 0;
                last_stats_at = tick_now;
            }
        }

        if STOP_REQUESTED.load(Ordering::Relaxed) {
            break;
        }

        // Zero busy-spin wait on Wayland fd until next deadline or compositor frame event.
        if let Err(err) = wayland.wait_until(earliest_deadline) {
            warn!(error = %err, "Wayland wait_until failed; exiting");
            break;
        }
    }

    info!("shutting down cleanly");

    // Deterministic teardown order:
    // 1. Destroy SceneRenderers & VideoDecoders while EglContext is still alive.
    let mut egl_surfaces_to_destroy: Vec<egl::Surface> = Vec::new();
    for inst in instances.drain(..) {
        for t in inst.targets {
            if let Some(s) = t.egl_surface {
                egl_surfaces_to_destroy.push(s);
            }
        }
        drop(inst.runtime);
    }

    // 2. Destroy EGL window surfaces before dropping EglContext and WaylandApp (WlEglSurface).
    if let Some(ref egl) = egl_ctx {
        let _ = egl.make_current(None);
        for surf in egl_surfaces_to_destroy {
            let _ = egl.destroy_surface(surf);
        }
    }
    drop(egl_ctx);
    drop(hypr);
    drop(wayland);

    Ok(())
}
} // mod wayland_runtime

// ============================================================================
// Unit tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    use super::wayland_runtime::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn wallpaper_key_canonicalizes_and_deduplicates_properties() {
        let k1 = WallpaperKey::new(
            "3509578940",
            &[
                ("b".into(), "2".into()),
                ("a".into(), "1".into()),
                ("b".into(), "3".into()),
            ],
        );
        let k2 = WallpaperKey::new(
            "3509578940",
            &[("a".into(), "1".into()), ("b".into(), "3".into())],
        );
        assert_eq!(k1, k2);
        assert_eq!(
            k1.sorted_props,
            vec![("a".into(), "1".into()), ("b".into(), "3".into())]
        );
    }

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

    #[cfg(target_os = "linux")]
    #[test]
    fn render_size_clamps_preserving_aspect() {
        let outputs = vec![
            OutputSurfaceInfo {
                name: "DP-2".into(),
                width: 2560,
                height: 1440,
                physical_width: 3840,
                physical_height: 2160,
                x: 0,
                y: 0,
                scale: 1,
                mode: SurfaceMode::EglScene,
                scaling: ScalingMode::Fill,
                egl_window_ptr: None,
                configured: true,
                frame_ready: true,
                dpms_on: true,
                closed: false,
                attached: true,
                generation: 1,
            },
            OutputSurfaceInfo {
                name: "HDMI-A-2".into(),
                width: 1920,
                height: 1080,
                physical_width: 1920,
                physical_height: 1080,
                x: 2560,
                y: 0,
                scale: 1,
                mode: SurfaceMode::EglScene,
                scaling: ScalingMode::Fill,
                egl_window_ptr: None,
                configured: true,
                frame_ready: true,
                dpms_on: true,
                closed: false,
                attached: true,
                generation: 1,
            },
        ];
        let targets = vec![
            MonitorTarget {
                output_idx: 0,
                output_name: "DP-2".into(),
                scaling: ScalingMode::Fill,
                clamp: ClampMode::Clamp,
                egl_surface: None,
                surface_generation: 1,
            },
            MonitorTarget {
                output_idx: 1,
                output_name: "HDMI-A-2".into(),
                scaling: ScalingMode::Fill,
                clamp: ClampMode::Clamp,
                egl_surface: None,
                surface_generation: 1,
            },
        ];
        assert_eq!(compute_scene_render_size(&targets, &outputs, 1440), (2560, 1440));
        assert_eq!(compute_scene_render_size(&targets, &outputs, 1080), (1920, 1080));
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

    #[cfg(target_os = "linux")]
    #[test]
    fn compute_normalized_pointer_prefers_hovered_and_maps_multimonitor_rects() {
        let outputs = vec![
            OutputSurfaceInfo {
                name: "DP-2".into(),
                width: 2560,
                height: 1440,
                physical_width: 2560,
                physical_height: 1440,
                x: 0,
                y: 0,
                scale: 1,
                mode: SurfaceMode::EglScene,
                scaling: ScalingMode::Fill,
                egl_window_ptr: None,
                configured: true,
                frame_ready: true,
                dpms_on: true,
                closed: false,
                attached: true,
                generation: 1,
            },
            OutputSurfaceInfo {
                name: "HDMI-A-2".into(),
                width: 1920,
                height: 1080,
                physical_width: 1920,
                physical_height: 1080,
                x: 2560,
                y: 0,
                scale: 1,
                mode: SurfaceMode::EglScene,
                scaling: ScalingMode::Fill,
                egl_window_ptr: None,
                configured: true,
                frame_ready: true,
                dpms_on: true,
                closed: false,
                attached: true,
                generation: 1,
            },
        ];
        let targets = vec![
            MonitorTarget {
                output_idx: 0,
                output_name: "DP-2".into(),
                scaling: ScalingMode::Fill,
                clamp: ClampMode::Clamp,
                egl_surface: None,
                surface_generation: 1,
            },
            MonitorTarget {
                output_idx: 1,
                output_name: "HDMI-A-2".into(),
                scaling: ScalingMode::Fill,
                clamp: ClampMode::Clamp,
                egl_surface: None,
                surface_generation: 1,
            },
        ];
        let hypr = HyprlandTracker::connect(false);
        let visible = [0usize, 1usize];

        // 1. Native wl_pointer hover on HDMI-A-2 (output_idx=1) takes precedence over stale global cursor.
        let p_hovered = compute_normalized_pointer(
            Some((1, 960.0, 270.0)),
            (100.0, 100.0),
            &targets,
            &visible,
            &outputs,
            &hypr,
            (1920, 1080),
        );
        assert!(
            (p_hovered.x - 0.5).abs() < 1e-5 && (p_hovered.y - 0.25).abs() < 1e-5,
            "hovered HDMI-A-2 expected (0.5, 0.25), got {p_hovered:?}"
        );

        // 2. Fallback to global cursorpos on DP-2 (0..2560, 0..1440)
        let p_dp2 = compute_normalized_pointer(
            None,
            (640.0, 360.0),
            &targets,
            &visible,
            &outputs,
            &hypr,
            (2560, 1440),
        );
        assert!(
            (p_dp2.x - 0.25).abs() < 1e-5 && (p_dp2.y - 0.25).abs() < 1e-5,
            "DP-2 expected (0.25, 0.25), got {p_dp2:?}"
        );

        // 3. Fallback to global cursorpos on HDMI-A-2 (2560..4480, 0..1080)
        let p_hdmi = compute_normalized_pointer(
            None,
            (2560.0 + 960.0, 540.0),
            &targets,
            &visible,
            &outputs,
            &hypr,
            (2560, 1440),
        );
        assert!(
            (p_hdmi.x - 0.5).abs() < 1e-5 && (p_hdmi.y - 0.5).abs() < 1e-5,
            "HDMI-A-2 expected (0.5, 0.5), got {p_hdmi:?}"
        );

        // 4. Shared edge x=2560.0 resolves to left edge of HDMI-A-2 (u=0.0), NOT right edge of DP-2 (u=1.0).
        let p_edge = compute_normalized_pointer(
            None,
            (2560.0, 540.0),
            &targets,
            &visible,
            &outputs,
            &hypr,
            (2560, 1440),
        );
        assert!(
            p_edge.x.abs() < 1e-5 && (p_edge.y - 0.5).abs() < 1e-5,
            "shared edge expected (0.0, 0.5), got {p_edge:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn hotplug_detached_monitor_is_not_visible_and_render_size_falls_back_cleanly() {
        let hypr = HyprlandTracker::connect(false);
        let perf = PerfConfig {
            fullscreen_pause: false,
            dpms_pause: false,
            ..PerfConfig::default()
        };

        let attached_ok = OutputSurfaceInfo {
            name: "DP-2".into(),
            width: 2560,
            height: 1440,
            physical_width: 2560,
            physical_height: 1440,
            x: 0,
            y: 0,
            scale: 1,
            mode: SurfaceMode::DirectVideo,
            scaling: ScalingMode::Fill,
            egl_window_ptr: None,
            configured: true,
            frame_ready: true,
            dpms_on: true,
            closed: false,
            attached: true,
            generation: 1,
        };
        let detached = OutputSurfaceInfo {
            name: "HDMI-A-2".into(),
            width: 0,
            height: 0,
            physical_width: 0,
            physical_height: 0,
            x: 0,
            y: 0,
            scale: 1,
            mode: SurfaceMode::DirectVideo,
            scaling: ScalingMode::Fill,
            egl_window_ptr: None,
            configured: false,
            frame_ready: false,
            dpms_on: true,
            closed: true,
            attached: false,
            generation: 1,
        };

        assert!(is_monitor_visible(&attached_ok, &hypr, &perf));
        assert!(!is_monitor_visible(&detached, &hypr, &perf));

        // When all targets are detached at boot (0x0), scene render size falls back to 1920x1080.
        let targets = vec![MonitorTarget {
            output_idx: 0,
            output_name: "HDMI-A-2".into(),
            scaling: ScalingMode::Fill,
            clamp: ClampMode::Clamp,
            egl_surface: None,
            surface_generation: 0,
        }];
        assert_eq!(
            compute_scene_render_size(&targets, &[detached], 1440),
            (1920, 1080)
        );
    }
}
