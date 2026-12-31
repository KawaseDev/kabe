use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use glow::HasContext;
use tracing::{debug, info, warn};
use wpe_core::{
    AssetResolver, ClampMode, CliArgs, MonitorBg, PerfConfig, ProjectInfo, ScalingMode, Vec2,
    WallpaperKind,
};
use wpe_macos::{
    DesktopWindow, DisplayInfo, HardwareVideoPlayer, IoSurface, PowerState, ThermalState,
};
use wpe_render::{CursorEventKind, EglContext, RenderOptions, SceneRenderer};

use crate::{
    extract_global_scaling_and_clamp, extract_global_set_properties, map_monitor_uv_to_scene_uv,
    resolve_video_path,
};

const IOSURFACE_RING_LEN: usize = 3;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct WallpaperKey {
    id: String,
    sorted_props: Vec<(String, String)>,
}

impl WallpaperKey {
    fn new(id: &str, props: &[(String, String)]) -> Self {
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

struct MacAssignment {
    output_spec: String,
    scaling: ScalingMode,
    clamp: ClampMode,
    key: WallpaperKey,
    project: ProjectInfo,
}

struct IoSurfaceSlot {
    surface: IoSurface,
    fbo: glow::Framebuffer,
    tex: glow::Texture,
}

/// Triple-buffered zero-copy `IOSurface` + OpenGL FBO ring for CoreAnimation presentation.
struct IoSurfaceRing {
    width: u32,
    height: u32,
    slots: Vec<IoSurfaceSlot>,
    next_idx: usize,
}

impl IoSurfaceRing {
    fn new(egl: &EglContext, width: u32, height: u32) -> Result<Self> {
        let w = width.max(2);
        let h = height.max(2);
        let mut slots = Vec::with_capacity(IOSURFACE_RING_LEN);
        for _ in 0..IOSURFACE_RING_LEN {
            let surface = IoSurface::new(w, h)?;
            let (fbo, tex) = egl.bind_iosurface_to_fbo(surface.as_ptr(), w, h)?;
            slots.push(IoSurfaceSlot { surface, fbo, tex });
        }
        Ok(Self {
            width: w,
            height: h,
            slots,
            next_idx: 0,
        })
    }

    fn acquire_next(&mut self) -> &IoSurfaceSlot {
        let idx = self.next_idx % self.slots.len();
        self.next_idx = self.next_idx.wrapping_add(1);
        &self.slots[idx]
    }

    fn destroy(&mut self, gl: &glow::Context) {
        unsafe {
            for slot in self.slots.drain(..) {
                gl.delete_framebuffer(slot.fbo);
                gl.delete_texture(slot.tex);
                drop(slot.surface);
            }
        }
    }
}

struct MacMonitorTarget {
    display_id: u32,
    display_name: String,
    logical_w: u32,
    logical_h: u32,
    physical_w: u32,
    physical_h: u32,
    scaling: ScalingMode,
    clamp: ClampMode,
    window: DesktopWindow,
    surface_ring: Option<IoSurfaceRing>,
    occluded: bool,
}

struct MacSceneRuntime {
    renderer: SceneRenderer,
    frames_rendered: u64,
    frames_skipped: u64,
    consecutive_idle_skips: u32,
}

struct MacVideoRuntime {
    player: HardwareVideoPlayer,
}

enum MacWallpaperRuntime {
    Video(MacVideoRuntime),
    Scene(MacSceneRuntime),
}

struct MacWallpaperInstance {
    key: WallpaperKey,
    project: ProjectInfo,
    targets: Vec<MacMonitorTarget>,
    runtime: MacWallpaperRuntime,
    next_frame_at: Instant,
    last_tick_at: Instant,
    paused: bool,
    force_present_once: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PowerProfile {
    Ac,
    Battery,
    LowPower,
    ThermalThrottle,
    Paused,
}

impl PowerProfile {
    fn label(self) -> &'static str {
        match self {
            Self::Ac => "ac",
            Self::Battery => "battery",
            Self::LowPower => "low-power",
            Self::ThermalThrottle => "thermal",
            Self::Paused => "paused",
        }
    }
}

fn evaluate_power_policy(
    power: PowerState,
    perf: &PerfConfig,
) -> (PowerProfile, u32, f32, f32, bool) {
    if power.display_asleep || power.screen_locked {
        return (PowerProfile::Paused, 1, 0.5, 2.0, true);
    }
    if perf.power_save && power.thermal_state == ThermalState::Critical {
        return (PowerProfile::Paused, 1, 0.5, 2.0, true);
    }
    if power.low_power_mode && perf.pause_on_low_power {
        return (PowerProfile::Paused, 1, 0.5, 2.0, true);
    }
    if power.on_battery && perf.pause_on_battery {
        return (PowerProfile::Paused, 1, 0.5, 2.0, true);
    }

    if !perf.power_save {
        return (
            PowerProfile::Ac,
            perf.fps.max(1),
            perf.effect_fbo_scale,
            perf.gpu_budget_ms,
            false,
        );
    }

    if power.low_power_mode {
        if perf.low_power_fps == 0 {
            return (PowerProfile::Paused, 1, 0.5, 2.0, true);
        }
        let fps = perf.fps.min(perf.low_power_fps).max(1);
        return (
            PowerProfile::LowPower,
            fps,
            perf.effect_fbo_scale.min(0.5),
            perf.gpu_budget_ms.min(2.5),
            false,
        );
    }

    if power.thermal_state == ThermalState::Serious {
        let fps = perf.fps.min(20).max(1);
        return (
            PowerProfile::ThermalThrottle,
            fps,
            perf.effect_fbo_scale.min(0.6),
            perf.gpu_budget_ms.min(3.0),
            false,
        );
    }

    if power.on_battery {
        let fps = if perf.battery_fps > 0 {
            if perf.user_set_fps {
                perf.fps.min(perf.battery_fps).max(1)
            } else {
                perf.battery_fps.max(1)
            }
        } else {
            perf.fps.max(1)
        };
        return (
            PowerProfile::Battery,
            fps,
            perf.effect_fbo_scale.min(0.75),
            perf.gpu_budget_ms.min(4.0),
            false,
        );
    }

    (
        PowerProfile::Ac,
        perf.fps.max(1),
        perf.effect_fbo_scale,
        perf.gpu_budget_ms,
        false,
    )
}

fn cap_dimensions(w: u32, h: u32, max_h: u32) -> (u32, u32) {
    let w = w.max(2);
    let h = h.max(2);
    let cap = max_h.max(360);
    if h > cap {
        let sw = ((w as f64) * (cap as f64) / (h as f64)).round() as u32;
        ((sw & !1).max(2), (cap & !1).max(2))
    } else {
        (w, h)
    }
}

fn build_assignments(args: &CliArgs, workshop_dir: &Path) -> Result<Vec<MacAssignment>> {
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
        bail!(
            "no wallpaper specified; pass --bg <ID|PATH|VIDEO> or --screen-root <DISPLAY> --bg <ID|PATH> (try --help or --list-displays)"
        );
    };

    let mut assignments = Vec::with_capacity(monitor_bgs.len());
    for m in monitor_bgs {
        if m.background.is_empty() {
            bail!(
                "missing --bg wallpaper ID/path for display `{}`",
                m.output_name
            );
        }
        let project = ProjectInfo::load(&m.background, workshop_dir, &m.properties)
            .with_context(|| format!("failed to load wallpaper `{}`", m.background))?;
        match project.kind {
            WallpaperKind::Video | WallpaperKind::Scene => {}
            other => {
                bail!(
                    "wallpaper {} ({}) has unsupported type `{:?}`",
                    project.id,
                    project.title,
                    other
                );
            }
        }
        let key = WallpaperKey::new(&project.id, &m.properties);
        assignments.push(MacAssignment {
            output_spec: m.output_name,
            scaling: m.scaling,
            clamp: m.clamp,
            key,
            project,
        });
    }
    Ok(assignments)
}

fn find_assignment_for_display<'a>(
    assignments: &'a [MacAssignment],
    display: &DisplayInfo,
) -> Option<&'a MacAssignment> {
    // Prefer specific (non-wildcard) matches first.
    assignments
        .iter()
        .find(|a| {
            let s = a.output_spec.trim();
            !s.is_empty()
                && s != "*"
                && !s.eq_ignore_ascii_case("all")
                && display.matches_spec(s)
        })
        .or_else(|| {
            assignments.iter().find(|a| {
                let s = a.output_spec.trim();
                s.is_empty() || s == "*" || s.eq_ignore_ascii_case("all")
            })
        })
}

pub fn cmd_list_displays() -> Result<()> {
    wpe_macos::init_host()?;
    let displays = wpe_macos::list_displays();
    if displays.is_empty() {
        println!("No displays detected.");
        return Ok(());
    }
    for d in displays {
        let main_tag = if d.is_main { " [main]" } else { "" };
        println!(
            "display-{} | id={} | name=\"{}\" | logical={}x{} ({},{}) | physical={}x{} ({:.1}x) | {:.0}Hz{}",
            d.index,
            d.display_id,
            d.name,
            d.width,
            d.height,
            d.x,
            d.y,
            d.physical_width,
            d.physical_height,
            d.backing_scale,
            d.refresh_hz,
            main_tag
        );
    }
    Ok(())
}

pub fn run_macos_daemon(
    args: &CliArgs,
    workshop_dir: &Path,
    assets_dir: &Path,
    stop_requested: &AtomicBool,
) -> Result<()> {
    wpe_macos::init_host()?;
    wpe_macos::set_efficiency_qos();

    let assignments = build_assignments(args, workshop_dir)?;
    let displays = wpe_macos::list_displays();
    if displays.is_empty() {
        bail!("no macOS displays found");
    }

    // Group connected displays by deduplicated WallpaperKey.
    let mut key_order: Vec<WallpaperKey> = Vec::new();
    let mut groups: HashMap<WallpaperKey, (ProjectInfo, Vec<(DisplayInfo, ScalingMode, ClampMode)>)> =
        HashMap::new();

    for disp in &displays {
        let Some(assign) = find_assignment_for_display(&assignments, disp) else {
            debug!(display = %disp.name, id = disp.display_id, "no assignment matched display; skipping");
            continue;
        };
        let entry = groups.entry(assign.key.clone()).or_insert_with(|| {
            key_order.push(assign.key.clone());
            (assign.project.clone(), Vec::new())
        });
        entry.1.push((disp.clone(), assign.scaling, assign.clamp));
    }

    if key_order.is_empty() {
        bail!(
            "none of the connected displays matched your --screen-root filter (run `kabe --list-displays`)"
        );
    }

    let needs_gl = groups
        .values()
        .any(|(proj, _)| proj.kind == WallpaperKind::Scene);

    // Zero OpenGL context when ALL displays play direct AVFoundation hardware video!
    let egl_ctx: Option<EglContext> = if needs_gl {
        Some(
            EglContext::new_headless()
                .context("initialize macOS OpenGL 4.1 Core CGL context for scene wallpapers")?,
        )
    } else {
        info!("all displays are direct AVFoundation hardware video; running with ZERO OpenGL context (0% 3D GPU)");
        None
    };

    let render_opts = RenderOptions {
        silent: args.silent,
        volume: (args.volume as f32 / 100.0).clamp(0.0, 1.0),
        disable_particles: args.disable_particles,
        disable_mouse: args.disable_mouse,
        disable_parallax: args.disable_parallax,
        prefer_vaapi: false,
        dmabuf_importer: None,
    };

    let now = Instant::now();
    let mut instances: Vec<MacWallpaperInstance> = Vec::with_capacity(key_order.len());

    for key in key_order {
        let Some((project, disp_list)) = groups.remove(&key) else {
            continue;
        };
        let target_names: Vec<String> = disp_list.iter().map(|(d, _, _)| d.name.clone()).collect();

        match project.kind {
            WallpaperKind::Video => {
                let video_path = resolve_video_path(&project)?;
                let player = HardwareVideoPlayer::open(&video_path, args.silent, args.volume)?;
                let mut targets = Vec::with_capacity(disp_list.len());
                for (disp, scaling, clamp) in disp_list {
                    let window = DesktopWindow::create(disp.display_id, &args.layer)?;
                    window.attach_video_player(&player, scaling)?;
                    targets.push(MacMonitorTarget {
                        display_id: disp.display_id,
                        display_name: disp.name,
                        logical_w: disp.width,
                        logical_h: disp.height,
                        physical_w: disp.physical_width,
                        physical_h: disp.physical_height,
                        scaling,
                        clamp,
                        window,
                        surface_ring: None,
                        occluded: false,
                    });
                }
                player.set_playing(true);
                info!(
                    id = %project.id,
                    displays = ?target_names,
                    path = %video_path.display(),
                    "loaded zero-GL AVFoundation hardware video wallpaper"
                );
                instances.push(MacWallpaperInstance {
                    key,
                    project,
                    targets,
                    runtime: MacWallpaperRuntime::Video(MacVideoRuntime { player }),
                    next_frame_at: now,
                    last_tick_at: now,
                    paused: false,
                    force_present_once: false,
                });
            }
            WallpaperKind::Scene => {
                let egl = egl_ctx
                    .as_ref()
                    .ok_or_else(|| anyhow!("internal error: missing CGL context for scene"))?;

                let mut best_w = 0u32;
                let mut best_h = 0u32;
                let mut targets = Vec::with_capacity(disp_list.len());
                for (disp, scaling, clamp) in disp_list {
                    let (sw, sh) = cap_dimensions(
                        disp.physical_width,
                        disp.physical_height,
                        args.perf.max_render_height,
                    );
                    if sh > best_h || (sh == best_h && sw > best_w) {
                        best_w = sw;
                        best_h = sh;
                    }
                    let window = DesktopWindow::create(disp.display_id, &args.layer)?;
                    let ring = IoSurfaceRing::new(egl, sw, sh)?;
                    targets.push(MacMonitorTarget {
                        display_id: disp.display_id,
                        display_name: disp.name,
                        logical_w: disp.width,
                        logical_h: disp.height,
                        physical_w: sw,
                        physical_h: sh,
                        scaling,
                        clamp,
                        window,
                        surface_ring: Some(ring),
                        occluded: false,
                    });
                }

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
                    best_w.max(2),
                    best_h.max(2),
                    render_opts.clone(),
                )?;
                let (actual_w, actual_h) = renderer.render_size();
                info!(
                    id = %project.id,
                    displays = ?target_names,
                    render_size = %format!("{actual_w}x{actual_h}"),
                    layers = renderer.stats().total_layers,
                    "loaded deduplicated macOS scene wallpaper (CGL + IOSurface)"
                );
                instances.push(MacWallpaperInstance {
                    key,
                    project,
                    targets,
                    runtime: MacWallpaperRuntime::Scene(MacSceneRuntime {
                        renderer,
                        frames_rendered: 0,
                        frames_skipped: 0,
                        consecutive_idle_skips: 0,
                    }),
                    next_frame_at: now,
                    last_tick_at: now,
                    paused: false,
                    force_present_once: true,
                });
            }
            _ => unreachable!(),
        }
    }

    let mut last_profile: Option<PowerProfile> = None;
    let mut last_occlusion_check = Instant::now() - Duration::from_secs(1);
    let occlusion_interval = Duration::from_millis(400);
    let video_idle_sleep = Duration::from_millis(400);
    let paused_sleep = Duration::from_millis(250);

    let stats_period = args
        .stats_interval
        .map(|s| Duration::from_secs(s.max(1) as u64));
    let mut last_stats_at = Instant::now();
    let mut interval_frames: u64 = 0;

    let mut prev_left_down = false;
    let mut press_uv: Option<Vec2> = None;

    while !stop_requested.load(Ordering::Relaxed) {
        let tick_now = Instant::now();
        let power = wpe_macos::power_state(true);

        // 1. Handle display hotplug / resolution / arrangement changes cleanly.
        if power.screens_changed {
            let latest_displays = wpe_macos::list_displays();
            reconcile_hotplug(
                &mut instances,
                &assignments,
                &latest_displays,
                egl_ctx.as_ref(),
                &args.layer,
                args.perf.max_render_height,
            );
        }

        // 2. Refresh per-display occlusion on Space/App switch or every 400ms.
        if args.perf.fullscreen_pause
            && (power.occlusion_dirty
                || tick_now.duration_since(last_occlusion_check) >= occlusion_interval)
        {
            let mut all_ids: Vec<u32> = Vec::new();
            for inst in &instances {
                for t in &inst.targets {
                    if !all_ids.contains(&t.display_id) {
                        all_ids.push(t.display_id);
                    }
                }
            }
            let occluded_flags = wpe_macos::check_occluded_displays(&all_ids);
            let occ_map: HashMap<u32, bool> = all_ids
                .into_iter()
                .zip(occluded_flags.into_iter())
                .collect();
            for inst in &mut instances {
                for t in &mut inst.targets {
                    t.occluded = occ_map.get(&t.display_id).copied().unwrap_or(false);
                }
            }
            last_occlusion_check = tick_now;
        }

        // 3. Evaluate battery / Low Power Mode / thermal power policy.
        let (profile, effective_fps, effect_scale, gpu_budget_ms, global_pause) =
            evaluate_power_policy(power, &args.perf);
        if last_profile != Some(profile) {
            info!(
                profile = profile.label(),
                fps = effective_fps,
                on_battery = power.on_battery,
                low_power = power.low_power_mode,
                thermal = ?power.thermal_state,
                paused = global_pause,
                "macOS power profile updated"
            );
            for inst in &mut instances {
                if let MacWallpaperRuntime::Scene(ref mut scene) = inst.runtime {
                    scene
                        .renderer
                        .set_power_profile(effect_scale, gpu_budget_ms);
                }
            }
            last_profile = Some(profile);
        }

        let scene_frame_dur = Duration::from_secs_f64(1.0 / (effective_fps.max(1) as f64));
        let mut earliest_deadline = tick_now
            + if global_pause {
                paused_sleep
            } else if needs_gl {
                paused_sleep
            } else {
                video_idle_sleep
            };

        let cursor = if !global_pause && needs_gl && !args.disable_mouse {
            Some(wpe_macos::cursor_state())
        } else {
            None
        };

        let mut active_monitors = 0usize;
        let mut paused_monitors = 0usize;

        for inst in &mut instances {
            let mut any_visible = false;
            for t in &inst.targets {
                let vis = !global_pause && !(args.perf.fullscreen_pause && t.occluded);
                if vis {
                    any_visible = true;
                    active_monitors += 1;
                } else {
                    paused_monitors += 1;
                }
            }

            if !any_visible {
                if !inst.paused {
                    debug!(id = %inst.project.id, "all displays paused/occluded/asleep; halting playback");
                    inst.paused = true;
                    if let MacWallpaperRuntime::Video(ref v) = inst.runtime {
                        v.player.set_playing(false);
                    }
                }
                inst.last_tick_at = tick_now;
                inst.next_frame_at = tick_now + paused_sleep;
                continue;
            }

            if inst.paused {
                debug!(id = %inst.project.id, "display visible again; resuming playback");
                inst.paused = false;
                inst.last_tick_at = tick_now;
                inst.next_frame_at = tick_now;
                inst.force_present_once = true;
                if let MacWallpaperRuntime::Video(ref v) = inst.runtime {
                    v.player.set_playing(true);
                }
            }

            match &mut inst.runtime {
                MacWallpaperRuntime::Video(v) => {
                    // AVPlayerLayer drives hardware decode & compositing at native refresh rate
                    // with zero CPU/GL work in this loop!
                    v.player.set_playing(true);
                    let next_poll = tick_now + video_idle_sleep;
                    if next_poll < earliest_deadline {
                        earliest_deadline = next_poll;
                    }
                }
                MacWallpaperRuntime::Scene(scene) => {
                    if tick_now < inst.next_frame_at {
                        if inst.next_frame_at < earliest_deadline {
                            earliest_deadline = inst.next_frame_at;
                        }
                        continue;
                    }

                    let Some(ref egl) = egl_ctx else {
                        continue;
                    };
                    let dt = tick_now
                        .duration_since(inst.last_tick_at)
                        .as_secs_f32()
                        .clamp(1.0 / 240.0, 0.1);

                    let scene_size = scene.renderer.render_size();
                    let ptr_norm = if let Some(cur) = cursor.filter(|c| c.valid) {
                        if let Some(t) = inst
                            .targets
                            .iter()
                            .find(|t| t.display_id == cur.display_id)
                        {
                            let uv = map_monitor_uv_to_scene_uv(
                                cur.u,
                                cur.v,
                                t.logical_w as f32,
                                t.logical_h as f32,
                                scene_size.0,
                                scene_size.1,
                                t.scaling,
                            );
                            let (ow, oh) = scene.renderer.ortho_size();
                            let wp = Vec2::new(uv.x * ow, (1.0 - uv.y) * oh);
                            scene.renderer.set_pointer_state(uv, cur.left_down);
                            if cur.left_down != prev_left_down {
                                if cur.left_down {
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
                            } else {
                                scene
                                    .renderer
                                    .dispatch_cursor_event(CursorEventKind::Move, wp);
                            }
                            uv
                        } else {
                            Vec2::new(cur.u, cur.v)
                        }
                    } else {
                        Vec2::splat(0.5)
                    };

                    if let Err(err) = egl.make_current(None) {
                        warn!(error = %err, "CGL make_current failed");
                        continue;
                    }
                    if let Err(err) = scene.renderer.update_and_render(dt, ptr_norm) {
                        warn!(id = %inst.project.id, error = %err, "scene update_and_render failed");
                        continue;
                    }

                    if scene.renderer.last_frame_skipped() && !inst.force_present_once {
                        scene.frames_skipped += 1;
                        scene.consecutive_idle_skips = scene.consecutive_idle_skips.saturating_add(1);
                    } else {
                        scene.consecutive_idle_skips = 0;
                        inst.force_present_once = false;
                        for t in &mut inst.targets {
                            if args.perf.fullscreen_pause && t.occluded {
                                continue;
                            }
                            if let Some(ref mut ring) = t.surface_ring {
                                let (rw, rh) = (ring.width, ring.height);
                                let slot = ring.acquire_next();
                                scene.renderer.blit_to_fbo(
                                    Some(slot.fbo),
                                    rw,
                                    rh,
                                    t.scaling,
                                    t.clamp,
                                    true,
                                );
                                unsafe {
                                    egl.gl().flush();
                                }
                                t.window
                                    .present_iosurface(&slot.surface, ScalingMode::Stretch);
                            }
                        }
                        scene.frames_rendered += 1;
                        interval_frames += 1;
                    }

                    inst.last_tick_at = tick_now;
                    // Back off timer wakeups to ~8Hz once a static/settled scene has been
                    // idle for several consecutive frames (cuts idle CPU wakeups by 4x-8x).
                    let step = if scene.consecutive_idle_skips >= 3 {
                        scene_frame_dur.max(Duration::from_millis(120))
                    } else {
                        scene_frame_dur
                    };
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
            }
        }

        if let Some(cur) = cursor {
            prev_left_down = cur.left_down;
        }

        // Periodic telemetry logging (`--stats <SEC>`)
        if let Some(period) = stats_period {
            let elapsed = tick_now.duration_since(last_stats_at);
            if elapsed >= period {
                let fps_str = if needs_gl {
                    format!("{:.1}", (interval_frames as f64) / elapsed.as_secs_f64().max(0.001))
                } else {
                    "native".to_string()
                };
                let mut detail_parts = Vec::with_capacity(instances.len());
                for inst in &instances {
                    let state_str = if inst.paused { "paused" } else { "active" };
                    match &inst.runtime {
                        MacWallpaperRuntime::Video(_) => {
                            detail_parts.push(format!(
                                "video:{}({state_str},avfoundation-zero-gl)",
                                inst.project.id
                            ));
                        }
                        MacWallpaperRuntime::Scene(s) => {
                            let st = s.renderer.stats();
                            detail_parts.push(format!(
                                "scene:{}({state_str},gpu={:.2}ms,draws={},fx={},baked={},ptcl={},scale={:.2},idle_skips={})",
                                inst.project.id,
                                st.gpu_time_ms,
                                st.draw_calls,
                                st.effect_passes,
                                st.baked_static_layers,
                                st.active_particles,
                                st.dynamic_effect_scale,
                                s.frames_skipped
                            ));
                        }
                    }
                }
                info!(
                    "stats | profile={} fps={fps_str} active_mons={active_monitors} paused_mons={paused_monitors} | {}",
                    profile.label(),
                    detail_parts.join(" ; ")
                );
                interval_frames = 0;
                last_stats_at = tick_now;
            }
        }

        if stop_requested.load(Ordering::Relaxed) {
            break;
        }

        let wait_dur = earliest_deadline.saturating_duration_since(Instant::now());
        wpe_macos::pump_events(wait_dur);
    }

    info!("shutting down cleanly");

    // Deterministic teardown: destroy GL IOSurface FBOs & SceneRenderers BEFORE dropping CGL context.
    if let Some(ref egl) = egl_ctx {
        let _ = egl.make_current(None);
        for inst in &mut instances {
            for t in &mut inst.targets {
                if let Some(ref mut ring) = t.surface_ring {
                    ring.destroy(egl.gl());
                }
            }
        }
    }
    instances.clear();
    drop(egl_ctx);

    Ok(())
}

fn reconcile_hotplug(
    instances: &mut [MacWallpaperInstance],
    assignments: &[MacAssignment],
    displays: &[DisplayInfo],
    egl_ctx: Option<&EglContext>,
    layer: &str,
    max_render_height: u32,
) {
    let live_ids: HashMap<u32, &DisplayInfo> =
        displays.iter().map(|d| (d.display_id, d)).collect();

    for inst in instances.iter_mut() {
        let is_scene = matches!(inst.runtime, MacWallpaperRuntime::Scene(_));

        // 1. Remove disconnected displays & update frames/resolutions on surviving displays.
        let mut i = 0;
        while i < inst.targets.len() {
            let did = inst.targets[i].display_id;
            if let Some(disp) = live_ids.get(&did) {
                let t = &mut inst.targets[i];
                t.logical_w = disp.width;
                t.logical_h = disp.height;
                t.window.sync_frame();
                let (sw, sh) = cap_dimensions(
                    disp.physical_width,
                    disp.physical_height,
                    max_render_height,
                );
                if is_scene && (t.physical_w != sw || t.physical_h != sh) {
                    if let Some(egl) = egl_ctx {
                        if let Some(ref mut old_ring) = t.surface_ring {
                            old_ring.destroy(egl.gl());
                        }
                        match IoSurfaceRing::new(egl, sw, sh) {
                            Ok(new_ring) => {
                                t.surface_ring = Some(new_ring);
                                t.physical_w = sw;
                                t.physical_h = sh;
                                inst.force_present_once = true;
                                info!(
                                    display = %disp.name,
                                    size = %format!("{sw}x{sh}"),
                                    "resized macOS IOSurface ring after display change"
                                );
                            }
                            Err(err) => {
                                warn!(display = %disp.name, error = %err, "failed resizing IOSurface ring");
                            }
                        }
                    }
                }
                i += 1;
            } else {
                let mut removed = inst.targets.swap_remove(i);
                if let (Some(egl), Some(ref mut ring)) = (egl_ctx, removed.surface_ring.as_mut()) {
                    ring.destroy(egl.gl());
                }
                info!(display = %removed.display_name, id = removed.display_id, "detached disconnected macOS display");
            }
        }

        // 2. Attach newly plugged displays matching this wallpaper instance's key.
        for disp in displays {
            if inst.targets.iter().any(|t| t.display_id == disp.display_id) {
                continue;
            }
            let Some(assign) = find_assignment_for_display(assignments, disp) else {
                continue;
            };
            if assign.key != inst.key {
                continue;
            }
            match DesktopWindow::create(disp.display_id, layer) {
                Ok(window) => {
                    let (sw, sh) = cap_dimensions(
                        disp.physical_width,
                        disp.physical_height,
                        max_render_height,
                    );
                    let surface_ring = match &inst.runtime {
                        MacWallpaperRuntime::Video(v) => {
                            if let Err(err) = window.attach_video_player(&v.player, assign.scaling) {
                                warn!(display = %disp.name, error = %err, "failed attaching video player on hotplug");
                                continue;
                            }
                            None
                        }
                        MacWallpaperRuntime::Scene(_) => {
                            let Some(egl) = egl_ctx else { continue };
                            match IoSurfaceRing::new(egl, sw, sh) {
                                Ok(r) => Some(r),
                                Err(err) => {
                                    warn!(display = %disp.name, error = %err, "failed creating IOSurface ring on hotplug");
                                    continue;
                                }
                            }
                        }
                    };
                    inst.targets.push(MacMonitorTarget {
                        display_id: disp.display_id,
                        display_name: disp.name.clone(),
                        logical_w: disp.width,
                        logical_h: disp.height,
                        physical_w: sw,
                        physical_h: sh,
                        scaling: assign.scaling,
                        clamp: assign.clamp,
                        window,
                        surface_ring,
                        occluded: false,
                    });
                    inst.force_present_once = true;
                    info!(display = %disp.name, id = disp.display_id, "attached hotplugged macOS display");
                }
                Err(err) => {
                    warn!(display = %disp.name, error = %err, "failed creating window on hotplug");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_power() -> PowerState {
        PowerState {
            on_battery: false,
            low_power_mode: false,
            thermal_state: ThermalState::Nominal,
            display_asleep: false,
            screen_locked: false,
            screens_changed: false,
            occlusion_dirty: false,
        }
    }

    #[test]
    fn power_policy_throttles_on_battery_low_power_and_pauses_when_asleep() {
        let perf = PerfConfig::default();

        let (prof, fps, scale, _, paused) = evaluate_power_policy(base_power(), &perf);
        assert_eq!(prof, PowerProfile::Ac);
        assert_eq!(fps, 60);
        assert!((scale - 1.0).abs() < 1e-5);
        assert!(!paused);

        let mut batt = base_power();
        batt.on_battery = true;
        let (prof, fps, scale, _, paused) = evaluate_power_policy(batt, &perf);
        assert_eq!(prof, PowerProfile::Battery);
        assert_eq!(fps, 30);
        assert!(scale <= 0.75);
        assert!(!paused);

        let mut lpm = batt;
        lpm.low_power_mode = true;
        let (prof, fps, scale, _, paused) = evaluate_power_policy(lpm, &perf);
        assert_eq!(prof, PowerProfile::LowPower);
        assert_eq!(fps, 15);
        assert!(scale <= 0.5);
        assert!(!paused);

        let mut locked = base_power();
        locked.screen_locked = true;
        let (prof, _, _, _, paused) = evaluate_power_policy(locked, &perf);
        assert_eq!(prof, PowerProfile::Paused);
        assert!(paused);

        let mut crit = base_power();
        crit.thermal_state = ThermalState::Critical;
        let (prof, _, _, _, paused) = evaluate_power_policy(crit, &perf);
        assert_eq!(prof, PowerProfile::Paused);
        assert!(paused);
    }

    #[test]
    fn cap_dimensions_preserves_aspect_and_even_sizes() {
        assert_eq!(cap_dimensions(3024, 1964, 1440), (2216, 1440));
        assert_eq!(cap_dimensions(1920, 1080, 1440), (1920, 1080));
    }
}
