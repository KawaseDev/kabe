use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScalingMode {
    #[default]
    Fill,
    Fit,
    Stretch,
    Default,
}

impl ScalingMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "fill" => Self::Fill,
            "fit" => Self::Fit,
            "stretch" => Self::Stretch,
            _ => Self::Default,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClampMode {
    #[default]
    Clamp,
    Border,
    Repeat,
}

impl ClampMode {
    pub fn parse(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "border" => Self::Border,
            "repeat" => Self::Repeat,
            _ => Self::Clamp,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MonitorBg {
    pub output_name: String,
    pub background: String,
    pub scaling: ScalingMode,
    pub clamp: ClampMode,
    pub properties: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct PerfConfig {
    /// Target FPS cap (default 60).
    pub fps: u32,
    /// Whether the user explicitly passed `--fps` / `-f`.
    pub user_set_fps: bool,
    /// Target FPS cap while running on battery power (default 30; 0 = use `fps`).
    pub battery_fps: u32,
    /// Target FPS cap while OS Low Power Mode is active (default 15; 0 = pause).
    pub low_power_fps: u32,
    /// Enable automatic battery / Low Power Mode / thermal throttling (default true).
    pub power_save: bool,
    /// Pause wallpaper playback completely while on battery power (default false).
    pub pause_on_battery: bool,
    /// Pause wallpaper playback completely while OS Low Power Mode is active (default false).
    pub pause_on_low_power: bool,
    /// Maximum internal render height for scenes (default 1440; keeps 4K scenes crisp without 4K fillrate burn).
    pub max_render_height: u32,
    /// Scale factor applied to heavy post-processing effect FBOs (blur/bloom/godrays) in (0.25..=1.0).
    pub effect_fbo_scale: f32,
    /// Enable static layer caching/baking (skip re-running static effect passes each frame).
    pub cache_static_layers: bool,
    /// Pause rendering on a monitor when DPMS / display is off.
    pub dpms_pause: bool,
    /// Pause rendering when an opaque fullscreen/maximized window covers the monitor.
    pub fullscreen_pause: bool,
    /// Target frame GPU budget in milliseconds before adaptive effect scaling kicks in (default 6.0ms).
    pub gpu_budget_ms: f32,
    /// Maximum particles per emitter before LOD capping (default 4096).
    pub max_particles_per_emitter: usize,
    /// Playback speed multiplier (0.25..=2.0, default 1.0).
    pub playback_speed: f32,
    /// Particle density scale (0.1..=1.0, default 1.0).
    pub particle_density: f32,
    /// Force-disable scene bloom post-processing pass.
    pub disable_bloom: bool,
}

impl Default for PerfConfig {
    fn default() -> Self {
        Self {
            fps: 60,
            user_set_fps: false,
            battery_fps: 30,
            low_power_fps: 15,
            power_save: true,
            pause_on_battery: false,
            pause_on_low_power: false,
            max_render_height: 1440,
            effect_fbo_scale: 1.0,
            cache_static_layers: true,
            dpms_pause: true,
            fullscreen_pause: true,
            gpu_budget_ms: 6.0,
            max_particles_per_emitter: 32768,
            playback_speed: 1.0,
            particle_density: 1.0,
            disable_bloom: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CliArgs {
    pub monitors: Vec<MonitorBg>,
    pub default_bg: Option<String>,
    pub assets_dir: Option<PathBuf>,
    pub workshop_dir: Option<PathBuf>,
    pub silent: bool,
    pub volume: u32,
    pub no_automute: bool,
    pub disable_particles: bool,
    pub disable_mouse: bool,
    pub disable_parallax: bool,
    pub perf: PerfConfig,
    pub list_properties: Option<String>,
    /// Print connected display names/IDs and exit.
    pub list_displays: bool,
    /// Headless render test: render <id> for N frames and save PNG to <out_path>.
    pub headless_render: Option<(String, PathBuf, u32)>,
    /// Batch verify all wallpapers in workshop dir.
    pub verify_all: bool,
    /// Dump stats every N seconds to stderr.
    pub stats_interval: Option<u32>,
    /// Render layer override (background, bottom, top, overlay) for testing.
    pub layer: String,
    /// File written atomically after the first Wayland frame is presented (zero-flash hotswap).
    pub ready_file: Option<PathBuf>,
    /// Visual diff command: compare <ref.png> <cand.png> [diff_out.png].
    pub compare: Option<(PathBuf, PathBuf, Option<PathBuf>)>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            monitors: Vec::new(),
            default_bg: None,
            assets_dir: None,
            workshop_dir: None,
            silent: false,
            volume: 100,
            no_automute: false,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            perf: PerfConfig::default(),
            list_properties: None,
            list_displays: false,
            headless_render: None,
            verify_all: false,
            stats_interval: None,
            layer: "background".to_string(),
            ready_file: None,
            compare: None,
        }
    }
}

impl CliArgs {
    /// Drop-in compatible parser with linux-wallpaperengine CLI flags plus kabe perf/test flags.
    pub fn parse_from_env() -> anyhow::Result<Self> {
        let raw: Vec<String> = std::env::args().skip(1).collect();
        Self::parse_slice(&raw)
    }

    pub fn parse_slice(args: &[String]) -> anyhow::Result<Self> {
        let mut out = CliArgs::default();
        let mut cur_monitor: Option<MonitorBg> = None;
        let mut global_props: Vec<(String, String)> = Vec::new();
        let mut global_scaling = ScalingMode::Fill;
        let mut global_clamp = ClampMode::Clamp;

        let mut i = 0;
        while i < args.len() {
            let a = args[i].as_str();
            let next = |idx: &mut usize, flag: &str| -> anyhow::Result<String> {
                *idx += 1;
                args.get(*idx)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("missing value for {flag}"))
            };

            match a {
                "--help" | "-h" => {
                    println!(
                        "kabe: Native Wallpaper Engine renderer in Rust (Wayland & macOS)\n\
                         Compatible with linux-wallpaperengine CLI flags:\n\
                         --screen-root <OUTPUT> --bg <ID|PATH|VIDEO> [--scaling fill|fit|stretch|default] [--clamp clamp|border|repeat]\n\
                         --fps <N> --silent --volume <0-100> --noautomute --disable-particles --disable-mouse --disable-parallax\n\
                         --no-fullscreen-pause --set-property <k=v> --list-properties <ID> --list-displays --assets-dir <DIR>\n\
                         Battery, Optimization & Testing flags:\n\
                         --battery-fps <N> --pause-on-battery --pause-on-low-power --no-power-save\n\
                         --max-render-height <PX> --effect-scale <0.25..1.0> --particle-density <0.1..1.0> --speed <0.25..2.0>\n\
                         --no-bloom --no-static-cache --layer <background|bottom|top|overlay> --ready-file <PATH>\n\
                         --headless-render <ID|PATH> <OUT.png> [FRAMES] --compare <REF> <CAND> [DIFF] --verify-all --stats <SEC>"
                    );
                    std::process::exit(0);
                }
                "--fps" | "-f" => {
                    out.perf.fps = next(&mut i, a)?.parse().unwrap_or(60).max(1);
                    out.perf.user_set_fps = true;
                }
                "--battery-fps" => {
                    out.perf.battery_fps = next(&mut i, a)?.parse().unwrap_or(30);
                }
                "--low-power-fps" => {
                    out.perf.low_power_fps = next(&mut i, a)?.parse().unwrap_or(15);
                }
                "--no-power-save" => out.perf.power_save = false,
                "--pause-on-battery" => out.perf.pause_on_battery = true,
                "--pause-on-low-power" => out.perf.pause_on_low_power = true,
                "--list-displays" => out.list_displays = true,
                "--silent" | "-s" => out.silent = true,
                "--volume" => {
                    out.volume = next(&mut i, a)?.parse().unwrap_or(100).min(100);
                }
                "--noautomute" | "--no-automute" => out.no_automute = true,
                "--no-audio-processing" => {}
                "--disable-particles" => out.disable_particles = true,
                "--disable-mouse" => out.disable_mouse = true,
                "--disable-parallax" => out.disable_parallax = true,
                "--no-fullscreen-pause" => out.perf.fullscreen_pause = false,
                "--fullscreen-pause-only-active" => out.perf.fullscreen_pause = true,
                "--no-dpms-pause" => out.perf.dpms_pause = false,
                "--no-static-cache" => out.perf.cache_static_layers = false,
                "--max-render-height" => {
                    out.perf.max_render_height = next(&mut i, a)?.parse().unwrap_or(1440).max(360);
                }
                "--effect-scale" => {
                    out.perf.effect_fbo_scale = next(&mut i, a)?
                        .parse::<f32>()
                        .unwrap_or(1.0)
                        .clamp(0.25, 1.0);
                }
                "--speed" => {
                    out.perf.playback_speed = next(&mut i, a)?
                        .parse::<f32>()
                        .unwrap_or(1.0)
                        .clamp(0.25, 2.0);
                }
                "--particle-density" => {
                    out.perf.particle_density = next(&mut i, a)?
                        .parse::<f32>()
                        .unwrap_or(1.0)
                        .clamp(0.1, 1.0);
                }
                "--no-bloom" => out.perf.disable_bloom = true,
                "--ready-file" => out.ready_file = Some(PathBuf::from(next(&mut i, a)?)),
                "--compare" => {
                    let ref_p = PathBuf::from(next(&mut i, a)?);
                    let cand_p = PathBuf::from(next(&mut i, a)?);
                    let diff_p = if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        i += 1;
                        Some(PathBuf::from(args[i].clone()))
                    } else {
                        None
                    };
                    out.compare = Some((ref_p, cand_p, diff_p));
                }
                "--assets-dir" => out.assets_dir = Some(PathBuf::from(next(&mut i, a)?)),
                "--workshop-dir" => out.workshop_dir = Some(PathBuf::from(next(&mut i, a)?)),
                "--layer" => out.layer = next(&mut i, a)?,
                "--stats" => out.stats_interval = Some(next(&mut i, a)?.parse().unwrap_or(5)),
                "--screen-root" | "-r" => {
                    if let Some(m) = cur_monitor.take() {
                        out.monitors.push(m);
                    }
                    let output_name = next(&mut i, a)?;
                    cur_monitor = Some(MonitorBg {
                        output_name,
                        background: String::new(),
                        scaling: global_scaling,
                        clamp: global_clamp,
                        properties: Vec::new(),
                    });
                }
                "--bg" | "-b" => {
                    let bg = next(&mut i, a)?;
                    if let Some(m) = cur_monitor.as_mut() {
                        m.background = bg;
                    } else {
                        out.default_bg = Some(bg);
                    }
                }
                "--scaling" => {
                    let mode = ScalingMode::parse(&next(&mut i, a)?);
                    if let Some(m) = cur_monitor.as_mut() {
                        m.scaling = mode;
                    } else {
                        global_scaling = mode;
                    }
                }
                "--clamp" => {
                    let mode = ClampMode::parse(&next(&mut i, a)?);
                    if let Some(m) = cur_monitor.as_mut() {
                        m.clamp = mode;
                    } else {
                        global_clamp = mode;
                    }
                }
                "--set-property" => {
                    let kv = next(&mut i, a)?;
                    if let Some((k, v)) = kv.split_once('=') {
                        let pair = (k.to_string(), v.to_string());
                        if let Some(m) = cur_monitor.as_mut() {
                            m.properties.push(pair);
                        } else {
                            global_props.push(pair);
                        }
                    }
                }
                "--list-properties" => {
                    out.list_properties = Some(next(&mut i, a)?);
                }
                "--headless-render" => {
                    let id = next(&mut i, a)?;
                    let path = PathBuf::from(next(&mut i, a)?);
                    let frames = if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                        i += 1;
                        args[i].parse().unwrap_or(3)
                    } else {
                        3
                    };
                    out.headless_render = Some((id, path, frames));
                }
                "--verify-all" => {
                    out.verify_all = true;
                }
                "--window" | "-w" => {
                    // Accepted for compatibility, ignore geometry value
                    let _ = next(&mut i, a);
                }
                other if !other.starts_with('-') => {
                    if let Some(m) = cur_monitor.as_mut() {
                        if m.background.is_empty() {
                            m.background = other.to_string();
                        }
                    } else if out.default_bg.is_none() {
                        out.default_bg = Some(other.to_string());
                    }
                }
                _ => {
                    // Ignore unknown flags gracefully so wrapper scripts never break
                }
            }
            i += 1;
        }

        if let Some(m) = cur_monitor.take() {
            out.monitors.push(m);
        }

        // Propagate default_bg and global_props into monitors missing them
        for m in &mut out.monitors {
            if m.background.is_empty() {
                if let Some(ref bg) = out.default_bg {
                    m.background = bg.clone();
                }
            }
            if !global_props.is_empty() {
                let mut merged = global_props.clone();
                merged.extend(m.properties.drain(..));
                m.properties = merged;
            }
        }

        Ok(out)
    }
}
