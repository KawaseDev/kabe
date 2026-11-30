use std::io::ErrorKind;
use std::os::fd::{AsFd, AsRawFd, RawFd};
use std::time::Instant;

use ahash::{AHashMap, AHashSet};
use anyhow::{Context, Result, anyhow, bail};
use tracing::{debug, trace, warn};
use wayland_client::backend::WaylandError;
use wayland_client::protocol::wl_buffer::{self, WlBuffer};
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_compositor::WlCompositor;
use wayland_client::protocol::wl_output::{self, WlOutput};
use wayland_client::protocol::wl_pointer::{self, WlPointer};
use wayland_client::protocol::wl_region::WlRegion;
use wayland_client::protocol::wl_registry::{self, WlRegistry};
use wayland_client::protocol::wl_seat::{self, WlSeat};
use wayland_client::protocol::wl_shm::{self, WlShm};
use wayland_client::protocol::wl_shm_pool::WlShmPool;
use wayland_client::protocol::wl_surface::{self, WlSurface};
use wayland_client::{
    Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum, event_created_child,
};
use wayland_egl::WlEglSurface;
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_buffer_params_v1::{
    self, ZwpLinuxBufferParamsV1,
};
use wayland_protocols::wp::linux_dmabuf::zv1::client::zwp_linux_dmabuf_v1::{
    self, ZwpLinuxDmabufV1,
};
use wayland_protocols::wp::viewporter::client::wp_viewport::WpViewport;
use wayland_protocols::wp::viewporter::client::wp_viewporter::WpViewporter;
use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_manager_v1::ZxdgOutputManagerV1;
use wayland_protocols::xdg::xdg_output::zv1::client::zxdg_output_v1::{self, ZxdgOutputV1};
use wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_shell_v1::{
    self, ZwlrLayerShellV1,
};
use wayland_protocols_wlr::layer_shell::v1::client::zwlr_layer_surface_v1::{
    self, ZwlrLayerSurfaceV1,
};
use wayland_protocols_wlr::output_power_management::v1::client::zwlr_output_power_manager_v1::ZwlrOutputPowerManagerV1;
use wayland_protocols_wlr::output_power_management::v1::client::zwlr_output_power_v1::{
    self, ZwlrOutputPowerV1,
};
use wpe_core::ScalingMode;
use wpe_video::DmaBufFrame;

use crate::dmabuf::{
    BufferTag, DRM_FORMAT_MOD_INVALID, ShmBufferRing, apply_viewport, compute_viewport_transform,
    create_dmabuf_wl_buffer,
};

const MAX_INFLIGHT_DMABUF_PER_SURFACE: usize = 8;

/// Linux evdev button codes delivered in [`WaylandPointerEvent::Button`].
pub const BTN_LEFT: u32 = 0x110;
pub const BTN_RIGHT: u32 = 0x111;
pub const BTN_MIDDLE: u32 = 0x112;

/// Native Wayland `wl_pointer` event delivered on one of our layer-shell surfaces.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WaylandPointerEvent {
    Enter {
        output_idx: usize,
        x: f64,
        y: f64,
    },
    Leave {
        output_idx: usize,
    },
    Motion {
        output_idx: usize,
        x: f64,
        y: f64,
    },
    Button {
        output_idx: usize,
        button: u32,
        pressed: bool,
        x: f64,
        y: f64,
    },
}

/// Presentation mode for a monitor's layer-shell surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceMode {
    /// Zero-copy VA-API DMABUF (or `wl_shm` fallback) presented directly via `wp_viewporter`.
    DirectVideo,
    /// OpenGL ES / EGL surface backed by `wayland-egl` (`WlEglSurface`).
    EglScene,
}

/// Request describing a monitor to attach a wallpaper layer surface to.
#[derive(Debug, Clone)]
pub struct MonitorRequest {
    /// Wayland output name (e.g. `"DP-2"`, `"HDMI-A-2"`, or `"*"` / `"all"` for every output).
    pub output_name: String,
    pub scaling: ScalingMode,
    pub mode: SurfaceMode,
}

/// Public snapshot of a managed output surface, exposed by [`WaylandApp::outputs`].
#[derive(Debug, Clone)]
pub struct OutputSurfaceInfo {
    pub name: String,
    /// Logical surface width in compositor coordinates.
    pub width: u32,
    /// Logical surface height in compositor coordinates.
    pub height: u32,
    /// Physical surface width (`width * scale`).
    pub physical_width: u32,
    /// Physical surface height (`height * scale`).
    pub physical_height: u32,
    pub x: i32,
    pub y: i32,
    pub scale: i32,
    pub mode: SurfaceMode,
    pub scaling: ScalingMode,
    /// Native `wl_egl_window*` handle for `SurfaceMode::EglScene` monitors once configured.
    pub egl_window_ptr: Option<*mut libc::c_void>,
    pub configured: bool,
    /// True when no frame callback is pending (compositor is ready for a new frame).
    pub frame_ready: bool,
    /// Output DPMS power state from `zwlr_output_power_manager_v1` (defaults to `true`).
    pub dpms_on: bool,
    /// True if the compositor closed this layer surface.
    pub closed: bool,
}

/// Discovered output information from a read-only Wayland global scan.
#[derive(Debug, Clone)]
pub struct DiscoveredOutput {
    pub global_name: u32,
    pub name: String,
    pub description: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale: i32,
    pub dpms_on: bool,
}

/// Summary of Wayland compositor globals and outputs without creating any surfaces.
#[derive(Debug, Clone)]
pub struct DiscoveredGlobals {
    pub has_compositor: bool,
    pub compositor_version: u32,
    pub has_shm: bool,
    pub has_layer_shell: bool,
    pub layer_shell_version: u32,
    pub has_linux_dmabuf: bool,
    pub dmabuf_version: u32,
    pub dmabuf_formats: Vec<(u32, u64)>,
    pub has_viewporter: bool,
    pub has_xdg_output: bool,
    pub has_output_power: bool,
    pub has_seat: bool,
    pub seat_version: u32,
    pub has_pointer: bool,
    pub outputs: Vec<DiscoveredOutput>,
}

struct BoundSeat {
    seat: WlSeat,
    pointer: Option<WlPointer>,
}

impl Drop for BoundSeat {
    fn drop(&mut self) {
        if let Some(ptr) = self.pointer.take() {
            if ptr.version() >= 3 {
                ptr.release();
            }
        }
        if self.seat.version() >= 5 {
            self.seat.release();
        }
    }
}

struct BoundOutput {
    global_name: u32,
    wl_output: WlOutput,
    xdg_output: Option<ZxdgOutputV1>,
    output_power: Option<ZwlrOutputPowerV1>,
    name: String,
    description: String,
    x: i32,
    y: i32,
    logical_width: u32,
    logical_height: u32,
    mode_width: u32,
    mode_height: u32,
    scale: i32,
    dpms_on: bool,
}

impl BoundOutput {
    fn effective_size(&self) -> (u32, u32) {
        if self.logical_width > 0 && self.logical_height > 0 {
            (self.logical_width, self.logical_height)
        } else {
            let s = self.scale.max(1) as u32;
            ((self.mode_width / s).max(1), (self.mode_height / s).max(1))
        }
    }
}

struct OutputSurface {
    output_global_name: u32,
    name: String,
    mode: SurfaceMode,
    scaling: ScalingMode,
    // IMPORTANT: `egl_surface` MUST be declared before `wl_surface` so Rust drops
    // `WlEglSurface` BEFORE `wl_surface` is destroyed (wayland-egl safety requirement).
    egl_surface: Option<WlEglSurface>,
    viewport: Option<WpViewport>,
    layer_surface: ZwlrLayerSurfaceV1,
    wl_surface: WlSurface,
    shm_ring: ShmBufferRing,
    inflight_dmabufs: Vec<WlBuffer>,
    frame_callback: Option<WlCallback>,
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    scale: i32,
    configured: bool,
    frame_ready: bool,
    closed: bool,
}

impl Drop for OutputSurface {
    fn drop(&mut self) {
        // Explicit deterministic teardown order:
        // 1. EGL window wrapper before wl_surface
        self.egl_surface = None;
        // 2. Pending DMABUF buffers
        for buf in self.inflight_dmabufs.drain(..) {
            buf.destroy();
        }
        // 3. Viewport & layer shell role before wl_surface
        if let Some(vp) = self.viewport.take() {
            vp.destroy();
        }
        self.layer_surface.destroy();
        self.wl_surface.destroy();
    }
}

struct WaylandState {
    compositor: Option<WlCompositor>,
    compositor_version: u32,
    shm: Option<WlShm>,
    layer_shell: Option<ZwlrLayerShellV1>,
    layer_shell_version: u32,
    dmabuf: Option<ZwpLinuxDmabufV1>,
    dmabuf_version: u32,
    dmabuf_formats: AHashSet<(u32, u64)>,
    dmabuf_fourccs: AHashSet<u32>,
    dmabuf_verified: AHashMap<(u32, u64), bool>,
    probe_buffer: Option<WlBuffer>,
    probe_result: Option<bool>,
    viewporter: Option<WpViewporter>,
    xdg_output_mgr: Option<ZxdgOutputManagerV1>,
    output_power_mgr: Option<ZwlrOutputPowerManagerV1>,
    seats: AHashMap<u32, BoundSeat>,
    seat_version: u32,
    pointer_events: Vec<WaylandPointerEvent>,
    hovered_pointer: Option<(usize, f64, f64)>,
    bound_outputs: AHashMap<u32, BoundOutput>,
    bound_output_order: Vec<u32>,
    surfaces: Vec<OutputSurface>,
}

impl WaylandState {
    fn new() -> Self {
        Self {
            compositor: None,
            compositor_version: 0,
            shm: None,
            layer_shell: None,
            layer_shell_version: 0,
            dmabuf: None,
            dmabuf_version: 0,
            dmabuf_formats: AHashSet::new(),
            dmabuf_fourccs: AHashSet::new(),
            dmabuf_verified: AHashMap::new(),
            probe_buffer: None,
            probe_result: None,
            viewporter: None,
            xdg_output_mgr: None,
            output_power_mgr: None,
            seats: AHashMap::new(),
            seat_version: 0,
            pointer_events: Vec::new(),
            hovered_pointer: None,
            bound_outputs: AHashMap::new(),
            bound_output_order: Vec::new(),
            surfaces: Vec::new(),
        }
    }

    fn find_surface_index(&self, surface: &WlSurface) -> Option<usize> {
        let target_id = surface.id();
        self.surfaces
            .iter()
            .position(|s| s.wl_surface.id() == target_id)
    }

    fn bind_output_extensions(&mut self, qh: &QueueHandle<Self>) {
        for &gname in &self.bound_output_order {
            if let Some(out) = self.bound_outputs.get_mut(&gname) {
                if out.xdg_output.is_none() {
                    if let Some(ref mgr) = self.xdg_output_mgr {
                        out.xdg_output = Some(mgr.get_xdg_output(&out.wl_output, qh, gname));
                    }
                }
                if out.output_power.is_none() {
                    if let Some(ref mgr) = self.output_power_mgr {
                        out.output_power = Some(mgr.get_output_power(&out.wl_output, qh, gname));
                    }
                }
            }
        }
    }

    fn build_output_infos(&self) -> Vec<OutputSurfaceInfo> {
        self.surfaces
            .iter()
            .map(|s| {
                let dpms_on = self
                    .bound_outputs
                    .get(&s.output_global_name)
                    .map(|o| o.dpms_on)
                    .unwrap_or(true);
                let scale = s.scale.max(1);
                OutputSurfaceInfo {
                    name: s.name.clone(),
                    width: s.width,
                    height: s.height,
                    physical_width: s.width.saturating_mul(scale as u32),
                    physical_height: s.height.saturating_mul(scale as u32),
                    x: s.x,
                    y: s.y,
                    scale,
                    mode: s.mode,
                    scaling: s.scaling,
                    egl_window_ptr: s.egl_surface.as_ref().map(|e| e.ptr() as *mut libc::c_void),
                    configured: s.configured,
                    frame_ready: s.frame_ready,
                    dpms_on,
                    closed: s.closed,
                }
            })
            .collect()
    }

    fn set_opaque_full_region(&self, surface: &WlSurface, width: u32, height: u32, qh: &QueueHandle<Self>) {
        if let Some(ref comp) = self.compositor {
            let region = comp.create_region(qh, ());
            region.add(0, 0, width.min(i32::MAX as u32) as i32, height.min(i32::MAX as u32) as i32);
            surface.set_opaque_region(Some(&region));
            region.destroy();
        }
    }
}

/// Parse a CLI `--layer` string into a `zwlr_layer_shell_v1::Layer`.
pub fn parse_layer(layer_name: &str) -> zwlr_layer_shell_v1::Layer {
    match layer_name.to_ascii_lowercase().as_str() {
        "bottom" => zwlr_layer_shell_v1::Layer::Bottom,
        "top" => zwlr_layer_shell_v1::Layer::Top,
        "overlay" => zwlr_layer_shell_v1::Layer::Overlay,
        _ => zwlr_layer_shell_v1::Layer::Background,
    }
}

/// Connect to the active Wayland display, discover globals and outputs (via `zxdg_output_manager_v1`),
/// and disconnect cleanly WITHOUT creating any visible windows or layer surfaces.
pub fn discover_wayland_globals() -> Result<DiscoveredGlobals> {
    let conn = Connection::connect_to_env().context("connect to Wayland display")?;
    let mut event_queue: EventQueue<WaylandState> = conn.new_event_queue();
    let qh = event_queue.handle();

    let display = conn.display();
    let _registry = display.get_registry(&qh, ());

    let mut state = WaylandState::new();
    event_queue
        .roundtrip(&mut state)
        .context("Wayland registry roundtrip")?;

    state.bind_output_extensions(&qh);
    event_queue
        .roundtrip(&mut state)
        .context("Wayland output/dmabuf metadata roundtrip")?;

    let outputs = state
        .bound_output_order
        .iter()
        .filter_map(|id| state.bound_outputs.get(id))
        .map(|o| {
            let (w, h) = o.effective_size();
            DiscoveredOutput {
                global_name: o.global_name,
                name: o.name.clone(),
                description: o.description.clone(),
                x: o.x,
                y: o.y,
                width: w,
                height: h,
                scale: o.scale.max(1),
                dpms_on: o.dpms_on,
            }
        })
        .collect();

    let mut dmabuf_formats: Vec<(u32, u64)> = state.dmabuf_formats.iter().copied().collect();
    dmabuf_formats.sort_unstable();

    Ok(DiscoveredGlobals {
        has_compositor: state.compositor.is_some(),
        compositor_version: state.compositor_version,
        has_shm: state.shm.is_some(),
        has_layer_shell: state.layer_shell.is_some(),
        layer_shell_version: state.layer_shell_version,
        has_linux_dmabuf: state.dmabuf.is_some(),
        dmabuf_version: state.dmabuf_version,
        dmabuf_formats,
        has_viewporter: state.viewporter.is_some(),
        has_xdg_output: state.xdg_output_mgr.is_some(),
        has_output_power: state.output_power_mgr.is_some(),
        has_seat: !state.seats.is_empty(),
        seat_version: state.seat_version,
        has_pointer: state.seats.values().any(|s| s.pointer.is_some()),
        outputs,
    })
}

/// Non-fatally probe whether the live Wayland compositor accepts importing `frame`
/// via `zwp_linux_buffer_params_v1.create()` (without creating any visible surfaces).
pub fn probe_dmabuf_import(frame: &DmaBufFrame) -> Result<bool> {
    let conn = Connection::connect_to_env().context("connect to Wayland display")?;
    let mut event_queue: EventQueue<WaylandState> = conn.new_event_queue();
    let qh = event_queue.handle();

    let display = conn.display();
    let _registry = display.get_registry(&qh, ());

    let mut state = WaylandState::new();
    event_queue
        .roundtrip(&mut state)
        .context("Wayland registry roundtrip")?;

    let Some(dmabuf) = state.dmabuf.clone() else {
        return Ok(false);
    };

    let params = dmabuf.create_params(&qh, ());
    for (plane_idx, plane) in frame.planes.iter().enumerate() {
        let fd = frame
            .fds
            .get(plane.fd_index)
            .ok_or_else(|| anyhow!("plane fd_index out of bounds"))?
            .as_fd();
        let mod_hi = (plane.modifier >> 32) as u32;
        let mod_lo = (plane.modifier & 0xffff_ffff) as u32;
        params.add(
            fd,
            plane_idx as u32,
            plane.offset,
            plane.stride,
            mod_hi,
            mod_lo,
        );
    }
    params.create(
        frame.width as i32,
        frame.height as i32,
        frame.fourcc,
        zwp_linux_buffer_params_v1::Flags::empty(),
    );

    event_queue
        .roundtrip(&mut state)
        .context("Wayland dmabuf probe roundtrip")?;

    if let Some(buf) = state.probe_buffer.take() {
        buf.destroy();
    }
    let _ = conn.flush();

    Ok(state.probe_result.unwrap_or(false))
}

/// Multi-monitor native Wayland layer-shell client supporting both zero-copy VA-API DMABUF
/// direct presentation (`wp_viewporter`) and shared `wayland-egl` OpenGL ES scene surfaces.
pub struct WaylandApp {
    conn: Connection,
    event_queue: EventQueue<WaylandState>,
    state: WaylandState,
    outputs_cache: Vec<OutputSurfaceInfo>,
}

impl WaylandApp {
    /// Connect to Wayland, discover outputs, and create `zwlr_layer_surface_v1` surfaces
    /// for all requested monitors.
    pub fn connect(requested_monitors: &[MonitorRequest], layer_name: &str) -> Result<Self> {
        let conn = Connection::connect_to_env().context("connect to Wayland display")?;
        let mut event_queue: EventQueue<WaylandState> = conn.new_event_queue();
        let qh = event_queue.handle();

        let display = conn.display();
        let _registry = display.get_registry(&qh, ());

        let mut state = WaylandState::new();
        event_queue
            .roundtrip(&mut state)
            .context("Wayland initial registry roundtrip")?;

        let compositor = state
            .compositor
            .clone()
            .ok_or_else(|| anyhow!("compositor did not advertise wl_compositor"))?;
        let layer_shell = state
            .layer_shell
            .clone()
            .ok_or_else(|| anyhow!("compositor did not advertise zwlr_layer_shell_v1"))?;

        state.bind_output_extensions(&qh);
        event_queue
            .roundtrip(&mut state)
            .context("Wayland output metadata roundtrip")?;

        // Check EGL availability up-front if any monitor requests EglScene.
        if requested_monitors
            .iter()
            .any(|r| r.mode == SurfaceMode::EglScene)
            && !wayland_egl::is_available()
        {
            bail!("libwayland-egl.so is not available on this system");
        }

        let layer = parse_layer(layer_name);

        // Expand requests against discovered outputs.
        let mut matched: Vec<(u32, ScalingMode, SurfaceMode)> = Vec::new();
        let mut seen_globals: AHashSet<u32> = AHashSet::new();

        for req in requested_monitors {
            let is_wildcard = req.output_name.is_empty()
                || req.output_name == "*"
                || req.output_name.eq_ignore_ascii_case("all");

            let mut found_any = false;
            for &gname in &state.bound_output_order {
                let Some(out) = state.bound_outputs.get(&gname) else {
                    continue;
                };
                if is_wildcard || out.name == req.output_name {
                    found_any = true;
                    if seen_globals.insert(gname) {
                        matched.push((gname, req.scaling, req.mode));
                    }
                }
            }
            if !found_any {
                warn!(output = %req.output_name, "requested Wayland output not found");
            }
        }

        if matched.is_empty() && !requested_monitors.is_empty() {
            let available: Vec<String> = state
                .bound_output_order
                .iter()
                .filter_map(|id| state.bound_outputs.get(id).map(|o| o.name.clone()))
                .collect();
            bail!(
                "none of the requested monitors matched any Wayland output (available: {:?})",
                available
            );
        }

        for (gname, scaling, mode) in matched {
            let Some(out) = state.bound_outputs.get(&gname) else {
                continue;
            };
            let output_idx = state.surfaces.len();
            let (init_w, init_h) = out.effective_size();
            let scale = out.scale.max(1);

            let wl_surface = compositor.create_surface(&qh, output_idx);

            // Keep an empty input region ONLY for Top / Overlay layers (e.g. test overlays) so
            // they never block clicks on desktop windows. On Background (and Bottom) layers,
            // normal windows sit above and ALWAYS intercept clicks first; leaving the default
            // full-surface input region lets bare-desktop hovers, clicks, and drags arrive
            // natively via `wl_pointer`!
            if matches!(
                layer,
                zwlr_layer_shell_v1::Layer::Top | zwlr_layer_shell_v1::Layer::Overlay
            ) {
                let empty_region = compositor.create_region(&qh, ());
                wl_surface.set_input_region(Some(&empty_region));
                empty_region.destroy();
            }

            // For EglScene surfaces, apply buffer scale so EGL renders at native HiDPI pixels.
            // For DirectVideo surfaces, keep buffer_scale = 1 so wp_viewport source coordinates
            // match DMABUF buffer pixels 1:1 while destination scales in hardware to physical output.
            if mode == SurfaceMode::EglScene && scale > 1 && state.compositor_version >= 3 {
                wl_surface.set_buffer_scale(scale);
            }

            let layer_surface = layer_shell.get_layer_surface(
                &wl_surface,
                Some(&out.wl_output),
                layer,
                "wpe-rs".to_string(),
                &qh,
                output_idx,
            );

            layer_surface.set_anchor(
                zwlr_layer_surface_v1::Anchor::Top
                    | zwlr_layer_surface_v1::Anchor::Bottom
                    | zwlr_layer_surface_v1::Anchor::Left
                    | zwlr_layer_surface_v1::Anchor::Right,
            );
            layer_surface.set_exclusive_zone(-1);
            layer_surface.set_size(0, 0);
            layer_surface.set_keyboard_interactivity(
                zwlr_layer_surface_v1::KeyboardInteractivity::None,
            );

            let viewport = if mode == SurfaceMode::DirectVideo {
                state
                    .viewporter
                    .as_ref()
                    .map(|vp| vp.get_viewport(&wl_surface, &qh, ()))
            } else {
                None
            };

            // Initial empty commit triggers compositor `configure`.
            wl_surface.commit();

            state.surfaces.push(OutputSurface {
                output_global_name: gname,
                name: out.name.clone(),
                mode,
                scaling,
                egl_surface: None,
                viewport,
                layer_surface,
                wl_surface,
                shm_ring: ShmBufferRing::default(),
                inflight_dmabufs: Vec::new(),
                frame_callback: None,
                width: init_w,
                height: init_h,
                x: out.x,
                y: out.y,
                scale,
                configured: false,
                frame_ready: true,
                closed: false,
            });
        }

        // Wait for initial configure events so EGL surfaces and dimensions are ready immediately.
        event_queue
            .roundtrip(&mut state)
            .context("Wayland layer-surface initial configure roundtrip")?;

        let outputs_cache = state.build_output_infos();
        debug!(
            surfaces = outputs_cache.len(),
            dmabuf = state.dmabuf.is_some(),
            viewporter = state.viewporter.is_some(),
            "WaylandApp connected"
        );

        Ok(Self {
            conn,
            event_queue,
            state,
            outputs_cache,
        })
    }

    /// Raw `*mut wl_display` pointer for creating a shared `khronos-egl` Wayland display.
    pub fn wl_display_ptr(&self) -> *mut libc::c_void {
        self.conn.display().id().as_ptr() as *mut libc::c_void
    }

    /// Underlying Wayland connection file descriptor (for external `poll()` integration).
    pub fn connection_fd(&self) -> RawFd {
        self.conn.as_fd().as_raw_fd()
    }

    /// Snapshot of all configured output surfaces.
    pub fn outputs(&self) -> &[OutputSurfaceInfo] {
        &self.outputs_cache
    }

    /// Returns `true` if the compositor advertised `zwp_linux_dmabuf_v1` (with `create_immed`).
    pub fn has_dmabuf(&self) -> bool {
        self.state.dmabuf.is_some() && self.state.dmabuf_version >= 2
    }

    /// Check whether a `(fourcc, modifier)` pair was advertised by the compositor.
    ///
    /// Returns `true` if:
    /// - `(fourcc, modifier)` was explicitly advertised, OR
    /// - `(fourcc, DRM_FORMAT_MOD_INVALID)` was advertised, OR
    /// - the compositor only sent legacy `format` events without `modifier` events (v1/v2) and listed `fourcc`.
    pub fn supports_dmabuf_format(&self, fourcc: u32, modifier: u64) -> bool {
        if !self.has_dmabuf() {
            return false;
        }
        if self.state.dmabuf_formats.contains(&(fourcc, modifier))
            || self
                .state
                .dmabuf_formats
                .contains(&(fourcc, DRM_FORMAT_MOD_INVALID))
        {
            return true;
        }
        if self.state.dmabuf_formats.is_empty() && self.state.dmabuf_fourccs.contains(&fourcc) {
            return true;
        }
        false
    }

    /// Returns `true` if any layer surface was closed by the compositor.
    pub fn any_closed(&self) -> bool {
        self.state.surfaces.iter().any(|s| s.closed)
    }

    /// Returns `true` if at least one bound `wl_seat` currently has an active `wl_pointer`.
    pub fn has_pointer(&self) -> bool {
        self.state.seats.values().any(|s| s.pointer.is_some())
    }

    /// Drain all `wl_pointer` events accumulated since the last call.
    pub fn drain_pointer_events(&mut self) -> Vec<WaylandPointerEvent> {
        std::mem::take(&mut self.state.pointer_events)
    }

    /// Active desktop surface under the pointer `(output_idx, surface_x, surface_y)` in
    /// surface-local logical coordinates, if the pointer is currently over one of our surfaces.
    pub fn hovered_pointer(&self) -> Option<(usize, f64, f64)> {
        self.state.hovered_pointer
    }

    /// Present a zero-copy VA-API [`DmaBufFrame`] directly to `output_idx` using
    /// `zwp_linux_dmabuf_v1` + `wp_viewporter` (zero 3D shader passes, zero CPU copies).
    pub fn present_dmabuf(
        &mut self,
        output_idx: usize,
        frame: &DmaBufFrame,
        scaling: ScalingMode,
    ) -> Result<()> {
        let dmabuf = self
            .state
            .dmabuf
            .as_ref()
            .ok_or_else(|| anyhow!("compositor does not support zwp_linux_dmabuf_v1"))?
            .clone();
        if self.state.dmabuf_version < 2 {
            bail!(
                "compositor zwp_linux_dmabuf_v1 version {} lacks create_immed",
                self.state.dmabuf_version
            );
        }

        // Some compositors (notably Hyprland) accept multi-plane YUV DMABUFs like NV12/P010
        // even when only RGB formats appear in v3 `modifier` events. For any unadvertised
        // `(fourcc, modifier)` pair, do a single non-fatal `params.create()` probe once and
        // cache the verdict so unsupported formats fall back cleanly to SHM without ever
        // triggering a fatal Wayland protocol error on `create_immed`.
        let key = (
            frame.fourcc,
            frame.planes.first().map(|p| p.modifier).unwrap_or(0),
        );
        let verified_ok = if self.supports_dmabuf_format(key.0, key.1) {
            true
        } else if let Some(&cached) = self.state.dmabuf_verified.get(&key) {
            cached
        } else {
            let qh = self.event_queue.handle();
            self.state.probe_result = None;
            self.state.probe_buffer = None;
            let params = dmabuf.create_params(&qh, ());
            for (plane_idx, plane) in frame.planes.iter().enumerate() {
                let fd = frame
                    .fds
                    .get(plane.fd_index)
                    .ok_or_else(|| anyhow!("DMABUF plane {plane_idx} fd_index out of bounds"))?
                    .as_fd();
                let mod_hi = (plane.modifier >> 32) as u32;
                let mod_lo = (plane.modifier & 0xffff_ffff) as u32;
                params.add(
                    fd,
                    plane_idx as u32,
                    plane.offset,
                    plane.stride,
                    mod_hi,
                    mod_lo,
                );
            }
            params.create(
                frame.width as i32,
                frame.height as i32,
                frame.fourcc,
                zwp_linux_buffer_params_v1::Flags::empty(),
            );
            self.event_queue
                .roundtrip(&mut self.state)
                .context("Wayland DMABUF format probe roundtrip")?;
            if let Some(buf) = self.state.probe_buffer.take() {
                buf.destroy();
            }
            let ok = self.state.probe_result.unwrap_or(false);
            self.state.dmabuf_verified.insert(key, ok);
            debug!(
                fourcc = %frame.fourcc_str(),
                modifier = format_args!("{:#x}", key.1),
                accepted = ok,
                "probed unadvertised DMABUF format with compositor"
            );
            ok
        };

        if !verified_ok {
            bail!(
                "compositor rejected DMABUF format {} with modifier {:#x}",
                frame.fourcc_str(),
                key.1
            );
        }

        let qh = self.event_queue.handle();
        let buffer = create_dmabuf_wl_buffer(&dmabuf, frame, &qh, output_idx)?;

        let compositor_version = self.state.compositor_version;
        let out = self
            .state
            .surfaces
            .get_mut(output_idx)
            .ok_or_else(|| anyhow!("invalid output_idx {output_idx}"))?;

        if out.closed {
            buffer.destroy();
            bail!("output `{}` layer surface was closed", out.name);
        }

        out.scaling = scaling;
        let tf = compute_viewport_transform(frame.width, frame.height, out.width, out.height, scaling);
        if let Some(ref vp) = out.viewport {
            apply_viewport(vp, tf);
        }

        out.wl_surface.attach(Some(&buffer), 0, 0);
        if compositor_version >= 4 {
            out.wl_surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
        } else {
            out.wl_surface
                .damage(0, 0, out.width.min(i32::MAX as u32) as i32, out.height.min(i32::MAX as u32) as i32);
        }

        // Request next compositor frame callback so we never queue ahead of vblank.
        let cb = out.wl_surface.frame(&qh, output_idx);
        out.frame_callback = Some(cb);
        out.frame_ready = false;

        out.wl_surface.commit();

        // Track in-flight DMABUF until `wl_buffer.release` destroys it cleanly.
        out.inflight_dmabufs.push(buffer);
        while out.inflight_dmabufs.len() > MAX_INFLIGHT_DMABUF_PER_SURFACE {
            let stale = out.inflight_dmabufs.remove(0);
            stale.destroy();
        }

        self.conn.flush().context("flush Wayland DMABUF commit")?;
        self.sync_outputs_cache();
        Ok(())
    }

    /// Fallback presentation path for CPU RGBA8 frames via double-buffered `wl_shm` + `wp_viewporter`.
    pub fn present_shm_rgba(
        &mut self,
        output_idx: usize,
        width: u32,
        height: u32,
        rgba: &[u8],
        scaling: ScalingMode,
    ) -> Result<()> {
        let shm = self
            .state
            .shm
            .as_ref()
            .ok_or_else(|| anyhow!("compositor does not advertise wl_shm"))?
            .clone();

        let qh = self.event_queue.handle();
        let compositor_version = self.state.compositor_version;

        let out = self
            .state
            .surfaces
            .get_mut(output_idx)
            .ok_or_else(|| anyhow!("invalid output_idx {output_idx}"))?;

        if out.closed {
            bail!("output `{}` layer surface was closed", out.name);
        }

        let buffer = out
            .shm_ring
            .upload_rgba(&shm, &qh, output_idx, width, height, rgba)?;

        out.scaling = scaling;
        let tf = compute_viewport_transform(width, height, out.width, out.height, scaling);
        if let Some(ref vp) = out.viewport {
            apply_viewport(vp, tf);
        }

        out.wl_surface.attach(Some(&buffer), 0, 0);
        if compositor_version >= 4 {
            out.wl_surface.damage_buffer(0, 0, i32::MAX, i32::MAX);
        } else {
            out.wl_surface
                .damage(0, 0, out.width.min(i32::MAX as u32) as i32, out.height.min(i32::MAX as u32) as i32);
        }

        let cb = out.wl_surface.frame(&qh, output_idx);
        out.frame_callback = Some(cb);
        out.frame_ready = false;

        out.wl_surface.commit();

        self.conn.flush().context("flush Wayland SHM commit")?;
        self.sync_outputs_cache();
        Ok(())
    }

    /// Request a `wl_surface.frame` callback for `output_idx` (call right before `eglSwapBuffers`
    /// on `SurfaceMode::EglScene` monitors so `frame_ready` tracks compositor vblank consumption).
    pub fn request_frame_callback(&mut self, output_idx: usize) {
        let qh = self.event_queue.handle();
        if let Some(out) = self.state.surfaces.get_mut(output_idx) {
            let cb = out.wl_surface.frame(&qh, output_idx);
            out.frame_callback = Some(cb);
            out.frame_ready = false;
            if let Some(info) = self.outputs_cache.get_mut(output_idx) {
                info.frame_ready = false;
            }
        }
    }

    /// Manually commit `wl_surface` for `output_idx` and flush outgoing requests.
    pub fn commit_surface(&mut self, output_idx: usize) -> Result<()> {
        if let Some(out) = self.state.surfaces.get(output_idx) {
            out.wl_surface.commit();
            self.conn.flush().context("flush Wayland surface commit")?;
        }
        Ok(())
    }

    /// Non-blocking flush + read + dispatch of all pending Wayland events.
    pub fn dispatch_pending(&mut self) -> Result<()> {
        self.flush_nonblocking()?;

        self.event_queue
            .dispatch_pending(&mut self.state)
            .context("dispatch pending Wayland events")?;

        if let Some(guard) = self.event_queue.prepare_read() {
            let mut pfd = libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
            if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                match guard.read() {
                    Ok(_) => {}
                    Err(WaylandError::Io(ref e)) if e.kind() == ErrorKind::WouldBlock => {}
                    Err(err) => return Err(err).context("read Wayland socket"),
                }
            } else {
                drop(guard);
            }
            self.event_queue
                .dispatch_pending(&mut self.state)
                .context("dispatch newly read Wayland events")?;
        }

        self.sync_outputs_cache();
        Ok(())
    }

    /// Poll the Wayland connection fd until either an incoming Wayland event is dispatched
    /// or `deadline` is reached (zero busy-spin, <0.1% idle CPU).
    pub fn wait_until(&mut self, deadline: Instant) -> Result<()> {
        self.flush_nonblocking()?;

        // First drain any already-queued events.
        let dispatched = self
            .event_queue
            .dispatch_pending(&mut self.state)
            .context("dispatch queued Wayland events")?;
        if dispatched > 0 {
            self.sync_outputs_cache();
            return Ok(());
        }

        loop {
            let now = Instant::now();
            if now >= deadline {
                self.sync_outputs_cache();
                return Ok(());
            }

            let Some(guard) = self.event_queue.prepare_read() else {
                self.event_queue
                    .dispatch_pending(&mut self.state)
                    .context("dispatch Wayland events")?;
                self.sync_outputs_cache();
                return Ok(());
            };

            let remaining = deadline.saturating_duration_since(now);
            let timeout_ms = remaining.as_millis().min(i32::MAX as u128) as i32;
            // Ensure sub-millisecond positive remainder still sleeps at least 1ms instead of spinning.
            let timeout_ms = if timeout_ms == 0 && !remaining.is_zero() {
                1
            } else {
                timeout_ms
            };

            let mut pfd = libc::pollfd {
                fd: guard.connection_fd().as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            };

            let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
            if rc < 0 {
                drop(guard);
                let err = std::io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                return Err(err).context("poll Wayland fd");
            }

            if rc == 0 {
                drop(guard);
                self.sync_outputs_cache();
                return Ok(());
            }

            if (pfd.revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                && (pfd.revents & libc::POLLIN) == 0
            {
                drop(guard);
                bail!("Wayland display connection closed by compositor");
            }

            match guard.read() {
                Ok(_) => {}
                Err(WaylandError::Io(ref e)) if e.kind() == ErrorKind::WouldBlock => {
                    continue;
                }
                Err(err) => return Err(err).context("read Wayland events"),
            }

            self.event_queue
                .dispatch_pending(&mut self.state)
                .context("dispatch Wayland events after poll")?;
            self.sync_outputs_cache();
            return Ok(());
        }
    }

    /// Sleep until `deadline`, continuously dispatching any Wayland events that arrive
    /// in the meantime (zero busy-spin).
    pub fn sleep_until(&mut self, deadline: Instant) -> Result<()> {
        while Instant::now() < deadline {
            self.wait_until(deadline)?;
        }
        Ok(())
    }

    fn flush_nonblocking(&self) -> Result<()> {
        match self.conn.flush() {
            Ok(()) => Ok(()),
            Err(WaylandError::Io(ref e)) if e.kind() == ErrorKind::WouldBlock => Ok(()),
            Err(err) => Err(err).context("flush Wayland connection"),
        }
    }

    fn sync_outputs_cache(&mut self) {
        self.outputs_cache = self.state.build_output_infos();
    }
}

// ============================================================================
// wayland-client Dispatch implementations
// ============================================================================

impl Dispatch<WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _data: &(),
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_registry::Event::Global {
                name,
                interface,
                version,
            } => match interface.as_str() {
                "wl_compositor" => {
                    let v = version.min(4);
                    state.compositor = Some(registry.bind::<WlCompositor, _, _>(name, v, qh, ()));
                    state.compositor_version = v;
                }
                "wl_shm" => {
                    state.shm = Some(registry.bind::<WlShm, _, _>(name, version.min(1), qh, ()));
                }
                "wl_seat" => {
                    let v = version.clamp(1, 9);
                    let seat = registry.bind::<WlSeat, _, _>(name, v, qh, name);
                    state.seat_version = state.seat_version.max(v);
                    state.seats.insert(
                        name,
                        BoundSeat {
                            seat,
                            pointer: None,
                        },
                    );
                }
                "wl_output" => {
                    let v = version.min(4);
                    let wl_output = registry.bind::<WlOutput, _, _>(name, v, qh, name);
                    let xdg_output = state
                        .xdg_output_mgr
                        .as_ref()
                        .map(|m| m.get_xdg_output(&wl_output, qh, name));
                    let output_power = state
                        .output_power_mgr
                        .as_ref()
                        .map(|m| m.get_output_power(&wl_output, qh, name));
                    state.bound_outputs.insert(
                        name,
                        BoundOutput {
                            global_name: name,
                            wl_output,
                            xdg_output,
                            output_power,
                            name: String::new(),
                            description: String::new(),
                            x: 0,
                            y: 0,
                            logical_width: 0,
                            logical_height: 0,
                            mode_width: 0,
                            mode_height: 0,
                            scale: 1,
                            dpms_on: true,
                        },
                    );
                    state.bound_output_order.push(name);
                }
                "zwlr_layer_shell_v1" => {
                    let v = version.min(4);
                    state.layer_shell =
                        Some(registry.bind::<ZwlrLayerShellV1, _, _>(name, v, qh, ()));
                    state.layer_shell_version = v;
                }
                "zwp_linux_dmabuf_v1" => {
                    // Bind up to v3 so compositor sends direct `modifier` events and supports
                    // `create_immed` (v2+) without v4 feedback-table protocol restrictions.
                    let v = version.min(3);
                    state.dmabuf = Some(registry.bind::<ZwpLinuxDmabufV1, _, _>(name, v, qh, ()));
                    state.dmabuf_version = v;
                }
                "wp_viewporter" => {
                    state.viewporter =
                        Some(registry.bind::<WpViewporter, _, _>(name, version.min(1), qh, ()));
                }
                "zxdg_output_manager_v1" => {
                    state.xdg_output_mgr = Some(registry.bind::<ZxdgOutputManagerV1, _, _>(
                        name,
                        version.min(3),
                        qh,
                        (),
                    ));
                }
                "zwlr_output_power_manager_v1" => {
                    state.output_power_mgr =
                        Some(registry.bind::<ZwlrOutputPowerManagerV1, _, _>(
                            name,
                            version.min(1),
                            qh,
                            (),
                        ));
                }
                _ => {}
            },
            wl_registry::Event::GlobalRemove { name } => {
                if let Some(removed) = state.bound_outputs.remove(&name) {
                    if let Some(p) = removed.output_power {
                        p.destroy();
                    }
                    if let Some(x) = removed.xdg_output {
                        x.destroy();
                    }
                    if removed.wl_output.version() >= 3 {
                        removed.wl_output.release();
                    }
                    state.bound_output_order.retain(|&id| id != name);
                }
                if state.seats.remove(&name).is_some()
                    && state.seats.values().all(|s| s.pointer.is_none())
                {
                    if let Some((output_idx, _, _)) = state.hovered_pointer.take() {
                        state
                            .pointer_events
                            .push(WaylandPointerEvent::Leave { output_idx });
                    }
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlCompositor, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlCompositor,
        _event: <WlCompositor as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlRegion, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlRegion,
        _event: <WlRegion as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShm, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlShm,
        _event: wl_shm::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlShmPool, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlShmPool,
        _event: <WlShmPool as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSurface, usize> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WlSurface,
        _event: wl_surface::Event,
        _data: &usize,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WlSeat, u32> for WaylandState {
    fn event(
        state: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        &global_name: &u32,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities { capabilities } = event {
            if let WEnum::Value(caps) = capabilities {
                let has_ptr = caps.contains(wl_seat::Capability::Pointer);
                if let Some(bound) = state.seats.get_mut(&global_name) {
                    if has_ptr {
                        if bound.pointer.is_none() {
                            bound.pointer = Some(seat.get_pointer(qh, global_name));
                            debug!(seat = global_name, "bound wl_pointer on seat");
                        }
                    } else if let Some(ptr) = bound.pointer.take() {
                        if ptr.version() >= 3 {
                            ptr.release();
                        }
                        if state.seats.values().all(|s| s.pointer.is_none()) {
                            if let Some((output_idx, _, _)) = state.hovered_pointer.take() {
                                state
                                    .pointer_events
                                    .push(WaylandPointerEvent::Leave { output_idx });
                            }
                        }
                    }
                }
            }
        }
    }
}

impl Dispatch<WlPointer, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _pointer: &WlPointer,
        event: wl_pointer::Event,
        _global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter {
                surface,
                surface_x,
                surface_y,
                ..
            } => {
                if let Some(output_idx) = state.find_surface_index(&surface) {
                    state.hovered_pointer = Some((output_idx, surface_x, surface_y));
                    state.pointer_events.push(WaylandPointerEvent::Enter {
                        output_idx,
                        x: surface_x,
                        y: surface_y,
                    });
                }
            }
            wl_pointer::Event::Leave { surface, .. } => {
                let output_idx = state
                    .find_surface_index(&surface)
                    .or_else(|| state.hovered_pointer.map(|(idx, _, _)| idx));
                if let Some(output_idx) = output_idx {
                    if state
                        .hovered_pointer
                        .is_some_and(|(idx, _, _)| idx == output_idx)
                    {
                        state.hovered_pointer = None;
                    }
                    state
                        .pointer_events
                        .push(WaylandPointerEvent::Leave { output_idx });
                }
            }
            wl_pointer::Event::Motion {
                surface_x,
                surface_y,
                ..
            } => {
                if let Some((output_idx, ref mut lx, ref mut ly)) = state.hovered_pointer {
                    *lx = surface_x;
                    *ly = surface_y;
                    state.pointer_events.push(WaylandPointerEvent::Motion {
                        output_idx,
                        x: surface_x,
                        y: surface_y,
                    });
                }
            }
            wl_pointer::Event::Button {
                button,
                state: btn_state,
                ..
            } => {
                if let Some((output_idx, x, y)) = state.hovered_pointer {
                    let pressed = matches!(btn_state, WEnum::Value(wl_pointer::ButtonState::Pressed));
                    state.pointer_events.push(WaylandPointerEvent::Button {
                        output_idx,
                        button,
                        pressed,
                        x,
                        y,
                    });
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlCallback, usize> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &WlCallback,
        event: wl_callback::Event,
        &output_idx: &usize,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_callback::Event::Done { .. } = event {
            if let Some(out) = state.surfaces.get_mut(output_idx) {
                if out
                    .frame_callback
                    .as_ref()
                    .is_some_and(|cb| cb.id() == proxy.id())
                {
                    out.frame_callback = None;
                }
                out.frame_ready = true;
            }
        }
    }
}

impl Dispatch<WlBuffer, BufferTag> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &WlBuffer,
        event: wl_buffer::Event,
        &tag: &BufferTag,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            match tag {
                BufferTag::DmaBuf { output_idx } => {
                    if let Some(out) = state.surfaces.get_mut(output_idx) {
                        if let Some(pos) =
                            out.inflight_dmabufs.iter().position(|b| b.id() == proxy.id())
                        {
                            let buf = out.inflight_dmabufs.remove(pos);
                            buf.destroy();
                        } else {
                            proxy.destroy();
                        }
                    } else {
                        proxy.destroy();
                    }
                }
                BufferTag::Shm {
                    output_idx,
                    slot_idx,
                } => {
                    if let Some(out) = state.surfaces.get_mut(output_idx) {
                        out.shm_ring.mark_released(slot_idx);
                    }
                }
            }
        }
    }
}

impl Dispatch<WlOutput, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &WlOutput,
        event: wl_output::Event,
        &global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(out) = state.bound_outputs.get_mut(&global_name) else {
            return;
        };
        match event {
            wl_output::Event::Mode {
                flags,
                width,
                height,
                ..
            } => {
                if let WEnum::Value(mode_flags) = flags {
                    if mode_flags.contains(wl_output::Mode::Current) {
                        out.mode_width = width.max(0) as u32;
                        out.mode_height = height.max(0) as u32;
                    }
                }
            }
            wl_output::Event::Scale { factor } => {
                let s = factor.max(1);
                out.scale = s;
                // Update any existing surface bound to this output.
                for surf in &mut state.surfaces {
                    if surf.output_global_name == global_name && surf.scale != s {
                        surf.scale = s;
                        if surf.mode == SurfaceMode::EglScene && state.compositor_version >= 3 {
                            surf.wl_surface.set_buffer_scale(s);
                            if let Some(ref egl) = surf.egl_surface {
                                let pw = surf.width.saturating_mul(s as u32).max(1) as i32;
                                let ph = surf.height.saturating_mul(s as u32).max(1) as i32;
                                egl.resize(pw, ph, 0, 0);
                            }
                        }
                    }
                }
            }
            wl_output::Event::Name { name } => {
                if out.name.is_empty() {
                    out.name = name;
                }
            }
            wl_output::Event::Description { description } => {
                if out.description.is_empty() {
                    out.description = description;
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<ZxdgOutputManagerV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZxdgOutputManagerV1,
        _event: <ZxdgOutputManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZxdgOutputV1, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZxdgOutputV1,
        event: zxdg_output_v1::Event,
        &global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(out) = state.bound_outputs.get_mut(&global_name) else {
            return;
        };
        match event {
            zxdg_output_v1::Event::Name { name } => {
                out.name = name;
            }
            zxdg_output_v1::Event::Description { description } => {
                out.description = description;
            }
            zxdg_output_v1::Event::LogicalPosition { x, y } => {
                out.x = x;
                out.y = y;
                for surf in &mut state.surfaces {
                    if surf.output_global_name == global_name {
                        surf.x = x;
                        surf.y = y;
                    }
                }
            }
            zxdg_output_v1::Event::LogicalSize { width, height } => {
                out.logical_width = width.max(0) as u32;
                out.logical_height = height.max(0) as u32;
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwlrLayerShellV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrLayerShellV1,
        _event: <ZwlrLayerShellV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, usize> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        &output_idx: &usize,
        _conn: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_layer_surface_v1::Event::Configure {
                serial,
                width,
                height,
            } => {
                proxy.ack_configure(serial);

                let mut opaque_update: Option<(WlSurface, u32, u32)> = None;

                if let Some(out) = state.surfaces.get_mut(output_idx) {
                    if width > 0 {
                        out.width = width;
                    }
                    if height > 0 {
                        out.height = height;
                    }
                    out.configured = true;

                    let phys_w = out.width.saturating_mul(out.scale.max(1) as u32).max(1) as i32;
                    let phys_h = out.height.saturating_mul(out.scale.max(1) as u32).max(1) as i32;

                    if out.mode == SurfaceMode::EglScene {
                        if let Some(ref egl) = out.egl_surface {
                            let (cur_w, cur_h) = egl.get_size();
                            if cur_w != phys_w || cur_h != phys_h {
                                egl.resize(phys_w, phys_h, 0, 0);
                            }
                        } else {
                            match WlEglSurface::new(out.wl_surface.id(), phys_w, phys_h) {
                                Ok(egl) => {
                                    out.egl_surface = Some(egl);
                                }
                                Err(err) => {
                                    warn!(
                                        output = %out.name,
                                        error = ?err,
                                        "failed to create WlEglSurface on configure"
                                    );
                                }
                            }
                        }
                    }

                    if out.scaling != ScalingMode::Fit {
                        opaque_update = Some((out.wl_surface.clone(), out.width, out.height));
                    }

                    trace!(
                        output = %out.name,
                        width = out.width,
                        height = out.height,
                        scale = out.scale,
                        "layer surface configured"
                    );
                }

                if let Some((surf, w, h)) = opaque_update {
                    state.set_opaque_full_region(&surf, w, h, qh);
                }
            }
            zwlr_layer_surface_v1::Event::Closed => {
                if let Some(out) = state.surfaces.get_mut(output_idx) {
                    warn!(output = %out.name, "layer surface closed by compositor");
                    out.closed = true;
                }
                if state
                    .hovered_pointer
                    .is_some_and(|(idx, _, _)| idx == output_idx)
                {
                    state.hovered_pointer = None;
                    state
                        .pointer_events
                        .push(WaylandPointerEvent::Leave { output_idx });
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwpLinuxDmabufV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZwpLinuxDmabufV1,
        event: zwp_linux_dmabuf_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_linux_dmabuf_v1::Event::Format { format } => {
                state.dmabuf_fourccs.insert(format);
            }
            zwp_linux_dmabuf_v1::Event::Modifier {
                format,
                modifier_hi,
                modifier_lo,
            } => {
                let modifier = ((modifier_hi as u64) << 32) | (modifier_lo as u64);
                state.dmabuf_fourccs.insert(format);
                state.dmabuf_formats.insert((format, modifier));
            }
            _ => {}
        }
    }
}

impl Dispatch<WlBuffer, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        proxy: &WlBuffer,
        event: wl_buffer::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        if let wl_buffer::Event::Release = event {
            proxy.destroy();
        }
    }
}

impl Dispatch<ZwpLinuxBufferParamsV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        proxy: &ZwpLinuxBufferParamsV1,
        event: zwp_linux_buffer_params_v1::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        match event {
            zwp_linux_buffer_params_v1::Event::Created { buffer } => {
                state.probe_result = Some(true);
                state.probe_buffer = Some(buffer);
                proxy.destroy();
            }
            zwp_linux_buffer_params_v1::Event::Failed => {
                state.probe_result = Some(false);
                warn!("compositor reported zwp_linux_buffer_params_v1::Failed");
                proxy.destroy();
            }
            _ => {}
        }
    }

    event_created_child!(WaylandState, ZwpLinuxBufferParamsV1, [
        zwp_linux_buffer_params_v1::EVT_CREATED_OPCODE => (WlBuffer, ()),
    ]);
}

impl Dispatch<WpViewporter, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewporter,
        _event: <WpViewporter as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<WpViewport, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &WpViewport,
        _event: <WpViewport as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrOutputPowerManagerV1, ()> for WaylandState {
    fn event(
        _state: &mut Self,
        _proxy: &ZwlrOutputPowerManagerV1,
        _event: <ZwlrOutputPowerManagerV1 as Proxy>::Event,
        _data: &(),
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ZwlrOutputPowerV1, u32> for WaylandState {
    fn event(
        state: &mut Self,
        _proxy: &ZwlrOutputPowerV1,
        event: zwlr_output_power_v1::Event,
        &global_name: &u32,
        _conn: &Connection,
        _qh: &QueueHandle<Self>,
    ) {
        let Some(out) = state.bound_outputs.get_mut(&global_name) else {
            return;
        };
        match event {
            zwlr_output_power_v1::Event::Mode { mode } => {
                if let WEnum::Value(m) = mode {
                    out.dpms_on = matches!(m, zwlr_output_power_v1::Mode::On);
                    debug!(output = %out.name, dpms_on = out.dpms_on, "output power state changed");
                }
            }
            zwlr_output_power_v1::Event::Failed => {
                debug!(output = %out.name, "zwlr_output_power_v1 failed for output");
            }
            _ => {}
        }
    }
}
