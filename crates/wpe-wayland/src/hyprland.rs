use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ahash::AHashMap;
use anyhow::{Context, Result};
use serde_json::Value;
use tracing::{debug, trace, warn};

use crate::wake::Waker;

/// Default minimum interval between `cursorpos` IPC polls (~30 Hz).
pub const DEFAULT_CURSOR_POLL_INTERVAL: Duration = Duration::from_millis(33);

const SOCKET_IO_TIMEOUT: Duration = Duration::from_millis(400);

/// Per-monitor state tracked via Hyprland IPC.
#[derive(Debug, Clone, PartialEq)]
pub struct MonitorHyprState {
    pub id: i64,
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    /// Hyprland monitor transform (`0..=7`; odd values swap logical width/height).
    pub transform: i32,
    pub active_workspace_id: i64,
    pub active_workspace_name: String,
    pub special_workspace_id: Option<i64>,
    pub special_workspace_name: Option<String>,
    /// True ONLY when a mapped, visible client with true fullscreen (`fullscreen == 2` / bit 1)
    /// is covering this monitor's active (or open special) workspace.
    pub has_true_fullscreen: bool,
    /// Monitor DPMS power state reported by Hyprland (`dpmsStatus`).
    pub dpms_on: bool,
}

impl MonitorHyprState {
    /// Effective logical dimensions `(width, height)` in Hyprland's global cursor coordinate space,
    /// accounting for fractional `scale` and 90°/270° `transform` rotation.
    pub fn logical_size(&self) -> (f32, f32) {
        let scale = if self.scale.is_finite() && self.scale > 0.01 {
            self.scale
        } else {
            1.0
        };
        let (pw, ph) = if (self.transform & 1) != 0 {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        };
        (pw as f32 / scale, ph as f32 / scale)
    }

    /// Strict half-open containment `[x, x + logical_w) x [y, y + logical_h)` in global cursor space.
    pub fn contains_cursor(&self, cursor: (f32, f32)) -> bool {
        let (lw, lh) = self.logical_size();
        if lw <= 0.0 || lh <= 0.0 {
            return false;
        }
        let x0 = self.x as f32;
        let y0 = self.y as f32;
        cursor.0 >= x0 && cursor.0 < x0 + lw && cursor.1 >= y0 && cursor.1 < y0 + lh
    }

    /// Inclusive containment `[x, x + logical_w] x [y, y + logical_h]` (fallback for far edges).
    pub fn contains_cursor_inclusive(&self, cursor: (f32, f32)) -> bool {
        let (lw, lh) = self.logical_size();
        if lw <= 0.0 || lh <= 0.0 {
            return false;
        }
        let x0 = self.x as f32;
        let y0 = self.y as f32;
        cursor.0 >= x0 && cursor.0 <= x0 + lw && cursor.1 >= y0 && cursor.1 <= y0 + lh
    }

    /// Map global compositor cursor coordinates to `[0.0, 1.0]` top-down normalized coordinates
    /// relative to this monitor's logical rectangle.
    pub fn normalized_cursor(&self, cursor: (f32, f32)) -> (f32, f32) {
        let (lw, lh) = self.logical_size();
        HyprlandTracker::normalized_cursor_for_rect_f32(cursor, self.x as f32, self.y as f32, lw, lh)
    }
}

#[derive(Debug, Default)]
struct SharedHyprState {
    monitors: AHashMap<String, MonitorHyprState>,
    active_workspace_id: Option<i64>,
}

#[derive(Debug)]
struct CursorCache {
    pos: (f32, f32),
    last_poll: Option<Instant>,
}

/// Zero-subprocess Hyprland IPC occlusion, DPMS, and cursor tracker.
///
/// Connects directly over Unix domain sockets to:
/// - `$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket.sock` (on-demand queries)
/// - `$XDG_RUNTIME_DIR/hypr/$HYPRLAND_INSTANCE_SIGNATURE/.socket2.sock` (event stream)
///
/// Falls back gracefully when not running under Hyprland (`occluded = false`, `dpms_on = true`).
pub struct HyprlandTracker {
    available: bool,
    cmd_socket: Option<PathBuf>,
    fullscreen_pause: Arc<AtomicBool>,
    state: Arc<RwLock<SharedHyprState>>,
    cursor: Mutex<CursorCache>,
    stop_flag: Arc<AtomicBool>,
    stop_waker: Option<Waker>,
    listener_thread: Option<JoinHandle<()>>,
}

impl HyprlandTracker {
    /// Discover Hyprland IPC sockets from environment variables, perform an initial
    /// state query, and spawn a low-overhead background listener on `.socket2.sock`.
    ///
    /// Never fails when Hyprland is absent — simply enters graceful fallback mode.
    /// `on_change` is woken whenever the tracked state changes.
    pub fn connect(fullscreen_pause: bool, on_change: Waker) -> Self {
        let fullscreen_flag = Arc::new(AtomicBool::new(fullscreen_pause));
        let state = Arc::new(RwLock::new(SharedHyprState::default()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let cursor = Mutex::new(CursorCache {
            pos: (0.0, 0.0),
            last_poll: None,
        });

        let Some((cmd_sock, event_sock)) = resolve_hyprland_sockets() else {
            debug!("Hyprland IPC sockets not found; occlusion tracker running in fallback mode");
            return Self {
                available: false,
                cmd_socket: None,
                fullscreen_pause: fullscreen_flag,
                state,
                cursor,
                stop_flag,
                stop_waker: None,
                listener_thread: None,
            };
        };

        if let Err(err) = refresh_state_from_socket(&cmd_sock, &state) {
            warn!(error = %err, "initial Hyprland IPC query failed; continuing with fallback state");
        }

        // Seed initial cursor position once (best-effort).
        if let Ok(raw) = query_socket(&cmd_sock, "cursorpos") {
            if let Some(pos) = parse_cursor_pos(&raw) {
                if let Ok(mut guard) = cursor.lock() {
                    guard.pos = pos;
                    guard.last_poll = Some(Instant::now());
                }
            }
        }

        let thread_cmd = cmd_sock.clone();
        let thread_event = event_sock;
        let thread_state = Arc::clone(&state);
        let thread_stop = Arc::clone(&stop_flag);

        let stop_waker = Waker::new().ok();
        let listener_thread = stop_waker.clone().and_then(|stop_waker| {
            thread::Builder::new()
                .name("wpe-hypr-ipc".to_string())
                .spawn(move || {
                    run_socket2_listener(thread_cmd, thread_event, thread_state, thread_stop, stop_waker, on_change);
                })
                .ok()
        });

        Self {
            available: true,
            cmd_socket: Some(cmd_sock),
            fullscreen_pause: fullscreen_flag,
            state,
            cursor,
            stop_flag,
            stop_waker,
            listener_thread,
        }
    }

    /// Returns `true` if Hyprland IPC sockets were detected and connected.
    pub fn is_available(&self) -> bool {
        self.available
    }

    /// Enable or disable fullscreen-based occlusion reporting at runtime.
    pub fn set_fullscreen_pause(&self, enabled: bool) {
        self.fullscreen_pause.store(enabled, Ordering::Relaxed);
    }

    /// Returns `true` ONLY when `fullscreen_pause` is enabled, Hyprland is available,
    /// and the specified monitor's active workspace currently has a genuinely fullscreen
    /// window (`fullscreen == 2`).
    pub fn is_occluded(&self, output_name: &str) -> bool {
        if !self.available || !self.fullscreen_pause.load(Ordering::Relaxed) {
            return false;
        }
        self.state
            .read()
            .ok()
            .and_then(|s| s.monitors.get(output_name).map(|m| m.has_true_fullscreen))
            .unwrap_or(false)
    }

    /// Returns whether the monitor has a true fullscreen window regardless of `fullscreen_pause`.
    pub fn has_true_fullscreen(&self, output_name: &str) -> bool {
        if !self.available {
            return false;
        }
        self.state
            .read()
            .ok()
            .and_then(|s| s.monitors.get(output_name).map(|m| m.has_true_fullscreen))
            .unwrap_or(false)
    }

    /// Returns monitor DPMS power status from Hyprland (`true` if unknown or not on Hyprland).
    pub fn is_dpms_on(&self, output_name: &str) -> bool {
        if !self.available {
            return true;
        }
        self.state
            .read()
            .ok()
            .and_then(|s| s.monitors.get(output_name).map(|m| m.dpms_on))
            .unwrap_or(true)
    }

    /// Snapshot of tracked Hyprland metadata for a single output.
    pub fn monitor_state(&self, output_name: &str) -> Option<MonitorHyprState> {
        self.state
            .read()
            .ok()
            .and_then(|s| s.monitors.get(output_name).cloned())
    }

    /// Snapshot of all tracked monitors.
    pub fn all_monitors(&self) -> Vec<MonitorHyprState> {
        self.state
            .read()
            .ok()
            .map(|s| s.monitors.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Last queried active workspace ID (if available).
    pub fn active_workspace_id(&self) -> Option<i64> {
        self.state.read().ok().and_then(|s| s.active_workspace_id)
    }

    /// Force an immediate synchronous refresh of monitor/client/workspace state.
    pub fn refresh_now(&self) -> Result<()> {
        let Some(ref cmd_sock) = self.cmd_socket else {
            return Ok(());
        };
        refresh_state_from_socket(cmd_sock, &self.state).map(|_| ())
    }

    /// Return the last cached cursor position without performing socket I/O.
    pub fn cursor_pos(&self) -> (f32, f32) {
        self.cursor
            .lock()
            .map(|c| c.pos)
            .unwrap_or((0.0, 0.0))
    }

    /// Poll cursor position directly over `.socket.sock` (`cursorpos`) at most once
    /// every [`DEFAULT_CURSOR_POLL_INTERVAL`] (~30 Hz).
    pub fn poll_cursor_pos(&self) -> (f32, f32) {
        self.poll_cursor_pos_with_interval(DEFAULT_CURSOR_POLL_INTERVAL)
    }

    /// Poll cursor position directly over `.socket.sock` (`cursorpos`) with a custom rate limit.
    pub fn poll_cursor_pos_with_interval(&self, min_interval: Duration) -> (f32, f32) {
        let Some(ref cmd_sock) = self.cmd_socket else {
            return (0.0, 0.0);
        };

        let now = Instant::now();
        {
            if let Ok(guard) = self.cursor.lock() {
                if let Some(last) = guard.last_poll {
                    if now.duration_since(last) < min_interval {
                        return guard.pos;
                    }
                }
            }
        }

        let queried = query_socket(cmd_sock, "cursorpos")
            .ok()
            .and_then(|raw| parse_cursor_pos(&raw));

        if let Ok(mut guard) = self.cursor.lock() {
            guard.last_poll = Some(now);
            if let Some(pos) = queried {
                guard.pos = pos;
            }
            guard.pos
        } else {
            queried.unwrap_or((0.0, 0.0))
        }
    }

    /// Find the Hyprland monitor whose logical rectangle contains `cursor`.
    ///
    /// Uses strict half-open bounds `[x, x + logical_w) x [y, y + logical_h)` first so shared
    /// monitor edges (e.g. `x = 2560` between `DP-2` and `HDMI-A-2`) resolve unambiguously to the
    /// right/bottom monitor, then falls back to inclusive bounds for outer desktop edges.
    pub fn monitor_at_cursor(&self, cursor: (f32, f32)) -> Option<MonitorHyprState> {
        let guard = self.state.read().ok()?;
        guard
            .monitors
            .values()
            .find(|m| m.contains_cursor(cursor))
            .or_else(|| {
                guard
                    .monitors
                    .values()
                    .find(|m| m.contains_cursor_inclusive(cursor))
            })
            .cloned()
    }

    /// Map global compositor cursor coordinates to `[0.0, 1.0]` normalized coordinates
    /// relative to the named monitor's logical rectangle (accounting for scale & rotation).
    pub fn normalized_cursor_for_monitor(
        &self,
        output_name: &str,
        cursor: (f32, f32),
    ) -> Option<(f32, f32)> {
        let mon = self.monitor_state(output_name)?;
        Some(mon.normalized_cursor(cursor))
    }

    /// Map global compositor cursor coordinates to `[0.0, 1.0]` normalized coordinates
    /// relative to a floating-point logical monitor rectangle.
    pub fn normalized_cursor_for_rect_f32(
        cursor: (f32, f32),
        mon_x: f32,
        mon_y: f32,
        mon_w: f32,
        mon_h: f32,
    ) -> (f32, f32) {
        if !mon_w.is_finite() || !mon_h.is_finite() || mon_w <= 0.0 || mon_h <= 0.0 {
            return (0.5, 0.5);
        }
        let u = ((cursor.0 - mon_x) / mon_w).clamp(0.0, 1.0);
        let v = ((cursor.1 - mon_y) / mon_h).clamp(0.0, 1.0);
        (u, v)
    }

    /// Map global compositor cursor coordinates to `[0.0, 1.0]` normalized coordinates
    /// relative to a monitor's logical rectangle.
    pub fn normalized_cursor_for_rect(
        cursor: (f32, f32),
        mon_x: i32,
        mon_y: i32,
        mon_w: u32,
        mon_h: u32,
    ) -> (f32, f32) {
        Self::normalized_cursor_for_rect_f32(
            cursor,
            mon_x as f32,
            mon_y as f32,
            mon_w as f32,
            mon_h as f32,
        )
    }
}

impl Drop for HyprlandTracker {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(waker) = &self.stop_waker {
            waker.wake();
        }
        if let Some(handle) = self.listener_thread.take() {
            let _ = handle.join();
        }
    }
}

/// Resolve Hyprland `.socket.sock` and `.socket2.sock` paths from the current environment.
pub fn resolve_hyprland_sockets() -> Option<(PathBuf, PathBuf)> {
    let sig = std::env::var("HYPRLAND_INSTANCE_SIGNATURE").ok()?;
    if sig.is_empty() {
        return None;
    }

    if let Ok(runtime_dir) = std::env::var("XDG_RUNTIME_DIR") {
        let base = PathBuf::from(runtime_dir).join("hypr").join(&sig);
        let s1 = base.join(".socket.sock");
        let s2 = base.join(".socket2.sock");
        if s1.exists() {
            return Some((s1, s2));
        }
    }

    // Legacy Hyprland fallback path
    let legacy = PathBuf::from("/tmp/hypr").join(&sig);
    let s1 = legacy.join(".socket.sock");
    let s2 = legacy.join(".socket2.sock");
    if s1.exists() {
        return Some((s1, s2));
    }

    None
}

/// Send a single IPC command directly over Hyprland's `.socket.sock` without spawning `hyprctl`.
pub fn query_socket(socket_path: &Path, command: &str) -> Result<String> {
    let mut stream = UnixStream::connect(socket_path)
        .with_context(|| format!("connect to Hyprland socket {}", socket_path.display()))?;
    let _ = stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT));

    stream
        .write_all(command.as_bytes())
        .with_context(|| format!("write Hyprland IPC command `{command}`"))?;

    let mut out = String::with_capacity(4096);
    stream
        .read_to_string(&mut out)
        .with_context(|| format!("read Hyprland IPC response for `{command}`"))?;
    Ok(out)
}

fn refresh_state_from_socket(
    cmd_sock: &Path,
    shared: &Arc<RwLock<SharedHyprState>>,
) -> Result<bool> {
    let monitors_json = query_socket(cmd_sock, "j/monitors")?;
    let clients_json = query_socket(cmd_sock, "j/clients")?;
    let active_ws_id = query_socket(cmd_sock, "j/activeworkspace")
        .ok()
        .and_then(|raw| parse_active_workspace_id(&raw));

    let monitors = parse_monitors_and_clients_json(&monitors_json, &clients_json)?;

    let mut changed = false;
    if let Ok(mut guard) = shared.write() {
        changed = guard.monitors != monitors;
        guard.monitors = monitors;
        guard.active_workspace_id = active_ws_id;
    }
    Ok(changed)
}

fn run_socket2_listener(
    cmd_sock: PathBuf,
    event_sock: PathBuf,
    state: Arc<RwLock<SharedHyprState>>,
    stop: Arc<AtomicBool>,
    stop_waker: Waker,
    on_change: Waker,
) {
    let mut read_buf = [0u8; 4096];
    let mut pending = String::new();

    while !stop.load(Ordering::Acquire) {
        let stream = match UnixStream::connect(&event_sock) {
            Ok(s) => s,
            Err(err) => {
                trace!(error = %err, "Hyprland .socket2.sock connect failed; retrying");
                thread::sleep(Duration::from_millis(250));
                continue;
            }
        };

        if stream.set_nonblocking(true).is_err() {
            thread::sleep(Duration::from_millis(250));
            continue;
        }
        let fd = stream.as_raw_fd();
        pending.clear();
        // catch up on what happened before the event stream was connected
        if let Ok(true) = refresh_state_from_socket(&cmd_sock, &state) {
            on_change.wake();
        }

        while !stop.load(Ordering::Acquire) {
            let mut fds = [
                libc::pollfd { fd, events: libc::POLLIN, revents: 0 },
                libc::pollfd { fd: stop_waker.fd(), events: libc::POLLIN, revents: 0 },
            ];

            let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, -1) };
            let pfd = fds[0];
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == ErrorKind::Interrupted {
                    continue;
                }
                break;
            }
            if (pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0 {
                break;
            }
            if (pfd.revents & libc::POLLIN) == 0 {
                continue;
            }

            let mut need_refresh = false;
            let mut disconnected = false;
            loop {
                match (&stream).read(&mut read_buf) {
                    Ok(0) => {
                        disconnected = true;
                        break;
                    }
                    Ok(n) => {
                        pending.push_str(&String::from_utf8_lossy(&read_buf[..n]));
                        while let Some(nl) = pending.find('\n') {
                            let line = pending[..nl].trim();
                            if is_relevant_socket2_event(line) {
                                need_refresh = true;
                            }
                            pending.drain(..=nl);
                        }
                        // Guard against malformed lines without newlines growing unbounded.
                        if pending.len() > 64 * 1024 {
                            pending.clear();
                        }
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(_) => {
                        disconnected = true;
                        break;
                    }
                }
            }

            if need_refresh {
                match refresh_state_from_socket(&cmd_sock, &state) {
                    Ok(true) => on_change.wake(),
                    Ok(false) => {}
                    Err(err) => trace!(error = %err, "Hyprland state refresh after socket2 event failed"),
                }
            }

            if disconnected {
                break;
            }
        }

        if !stop.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(200));
        }
    }
}

/// Returns `true` if a Hyprland `.socket2.sock` event line can affect monitor occlusion,
/// active workspaces, monitor geometry, or DPMS state.
pub fn is_relevant_socket2_event(line: &str) -> bool {
    let Some((event, _)) = line.split_once(">>") else {
        return false;
    };
    matches!(
        event,
        "fullscreen"
            | "workspace"
            | "workspacev2"
            | "focusedmon"
            | "focusedmonv2"
            | "activespecial"
            | "activespecialv2"
            | "openwindow"
            | "closewindow"
            | "movewindow"
            | "movewindowv2"
            | "changefloatingmode"
            | "monitoradded"
            | "monitoraddedv2"
            | "monitorremoved"
            | "monitorremovedv2"
            | "dpms"
            | "configreloaded"
    )
}

/// Parse Hyprland's `cursorpos` response (e.g. `"716, 1023"` or `"716,1023\n"`).
pub fn parse_cursor_pos(raw: &str) -> Option<(f32, f32)> {
    let trimmed = raw.trim();
    let (xs, ys) = trimmed.split_once(',')?;
    let x = xs.trim().parse::<f32>().ok()?;
    let y = ys.trim().parse::<f32>().ok()?;
    if x.is_finite() && y.is_finite() {
        Some((x, y))
    } else {
        None
    }
}

/// Parse the workspace ID from Hyprland's `j/activeworkspace` JSON response.
pub fn parse_active_workspace_id(raw: &str) -> Option<i64> {
    let val: Value = serde_json::from_str(raw).ok()?;
    val.get("id")?.as_i64()
}

/// Check whether a Hyprland client JSON entry is in genuine fullscreen mode (`fullscreen == 2`,
/// NOT merely maximized `fullscreen == 1`, tiled, or floating `fullscreen == 0`).
fn client_is_true_fullscreen(client: &Value) -> bool {
    let mapped = client
        .get("mapped")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let hidden = client
        .get("hidden")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if !mapped || hidden {
        return false;
    }

    match client.get("fullscreen") {
        // Hyprland >= 0.42: integer enum / bitmask
        // 0 = none, 1 = maximized, 2 = fullscreen, 3 = fullscreen + maximized
        Some(Value::Number(n)) => {
            let mode = n.as_i64().unwrap_or(0);
            (mode & 2) != 0
        }
        // Legacy Hyprland < 0.42: bool `fullscreen` + int `fullscreenMode` (0 = full, 1 = max)
        Some(Value::Bool(true)) => {
            let legacy_mode = client
                .get("fullscreenMode")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            legacy_mode == 0
        }
        _ => false,
    }
}

/// Parse Hyprland `j/monitors` and `j/clients` JSON payloads into per-monitor occlusion & DPMS state.
pub fn parse_monitors_and_clients_json(
    monitors_json: &str,
    clients_json: &str,
) -> Result<AHashMap<String, MonitorHyprState>> {
    let monitors_val: Value =
        serde_json::from_str(monitors_json).context("parse Hyprland j/monitors JSON")?;
    let clients_val: Value =
        serde_json::from_str(clients_json).context("parse Hyprland j/clients JSON")?;

    let mut monitors = AHashMap::new();

    if let Some(arr) = monitors_val.as_array() {
        for m in arr {
            let Some(name) = m.get("name").and_then(Value::as_str) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }

            let id = m.get("id").and_then(Value::as_i64).unwrap_or(-1);
            let x = m.get("x").and_then(Value::as_i64).unwrap_or(0) as i32;
            let y = m.get("y").and_then(Value::as_i64).unwrap_or(0) as i32;
            let width = m.get("width").and_then(Value::as_u64).unwrap_or(0) as u32;
            let height = m.get("height").and_then(Value::as_u64).unwrap_or(0) as u32;
            let scale = m.get("scale").and_then(Value::as_f64).unwrap_or(1.0) as f32;
            let transform = m.get("transform").and_then(Value::as_i64).unwrap_or(0) as i32;
            let dpms_on = m
                .get("dpmsStatus")
                .and_then(Value::as_bool)
                .unwrap_or(true);

            let active_ws = m.get("activeWorkspace");
            let active_workspace_id = active_ws
                .and_then(|w| w.get("id"))
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let active_workspace_name = active_ws
                .and_then(|w| w.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();

            let special_ws = m.get("specialWorkspace");
            let special_name_raw = special_ws
                .and_then(|w| w.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let (special_workspace_id, special_workspace_name) = if !special_name_raw.is_empty() {
                (
                    special_ws.and_then(|w| w.get("id")).and_then(Value::as_i64),
                    Some(special_name_raw.to_string()),
                )
            } else {
                (None, None)
            };

            monitors.insert(
                name.to_string(),
                MonitorHyprState {
                    id,
                    name: name.to_string(),
                    x,
                    y,
                    width,
                    height,
                    scale,
                    transform,
                    active_workspace_id,
                    active_workspace_name,
                    special_workspace_id,
                    special_workspace_name,
                    has_true_fullscreen: false,
                    dpms_on,
                },
            );
        }
    }

    if let Some(clients) = clients_val.as_array() {
        for client in clients {
            if !client_is_true_fullscreen(client) {
                continue;
            }

            let ws = client.get("workspace");
            let ws_id = ws.and_then(|w| w.get("id")).and_then(Value::as_i64);
            let ws_name = ws.and_then(|w| w.get("name")).and_then(Value::as_str);
            let client_mon_id = client.get("monitor").and_then(Value::as_i64);

            for mon in monitors.values_mut() {
                // If client reports a monitor id, ensure it matches when monitor id is known.
                if let Some(cm) = client_mon_id {
                    if mon.id >= 0 && cm != mon.id {
                        continue;
                    }
                }

                let on_active_ws = match (ws_id, ws_name) {
                    (Some(cid), _) if mon.active_workspace_id != 0 => {
                        cid == mon.active_workspace_id
                    }
                    (_, Some(cname)) if !mon.active_workspace_name.is_empty() => {
                        cname == mon.active_workspace_name
                    }
                    _ => false,
                };

                let on_open_special_ws = match (ws_id, ws_name) {
                    (Some(cid), _) if mon.special_workspace_id.is_some() => {
                        mon.special_workspace_id == Some(cid)
                    }
                    (_, Some(cname)) if mon.special_workspace_name.is_some() => {
                        mon.special_workspace_name.as_deref() == Some(cname)
                    }
                    _ => false,
                };

                if on_active_ws || on_open_special_ws {
                    mon.has_true_fullscreen = true;
                }
            }
        }
    }

    Ok(monitors)
}
