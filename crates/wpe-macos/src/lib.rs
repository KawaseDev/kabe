#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{CStr, CString, c_char, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;
    use std::time::Duration;

    use anyhow::{Context, Result, bail};
    use wpe_core::ScalingMode;

    #[repr(C)]
    #[derive(Clone)]
    struct WpeMacDisplayInfoC {
        display_id: u32,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        physical_width: u32,
        physical_height: u32,
        backing_scale: f32,
        refresh_hz: f32,
        is_main: i32,
        name: [c_char; 128],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WpeMacPowerStateC {
        on_battery: i32,
        low_power_mode: i32,
        thermal_state: i32,
        display_asleep: i32,
        screen_locked: i32,
        screens_changed: i32,
        occlusion_dirty: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct WpeMacCursorStateC {
        display_id: u32,
        u: f32,
        v: f32,
        left_down: i32,
        valid: i32,
    }

    #[repr(C)]
    struct WpeMacWindowC {
        _private: [u8; 0],
    }

    #[repr(C)]
    struct WpeMacVideoPlayerC {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        fn wpe_mac_init() -> i32;
        fn wpe_mac_set_efficiency_qos();
        fn wpe_mac_pump_events(timeout_sec: f64);
        fn wpe_mac_get_displays(out_buf: *mut WpeMacDisplayInfoC, max_count: i32) -> i32;
        fn wpe_mac_get_power_state(out_state: *mut WpeMacPowerStateC, consume_flags: i32);
        fn wpe_mac_get_cursor(out_cursor: *mut WpeMacCursorStateC);
        fn wpe_mac_check_occluded_displays(
            display_ids: *const u32,
            out_occluded: *mut i32,
            count: i32,
        ) -> i32;

        fn wpe_mac_window_create(display_id: u32, layer_mode: i32) -> *mut WpeMacWindowC;
        fn wpe_mac_window_sync_frame(handle: *mut WpeMacWindowC) -> i32;
        fn wpe_mac_window_destroy(handle: *mut WpeMacWindowC);

        fn wpe_mac_iosurface_create(width: u32, height: u32) -> *mut c_void;
        fn wpe_mac_iosurface_release(surf_ptr: *mut c_void);
        fn wpe_mac_window_present_iosurface(
            handle: *mut WpeMacWindowC,
            surf_ptr: *mut c_void,
            scaling_mode: i32,
        );

        fn wpe_mac_video_player_create(
            path: *const c_char,
            muted: i32,
            volume: f32,
            err_buf: *mut c_char,
            err_cap: usize,
        ) -> *mut WpeMacVideoPlayerC;
        fn wpe_mac_window_attach_video_player(
            win: *mut WpeMacWindowC,
            player: *mut WpeMacVideoPlayerC,
            scaling_mode: i32,
        ) -> i32;
        fn wpe_mac_video_player_set_playing(player: *mut WpeMacVideoPlayerC, playing: i32);
        fn wpe_mac_video_player_set_audio(
            player: *mut WpeMacVideoPlayerC,
            muted: i32,
            volume: f32,
        );
        fn wpe_mac_video_player_destroy(player: *mut WpeMacVideoPlayerC);
    }

    #[derive(Debug, Clone)]
    pub struct DisplayInfo {
        pub display_id: u32,
        pub index: usize,
        pub name: String,
        pub x: i32,
        pub y: i32,
        pub width: u32,
        pub height: u32,
        pub physical_width: u32,
        pub physical_height: u32,
        pub backing_scale: f32,
        pub refresh_hz: f32,
        pub is_main: bool,
    }

    impl DisplayInfo {
        /// Check whether a CLI `--screen-root <SPEC>` matches this display.
        /// Accepts wildcard (`*`/`all`), localized name (case-insensitive), `main`,
        /// `display-<idx>`, `<idx>`, or numeric `CGDirectDisplayID`.
        pub fn matches_spec(&self, spec: &str) -> bool {
            let s = spec.trim();
            if s.is_empty() || s == "*" || s.eq_ignore_ascii_case("all") {
                return true;
            }
            if s.eq_ignore_ascii_case("main") || s.eq_ignore_ascii_case("primary") {
                return self.is_main;
            }
            if s.eq_ignore_ascii_case(&self.name) {
                return true;
            }
            if s == self.display_id.to_string() {
                return true;
            }
            if s == self.index.to_string() || s.eq_ignore_ascii_case(&format!("display-{}", self.index)) {
                return true;
            }
            false
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum ThermalState {
        Nominal = 0,
        Fair = 1,
        Serious = 2,
        Critical = 3,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct PowerState {
        pub on_battery: bool,
        pub low_power_mode: bool,
        pub thermal_state: ThermalState,
        pub display_asleep: bool,
        pub screen_locked: bool,
        pub screens_changed: bool,
        pub occlusion_dirty: bool,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct CursorState {
        pub display_id: u32,
        pub u: f32,
        pub v: f32,
        pub left_down: bool,
        pub valid: bool,
    }

    pub fn parse_layer_mode(layer: &str) -> i32 {
        match layer.trim().to_ascii_lowercase().as_str() {
            "bottom" => 1,
            "top" => 2,
            "overlay" => 3,
            _ => 0,
        }
    }

    fn scaling_to_c(mode: ScalingMode) -> i32 {
        match mode {
            ScalingMode::Fill => 0,
            ScalingMode::Fit => 1,
            ScalingMode::Stretch => 2,
            ScalingMode::Default => 3,
        }
    }

    /// Initialize macOS AppKit accessory application and system/power/display observers.
    /// Must be called on the main thread.
    pub fn init_host() -> Result<()> {
        let rc = unsafe { wpe_mac_init() };
        if rc != 0 {
            bail!("failed to initialize macOS AppKit host");
        }
        Ok(())
    }

    /// Hint macOS scheduler to run wallpaper work on Apple Silicon Efficiency (E) cores.
    pub fn set_efficiency_qos() {
        unsafe {
            wpe_mac_set_efficiency_qos();
        }
    }

    /// Block efficiently in AppKit/CFRunLoop until either an OS event fires or `timeout` elapses.
    pub fn pump_events(timeout: Duration) {
        unsafe {
            wpe_mac_pump_events(timeout.as_secs_f64());
        }
    }

    /// Enumerate all connected macOS displays (`NSScreen`).
    pub fn list_displays() -> Vec<DisplayInfo> {
        let mut raw = vec![
            WpeMacDisplayInfoC {
                display_id: 0,
                x: 0,
                y: 0,
                width: 0,
                height: 0,
                physical_width: 0,
                physical_height: 0,
                backing_scale: 1.0,
                refresh_hz: 60.0,
                is_main: 0,
                name: [0; 128],
            };
            16
        ];
        let count = unsafe { wpe_mac_get_displays(raw.as_mut_ptr(), raw.len() as i32) };
        if count <= 0 {
            return Vec::new();
        }
        let n = (count as usize).min(raw.len());
        let mut out = Vec::with_capacity(n);
        for (index, item) in raw[..n].iter().enumerate() {
            let name = unsafe { CStr::from_ptr(item.name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            out.push(DisplayInfo {
                display_id: item.display_id,
                index,
                name,
                x: item.x,
                y: item.y,
                width: item.width.max(1),
                height: item.height.max(1),
                physical_width: item.physical_width.max(1),
                physical_height: item.physical_height.max(1),
                backing_scale: item.backing_scale.max(1.0),
                refresh_hz: item.refresh_hz.max(1.0),
                is_main: item.is_main != 0,
            });
        }
        out
    }

    /// Snapshot current macOS battery, Low Power Mode, thermal, sleep, lock, and hotplug flags.
    pub fn power_state(consume_flags: bool) -> PowerState {
        let mut raw = WpeMacPowerStateC::default();
        unsafe {
            wpe_mac_get_power_state(&mut raw, i32::from(consume_flags));
        }
        let thermal_state = match raw.thermal_state {
            1 => ThermalState::Fair,
            2 => ThermalState::Serious,
            3 => ThermalState::Critical,
            _ => ThermalState::Nominal,
        };
        PowerState {
            on_battery: raw.on_battery != 0,
            low_power_mode: raw.low_power_mode != 0,
            thermal_state,
            display_asleep: raw.display_asleep != 0,
            screen_locked: raw.screen_locked != 0,
            screens_changed: raw.screens_changed != 0,
            occlusion_dirty: raw.occlusion_dirty != 0,
        }
    }

    /// Query global cursor position mapped into top-down `[0..1]` coordinates of the display under it.
    pub fn cursor_state() -> CursorState {
        let mut raw = WpeMacCursorStateC::default();
        unsafe {
            wpe_mac_get_cursor(&mut raw);
        }
        CursorState {
            display_id: raw.display_id,
            u: raw.u,
            v: raw.v,
            left_down: raw.left_down != 0,
            valid: raw.valid != 0,
        }
    }

    /// Check which of `display_ids` are currently covered by a fullscreen or opaque maximized window.
    pub fn check_occluded_displays(display_ids: &[u32]) -> Vec<bool> {
        if display_ids.is_empty() {
            return Vec::new();
        }
        let mut out = vec![0i32; display_ids.len()];
        unsafe {
            wpe_mac_check_occluded_displays(
                display_ids.as_ptr(),
                out.as_mut_ptr(),
                display_ids.len() as i32,
            );
        }
        out.into_iter().map(|v| v != 0).collect()
    }

    /// Owned BGRA8 `IOSurfaceRef` for zero-copy GPU rendering to CoreAnimation `CALayer`.
    pub struct IoSurface {
        ptr: *mut c_void,
        width: u32,
        height: u32,
    }

    impl IoSurface {
        pub fn new(width: u32, height: u32) -> Result<Self> {
            let w = width.max(1);
            let h = height.max(1);
            let ptr = unsafe { wpe_mac_iosurface_create(w, h) };
            if ptr.is_null() {
                bail!("IOSurfaceCreate({w}x{h}) failed");
            }
            Ok(Self {
                ptr,
                width: w,
                height: h,
            })
        }

        pub fn as_ptr(&self) -> *mut c_void {
            self.ptr
        }

        pub fn width(&self) -> u32 {
            self.width
        }

        pub fn height(&self) -> u32 {
            self.height
        }
    }

    impl Drop for IoSurface {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    wpe_mac_iosurface_release(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Borderless desktop wallpaper `NSWindow` bound to a specific macOS display.
    pub struct DesktopWindow {
        ptr: *mut WpeMacWindowC,
        display_id: u32,
    }

    impl DesktopWindow {
        pub fn create(display_id: u32, layer: &str) -> Result<Self> {
            let mode = parse_layer_mode(layer);
            let ptr = unsafe { wpe_mac_window_create(display_id, mode) };
            if ptr.is_null() {
                bail!("failed to create macOS desktop window for display {display_id}");
            }
            Ok(Self { ptr, display_id })
        }

        pub fn display_id(&self) -> u32 {
            self.display_id
        }

        /// Re-sync window frame with the display after resolution/arrangement changes.
        pub fn sync_frame(&self) -> bool {
            unsafe { wpe_mac_window_sync_frame(self.ptr) == 0 }
        }

        /// Present a GPU-rendered `IOSurface` directly onto the window's CoreAnimation layer (zero-copy).
        pub fn present_iosurface(&self, surface: &IoSurface, scaling: ScalingMode) {
            unsafe {
                wpe_mac_window_present_iosurface(self.ptr, surface.as_ptr(), scaling_to_c(scaling));
            }
        }

        /// Attach a hardware-decoded `AVQueuePlayer` directly via `AVPlayerLayer` (zero OpenGL!).
        pub fn attach_video_player(
            &self,
            player: &HardwareVideoPlayer,
            scaling: ScalingMode,
        ) -> Result<()> {
            let rc = unsafe {
                wpe_mac_window_attach_video_player(self.ptr, player.ptr, scaling_to_c(scaling))
            };
            if rc != 0 {
                bail!(
                    "failed attaching AVPlayerLayer to display {}",
                    self.display_id
                );
            }
            Ok(())
        }
    }

    impl Drop for DesktopWindow {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    wpe_mac_window_destroy(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    /// Zero-GL hardware video player (`AVQueuePlayer` + `AVPlayerLooper`).
    /// Decodes directly on the Apple Media Engine and composites via `AVPlayerLayer`
    /// with zero OpenGL context and zero CPU pixel copies.
    pub struct HardwareVideoPlayer {
        ptr: *mut WpeMacVideoPlayerC,
    }

    impl HardwareVideoPlayer {
        pub fn open(path: &Path, muted: bool, volume_0_to_100: u32) -> Result<Self> {
            let c_path = CString::new(path.as_os_str().as_bytes())
                .with_context(|| format!("video path contains NUL: {}", path.display()))?;
            let vol = (volume_0_to_100.min(100) as f32) / 100.0;
            let mut err_buf = [0 as c_char; 256];
            let ptr = unsafe {
                wpe_mac_video_player_create(
                    c_path.as_ptr(),
                    i32::from(muted),
                    vol,
                    err_buf.as_mut_ptr(),
                    err_buf.len(),
                )
            };
            if ptr.is_null() {
                let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                bail!("AVFoundation video player failed for {}: {msg}", path.display());
            }
            Ok(Self { ptr })
        }

        pub fn set_playing(&self, playing: bool) {
            unsafe {
                wpe_mac_video_player_set_playing(self.ptr, i32::from(playing));
            }
        }

        pub fn set_audio(&self, muted: bool, volume_0_to_100: u32) {
            let vol = (volume_0_to_100.min(100) as f32) / 100.0;
            unsafe {
                wpe_mac_video_player_set_audio(self.ptr, i32::from(muted), vol);
            }
        }
    }

    impl Drop for HardwareVideoPlayer {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    wpe_mac_video_player_destroy(self.ptr);
                }
                self.ptr = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(target_os = "macos")]
pub use imp::*;
