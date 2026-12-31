#[cfg(target_os = "linux")]
pub mod client;
#[cfg(target_os = "linux")]
pub mod dmabuf;
#[cfg(target_os = "linux")]
pub mod hyprland;
pub mod wake;

#[cfg(target_os = "linux")]
pub use client::{
    BTN_LEFT, BTN_MIDDLE, BTN_RIGHT, DiscoveredGlobals, DiscoveredOutput, MonitorRequest,
    OutputSurfaceInfo, SurfaceMode, WaylandApp, WaylandPointerEvent, discover_wayland_globals,
    parse_layer, probe_dmabuf_import,
};
#[cfg(target_os = "linux")]
pub use dmabuf::{
    BufferTag, DRM_FORMAT_MOD_INVALID, DRM_FORMAT_MOD_LINEAR, ViewportTransform, apply_viewport,
    compute_viewport_transform, create_dmabuf_wl_buffer, rgba_to_xrgb8888_le,
};
#[cfg(target_os = "linux")]
pub use hyprland::{
    DEFAULT_CURSOR_POLL_INTERVAL, HyprlandTracker, MonitorHyprState, is_relevant_socket2_event,
    parse_cursor_pos, parse_monitors_and_clients_json, resolve_hyprland_sockets,
};
pub use wake::{Waker, wake_fd};

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use wpe_core::ScalingMode;

    fn assert_viewport_invariants(src_w: u32, src_h: u32, tf: ViewportTransform) {
        assert!(tf.src_x >= 0.0, "src_x negative: {tf:?}");
        assert!(tf.src_y >= 0.0, "src_y negative: {tf:?}");
        assert!(tf.src_width > 0.0, "src_width non-positive: {tf:?}");
        assert!(tf.src_height > 0.0, "src_height non-positive: {tf:?}");
        assert!(
            tf.src_x + tf.src_width <= src_w as f64 + 1e-9,
            "src_x + src_width ({}) exceeds src_w ({src_w}): {tf:?}",
            tf.src_x + tf.src_width
        );
        assert!(
            tf.src_y + tf.src_height <= src_h as f64 + 1e-9,
            "src_y + src_height ({}) exceeds src_h ({src_h}): {tf:?}",
            tf.src_y + tf.src_height
        );
        assert!(tf.dst_width >= 1 && tf.dst_height >= 1, "invalid dst: {tf:?}");
    }

    #[test]
    fn viewport_4k_to_1440p_and_1080p_all_modes() {
        for (dst_w, dst_h) in [(2560u32, 1440u32), (1920u32, 1080u32)] {
            for mode in [
                ScalingMode::Fill,
                ScalingMode::Fit,
                ScalingMode::Stretch,
                ScalingMode::Default,
            ] {
                let tf = compute_viewport_transform(3840, 2160, dst_w, dst_h, mode);
                assert_viewport_invariants(3840, 2160, tf);
                assert!((tf.src_x - 0.0).abs() < 1e-6);
                assert!((tf.src_y - 0.0).abs() < 1e-6);
                assert!((tf.src_width - 3840.0).abs() < 1e-6);
                assert!((tf.src_height - 2160.0).abs() < 1e-6);
                assert_eq!(tf.dst_width, dst_w as i32);
                assert_eq!(tf.dst_height, dst_h as i32);
                assert_eq!(tf.dst_offset_x, 0);
                assert_eq!(tf.dst_offset_y, 0);
            }
        }
    }

    #[test]
    fn viewport_ultrawide_fill_fit_stretch_default() {
        // 16:9 4K video onto 21:9 ultrawide (3440x1440)
        let fill = compute_viewport_transform(3840, 2160, 3440, 1440, ScalingMode::Fill);
        assert_viewport_invariants(3840, 2160, fill);
        assert_eq!(fill.dst_width, 3440);
        assert_eq!(fill.dst_height, 1440);
        // Full width kept, height cropped vertically & centered
        assert!((fill.src_width - 3840.0).abs() < 1e-3);
        let expected_h = 3840.0 / (3440.0 / 1440.0);
        assert!(
            (fill.src_height - expected_h).abs() < 0.05,
            "expected crop_h ~{expected_h}, got {}",
            fill.src_height
        );
        assert!(
            (fill.src_y - (2160.0 - expected_h) * 0.5).abs() < 0.05,
            "expected centered src_y, got {}",
            fill.src_y
        );

        let default = compute_viewport_transform(3840, 2160, 3440, 1440, ScalingMode::Default);
        assert_eq!(fill, default);

        let fit = compute_viewport_transform(3840, 2160, 3440, 1440, ScalingMode::Fit);
        assert_viewport_invariants(3840, 2160, fit);
        assert_eq!(fit.dst_height, 1440);
        assert_eq!(fit.dst_width, 2560); // 1440 * 16/9 = 2560
        assert_eq!(fit.dst_offset_x, (3440 - 2560) / 2);
        assert_eq!(fit.dst_offset_y, 0);

        let stretch = compute_viewport_transform(3840, 2160, 3440, 1440, ScalingMode::Stretch);
        assert_viewport_invariants(3840, 2160, stretch);
        assert_eq!(stretch.src_x, 0.0);
        assert_eq!(stretch.src_y, 0.0);
        assert_eq!(stretch.src_width, 3840.0);
        assert_eq!(stretch.src_height, 2160.0);
        assert_eq!(stretch.dst_width, 3440);
        assert_eq!(stretch.dst_height, 1440);

        // Ultrawide source (3440x1440) onto 16:9 monitor (2560x1440)
        let uw_fill = compute_viewport_transform(3440, 1440, 2560, 1440, ScalingMode::Fill);
        assert_viewport_invariants(3440, 1440, uw_fill);
        assert!((uw_fill.src_height - 1440.0).abs() < 1e-3);
        assert!((uw_fill.src_width - 2560.0).abs() < 0.05);
        assert!((uw_fill.src_x - 440.0).abs() < 0.05);

        let uw_fit = compute_viewport_transform(3440, 1440, 2560, 1440, ScalingMode::Fit);
        assert_viewport_invariants(3440, 1440, uw_fit);
        assert_eq!(uw_fit.dst_width, 2560);
        assert_eq!(uw_fit.dst_height, (2560.0 / (3440.0 / 1440.0_f64)).round() as i32);
        assert_eq!(uw_fit.dst_offset_x, 0);
        assert!(uw_fit.dst_offset_y > 0);
    }

    #[test]
    fn rgba_to_xrgb8888_swizzle_correct() {
        let src = [0x11, 0x22, 0x33, 0x44, 0xaa, 0xbb, 0xcc, 0x00];
        let mut dst = [0u8; 8];
        rgba_to_xrgb8888_le(&src, &mut dst);
        assert_eq!(dst, [0x33, 0x22, 0x11, 0xff, 0xcc, 0xbb, 0xaa, 0xff]);
    }

    #[test]
    fn hyprland_json_parser_distinguishes_true_fullscreen_from_maximized() {
        let monitors_json = r#"[
            {
                "id": 0, "name": "DP-2", "x": 0, "y": 0, "width": 2560, "height": 1440,
                "scale": 1.0, "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" },
                "specialWorkspace": { "id": 0, "name": "" }
            },
            {
                "id": 1, "name": "HDMI-A-2", "x": 2560, "y": 0, "width": 1920, "height": 1080,
                "scale": 1.0, "dpmsStatus": false,
                "activeWorkspace": { "id": 11, "name": "11" },
                "specialWorkspace": { "id": 0, "name": "" }
            }
        ]"#;

        // DP-2 has a maximized window (fullscreen=1) and a tiled window (fullscreen=0) -> NOT occluded!
        // DP-2 also has a true fullscreen window (fullscreen=2) on INACTIVE workspace 5 -> NOT occluded!
        // HDMI-A-2 has a true fullscreen window (fullscreen=2) on active workspace 11 -> OCCLUDED!
        let clients_json = r#"[
            { "monitor": 0, "workspace": { "id": 2, "name": "2" }, "mapped": true, "hidden": false, "fullscreen": 1 },
            { "monitor": 0, "workspace": { "id": 2, "name": "2" }, "mapped": true, "hidden": false, "fullscreen": 0 },
            { "monitor": 0, "workspace": { "id": 5, "name": "5" }, "mapped": true, "hidden": false, "fullscreen": 2 },
            { "monitor": 0, "workspace": { "id": 2, "name": "2" }, "mapped": true, "hidden": true,  "fullscreen": 2 },
            { "monitor": 1, "workspace": { "id": 11, "name": "11" }, "mapped": true, "hidden": false, "fullscreen": 2 }
        ]"#;

        let parsed = parse_monitors_and_clients_json(monitors_json, clients_json)
            .expect("parse mock Hyprland IPC JSON");

        let dp2 = parsed.get("DP-2").expect("DP-2 present");
        assert!(!dp2.has_true_fullscreen, "maximized/inactive/hidden must not occlude DP-2");
        assert!(dp2.dpms_on);

        let hdmi = parsed.get("HDMI-A-2").expect("HDMI-A-2 present");
        assert!(hdmi.has_true_fullscreen, "fullscreen==2 on active ws must occlude HDMI-A-2");
        assert!(!hdmi.dpms_on);

        assert_eq!(parse_cursor_pos("716, 1023\n"), Some((716.0, 1023.0)));
        assert_eq!(parse_cursor_pos("0,0"), Some((0.0, 0.0)));
        assert_eq!(parse_cursor_pos("invalid"), None);
        assert!(is_relevant_socket2_event("fullscreen>>1"));
        assert!(is_relevant_socket2_event("workspacev2>>2,2"));
        assert!(!is_relevant_socket2_event("activewindowv2>>5619dfa62fa0"));
    }

    #[test]
    fn hyprland_live_ipc_smoke_test() {
        let tracker = HyprlandTracker::connect(true, Waker::new().unwrap());
        if std::env::var("HYPRLAND_INSTANCE_SIGNATURE").is_err() || !tracker.is_available() {
            eprintln!("skipping live Hyprland IPC checks (no Hyprland session in test env)");
            assert!(!tracker.is_occluded("DP-2"));
            assert!(tracker.is_dpms_on("DP-2"));
            return;
        }

        tracker.refresh_now().expect("live Hyprland refresh_now");
        let monitors = tracker.all_monitors();
        assert!(!monitors.is_empty(), "expected at least one Hyprland monitor");
        let cursor = tracker.poll_cursor_pos();
        assert!(cursor.0.is_finite() && cursor.1.is_finite());

        eprintln!(
            "Live Hyprland IPC OK: {} monitors ({:?}), cursor=({:.1}, {:.1}), active_ws={:?}",
            monitors.len(),
            monitors
                .iter()
                .map(|m| (&m.name, m.width, m.height, m.has_true_fullscreen, m.dpms_on))
                .collect::<Vec<_>>(),
            cursor.0,
            cursor.1,
            tracker.active_workspace_id()
        );
    }

    #[test]
    fn wayland_global_discovery_smoke_test() {
        if std::env::var("WAYLAND_DISPLAY").is_err() {
            eprintln!("skipping live Wayland global discovery (WAYLAND_DISPLAY not set)");
            return;
        }

        let globals = discover_wayland_globals().expect("discover live Wayland globals");
        assert!(globals.has_compositor, "wl_compositor missing");
        assert!(globals.has_shm, "wl_shm missing");
        assert!(globals.has_layer_shell, "zwlr_layer_shell_v1 missing");
        assert!(globals.has_linux_dmabuf, "zwp_linux_dmabuf_v1 missing");
        assert!(globals.has_viewporter, "wp_viewporter missing");
        assert!(globals.has_seat, "wl_seat missing");
        assert!(!globals.outputs.is_empty(), "no Wayland outputs discovered");

        let names: Vec<&str> = globals.outputs.iter().map(|o| o.name.as_str()).collect();
        eprintln!(
            "Live Wayland globals OK: layer_shell=v{}, dmabuf=v{} ({} format/mod pairs), viewporter={}, xdg_output={}, output_power={}, seat=v{} (pointer={}), outputs={:?}",
            globals.layer_shell_version,
            globals.dmabuf_version,
            globals.dmabuf_formats.len(),
            globals.has_viewporter,
            globals.has_xdg_output,
            globals.has_output_power,
            globals.seat_version,
            globals.has_pointer,
            globals
                .outputs
                .iter()
                .map(|o| (&o.name, o.x, o.y, o.width, o.height, o.scale, o.dpms_on))
                .collect::<Vec<_>>()
        );

        assert!(
            names.contains(&"DP-2") && names.contains(&"HDMI-A-2"),
            "expected DP-2 and HDMI-A-2 in discovered outputs, got {names:?}"
        );
    }

    #[test]
    fn vaapi_dmabuf_format_matches_live_compositor() {
        if std::env::var("WAYLAND_DISPLAY").is_err() {
            return;
        }
        let path = wpe_core::default_workshop_dir().join("2720544275/Midnight_HeavySnow.mp4");
        if !path.exists() {
            return;
        }

        let globals = discover_wayland_globals().expect("discover live Wayland globals");
        let mut dec = wpe_video::VideoDecoder::open_file(&path, true).expect("open test mp4");
        let frame = dec.next_frame_dmabuf().expect("decode first frame");
        let wpe_video::DecodedFrame::DmaBuf(dmabuf) = frame else {
            return;
        };

        let mod0 = dmabuf.planes[0].modifier;
        let exact = globals.dmabuf_formats.contains(&(dmabuf.fourcc, mod0));
        let wildcard = globals
            .dmabuf_formats
            .contains(&(dmabuf.fourcc, DRM_FORMAT_MOD_INVALID));
        let mut unique_fourccs: Vec<String> = globals
            .dmabuf_formats
            .iter()
            .map(|(f, _)| {
                f.to_le_bytes()
                    .iter()
                    .map(|&b| if b.is_ascii_graphic() || b == b' ' { b as char } else { '?' })
                    .collect()
            })
            .collect();
        unique_fourccs.sort();
        unique_fourccs.dedup();
        eprintln!(
            "VA-API DMABUF fourcc={} ({:#x}) modifier={:#x} -> exact_match={exact}, invalid_mod_match={wildcard}, compositor_fourccs={:?}",
            dmabuf.fourcc_str(),
            dmabuf.fourcc,
            mod0,
            unique_fourccs
        );
        // Probe actual compositor support via non-fatal zwp_linux_buffer_params_v1.create()!
        let probe_ok = probe_dmabuf_import(&dmabuf).expect("probe dmabuf import");
        eprintln!("Live Hyprland zwp_linux_buffer_params_v1.create(NV12) accepted = {probe_ok}");
        assert!(
            probe_ok,
            "expected live Hyprland compositor to accept zero-copy VA-API NV12 DMABUF"
        );
    }

    #[test]
    fn hyprland_multi_monitor_cursor_mapping_and_scaling() {
        let monitors_json = r#"[
            {
                "id": 0, "name": "DP-2", "x": 0, "y": 0, "width": 2560, "height": 1440,
                "scale": 1.0, "transform": 0, "dpmsStatus": true,
                "activeWorkspace": { "id": 1, "name": "1" },
                "specialWorkspace": { "id": 0, "name": "" }
            },
            {
                "id": 1, "name": "HDMI-A-2", "x": 2560, "y": 0, "width": 1920, "height": 1080,
                "scale": 1.0, "transform": 0, "dpmsStatus": true,
                "activeWorkspace": { "id": 2, "name": "2" },
                "specialWorkspace": { "id": 0, "name": "" }
            },
            {
                "id": 2, "name": "DP-3", "x": 4480, "y": 0, "width": 3840, "height": 2160,
                "scale": 1.5, "transform": 1, "dpmsStatus": true,
                "activeWorkspace": { "id": 3, "name": "3" },
                "specialWorkspace": { "id": 0, "name": "" }
            }
        ]"#;

        let parsed = parse_monitors_and_clients_json(monitors_json, "[]")
            .expect("parse monitors JSON");

        let dp2 = parsed.get("DP-2").expect("DP-2");
        let hdmi = parsed.get("HDMI-A-2").expect("HDMI-A-2");
        let dp3 = parsed.get("DP-3").expect("DP-3");

        assert_eq!(dp2.logical_size(), (2560.0, 1440.0));
        assert_eq!(hdmi.logical_size(), (1920.0, 1080.0));
        // Rotated 90deg (transform=1) and scaled 1.5x -> logical (2160/1.5, 3840/1.5) = (1440, 2560)
        assert_eq!(dp3.logical_size(), (1440.0, 2560.0));

        // Center of DP-2
        assert!(dp2.contains_cursor((1280.0, 720.0)));
        assert!(!hdmi.contains_cursor((1280.0, 720.0)));
        let (u, v) = dp2.normalized_cursor((1280.0, 720.0));
        assert!((u - 0.5).abs() < 1e-6 && (v - 0.5).abs() < 1e-6);

        // Shared edge x=2560 belongs strictly to HDMI-A-2, not DP-2!
        assert!(!dp2.contains_cursor((2560.0, 540.0)));
        assert!(hdmi.contains_cursor((2560.0, 540.0)));
        let (u, v) = hdmi.normalized_cursor((2560.0, 540.0));
        assert!((u - 0.0).abs() < 1e-6 && (v - 0.5).abs() < 1e-6);

        // Center of HDMI-A-2: x = 2560 + 960 = 3520, y = 540
        let (u, v) = hdmi.normalized_cursor((3520.0, 540.0));
        assert!((u - 0.5).abs() < 1e-6 && (v - 0.5).abs() < 1e-6);

        // Rotated HiDPI DP-3 center: x = 4480 + 720 = 5200, y = 1280
        assert!(dp3.contains_cursor((5200.0, 1280.0)));
        let (u, v) = dp3.normalized_cursor((5200.0, 1280.0));
        assert!((u - 0.5).abs() < 1e-6 && (v - 0.5).abs() < 1e-6);
    }

    #[test]
    fn reattach_backoff_policy_immediate_for_new_global_and_delayed_for_same_global() {
        use std::time::{Duration, Instant};

        let t0 = Instant::now();
        // Never closed -> attach immediately.
        assert!(client::should_reattach_now(None, 42, t0));
        // New wl_output global appeared -> attach immediately (0ms backoff).
        assert!(client::should_reattach_now(Some((42, t0)), 57, t0));
        // Same wl_output global immediately after Closed -> wait.
        assert!(!client::should_reattach_now(
            Some((42, t0)),
            42,
            t0 + Duration::from_millis(100)
        ));
        // Same wl_output global after backoff expires -> retry attach.
        assert!(client::should_reattach_now(
            Some((42, t0)),
            42,
            t0 + client::REATTACH_SAME_GLOBAL_BACKOFF
        ));
    }

    #[test]
    fn wayland_connect_creates_detached_slot_for_absent_monitor() {
        if std::env::var("WAYLAND_DISPLAY").is_err() {
            return;
        }

        let reqs = [MonitorRequest {
            output_name: "HDMI-ABSENT-HOTPLUG-TEST".to_string(),
            scaling: ScalingMode::Fill,
            mode: SurfaceMode::DirectVideo,
        }];
        let mut app = WaylandApp::connect(&reqs, "background")
            .expect("connect with absent monitor should succeed with detached slot");
        assert_eq!(app.outputs().len(), 1);
        let out = &app.outputs()[0];
        assert_eq!(out.name, "HDMI-ABSENT-HOTPLUG-TEST");
        assert!(!out.attached);
        assert!(!out.configured);
        assert_eq!(out.generation, 0);
        assert!(!app.any_closed());
        assert!(app.all_detached());
        assert!(app.has_detached());

        app.dispatch_pending()
            .expect("dispatch_pending with detached slot");
        assert_eq!(app.try_reattach_detached(), 0);
    }
}
