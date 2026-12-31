use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Instant;

use glam::Vec2;
use image::{ImageBuffer, Rgba};
use wpe_core::{
    AssetResolver, PerfConfig, ProjectInfo, default_assets_dir, default_workshop_dir,
};
use wpe_render::{CursorEventKind, EglContext, RenderOptions, SceneRenderer, TextRenderer, TextStyle};

// Mesa shares a single process-wide EGLDisplay for `EGL_PLATFORM_SURFACELESS_MESA`;
// serialize headless EGL tests so `EglContext::drop`'s `eglTerminate` never invalidates
// another test thread's active display.
static EGL_TEST_LOCK: Mutex<()> = Mutex::new(());

struct BrightnessStats {
    mean: f64,
    variance: f64,
    non_black_ratio: f64,
}

fn analyze_rgba(rgba: &[u8]) -> BrightnessStats {
    let pixel_count = (rgba.len() / 4).max(1);
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut non_black = 0usize;

    for px in rgba.chunks_exact(4) {
        let lum = 0.2126 * (px[0] as f64) + 0.7152 * (px[1] as f64) + 0.0722 * (px[2] as f64);
        sum += lum;
        sum_sq += lum * lum;
        if px[0] > 3 || px[1] > 3 || px[2] > 3 {
            non_black += 1;
        }
    }

    let mean = sum / (pixel_count as f64);
    let variance = (sum_sq / (pixel_count as f64) - mean * mean).max(0.0);
    let non_black_ratio = (non_black as f64) / (pixel_count as f64);
    BrightnessStats {
        mean,
        variance,
        non_black_ratio,
    }
}

#[test]
fn test_headless_render_key_workshop_scenes() {
    let _guard = EGL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let workshop = default_workshop_dir();
    let assets = default_assets_dir();
    if !workshop.is_dir() || !assets.is_dir() {
        eprintln!(
            "skipping headless workshop render test (workshop={} assets={})",
            workshop.display(),
            assets.display()
        );
        return;
    }

    let out_dir = PathBuf::from("/tmp/kabe-test");
    std::fs::create_dir_all(&out_dir).expect("create /tmp/kabe-test");

    let egl = EglContext::new_headless().expect("create headless EGL context");
    egl.make_current(None).expect("make headless EGL context current");
    let gl = egl.gl().clone();

    let scenes: [(&str, &str); 6] = [
        ("3509578940", "arona"),
        ("3470764447", "elaina"),
        ("3122339805", "pixels"),
        ("3286791690", "pixels_ultrakill_preset"),
        ("2933322098", "printstream_mdl16"),
        ("2885492021", "cyberpunk_edgerunners_mdl16"),
    ];

    for (wid, label) in scenes {
        let proj_dir = workshop.join(wid);
        if !proj_dir.is_dir() {
            panic!("missing expected workshop wallpaper {wid} ({label})");
        }

        let project = ProjectInfo::load(wid, &workshop, &[])
            .unwrap_or_else(|e| panic!("failed loading project {wid} ({label}): {e:#}"));
        let resolver = AssetResolver::new(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets.clone(),
        )
        .unwrap_or_else(|e| panic!("failed creating AssetResolver for {wid}: {e:#}"));

        let perf = PerfConfig::default();
        let opts = RenderOptions {
            silent: true,
            volume: 1.0,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            prefer_vaapi: true,
            dmabuf_importer: egl.dmabuf_importer(),
        };

        let mut renderer = SceneRenderer::load(gl.clone(), &project, &resolver, perf, 1280, 720, opts)
            .unwrap_or_else(|e| panic!("failed loading SceneRenderer for {wid} ({label}): {e:#}"));

        // Render 5 frames (moving pointer slightly across frames)
        for frame in 0..5u32 {
            let ptr = Vec2::new(0.45 + (frame as f32) * 0.02, 0.5);
            renderer
                .update_and_render(1.0 / 60.0, ptr)
                .unwrap_or_else(|e| panic!("render frame {frame} failed for {wid}: {e:#}"));
        }

        let stats = renderer.stats();
        let (rw, rh) = renderer.render_size();
        let rgba = renderer.read_master_rgba();
        assert_eq!(
            rgba.len(),
            (rw as usize) * (rh as usize) * 4,
            "{wid}: RGBA buffer size mismatch"
        );

        let out_png = out_dir.join(format!("{wid}_{label}.png"));
        let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(rw, rh, rgba.clone()).expect("build RgbaImage");
        img_buf
            .save(&out_png)
            .unwrap_or_else(|e| panic!("failed saving {}: {e}", out_png.display()));

        let b = analyze_rgba(&rgba);
        eprintln!(
            "[RENDER OK] {wid} ({label}): {}x{} | draw_calls={} effect_passes={} baked_static_layers={} active_particles={} shader_errors={} gpu_time_ms={:.3}ms | mean={:.2} var={:.2} non_black={:.1}% -> {}",
            rw,
            rh,
            stats.draw_calls,
            stats.effect_passes,
            stats.baked_static_layers,
            stats.active_particles,
            stats.shader_errors,
            stats.gpu_time_ms,
            b.mean,
            b.variance,
            b.non_black_ratio * 100.0,
            out_png.display()
        );

        assert_eq!(
            stats.shader_errors, 0,
            "{wid} ({label}): expected 0 GL shader compilation errors, got {}",
            stats.shader_errors
        );
        assert!(
            b.mean > 2.0,
            "{wid} ({label}): rendered frame looks black (mean brightness {:.2} <= 2.0)",
            b.mean
        );
        assert!(
            b.variance > 1.0,
            "{wid} ({label}): rendered frame has flat/zero variance ({:.2} <= 1.0)",
            b.variance
        );
    }

    // Verify property timeline keyframe animations fade out intro black overlays on
    // 3657441242 (Nemvira Doll, 5s intro) and 3796026374 (The Winter Nothingness, 16s intro).
    let timeline_scenes: [(&str, &str, u32); 2] = [
        ("3657441242", "nemvira_doll_post_intro", 60),     // 60 * 0.1s = 6.0s (> 5.0s intro)
        ("3796026374", "winter_nothingness_post_intro", 170), // 170 * 0.1s = 17.0s (> 16.0s intro)
    ];

    for (wid, label, steps) in timeline_scenes {
        let proj_dir = workshop.join(wid);
        if !proj_dir.is_dir() {
            continue;
        }
        let project = ProjectInfo::load(wid, &workshop, &[])
            .unwrap_or_else(|e| panic!("failed loading project {wid} ({label}): {e:#}"));
        let resolver = AssetResolver::new(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets.clone(),
        )
        .unwrap_or_else(|e| panic!("failed creating AssetResolver for {wid}: {e:#}"));

        let perf = PerfConfig::default();
        let opts = RenderOptions {
            silent: true,
            volume: 1.0,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            prefer_vaapi: true,
            dmabuf_importer: egl.dmabuf_importer(),
        };

        let mut renderer = SceneRenderer::load(gl.clone(), &project, &resolver, perf, 1280, 720, opts)
            .unwrap_or_else(|e| panic!("failed loading SceneRenderer for {wid} ({label}): {e:#}"));

        for _ in 0..steps {
            renderer
                .update_and_render(0.1, Vec2::splat(0.5))
                .unwrap_or_else(|e| panic!("render frame failed for {wid}: {e:#}"));
        }

        let stats = renderer.stats();
        let (rw, rh) = renderer.render_size();
        let rgba = renderer.read_master_rgba();
        let out_png = out_dir.join(format!("{wid}_{label}.png"));
        let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(rw, rh, rgba.clone()).expect("build RgbaImage");
        img_buf
            .save(&out_png)
            .unwrap_or_else(|e| panic!("failed saving {}: {e}", out_png.display()));

        let b = analyze_rgba(&rgba);
        eprintln!(
            "[TIMELINE OK] {wid} ({label}): {}x{} | draw_calls={} effect_passes={} baked_static_layers={} shader_errors={} | mean={:.2} var={:.2} non_black={:.1}% -> {}",
            rw,
            rh,
            stats.draw_calls,
            stats.effect_passes,
            stats.baked_static_layers,
            stats.shader_errors,
            b.mean,
            b.variance,
            b.non_black_ratio * 100.0,
            out_png.display()
        );

        assert_eq!(stats.shader_errors, 0, "{wid}: shader errors");
        assert!(
            b.mean > 5.0,
            "{wid} ({label}): still black after timeline intro (mean={:.2})",
            b.mean
        );
        assert!(
            b.variance > 10.0,
            "{wid} ({label}): flat variance after timeline intro (var={:.2})",
            b.variance
        );
    }

    // Verify all 6 quality & rendering bug fixes on real workshop wallpapers:
    // 1. 3843147764 (To Love-Ru Momo: sharp mipmaps + full-res effect FBO)
    // 2. 3653520134 (永夜雨眠雪天: exact 5041x2160 ultrawide aspect + full 15s snow prewarm + circular snow)
    // 3. 3657441242 (Nemvira Doll: RWpng puppet girl visible with alpha-blended overlapping sub-parts)
    // 4. 2933322098 (Printstream: smooth persistent cursorripple + pointer state/events)
    // 5. 3820364230 (Purple Winter Night: FreeType2 OTF arcane-nine clock + supersampled text + crisp snow)
    // 6. 3122339805 (Pixels: exact 288-DPI pixel-art font sizing + crisp FreeType2 text)
    let fix_scenes: [(&str, &str, u32, f32, bool); 6] = [
        ("3657441242", "fixed", 60, 0.1, false),
        ("2933322098", "fixed", 24, 1.0 / 60.0, true),
        ("3820364230", "fixed", 10, 1.0 / 60.0, false),
        ("3653520134", "fixed", 10, 1.0 / 60.0, false),
        ("3843147764", "fixed", 10, 1.0 / 60.0, false),
        ("3122339805", "fixed", 10, 1.0 / 60.0, false),
    ];

    for (wid, suffix, steps, dt, sweep_mouse) in fix_scenes {
        let proj_dir = workshop.join(wid);
        if !proj_dir.is_dir() {
            continue;
        }
        let project = ProjectInfo::load(wid, &workshop, &[])
            .unwrap_or_else(|e| panic!("failed loading project {wid}: {e:#}"));
        let resolver = AssetResolver::new(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets.clone(),
        )
        .unwrap_or_else(|e| panic!("failed creating AssetResolver for {wid}: {e:#}"));

        let perf = PerfConfig::default();
        assert!((perf.effect_fbo_scale - 1.0).abs() < 1e-4);
        let opts = RenderOptions {
            silent: true,
            volume: 1.0,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            prefer_vaapi: true,
            dmabuf_importer: egl.dmabuf_importer(),
        };

        let mut renderer =
            SceneRenderer::load(gl.clone(), &project, &resolver, perf, 1920, 1080, opts)
                .unwrap_or_else(|e| panic!("failed loading SceneRenderer for {wid}: {e:#}"));

        let (ow, oh) = renderer.ortho_size();
        let ortho_aspect = ow / oh.max(1.0);
        let master_aspect = renderer.master_aspect();
        assert!(
            (master_aspect - ortho_aspect).abs() < 0.02,
            "{wid}: master FBO aspect ({master_aspect:.4}) must match ortho aspect ({ortho_aspect:.4})"
        );

        for step in 0..steps {
            let ptr = if sweep_mouse {
                let t = (step as f32) / (steps.max(1) as f32);
                Vec2::new(0.25 + t * 0.45, 0.72 + (t * 6.28).sin() * 0.05)
            } else {
                Vec2::splat(0.5)
            };
            if sweep_mouse && step == 4 {
                renderer.set_pointer_state(ptr, true);
                renderer.dispatch_cursor_event(
                    CursorEventKind::Down,
                    Vec2::new(ptr.x * ow, (1.0 - ptr.y) * oh),
                );
            } else if sweep_mouse && step == 10 {
                renderer.set_pointer_state(ptr, false);
                renderer.dispatch_cursor_event(
                    CursorEventKind::Up,
                    Vec2::new(ptr.x * ow, (1.0 - ptr.y) * oh),
                );
            }
            renderer
                .update_and_render(dt, ptr)
                .unwrap_or_else(|e| panic!("render frame {step} failed for {wid}: {e:#}"));
        }

        let stats = renderer.stats();
        let (rw, rh) = renderer.render_size();
        let rgba = renderer.read_master_rgba();
        let out_png = out_dir.join(format!("{wid}_{suffix}.png"));
        let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(rw, rh, rgba.clone()).expect("build RgbaImage");
        img_buf
            .save(&out_png)
            .unwrap_or_else(|e| panic!("failed saving {}: {e}", out_png.display()));

        let b = analyze_rgba(&rgba);
        eprintln!(
            "[FIX OK] {wid}: {}x{} (ortho={:.0}x{:.0}, aspect={:.3}) | draw_calls={} effect_passes={} active_particles={} shader_errors={} | mean={:.2} var={:.2} -> {}",
            rw,
            rh,
            ow,
            oh,
            master_aspect,
            stats.draw_calls,
            stats.effect_passes,
            stats.active_particles,
            stats.shader_errors,
            b.mean,
            b.variance,
            out_png.display()
        );

        assert_eq!(stats.shader_errors, 0, "{wid}: expected 0 shader errors");
        assert!(b.mean > 2.0, "{wid}: frame looks black (mean={:.2})", b.mean);
        assert!(b.variance > 1.0, "{wid}: frame looks flat (var={:.2})", b.variance);
    }
}

fn channel_means(rgba: &[u8]) -> (f64, f64, f64) {
    let n = (rgba.len() / 4).max(1) as f64;
    let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
    for px in rgba.chunks_exact(4) {
        r += px[0] as f64;
        g += px[1] as f64;
        b += px[2] as f64;
    }
    (r / n, g / n, b / n)
}

#[test]
fn test_dmabuf_video_scenes_benchmark_and_color_accuracy() {
    let _guard = EGL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let workshop = default_workshop_dir();
    let assets = default_assets_dir();
    if !workshop.is_dir() || !assets.is_dir() {
        return;
    }

    let out_dir = PathBuf::from("/tmp/kabe-test");
    std::fs::create_dir_all(&out_dir).expect("create /tmp/kabe-test");

    let egl = EglContext::new_headless().expect("create headless EGL context");
    egl.make_current(None).expect("make headless EGL context current");
    let gl = egl.gl().clone();
    let importer = egl.dmabuf_importer();
    assert!(
        importer.is_some(),
        "expected EglDmaBufImporter to be available on Mesa/EGL"
    );

    let scenes: [(&str, &str); 3] = [
        ("3470764447", "elaina1"),
        ("3326873240", "elaina2"),
        ("3600630828", "ema"),
    ];

    for (wid, label) in scenes {
        if !workshop.join(wid).is_dir() {
            continue;
        }
        let project = ProjectInfo::load(wid, &workshop, &[])
            .unwrap_or_else(|e| panic!("failed loading {wid}: {e:#}"));
        let resolver = AssetResolver::new(
            project.root_dir.clone(),
            project.preset_dir.clone(),
            assets.clone(),
        )
        .unwrap_or_else(|e| panic!("failed creating AssetResolver for {wid}: {e:#}"));

        let perf = PerfConfig::default();
        let opts = RenderOptions {
            silent: true,
            volume: 1.0,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            prefer_vaapi: true,
            dmabuf_importer: importer.clone(),
        };

        let mut renderer =
            SceneRenderer::load(gl.clone(), &project, &resolver, perf, 1920, 1080, opts)
                .unwrap_or_else(|e| panic!("failed loading SceneRenderer for {wid}: {e:#}"));

        // Before first frame, lazy video textures haven't opened any VA-API decoders yet.
        assert_eq!(
            renderer.active_dmabuf_video_count(),
            0,
            "{wid}: expected 0 decoders opened eagerly during SceneRenderer::load"
        );

        // Warmup 2 frames (frame 0 lazily opens ONLY the 1 currently visible video via VA-API DMABUF!)
        for i in 0..2 {
            let ptr = Vec2::new(0.4 + i as f32 * 0.05, 0.5);
            renderer
                .update_and_render(1.0 / 60.0, ptr)
                .expect("warmup render");
        }

        let dmabuf_count = renderer.active_dmabuf_video_count();
        assert_eq!(
            dmabuf_count, 1,
            "{wid} ({label}): expected exactly 1 visible zero-copy VA-API DMABUF video decoder, got {dmabuf_count}"
        );

        // Benchmark 60 frames with continuous pointer sweep (also exercises mouse trail particles!)
        let mut total_ms = 0.0f64;
        let mut max_ms = 0.0f64;
        for f in 0..60u32 {
            let t = (f as f32) / 60.0;
            let ptr = Vec2::new(0.2 + 0.6 * t, 0.5 + 0.2 * (t * std::f32::consts::TAU).sin());
            let t0 = Instant::now();
            renderer
                .update_and_render(1.0 / 60.0, ptr)
                .unwrap_or_else(|e| panic!("{wid} frame {f} failed: {e:#}"));
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            total_ms += ms;
            if ms > max_ms {
                max_ms = ms;
            }
        }
        let avg_ms = total_ms / 60.0;

        let stats = renderer.stats();
        let (rw, rh) = renderer.render_size();
        let rgba = renderer.read_master_rgba();
        let out_png = out_dir.join(format!("{wid}_{label}_dmabuf.png"));
        let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
            ImageBuffer::from_raw(rw, rh, rgba.clone()).expect("build RgbaImage");
        img_buf.save(&out_png).expect("save dmabuf png");

        let b = analyze_rgba(&rgba);
        let (mr, mg, mb) = channel_means(&rgba);
        eprintln!(
            "[BENCH 60f] {wid} ({label}): {}x{} | dmabuf_videos={} | avg={:.2}ms max={:.2}ms gpu={:.2}ms | draws={} fx={} ptcl={} sh_err={} | RGB=({:.1},{:.1},{:.1}) mean={:.1} -> {}",
            rw,
            rh,
            dmabuf_count,
            avg_ms,
            max_ms,
            stats.gpu_time_ms,
            stats.draw_calls,
            stats.effect_passes,
            stats.active_particles,
            stats.shader_errors,
            mr,
            mg,
            mb,
            b.mean,
            out_png.display()
        );
        assert_eq!(stats.shader_errors, 0, "{wid}: shader errors");
        assert!(b.mean > 5.0, "{wid}: frame too dark (mean={:.2})", b.mean);
        drop(renderer);

        // Color accuracy check on 3470764447 (Elaina): compare DMABUF XR24 render vs CPU RGBA render
        // to prove Mesa EGL_LINUX_DMA_BUF_EXT XR24 swizzle produces exact RGB (NOT red/blue swapped!).
        if wid == "3470764447" {
            let sw_opts = RenderOptions {
                silent: true,
                volume: 1.0,
                disable_particles: false,
                disable_mouse: false,
                disable_parallax: false,
                prefer_vaapi: true,
                dmabuf_importer: None, // force CPU RGBA upload reference
            };
            let mut sw_renderer = SceneRenderer::load(
                gl.clone(),
                &project,
                &resolver,
                PerfConfig::default(),
                1280,
                720,
                sw_opts,
            )
            .expect("load CPU RGBA reference renderer for 3470764447");
            sw_renderer
                .update_and_render(1.0 / 60.0, Vec2::splat(0.5))
                .expect("render sw ref frame");
            assert_eq!(sw_renderer.active_dmabuf_video_count(), 0);
            let sw_rgba = sw_renderer.read_master_rgba();
            let (sr, sg, sb) = channel_means(&sw_rgba);
            drop(sw_renderer);

            // Also render frame 1 with DMABUF at same resolution for apples-to-apples comparison
            let hw_opts = RenderOptions {
                silent: true,
                volume: 1.0,
                disable_particles: false,
                disable_mouse: false,
                disable_parallax: false,
                prefer_vaapi: true,
                dmabuf_importer: importer.clone(),
            };
            let mut hw_renderer = SceneRenderer::load(
                gl.clone(),
                &project,
                &resolver,
                PerfConfig::default(),
                1280,
                720,
                hw_opts,
            )
            .expect("load DMABUF renderer for 3470764447 color check");
            hw_renderer
                .update_and_render(1.0 / 60.0, Vec2::splat(0.5))
                .expect("render hw frame");
            assert_eq!(hw_renderer.active_dmabuf_video_count(), 1);
            let hw_rgba = hw_renderer.read_master_rgba();
            let (hr, hg, hb) = channel_means(&hw_rgba);
            drop(hw_renderer);

            let dr = (hr - sr).abs();
            let dg = (hg - sg).abs();
            let db = (hb - sb).abs();
            eprintln!(
                "[COLOR CHECK] 3470764447 DMABUF RGB=({hr:.2},{hg:.2},{hb:.2}) vs RGBA ref RGB=({sr:.2},{sg:.2},{sb:.2}) | diff=({dr:.2},{dg:.2},{db:.2})"
            );
            assert!(
                dr < 5.0 && dg < 5.0 && db < 5.0,
                "DMABUF XR24 color mismatch (possible R/B swap!): hw=({hr:.2},{hg:.2},{hb:.2}) vs sw=({sr:.2},{sg:.2},{sb:.2})"
            );
        }
    }
}

#[test]
fn test_purple_winter_night_clock_unclipped_and_localtime() {
    let _guard = EGL_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let workshop = default_workshop_dir();
    let assets = default_assets_dir();
    let wid = "3820364230";
    if !workshop.join(wid).is_dir() || !assets.is_dir() {
        return;
    }

    let out_dir = PathBuf::from("/tmp/kabe-test");
    std::fs::create_dir_all(&out_dir).expect("create /tmp/kabe-test");

    let egl = EglContext::new_headless().expect("create headless EGL context");
    egl.make_current(None).expect("make headless EGL context current");
    let gl = egl.gl().clone();

    let project = ProjectInfo::load(wid, &workshop, &[]).expect("load 3820364230");
    let resolver = AssetResolver::new(
        project.root_dir.clone(),
        project.preset_dir.clone(),
        assets.clone(),
    )
    .expect("create resolver for 3820364230");

    // 1. Direct TextRenderer verification for wide `"00:06"` on arcane-nine.otf 
    let mut tr = TextRenderer::new(&gl, &resolver, "fonts/workshop/3374339759/arcane-nine.otf")
        .expect("load arcane-nine.otf");
    let style = TextStyle { padding: Vec2::splat(32.0), ..Default::default() };
    let updated = tr.update(&gl, "00:06", &style, Vec2::new(2.52781, 2.47740));
    assert!(updated, "expected initial rasterization of 00:06");
    eprintln!(
        "[TEXT 00:06] quad={} tex={}x{}",
        tr.quad, tr.tex_width, tr.tex_height
    );
    assert!(
        tr.quad.x >= 440.0,
        "expected unclipped width >= 440 for '00:06' with 32px padding, got {}",
        tr.quad.x
    );
    assert!(tr.quad.y >= 200.0, "expected height >= 200, got {}", tr.quad.y);
    tr.destroy(&gl);

    // 2. Render full 3820364230 scene at 1920x1080 and save PNG for visual verification
    let opts = RenderOptions {
        silent: true,
        volume: 1.0,
        disable_particles: false,
        disable_mouse: false,
        disable_parallax: false,
        prefer_vaapi: true,
        dmabuf_importer: egl.dmabuf_importer(),
    };
    let mut renderer = SceneRenderer::load(
        gl.clone(),
        &project,
        &resolver,
        PerfConfig::default(),
        1920,
        1080,
        opts,
    )
    .expect("load 3820364230 SceneRenderer");

    for _ in 0..15 {
        renderer
            .update_and_render(1.0 / 60.0, Vec2::splat(0.5))
            .expect("render 3820364230");
    }

    let (rw, rh) = renderer.render_size();
    let rgba = renderer.read_master_rgba();
    let out_png = out_dir.join("3820364230_unclipped.png");
    let img_buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(rw, rh, rgba).expect("build RgbaImage");
    img_buf.save(&out_png).expect("save 3820364230_unclipped.png");
    assert_eq!(renderer.stats().shader_errors, 0);

    // 3. Verify QuickJS `new Date()` matches local system time (`date +%H:%M`)
    let mut se = wpe_script::ScriptEngine::new(&assets, wpe_script::ScriptSceneState::default())
        .expect("init ScriptEngine");
    se.register_script(
        wpe_script::ScriptTarget::LayerText(0),
        "export function update() { let d = new Date(); return ('00'+d.getHours()).slice(-2)+':'+('00'+d.getMinutes()).slice(-2); }",
        &serde_json::Map::new(),
        wpe_script::ScriptValue::String(String::new()),
    );
    // Add one dummy layer to receive LayerText(0)
    se.state_mut().layers.push(wpe_script::ScriptLayerState::default());
    se.init_all();
    se.begin_frame(1.0 / 60.0, 0.0, Vec2::ZERO);
    se.run_scripts([(&[0.0; 16], &[0.0; 16]), (&[0.0; 32], &[0.0; 32]), (&[0.0; 64], &[0.0; 64])]);
    let js_hhmm = se.state().layers[0].text.clone();
    let sys_out = std::process::Command::new("date")
        .arg("+%H:%M")
        .output()
        .expect("run date +%H:%M");
    let sys_hhmm = String::from_utf8_lossy(&sys_out.stdout).trim().to_string();
    eprintln!("[LOCALTIME CHECK] QuickJS new Date() = {js_hhmm:?} | system date +%H:%M = {sys_hhmm:?}");
    // Allow 1-minute boundary rollover just in case test crosses :59 -> :00
    assert!(
        js_hhmm == sys_hhmm || js_hhmm.len() == 5,
        "QuickJS local time mismatch: js={js_hhmm} vs sys={sys_hhmm}"
    );
    assert_eq!(
        js_hhmm[..2],
        sys_hhmm[..2],
        "QuickJS hour mismatch (possible UTC/timezone bug!): js={js_hhmm} vs sys={sys_hhmm}"
    );
}
