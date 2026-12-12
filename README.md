<div align="center">

![kabe banner](assets/social-preview.png)

# kabe `壁`

**Native Wallpaper Engine renderer in Rust for Linux (Wayland) and macOS**

[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Wayland](https://img.shields.io/badge/Wayland-wlr--layer--shell-FFBC00?style=flat-square&logo=wayland&logoColor=black)](https://wayland.freedesktop.org/)
[![macOS](https://img.shields.io/badge/macOS-AppKit%20%2B%20AVFoundation%20%2B%20IOSurface-000000?style=flat-square&logo=apple&logoColor=white)](https://developer.apple.com/macos/)
[![OpenGL](https://img.shields.io/badge/OpenGL-4.6%20%2F%204.1%20Core-5586A4?style=flat-square&logo=opengl&logoColor=white)](https://www.opengl.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

*Drop-in CLI compatibility with `linux-wallpaperengine`. Zero-GL hardware video on both Linux (VA-API DMABUF) and macOS (AVFoundation Media Engine), full SceneScript/puppet support, automatic MacBook battery management, and a ~6–7 MB single binary.*

</div>

---

`kabe` renders Steam Wallpaper Engine scenes, videos, presets, and standalone video files directly onto **Wayland** compositors (`zwlr_layer_shell_v1`) and **macOS** desktops (native AppKit desktop windows behind Finder icons). Inspired by [linux-wallpaperengine](https://github.com/Almamu/linux-wallpaperengine), it is a from-scratch Rust implementation focused on minimal GPU/battery load, accurate scene rendering, and drop-in compatibility with existing `linux-wallpaperengine` scripts and frontends.

## Why kabe

Most Wallpaper Engine ports decode video through CPU pipelines, spin up a full OpenGL context even for plain MP4 files, re-render identical scenes once per monitor, or drain laptop batteries in the background. `kabe` takes a different path:

```text
Video wallpapers (no OpenGL context):
  Linux: MP4/WebM -> FFmpeg + VA-API VCN decode -> VA-API VPP (NV12 -> XR24 + HQ scale)
                  -> DRM PRIME fd -> zwp_linux_dmabuf_v1 + wp_viewporter -> Compositor
  macOS: MP4/MOV  -> AVQueuePlayer + AVPlayerLooper (Apple Media Engine)
                  -> AVPlayerLayer -> WindowServer hardware compositor

Scene wallpapers (OpenGL 4.6 Core on Linux / OpenGL 4.1 Core CGL on macOS):
  PKG/TEX/MDL -> Static layer baking + idle-frame skipping + BLAKE3 shader cache + QuickJS SceneScript
              -> Single offscreen render -> Blit to all monitors (EGL on Wayland / zero-copy IOSurface on macOS)
```

- **Zero-GL video fast path:** On Linux, video wallpapers decode in hardware through VA-API, convert `NV12 -> XRGB8888` and downscale in VA-API VPP (`VA_FILTER_SCALING_HQ`), and attach directly to Wayland via `zwp_linux_dmabuf_v1` + `wp_viewporter`. On macOS, video wallpapers stream straight through `AVQueuePlayer` + `AVPlayerLooper` -> `AVPlayerLayer` on the Apple Media Engine & WindowServer hardware compositor. No OpenGL context is created on either platform.
- **Single-render multi-monitor sharing:** Monitors showing the same wallpaper share one scene instance and one render pass, blitting the master framebuffer to each output's EGL surface (Linux) or triple-buffered `IOSurface` (macOS).
- **Lazy zero-copy video textures:** Scenes with multiple embedded MP4 `.tex` files decode only visible layers, release idle decoders, and import frames via `EGLImageKHR` (Linux VA-API) or VideoToolbox + Accelerate SIMD with reusable buffers (macOS).
- **Static layer baking & idle-frame skipping:** A static shader analyzer bakes static layers once into cached textures, and settled/static scenes skip OpenGL draw calls and compositor swaps entirely (`0.0% CPU` idle).
- **Compositor, occlusion & battery-aware pausing:** On Hyprland, `kabe` tracks true fullscreen windows, DPMS state, and global cursor over IPC with zero subprocesses. On macOS, `kabe` automatically detects battery power (IOKit), Low Power Mode, thermal pressure, display/system sleep, screen lock, and per-display fullscreen/maximized window occlusion, while running on Apple Silicon Efficiency cores (`QOS_CLASS_UTILITY`). Monitor hotplug reattaches surfaces automatically on both platforms.

## Benchmarks

Measured on an AMD Radeon RX 9070 XT (Mesa 26.3.1, VA-API 1.24) driving dual monitors (`2560x1440@240Hz` + `1920x1080@165Hz`) on Hyprland:

| Workload | `kabe` | `linux-wallpaperengine` |
| :--- | :--- | :--- |
| **4K60 56 Mbps H.264 video (2 monitors)** | **+0-2% GPU**, 5.1% CPU, 89 MB RAM | +17-39% GPU, 78.5% CPU, 490 MB RAM |
| **Scene with 5x embedded 4K60 MP4 layers** | **4.75 ms/frame** (0.16 ms GPU) | High VCN/CPU contention |
| **81-layer puppet + 106 SceneScript JS (1440p60, 2 monitors)** | **+8-10% GPU**, 152 MB RAM, 186 ms load | Higher GPU + memory overhead |
| **121 Workshop particle systems combined (5,576 particles)** | **0.299 ms/frame** | - |
| **Stripped release binary** | **7.3 MB** | ~281 MB (with bundled CEF) |

Measured on an Apple M5 Pro MacBook Pro (macOS, on battery, Retina `3024x1964` display capped to `1440p` internal render):

| Workload | `kabe` (macOS) | Notes |
| :--- | :--- | :--- |
| **Hardware video wallpaper (`AVFoundation`)** | **1.6–1.8% CPU**, **0% 3D GPU**, 72 MB RAM | Zero OpenGL context, Media Engine + `AVPlayerLayer` |
| **Animated scene (`2560x1440`, particles + JS + text)** | **2.7% CPU**, **0.52 ms GPU**, 100 MB RAM | 30 FPS battery profile, zero-copy `IOSurface` |
| **Static / settled scene** | **0.0% CPU**, **0 draws**, 72 MB RAM | Automatic idle-frame skipping + wakeup backoff |
| **Stripped ARM64 release binary** | **5.7 MB** | Zero Homebrew dependencies required |

Shader transpilation compiles 521/521 tested shader pairs (402 Workshop + 119 built-in Wallpaper Engine shaders) cleanly to GLSL 450 Core under `glslangValidator -l` and Mesa (and targets GLSL 410 Core on macOS OpenGL 4.1).

## Feature Support

| Feature | Status | Notes |
| :--- | :---: | :--- |
| **Scene wallpapers** | Supported | `PKGV0001-0024`, `TEXV0005` (`TEXB0001-0004`, LZ4, DXT/BCn, PNG/JPEG, spritesheets, embedded MP4) |
| **Video wallpapers** | Supported | Zero-GL VA-API DMABUF (Linux), NVDEC/software fallback, zero-GL `AVPlayerLayer` + VideoToolbox (macOS), standalone MP4/MOV support |
| **Preset wallpapers** | Supported | Resolves parent workshop dependencies and overrides automatically |
| **Puppet / skeletal animation** | Supported | `MDLV0016/0017/0021/0023` + `MDLS`/`MDAT`/`MDLA`/`MDLE`, bone skinning, timeline keyframes |
| **SceneScript (JavaScript)** | Supported | Embedded QuickJS (`rquickjs`), loads Wallpaper Engine `baseclasses.js` + `jsmodules` |
| **Particles** | Supported | SoA simulator, `Sprite`, `SpriteTrail`, `Rope`, `RopeTrail`, `starttime` pre-warm |
| **Shaders & post-processing** | Supported | WE HLSL/GLSL -> GLSL 450/410 Core transpiler, BLAKE3 disk cache, persistent feedback FBOs |
| **Dynamic text layers** | Supported | FreeType2 (`.ttf` and `.otf`) + native macOS system/CJK fonts, supersampled + mipmapped |
| **Audio visualization** | Supported | 256-bin FFT spectrum via PulseAudio / PipeWire on Linux (`libpulse-simple.so.0`) |
| **Mouse interaction & parallax** | Supported | `wl_seat`/`wl_pointer` & Hyprland IPC (Linux); `NSEvent` global cursor & clicks with zero permissions (macOS) |
| **Multi-monitor & hotplug** | Supported | Per-output `--screen-root`, automatic recovery on monitor disconnect/reconnect |
| **Web wallpapers (CEF)** | Not supported | Intentionally omitted to avoid bundling Chromium |

## Installation

### macOS (Apple Silicon — Quick Install)

No Homebrew packages or external dependencies required — installs a standalone 5.7 MB binary using only built-in Apple frameworks (`AppKit`, `AVFoundation`, `VideoToolbox`, `IOSurface`, `OpenGL`, `IOKit`):

```bash
curl -fsSL https://github.com/KawaseDev/kabe/releases/download/v0.2.0/kabe-v0.2.0-aarch64-apple-darwin.tar.gz \
  | tar -xz -C /tmp \
  && mkdir -p ~/.local/bin \
  && install -m755 /tmp/kabe-v0.2.0-aarch64-apple-darwin/kabe ~/.local/bin/kabe \
  && xattr -d com.apple.quarantine ~/.local/bin/kabe 2>/dev/null || true
```

Or build from source on **Apple Silicon & Intel macOS** (requires only `xcode-select --install` and Rust):

```bash
git clone https://github.com/KawaseDev/kabe.git
cd kabe
cargo build --release -p wpe-cli
mkdir -p ~/.local/bin && install -m755 target/release/kabe ~/.local/bin/kabe
```

> Make sure `~/.local/bin` is in your `$PATH` (or install to `/usr/local/bin/kabe`).

### Linux Dependencies

On Linux, `kabe` links dynamically against FFmpeg, libva, OpenGL/EGL, Wayland, and FreeType2 (`libpulse-simple` is loaded dynamically at runtime for audio reactivity).

**Arch Linux / Artix:**
```bash
sudo pacman -S rust cargo clang ffmpeg libva mesa wayland freetype2
```

**Void Linux:**
```bash
sudo xbps-install -S rust cargo clang gcc pkg-config ffmpeg6-devel libva-devel wayland-devel MesaLib-devel freetype-devel
```

**Fedora:**
```bash
sudo dnf install rust cargo clang ffmpeg-free-devel libva-devel mesa-libEGL-devel wayland-devel freetype-devel
```

**Debian / Ubuntu:**
```bash
sudo apt install cargo clang libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libva-dev libegl-dev libwayland-dev libfreetype-dev
```

### Arch Linux / Artix (`PKGBUILD`)

```bash
git clone https://github.com/KawaseDev/kabe.git
cd kabe/packaging/arch
makepkg -si
```

### Void Linux

Prebuilt `x86_64` glibc tarballs are attached to [GitHub Releases](https://github.com/KawaseDev/kabe/releases) (requires runtime packages `ffmpeg6 libva wayland MesaLib freetype`). An `xbps-src` template is also included at [`packaging/void/template`](packaging/void/template).

### Cargo

```bash
cargo install --git https://github.com/KawaseDev/kabe.git wpe-cli
```

### Build from Source

```bash
git clone https://github.com/KawaseDev/kabe.git
cd kabe
cargo build --release -p wpe-cli
install -Dm755 target/release/kabe ~/.local/bin/kabe
```

## Usage

`kabe` runs natively on both **macOS** and **Linux (Wayland)** with drop-in compatibility for `linux-wallpaperengine` CLI flags.

### macOS Examples

```bash
# List connected displays (names, IDs, resolutions, refresh rates)
kabe --list-displays

# Play a standalone MP4/MOV video wallpaper on all displays (zero OpenGL, Media Engine only)
kabe --bg ~/Movies/wallpaper.mp4 --silent

# Play a Wallpaper Engine Workshop folder or Steam Workshop ID on a specific display
kabe --screen-root "Built-in Retina Display" --bg /path/to/wallpaper --stats 5

# Multi-monitor setup (same wallpaper shares one render pass / one hardware video stream)
kabe --silent \
  --screen-root main --bg 2405325321 \
  --screen-root display-1 --bg 2405325321

# Extra battery saving on MacBooks (cap battery FPS to 24 and pause in Low Power Mode)
kabe --bg /path/to/wallpaper --battery-fps 24 --pause-on-low-power
```

### macOS Battery & Power Management

Out of the box on macOS, `kabe` automatically adapts to save MacBook battery with zero configuration:
- **On Battery (IOKit):** Caps scene FPS to `30` (configurable via `--battery-fps`) and effect FBO scale to `0.75x`.
- **Low Power Mode:** Drops to `15` FPS and `0.50x` effect scale (or pauses completely with `--pause-on-low-power`).
- **Thermal Pressure:** Throttles under `Serious` thermal state and pauses under `Critical`.
- **Occlusion, Sleep & Lock:** Pauses rendering and halts `AVPlayer` whenever a fullscreen/maximized app covers a display, the display sleeps, the system sleeps, or the screen locks (and sets `preventsDisplaySleepDuringVideoPlayback = NO`).
- **Apple Silicon Efficiency Cores:** Schedules wallpaper work at `QOS_CLASS_UTILITY` so P-cores stay asleep.

### Linux (Wayland) Examples

```bash
# Run a Steam Workshop wallpaper by ID on a single monitor
kabe --screen-root DP-2 --bg 2405325321

# Run on multiple monitors (identical wallpapers share one render pass)
kabe --fps 60 --silent \
  --screen-root DP-2 --bg 2405325321 \
  --screen-root HDMI-A-2 --bg 2405325321

# Run a local wallpaper folder with custom user properties
kabe --screen-root DP-2 --bg /path/to/wallpaper \
  --scaling fill \
  --set-property "schemecolor=0.1 0.2 0.4" \
  --set-property "clock_24h=true"

# Inspect available user properties for a wallpaper
kabe --list-properties 2405325321
```

### CLI Options

| Flag | Description |
| :--- | :--- |
| `--screen-root <OUTPUT>` | Target display name/ID (e.g. `DP-2` on Wayland; `"Built-in Retina Display"`, `main`, `display-0`, or display ID on macOS). Repeat for multiple monitors. |
| `--bg <ID\|PATH\|VIDEO>` | Steam Workshop ID, wallpaper directory, or standalone video file (`.mp4`/`.mov`/`.m4v`/`.webm`). |
| `--scaling <MODE>` | `fill` (default), `fit`, `stretch`, or `default`. |
| `--clamp <MODE>` | `clamp` (default), `border`, or `repeat`. |
| `--fps <N>` / `-f <N>` | Target frame rate cap (default: `60`). |
| `--silent` / `-s` | Mute wallpaper audio. |
| `--volume <0-100>` | Set audio volume. |
| `--noautomute` | Keep audio playing when other apps output sound. |
| `--disable-particles` | Disable particle emitters. |
| `--disable-mouse` | Disable cursor interaction. |
| `--disable-parallax` | Disable camera parallax. |
| `--no-fullscreen-pause` | Keep rendering while a fullscreen window covers the output. |
| `--battery-fps <N>` | FPS cap when running on battery power on macOS (default: `30`). |
| `--low-power-fps <N>` | FPS cap when macOS Low Power Mode is enabled (default: `15`, `0` = pause). |
| `--pause-on-battery` | Pause playback completely while on battery power. |
| `--pause-on-low-power` | Pause playback completely while Low Power Mode is active. |
| `--no-power-save` | Disable automatic battery, Low Power Mode, and thermal throttling. |
| `--list-displays` | List connected display names/IDs and exit. |
| `--set-property <k=v>` | Override a `project.json` user property. |
| `--list-properties <ID>` | Print configurable properties for a wallpaper and exit. |
| `--assets-dir <DIR>` | Override the Steam Wallpaper Engine `assets/` directory. |
| `--max-render-height <PX>` | Cap internal render height (default: `1440`, also clamps to monitor height). |
| `--effect-scale <0.25..1.0>` | Scale factor for effect scratch framebuffers (default: `1.0`). |
| `--no-static-cache` | Disable static layer baking. |
| `--layer <LAYER>` | Window layer: `background` (default, behind desktop icons on macOS), `bottom`, `top`, or `overlay`. |
| `--stats <SEC>` | Log live FPS, power profile, frame time, and GPU stats every `SEC` seconds. |
| `--headless-render <ID> <OUT.png> [FRAMES]` | Render a wallpaper offscreen (surfaceless EGL on Linux / CGL on macOS) and save a PNG. |
| `--verify-all` | Load and render every installed Workshop wallpaper offscreen to check for errors. |

## Workspace Layout

`kabe` is organized as a 10-crate Rust workspace:

| Crate | Responsibility |
| :--- | :--- |
| `crates/wpe-core` | CLI parser, `project.json` & preset dependency resolver, standalone video loader, asset VFS, user properties |
| `crates/wpe-formats` | Parsers for `PKG`, `TEX` (LZ4/BCn/spritesheets/embedded MP4), `MDL`, `scene.json`, materials, keyframes |
| `crates/wpe-shader` | Wallpaper Engine HLSL/GLSL to GLSL 450/410 Core transpiler, static dependency analyzer, BLAKE3 cache |
| `crates/wpe-script` | QuickJS (`rquickjs`) SceneScript VM with `engine`, `thisLayer`, `thisScene`, `Vec2`/`Vec3`/`Vec4` bindings |
| `crates/wpe-particles` | SoA particle simulator and geometry builder (`Sprite`, `SpriteTrail`, `Rope`, `RopeTrail`) |
| `crates/wpe-video` | FFmpeg + libva/NVDEC C shim (Linux) and native AVFoundation/VideoToolbox + Accelerate Obj-C shim (macOS), plus animated GIF/image decoding |
| `crates/wpe-render` | OpenGL 4.6/4.1 Core renderer (EGL on Linux, CGL/IOSurface on macOS), FBO pool, BC7/ETC fallback, static layer baker, idle-frame skipping, puppet skinning, FreeType2 text, PulseAudio FFT |
| `crates/wpe-wayland` | `zwlr_layer_shell_v1`, `zwp_linux_dmabuf_v1`, `wp_viewporter`, `wl_pointer`, hotplug recovery, Hyprland IPC |
| `crates/wpe-macos` | Native AppKit desktop windows, `AVPlayerLayer` zero-GL video, zero-copy `IOSurface` presentation, occlusion, IOKit battery/Low Power/thermal & sleep observer |
| `crates/wpe-cli` | `kabe` binary entry point, multi-monitor Wayland & macOS runtimes, zero-GL video path, verification tooling |

## Platform & GPU Compatibility

- **macOS (Apple Silicon & Intel):** Native AppKit desktop wallpaper windows (`kCGDesktopWindowLevel + 1`), zero-GL hardware video via `AVFoundation` / Apple Media Engine, zero-copy `IOSurface` + OpenGL 4.1 Core CGL scenes (with automatic CPU decode fallback for BC7/ETC1/ETC2), automatic battery/Low Power Mode/thermal/sleep/occlusion pausing, and Apple Silicon E-core QoS scheduling. Zero Homebrew runtime dependencies.
- **Linux — AMD / Intel (Mesa + VA-API):** Full support, including zero-copy VA-API video decode, VPP scaling, and `EGLImageKHR` video textures. Developed and tested on AMD RDNA 4 (RX 9070 XT, Mesa 26.3).
- **Linux — NVIDIA (Wayland + NVDEC):** Scene wallpapers render through standard `EGL_PLATFORM_WAYLAND_KHR` + OpenGL 4.6 Core (requires `nvidia-drm.modeset=1`, 555+ explicit sync driver recommended). Video wallpapers and embedded MP4 scene textures automatically use FFmpeg NVDEC (`AV_HWDEVICE_TYPE_CUDA`) hardware decoding via FFmpeg's dynamic CUDA loader (no CUDA Toolkit build dependency required), downscaling output to monitor resolution before upload. Set `WPE_HWACCEL=vaapi|nvdec|none` or `WPE_CUDA_DEVICE=<idx>` to override automatic backend selection.

## Contributing

Contributions, bug reports, and pull requests are welcome. Feel free to open an issue or PR for compositor quirks, NVIDIA/NVDEC video decode support, shader edge cases, or distro packaging.

## Acknowledgments

Inspired by [Almamu/linux-wallpaperengine](https://github.com/Almamu/linux-wallpaperengine), which pioneered Wallpaper Engine support on Linux and established the CLI interface that `kabe` maintains compatibility with.

## Requirements & Legal

You must own [Wallpaper Engine](https://store.steampowered.com/app/431960/Wallpaper_Engine/) on Steam. `kabe` reads the official Wallpaper Engine `assets/` directory and your subscribed Workshop items from your local Steam installation (`~/.local/share/Steam/steamapps/...` on Linux and `~/Library/Application Support/Steam/steamapps/...` on macOS by default), or standalone local video files / directories via `--bg`.

This project is an independent open-source renderer licensed under the [MIT License](LICENSE). It is not affiliated with or endorsed by Wallpaper Engine Team.
