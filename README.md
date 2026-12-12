<div align="center">

```
 ██╗  ██╗ █████╗ ██████╗ ███████╗
 ██║ ██╔╝██╔══██╗██╔══██╗██╔════╝
 █████╔╝ ███████║██████╔╝█████╗
 ██╔═██╗ ██╔══██║██╔══██╗██╔══╝
 ██║  ██╗██║  ██║██████╔╝███████╗
 ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝   壁
```

### Wallpaper Engine, native. No Windows, no Chromium, no excuses.

**A from-scratch Rust renderer for Steam Wallpaper Engine on Linux (Wayland) and macOS.**

[![Release](https://img.shields.io/github/v/release/KawaseDev/kabe?style=for-the-badge&color=ff3e6c&label=release)](https://github.com/KawaseDev/kabe/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/KawaseDev/kabe/total?style=for-the-badge&color=8a2be2)](https://github.com/KawaseDev/kabe/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-1f6feb?style=for-the-badge)](LICENSE)

[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Wayland](https://img.shields.io/badge/Wayland-wlr--layer--shell-FFBC00?style=flat-square&logo=wayland&logoColor=black)](https://wayland.freedesktop.org/)
[![macOS](https://img.shields.io/badge/macOS-AppKit%20%2B%20AVFoundation%20%2B%20IOSurface-000000?style=flat-square&logo=apple&logoColor=white)](https://developer.apple.com/macos/)
[![OpenGL](https://img.shields.io/badge/OpenGL-4.6%20%2F%204.1%20Core-5586A4?style=flat-square&logo=opengl&logoColor=white)](https://www.opengl.org/)

| 🎞️ **0% GPU** | 🔋 **1.6% CPU** | 📦 **5.7 MB** | 🧩 **521/521** |
| :---: | :---: | :---: | :---: |
| 4K60 video on 2 monitors | video wallpaper on a MacBook, on battery | single macOS binary, zero deps | Workshop + built-in shaders transpiled |

[**Install**](#-install) · [**Usage**](#-usage) · [**Benchmarks**](#-benchmarks) · [**Features**](#-feature-support) · [**CLI**](#%EF%B8%8F-cli-options)

</div>

---

`kabe` renders Steam Wallpaper Engine **scenes, videos, presets, and plain video files** straight onto **Wayland** compositors (`zwlr_layer_shell_v1`) and the **macOS** desktop (native AppKit windows sitting behind your Finder icons).

It's a drop-in replacement for [`linux-wallpaperengine`](https://github.com/Almamu/linux-wallpaperengine): same CLI flags, same scripts, same frontends. The difference is what happens under the hood.

## ⚡ Quick install

**macOS (Apple Silicon)** — one command, no Homebrew, no dependencies:

```bash
curl -fsSL https://github.com/KawaseDev/kabe/releases/download/v0.2.0/kabe-v0.2.0-aarch64-apple-darwin.tar.gz | tar -xz -C /tmp && mkdir -p ~/.local/bin && install -m755 /tmp/kabe-v0.2.0-aarch64-apple-darwin/kabe ~/.local/bin/kabe && (xattr -d com.apple.quarantine ~/.local/bin/kabe 2>/dev/null; true) && ~/.local/bin/kabe --list-displays
```

**Arch / Artix:**

```bash
git clone https://github.com/KawaseDev/kabe.git && cd kabe/packaging/arch && makepkg -si
```

**Anywhere with Rust:**

```bash
cargo install --git https://github.com/KawaseDev/kabe.git wpe-cli
```

Then:

```bash
kabe --bg 2405325321
```

That's it. Your Workshop subscriptions are picked up from your local Steam install. More options in [Install](#-install).

## 🧠 Why kabe

Most Wallpaper Engine ports decode video on the CPU, spin up a full OpenGL context just to play an MP4, render the same scene once per monitor, and quietly eat your laptop battery. `kabe` doesn't.

```text
Video wallpapers (no OpenGL context at all):
  Linux: MP4/WebM -> FFmpeg + VA-API VCN decode -> VA-API VPP (NV12 -> XR24 + HQ scale)
                  -> DRM PRIME fd -> zwp_linux_dmabuf_v1 + wp_viewporter -> Compositor
  macOS: MP4/MOV  -> AVQueuePlayer + AVPlayerLooper (Apple Media Engine)
                  -> AVPlayerLayer -> WindowServer hardware compositor

Scene wallpapers (OpenGL 4.6 Core on Linux / OpenGL 4.1 Core CGL on macOS):
  PKG/TEX/MDL -> Static layer baking + idle-frame skipping + BLAKE3 shader cache + QuickJS SceneScript
              -> Single offscreen render -> Blit to all monitors (EGL on Wayland / zero-copy IOSurface on macOS)
```

- **🎞️ Zero-GL video.** On Linux, video decodes in hardware through VA-API, gets converted `NV12 -> XRGB8888` and downscaled in VA-API VPP (`VA_FILTER_SCALING_HQ`), then lands on Wayland via `zwp_linux_dmabuf_v1` + `wp_viewporter`. On macOS it streams through `AVQueuePlayer` + `AVPlayerLooper` -> `AVPlayerLayer` on the Media Engine and WindowServer. Neither platform creates an OpenGL context.
- **🖥️ One render, every monitor.** Monitors showing the same wallpaper share one scene instance and one render pass. The master framebuffer is blitted to each output's EGL surface (Linux) or a triple-buffered `IOSurface` (macOS).
- **🧵 Lazy zero-copy video textures.** Scenes with several embedded MP4 `.tex` files decode only visible layers, drop idle decoders, and import frames via `EGLImageKHR` (Linux VA-API) or VideoToolbox + Accelerate SIMD with reused buffers (macOS).
- **🧊 Static baking & idle skipping.** A shader analyzer bakes static layers once into cached textures. Settled scenes skip draw calls and compositor swaps completely: `0.0% CPU` at idle.
- **🔋 Knows when to back off.** On Hyprland, `kabe` tracks real fullscreen windows, DPMS state and the global cursor over IPC with zero subprocesses. On macOS it watches battery power (IOKit), Low Power Mode, thermal pressure, display/system sleep, screen lock, and per-display fullscreen/maximized occlusion, all while running on Apple Silicon E-cores (`QOS_CLASS_UTILITY`). Monitor hotplug reattaches surfaces automatically on both.

## 📊 Benchmarks

**Linux** — AMD Radeon RX 9070 XT (Mesa 26.3.1, VA-API 1.24), dual monitors (`2560x1440@240Hz` + `1920x1080@165Hz`) on Hyprland:

| Workload | `kabe` | `linux-wallpaperengine` |
| :--- | :--- | :--- |
| **4K60 56 Mbps H.264 video (2 monitors)** | **+0-2% GPU**, 5.1% CPU, 89 MB RAM | +17-39% GPU, 78.5% CPU, 490 MB RAM |
| **Scene with 5x embedded 4K60 MP4 layers** | **4.75 ms/frame** (0.16 ms GPU) | High VCN/CPU contention |
| **81-layer puppet + 106 SceneScript JS (1440p60, 2 monitors)** | **+8-10% GPU**, 152 MB RAM, 186 ms load | Higher GPU + memory overhead |
| **121 Workshop particle systems combined (5,576 particles)** | **0.299 ms/frame** | - |
| **Stripped release binary** | **7.3 MB** | ~281 MB (with bundled CEF) |

**macOS** — Apple M5 Pro MacBook Pro, on battery, Retina `3024x1964` capped to `1440p` internal render:

| Workload | `kabe` (macOS) | Notes |
| :--- | :--- | :--- |
| **Hardware video wallpaper (`AVFoundation`)** | **1.6–1.8% CPU**, **0% 3D GPU**, 72 MB RAM | Zero OpenGL context, Media Engine + `AVPlayerLayer` |
| **Animated scene (`2560x1440`, particles + JS + text)** | **2.7% CPU**, **0.52 ms GPU**, 100 MB RAM | 30 FPS battery profile, zero-copy `IOSurface` |
| **Static / settled scene** | **0.0% CPU**, **0 draws**, 72 MB RAM | Automatic idle-frame skipping + wakeup backoff |
| **Stripped ARM64 release binary** | **5.7 MB** | Zero Homebrew dependencies required |

The shader transpiler compiles **521/521** tested shader pairs (402 Workshop + 119 built-in Wallpaper Engine shaders) cleanly to GLSL 450 Core under `glslangValidator -l` and Mesa, and targets GLSL 410 Core on macOS.

## ✅ Feature support

| Feature | Status | Notes |
| :--- | :---: | :--- |
| **Scene wallpapers** | ✅ | `PKGV0001-0024`, `TEXV0005` (`TEXB0001-0004`, LZ4, DXT/BCn, PNG/JPEG, spritesheets, embedded MP4) |
| **Video wallpapers** | ✅ | Zero-GL VA-API DMABUF (Linux), NVDEC/software fallback, zero-GL `AVPlayerLayer` + VideoToolbox (macOS), standalone MP4/MOV |
| **Preset wallpapers** | ✅ | Resolves parent Workshop dependencies and overrides automatically |
| **Puppet / skeletal animation** | ✅ | `MDLV0016/0017/0021/0023` + `MDLS`/`MDAT`/`MDLA`/`MDLE`, bone skinning, timeline keyframes |
| **SceneScript (JavaScript)** | ✅ | Embedded QuickJS (`rquickjs`), loads Wallpaper Engine `baseclasses.js` + `jsmodules` |
| **Particles** | ✅ | SoA simulator, `Sprite`, `SpriteTrail`, `Rope`, `RopeTrail`, `starttime` pre-warm |
| **Shaders & post-processing** | ✅ | WE HLSL/GLSL -> GLSL 450/410 Core transpiler, BLAKE3 disk cache, persistent feedback FBOs |
| **Dynamic text layers** | ✅ | FreeType2 (`.ttf`/`.otf`) + native macOS system/CJK fonts, supersampled + mipmapped |
| **Audio visualization** | ✅ | 256-bin FFT spectrum via PulseAudio / PipeWire on Linux (`libpulse-simple.so.0`) |
| **Mouse interaction & parallax** | ✅ | `wl_seat`/`wl_pointer` & Hyprland IPC (Linux); `NSEvent` global cursor & clicks with zero permissions (macOS) |
| **Multi-monitor & hotplug** | ✅ | Per-output `--screen-root`, automatic recovery on disconnect/reconnect |
| **Web wallpapers (CEF)** | ❌ | Left out on purpose. Nobody wants Chromium running their wallpaper. |

## 📦 Install

### 🍎 macOS

**Prebuilt (Apple Silicon).** A standalone 5.7 MB binary that only uses built-in Apple frameworks (`AppKit`, `AVFoundation`, `VideoToolbox`, `IOSurface`, `OpenGL`, `IOKit`):

```bash
curl -fsSL https://github.com/KawaseDev/kabe/releases/download/v0.2.0/kabe-v0.2.0-aarch64-apple-darwin.tar.gz \
  | tar -xz -C /tmp \
  && mkdir -p ~/.local/bin \
  && install -m755 /tmp/kabe-v0.2.0-aarch64-apple-darwin/kabe ~/.local/bin/kabe \
  && (xattr -d com.apple.quarantine ~/.local/bin/kabe 2>/dev/null; true)
```

If `kabe` isn't found afterwards, put `~/.local/bin` on your `PATH`:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc && source ~/.zshrc
```

**From source (Apple Silicon & Intel).** Needs only the Xcode command line tools and Rust:

```bash
xcode-select --install
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
git clone https://github.com/KawaseDev/kabe.git && cd kabe
cargo build --release -p wpe-cli
mkdir -p ~/.local/bin && install -m755 target/release/kabe ~/.local/bin/kabe
```

### 🐧 Linux

On Linux, `kabe` links against FFmpeg, libva, OpenGL/EGL, Wayland and FreeType2. `libpulse-simple` is loaded at runtime for audio reactivity.

<details>
<summary><b>Build dependencies per distro</b></summary>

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

</details>

**Arch Linux / Artix (`PKGBUILD`):**

```bash
git clone https://github.com/KawaseDev/kabe.git
cd kabe/packaging/arch
makepkg -si
```

**Void Linux:** prebuilt `x86_64` glibc tarballs are on [GitHub Releases](https://github.com/KawaseDev/kabe/releases) (runtime packages: `ffmpeg6 libva wayland MesaLib freetype`). An `xbps-src` template lives at [`packaging/void/template`](packaging/void/template).

**Cargo:**

```bash
cargo install --git https://github.com/KawaseDev/kabe.git wpe-cli
```

**From source:**

```bash
git clone https://github.com/KawaseDev/kabe.git
cd kabe
cargo build --release -p wpe-cli
install -Dm755 target/release/kabe ~/.local/bin/kabe
```

## 🚀 Usage

Same flags as `linux-wallpaperengine`, on both **macOS** and **Linux (Wayland)**.

### 🍎 macOS

```bash
# List connected displays (names, IDs, resolutions, refresh rates)
kabe --list-displays

# Play a plain MP4/MOV on all displays (zero OpenGL, Media Engine only)
kabe --bg ~/Movies/wallpaper.mp4 --silent

# Play a Workshop folder or Steam Workshop ID on one display
kabe --screen-root "Built-in Retina Display" --bg /path/to/wallpaper --stats 5

# Multi-monitor (same wallpaper = one render pass / one hardware video stream)
kabe --silent \
  --screen-root main --bg 2405325321 \
  --screen-root display-1 --bg 2405325321

# Squeeze the battery harder (24 FPS on battery, pause in Low Power Mode)
kabe --bg /path/to/wallpaper --battery-fps 24 --pause-on-low-power
```

#### 🔋 Battery & power management

On macOS, `kabe` adapts to your MacBook's power state with zero config:

- **On battery (IOKit):** caps scenes to `30` FPS (`--battery-fps`) and effect FBO scale to `0.75x`.
- **Low Power Mode:** drops to `15` FPS and `0.50x` effect scale, or pauses entirely with `--pause-on-low-power`.
- **Thermal pressure:** throttles at `Serious`, pauses at `Critical`.
- **Occlusion, sleep & lock:** pauses rendering and halts `AVPlayer` when a fullscreen/maximized app covers a display, the display or system sleeps, or the screen locks (and sets `preventsDisplaySleepDuringVideoPlayback = NO`).
- **E-cores only:** wallpaper work runs at `QOS_CLASS_UTILITY`, so the P-cores stay asleep.

### 🐧 Linux (Wayland)

```bash
# Run a Steam Workshop wallpaper by ID on one monitor
kabe --screen-root DP-2 --bg 2405325321

# Multiple monitors (identical wallpapers share one render pass)
kabe --fps 60 --silent \
  --screen-root DP-2 --bg 2405325321 \
  --screen-root HDMI-A-2 --bg 2405325321

# Local wallpaper folder with custom user properties
kabe --screen-root DP-2 --bg /path/to/wallpaper \
  --scaling fill \
  --set-property "schemecolor=0.1 0.2 0.4" \
  --set-property "clock_24h=true"

# See which user properties a wallpaper exposes
kabe --list-properties 2405325321
```

## 🎛️ CLI options

<details open>
<summary><b>All flags</b></summary>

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
| `--battery-fps <N>` | FPS cap on battery power on macOS (default: `30`). |
| `--low-power-fps <N>` | FPS cap in macOS Low Power Mode (default: `15`, `0` = pause). |
| `--pause-on-battery` | Pause playback completely on battery power. |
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

</details>

## 🏗️ Workspace layout

A 10-crate Rust workspace:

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

## 🎮 Platform & GPU compatibility

- **🍎 macOS (Apple Silicon & Intel):** native AppKit desktop windows (`kCGDesktopWindowLevel + 1`), zero-GL hardware video via `AVFoundation` / Apple Media Engine, zero-copy `IOSurface` + OpenGL 4.1 Core CGL scenes (with CPU decode fallback for BC7/ETC1/ETC2), automatic battery/Low Power Mode/thermal/sleep/occlusion pausing, and E-core QoS scheduling. No Homebrew runtime dependencies.
- **🟥 Linux — AMD / Intel (Mesa + VA-API):** full support, including zero-copy VA-API video decode, VPP scaling, and `EGLImageKHR` video textures. Developed and tested on AMD RDNA 4 (RX 9070 XT, Mesa 26.3).
- **🟩 Linux — NVIDIA (Wayland + NVDEC):** scenes render through `EGL_PLATFORM_WAYLAND_KHR` + OpenGL 4.6 Core (needs `nvidia-drm.modeset=1`; a 555+ explicit-sync driver is recommended). Video wallpapers and embedded MP4 textures use FFmpeg NVDEC (`AV_HWDEVICE_TYPE_CUDA`) through FFmpeg's dynamic CUDA loader (no CUDA Toolkit needed to build), downscaled to monitor resolution before upload. Override backend selection with `WPE_HWACCEL=vaapi|nvdec|none` or `WPE_CUDA_DEVICE=<idx>`.

## 🤝 Contributing

Bug reports and PRs are welcome, especially for compositor quirks, NVIDIA/NVDEC video decode, shader edge cases, and distro packaging. If a wallpaper renders wrong, `kabe --headless-render <ID> out.png` plus the Workshop ID makes a great issue.

## 🙏 Acknowledgments

Inspired by [Almamu/linux-wallpaperengine](https://github.com/Almamu/linux-wallpaperengine), which pioneered Wallpaper Engine on Linux and established the CLI that `kabe` stays compatible with.

## ⚖️ Requirements & legal

You need to own [Wallpaper Engine](https://store.steampowered.com/app/431960/Wallpaper_Engine/) on Steam. `kabe` reads the official Wallpaper Engine `assets/` directory and your subscribed Workshop items from your local Steam install (`~/.local/share/Steam/steamapps/...` on Linux, `~/Library/Application Support/Steam/steamapps/...` on macOS by default), or any local video file / directory you pass with `--bg`.

`kabe` is an independent open-source renderer under the [MIT License](LICENSE). It is not affiliated with or endorsed by the Wallpaper Engine Team.

<div align="center">

**壁** — *made with Rust and spite for CPU video decoding.*

</div>
