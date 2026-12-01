<div align="center">

# kabe `壁`

**Wayland-native Wallpaper Engine renderer written in Rust**

[![Rust](https://img.shields.io/badge/Rust-2024-DEA584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Wayland](https://img.shields.io/badge/Wayland-wlr--layer--shell-FFBC00?style=flat-square&logo=wayland&logoColor=black)](https://wayland.freedesktop.org/)
[![OpenGL](https://img.shields.io/badge/OpenGL-4.6%20Core-5586A4?style=flat-square&logo=opengl&logoColor=white)](https://www.opengl.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

*Drop-in CLI compatibility with `linux-wallpaperengine`. Zero-copy VA-API video, full SceneScript/puppet support, and a 7 MB single binary.*

</div>

---

`kabe` renders Steam Wallpaper Engine scenes, videos, and presets directly onto Wayland compositors (`zwlr_layer_shell_v1`). Inspired by [linux-wallpaperengine](https://github.com/Almamu/linux-wallpaperengine), it is a from-scratch Rust implementation focused on low GPU load, accurate scene rendering, and drop-in compatibility with existing `linux-wallpaperengine` scripts and frontends.

## Why kabe

Most Wallpaper Engine ports on Linux decode video through CPU pipelines, spin up a full OpenGL context even for plain MP4 files, or re-render identical scenes once per monitor. `kabe` takes a different path:

```text
Video wallpapers (no OpenGL context):
  MP4/WebM -> FFmpeg + VA-API VCN decode -> VA-API VPP (NV12 -> XR24 + HQ scale)
           -> DRM PRIME fd -> zwp_linux_dmabuf_v1 + wp_viewporter -> Compositor

Scene wallpapers (OpenGL 4.6 Core + EGL):
  PKG/TEX/MDL -> Static layer baking + BLAKE3 shader cache + QuickJS SceneScript
              -> Single offscreen render -> Blit to all monitors sharing that scene
```

- **Zero-GL video fast path:** Video wallpapers decode in hardware through VA-API, convert `NV12 -> XRGB8888` and downscale to monitor resolution in VA-API VPP (`VA_FILTER_SCALING_HQ`), and attach directly to Wayland via `zwp_linux_dmabuf_v1` + `wp_viewporter`. No OpenGL context is created.
- **Single-render multi-monitor sharing:** Monitors showing the same wallpaper share one scene instance and one render pass, blitting the master framebuffer to each output's EGL surface.
- **Lazy zero-copy video textures:** Scenes with multiple embedded MP4 `.tex` files decode only visible layers, release idle decoders, and import frames straight into `GL_TEXTURE_2D` via `EGLImageKHR`.
- **Static layer baking:** A static shader analyzer identifies layers unaffected by time, cursor, audio, or scripts and bakes them once into cached textures.
- **Compositor-aware pausing & hotplug:** On Hyprland, `kabe` tracks true fullscreen windows, DPMS state, and global cursor coordinates over Hyprland IPC with zero subprocess spawning. Monitor unplug/replug events reattach layer and EGL surfaces automatically.

## Benchmarks

Measured on an AMD Radeon RX 9070 XT (Mesa 26.3.1, VA-API 1.24) driving dual monitors (`2560x1440@240Hz` + `1920x1080@165Hz`) on Hyprland:

| Workload | `kabe` | `linux-wallpaperengine` |
| :--- | :--- | :--- |
| **4K60 56 Mbps H.264 video (2 monitors)** | **+0-2% GPU**, 5.1% CPU, 89 MB RAM | +17-39% GPU, 78.5% CPU, 490 MB RAM |
| **Scene with 5x embedded 4K60 MP4 layers** | **4.75 ms/frame** (0.16 ms GPU) | High VCN/CPU contention |
| **81-layer puppet + 106 SceneScript JS (1440p60, 2 monitors)** | **+8-10% GPU**, 152 MB RAM, 186 ms load | Higher GPU + memory overhead |
| **121 Workshop particle systems combined (5,576 particles)** | **0.299 ms/frame** | - |
| **Stripped release binary** | **7.3 MB** | ~281 MB (with bundled CEF) |

Shader transpilation compiles 521/521 tested shader pairs (402 Workshop + 119 built-in Wallpaper Engine shaders) cleanly to GLSL 450 Core under `glslangValidator -l` and Mesa.

## Feature Support

| Feature | Status | Notes |
| :--- | :---: | :--- |
| **Scene wallpapers** | Supported | `PKGV0001-0024`, `TEXV0005` (`TEXB0001-0004`, LZ4, DXT/BCn, PNG/JPEG, spritesheets, embedded MP4) |
| **Video wallpapers** | Supported | Zero-copy VA-API DMABUF fast path with software fallback |
| **Preset wallpapers** | Supported | Resolves parent workshop dependencies and overrides automatically |
| **Puppet / skeletal animation** | Supported | `MDLV0016/0017/0021/0023` + `MDLS`/`MDAT`/`MDLA`/`MDLE`, bone skinning, timeline keyframes |
| **SceneScript (JavaScript)** | Supported | Embedded QuickJS (`rquickjs`), loads Wallpaper Engine `baseclasses.js` + `jsmodules` |
| **Particles** | Supported | SoA simulator, `Sprite`, `SpriteTrail`, `Rope`, `RopeTrail`, `starttime` pre-warm |
| **Shaders & post-processing** | Supported | WE HLSL/GLSL -> GLSL 450 Core transpiler, BLAKE3 disk cache, persistent feedback FBOs |
| **Dynamic text layers** | Supported | FreeType2 (`.ttf` and `.otf`), supersampled + mipmapped |
| **Audio visualization** | Supported | 256-bin FFT spectrum via PulseAudio / PipeWire (`libpulse-simple.so.0`) |
| **Mouse interaction & parallax** | Supported | `wl_seat`/`wl_pointer` click and drag on bare desktop, Hyprland IPC global cursor |
| **Multi-monitor & hotplug** | Supported | Per-output `--screen-root`, automatic recovery on monitor disconnect/reconnect |
| **Web wallpapers (CEF)** | Not supported | Intentionally omitted to avoid bundling Chromium |

## Installation

### Dependencies

`kabe` links dynamically against FFmpeg, libva, OpenGL/EGL, Wayland, and FreeType2 (`libpulse-simple` is loaded dynamically at runtime for audio reactivity).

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

`kabe` accepts the same CLI flags as `linux-wallpaperengine`, so existing scripts and wallpaper managers work with a binary swap.

### Basic Examples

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
| `--screen-root <OUTPUT>` | Target Wayland output name (e.g. `DP-2`, `HDMI-A-2`). Repeat for multiple monitors. |
| `--bg <ID\|PATH>` | Steam Workshop ID or path to a wallpaper directory. |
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
| `--set-property <k=v>` | Override a `project.json` user property. |
| `--list-properties <ID>` | Print configurable properties for a wallpaper and exit. |
| `--assets-dir <DIR>` | Override the Steam Wallpaper Engine `assets/` directory. |
| `--max-render-height <PX>` | Cap internal render height (default: `1440`, also clamps to monitor height). |
| `--effect-scale <0.25..1.0>` | Scale factor for effect scratch framebuffers (default: `1.0`). |
| `--no-static-cache` | Disable static layer baking. |
| `--layer <LAYER>` | Wayland layer-shell layer: `background` (default), `top`, or `overlay`. |
| `--stats <SEC>` | Log live FPS, frame time, and GPU stats every `SEC` seconds. |
| `--headless-render <ID> <OUT.png> [FRAMES]` | Render a wallpaper offscreen via surfaceless EGL and save a PNG. |
| `--verify-all` | Load and render every installed Workshop wallpaper offscreen to check for errors. |

## Workspace Layout

`kabe` is organized as a 9-crate Rust workspace:

| Crate | Responsibility |
| :--- | :--- |
| `crates/wpe-core` | CLI parser, `project.json` & preset dependency resolver, asset VFS, user properties |
| `crates/wpe-formats` | Parsers for `PKG`, `TEX` (LZ4/BCn/spritesheets/embedded MP4), `MDL`, `scene.json`, materials, keyframes |
| `crates/wpe-shader` | Wallpaper Engine HLSL/GLSL to GLSL 450 Core transpiler, static dependency analyzer, BLAKE3 cache |
| `crates/wpe-script` | QuickJS (`rquickjs`) SceneScript VM with `engine`, `thisLayer`, `thisScene`, `Vec2`/`Vec3`/`Vec4` bindings |
| `crates/wpe-particles` | SoA particle simulator and geometry builder (`Sprite`, `SpriteTrail`, `Rope`, `RopeTrail`) |
| `crates/wpe-video` | FFmpeg + libva C shim for VA-API decode, hardware VPP color/scale, DMABUF export, and animated GIF/image decoding |
| `crates/wpe-render` | OpenGL 4.6 Core + EGL renderer, FBO pool, static layer baker, puppet skinning, FreeType2 text, PulseAudio FFT |
| `crates/wpe-wayland` | `zwlr_layer_shell_v1`, `zwp_linux_dmabuf_v1`, `wp_viewporter`, `wl_pointer`, hotplug recovery, Hyprland IPC |
| `crates/wpe-cli` | `kabe` binary entry point, multi-monitor runtime, zero-GL video path, verification tooling |

## GPU Compatibility

- **AMD / Intel (Mesa + VA-API):** Full support, including zero-copy VA-API video decode, VPP scaling, and `EGLImageKHR` video textures. Developed and tested on AMD RDNA 4 (RX 9070 XT, Mesa 26.3).
- **NVIDIA (Wayland + NVDEC):** Scene wallpapers render through standard `EGL_PLATFORM_WAYLAND_KHR` + OpenGL 4.6 Core (requires `nvidia-drm.modeset=1`, 555+ explicit sync driver recommended). Video wallpapers and embedded MP4 scene textures automatically use FFmpeg NVDEC (`AV_HWDEVICE_TYPE_CUDA`) hardware decoding via FFmpeg's dynamic CUDA loader (no CUDA Toolkit build dependency required), downscaling output to monitor resolution before upload. Set `WPE_HWACCEL=vaapi|nvdec|none` or `WPE_CUDA_DEVICE=<idx>` to override automatic backend selection.

## Contributing

Contributions, bug reports, and pull requests are welcome. Feel free to open an issue or PR for compositor quirks, NVIDIA/NVDEC video decode support, shader edge cases, or distro packaging.

## Acknowledgments

Inspired by [Almamu/linux-wallpaperengine](https://github.com/Almamu/linux-wallpaperengine), which pioneered Wallpaper Engine support on Linux and established the CLI interface that `kabe` maintains compatibility with.

## Requirements & Legal

You must own [Wallpaper Engine](https://store.steampowered.com/app/431960/Wallpaper_Engine/) on Steam. `kabe` reads the official Wallpaper Engine `assets/` directory and your subscribed Workshop items from your local Steam installation (`~/.local/share/Steam/steamapps/common/wallpaper_engine/assets` and `~/.local/share/Steam/steamapps/workshop/content/431960` by default).

This project is an independent open-source renderer licensed under the [MIT License](LICENSE). It is not affiliated with or endorsed by Wallpaper Engine Team.
