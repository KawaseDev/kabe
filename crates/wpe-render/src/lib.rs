//! High-performance OpenGL 4.5+ Core (`glow`) Wallpaper Engine Scene Renderer.
//!
//! Features:
//! - Surfaceless + Wayland EGL context management with zero-copy DMABUF texture import
//! - Pooled offscreen FBO allocator with smart blur/bloom downsampling & adaptive GPU budget
//! - Zero-CPU-decompression compressed texture uploads (DXT1/DXT3/DXT5/BC7) + video/GIF textures
//! - Deduplicated GLSL 450 Core shader compiler & uniform reflector
//! - Change-cached UTF-8 / CJK text renderer (`rusttype` + `fontconfig`)
//! - Optional lightweight PulseAudio/PipeWire FFT audio spectrum capture
//! - Static layer caching/baking, GPU & CPU puppet skeletal skinning, full effect pipeline,
//!   SoA particles, bloom, and single-render multi-monitor blitting

pub mod audio;
#[cfg(target_os = "macos")]
pub mod cgl_ctx;
#[cfg(target_os = "linux")]
pub mod egl_ctx;
#[cfg(target_os = "macos")]
pub use cgl_ctx as egl_ctx;
pub mod fbo_pool;
pub mod gpu_tex;
pub mod scene_renderer;
pub mod shader_gl;
pub mod text;

pub use audio::{AudioCapture, AudioSpectrum};
pub use egl_ctx::{EglContext, EglDmaBufImporter, EglSurfaceTarget, ImportedDmaBuf};
pub use fbo_pool::{Fbo, FboPool, compute_effect_fbo_size};
pub use gpu_tex::{AnimatedTexSource, GpuTexture};
pub use scene_renderer::{CursorEventKind, RenderOptions, RenderStats, SceneRenderer};
pub use shader_gl::{GlProgram, ProgramCache};
pub use text::TextRenderer;
