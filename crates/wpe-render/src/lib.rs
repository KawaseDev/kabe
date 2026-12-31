//! High-performance OpenGL 4.5+ Core (`glow`) Wallpaper Engine Scene Renderer.
//!
//! Features:
//! - Surfaceless + Wayland EGL context management with zero-copy DMABUF texture import
//! - Pooled offscreen FBO allocator with smart blur/bloom downsampling & adaptive GPU budget
//! - Zero-CPU-decompression compressed texture uploads (DXT1/DXT3/DXT5/BC7) + video/GIF textures
//! - Deduplicated GLSL 450 Core shader compiler & uniform reflector
//! - Change-cached UTF-8 / CJK text renderer (FreeType, HarfBuzz and `fc-match`)
//! - Optional lightweight PulseAudio/PipeWire FFT audio spectrum capture
//! - Static layer caching/baking, GPU & CPU puppet skeletal skinning, full effect pipeline,
//!   SoA particles, bloom, and single-render multi-monitor blitting

pub mod audio;
#[cfg(target_os = "macos")]
pub mod cgl_ctx;
pub mod compare;
#[cfg(target_os = "linux")]
pub mod egl_ctx;
#[cfg(target_os = "macos")]
pub use cgl_ctx as egl_ctx;
pub mod fbo_pool;
pub mod gpu_tex;
pub mod live2d;
pub mod media_art;
pub mod mpris;
pub mod scene_renderer;
mod script_storage;
pub mod shader_gl;
pub mod sound;
pub mod tex_loader;
pub mod text;
pub mod video_gl;
pub mod video_worker;

pub use audio::{AudioCapture, AudioSpectrum, OtherAudioMonitor};
pub use compare::{CompareMetrics, compare_images, compare_rgba_images};
pub use egl_ctx::{EglContext, EglDmaBufImporter, EglSurfaceTarget, ImportedDmaBuf};
pub use fbo_pool::{Fbo, FboPool, compute_effect_fbo_size};
pub use gpu_tex::{AnimatedTexSource, GpuTexture};
pub use live2d::{Live2dAlignment, Live2dLoadReport, Live2dRenderer};
pub use mpris::{MprisMonitor, MprisSnapshot};
pub use scene_renderer::{CursorEventKind, RenderOptions, RenderStats, SceneMotion, SceneRenderer};
pub use shader_gl::{GlProgram, ProgramCache};
pub use sound::{SceneSoundPlayer, SoundLayer, SoundLayerSpec, SoundPlaybackMode, decode_audio_to_stereo_f32};
pub use text::{TextRenderer, TextStyle};
pub use video_gl::YuvPresenter;
