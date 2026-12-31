//! Wallpaper Engine SceneScript runtime powered by QuickJS (`rquickjs`).
//!
//! Provides an error-isolated, zero-panic, single-threaded JS runtime that executes
//! Wallpaper Engine ES-module SceneScripts with full support for `Vec2`/`Vec3`/`Vec4`,
//! `Mat3`/`Mat4`, `WEMath`/`WEVector`/`WEColor`, `thisScene`, `thisLayer`, `thisObject`,
//! `IEffect`, `IAnimationLayer`, `IAnimation`, `ITextureAnimation`, `IVideoTexture`,
//! `engine`, `input`, `localStorage`, `shared`, timers, and 16/32/64-band audio buffers.

pub mod runtime;
pub mod scene_bridge;
pub mod timeline;
pub mod transform;

pub use runtime::{MediaInfo, MediaThumbnail, ScriptEngine, ScriptRuntimeStats};
pub use scene_bridge::{
    LayerDirtyFlags, ScriptAnimLayerState, ScriptAttachment, ScriptClip, ScriptEffectState, ScriptLayerKind,
    ScriptLayerState, ScriptSceneState,
    ScriptTarget, ScriptTexAnimState, ScriptValue, ScriptVideoState,
};
pub use timeline::{ScriptTimeline, TimelineKey, TimelineMode};
pub use transform::{SCRIPT_HOOKS, TransformedScript, transform_module, transform_script};
