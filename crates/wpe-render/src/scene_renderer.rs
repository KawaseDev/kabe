use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use ahash::{AHashMap, AHashSet};
use anyhow::{Context, Result, anyhow};
use bytemuck::{Pod, Zeroable};
use glam::{EulerRot, Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use glow::HasContext;
use serde_json::Value as JsonValue;
use tracing::{debug, info, warn};
use wpe_core::{
    AssetBytes, AssetResolver, ClampMode, PerfConfig, ProjectInfo, ScalingMode, UserProperties,
    normalize_asset_path,
};
use wpe_formats::{
    DynamicVal, EffectData, EffectPass, ImageObject, MaterialData, MaterialPass, MdlFile,
    ModelData, ObjectEffect, ObjectKind, ParticleDef, SceneData, SceneObject, ShaderValue, TexFile,
    TexFormat, TexLayout, TextObject, VFLAG_BLEND_WEIGHTS,
};
use wpe_particles::UpdateContext;
use wpe_script::{
    MediaInfo, MediaThumbnail, ScriptAnimLayerState, ScriptEffectState, ScriptEngine, ScriptLayerState,
    ScriptSceneState, ScriptTarget, ScriptTexAnimState, ScriptValue,
};
use wpe_shader::{
    ShaderDiskCache, ShaderInput, extract_pair_metadata, transpile_cached,
};

use crate::audio::{AudioCapture, AudioSpectrum};
use crate::egl_ctx::EglDmaBufImporter;
use crate::fbo_pool::{Fbo, FboPool, compute_effect_fbo_size};
use crate::gpu_tex::GpuTexture;
use crate::media_art::MediaCover;
use crate::mpris::{MprisMonitor, MprisSnapshot};
use crate::script_storage;
use crate::shader_gl::{
    ATTR_BLEND_INDICES, ATTR_BLEND_WEIGHTS, ATTR_COLOR, ATTR_EXTRA_VEC4, ATTR_NORMAL,
    ATTR_POSITION, ATTR_TANGENT, ATTR_TEXCOORD, GlProgram, ProgramCache,
};
use crate::sound::{SceneSoundPlayer, SoundLayerSpec, SoundPlaybackMode};
use crate::tex_loader::TexLoader;
use crate::text::{TextRenderer, TextStyle};

mod budget;
mod compose;
mod lights;
mod motion;
mod particles;
mod puppet;
mod scripts;
mod video_control;
mod view;

pub use motion::SceneMotion;

// ============================================================================
// Public configuration & telemetry structs
// ============================================================================

/// Interactive pointer event forwarded into Wallpaper Engine SceneScripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorEventKind {
    Down,
    Up,
    Move,
    Click,
    Enter,
    Leave,
}

/// Runtime rendering switches (audio, particles, mouse, parallax, VA-API, DMABUF).
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub silent: bool,
    pub volume: f32,
    pub disable_particles: bool,
    pub disable_mouse: bool,
    pub disable_parallax: bool,
    pub prefer_vaapi: bool,
    /// Optional zero-copy VA-API DMABUF -> `EGLImageKHR` -> `GL_TEXTURE_2D` importer
    /// (typically obtained from [`crate::EglContext::dmabuf_importer`]).
    pub dmabuf_importer: Option<EglDmaBufImporter>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            silent: false,
            volume: 1.0,
            disable_particles: false,
            disable_mouse: false,
            disable_parallax: false,
            prefer_vaapi: true,
            dmabuf_importer: None,
        }
    }
}

/// Per-frame renderer diagnostics & optimization telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub effect_passes: u32,
    pub baked_static_layers: u32,
    pub active_particles: u32,
    pub shader_errors: u32,
    pub gpu_time_ms: f32,
    pub fbo_pool_count: usize,
    pub total_layers: usize,
    pub visible_layers: usize,
    pub dynamic_effect_scale: f32,
}

// ============================================================================
// Built-in GLSL 450 core shaders (blit, fallback textured quad, particles, bloom)
// ============================================================================

const BUILTIN_QUAD_VERT: &str = r#"#version 450 core
in vec3 a_Position;
in vec2 a_TexCoord;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 g_Texture0Rotation;
uniform vec2 g_Texture0Translation;
uniform int u_UseSpriteXform;
out vec2 v_TexCoord;
void main() {
    gl_Position = g_ModelViewProjectionMatrix * vec4(a_Position, 1.0);
    if (u_UseSpriteXform != 0) {
        v_TexCoord = g_Texture0Translation + a_TexCoord.x * g_Texture0Rotation.xy + a_TexCoord.y * g_Texture0Rotation.zw;
    } else {
        v_TexCoord = a_TexCoord;
    }
}
"#;

const BUILTIN_QUAD_FRAG: &str = concat!(
    r#"#version 450 core
in vec2 v_TexCoord;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture4;
uniform vec4 g_Color4;
uniform int u_TexFormat;
uniform int u_BlendMode;
uniform vec2 u_ScreenInv;
layout(location = 0) out vec4 fragColor;

"#,
    include_str!("scene_renderer/blend_modes.glsl"),
    r#"
void main() {
    vec4 c = texture(g_Texture0, v_TexCoord);
    if (u_TexFormat == 8 || u_TexFormat == 10) {
        c = c.rrrg;
    } else if (u_TexFormat == 9 || u_TexFormat == 11) {
        c = vec4(1.0, 1.0, 1.0, c.r);
    }
    c *= g_Color4;
    if (u_BlendMode > 0) {
        vec2 suv = gl_FragCoord.xy * u_ScreenInv;
        vec4 screen = texture(g_Texture4, suv);
        fragColor = vec4(_apply_blend(u_BlendMode, screen.rgb, c.rgb, clamp(c.a, 0.0, 1.0)), screen.a);
    } else {
        fragColor = c;
    }
}
"#
);

const BUILTIN_BLIT_VERT: &str = r#"#version 450 core
out vec2 v_Uv;
void main() {
    // Fullscreen single triangle (3 vertices, no VBO required)
    vec2 pos = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(pos, 0.0, 1.0);
    v_Uv = pos * 0.5 + 0.5;
}
"#;

const BUILTIN_BLIT_FRAG: &str = r#"#version 450 core
in vec2 v_Uv;
uniform sampler2D g_Texture0;
uniform vec2 u_UvScale;
uniform vec2 u_UvOffset;
uniform int u_ClipOutside;
uniform int u_FlipY;
uniform vec3 u_ClearColor;
layout(location = 0) out vec4 fragColor;
void main() {
    vec2 base_uv = (u_FlipY != 0) ? vec2(v_Uv.x, 1.0 - v_Uv.y) : v_Uv;
    vec2 uv = (base_uv - 0.5) * u_UvScale + 0.5 + u_UvOffset;
    if (u_ClipOutside != 0 && (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0)) {
        fragColor = vec4(u_ClearColor, 1.0);
        return;
    }
    vec4 c = texture(g_Texture0, uv);
    fragColor = vec4(c.rgb, 1.0);
}
"#;

// The three bloom passes are ports of the stock `downsample_quarter_bloom`,
// `downsample_eighth_blur_v` / `blur_h_bloom` and `combine` shaders.
const BUILTIN_BLOOM_THRESH_FRAG: &str = r#"#version 450 core
in vec2 v_Uv;
uniform sampler2D g_Texture0;
uniform vec2 g_TexelSize;
uniform float g_BloomStrength;
uniform float g_BloomThreshold;
uniform vec3 g_BloomTint;
layout(location = 0) out vec4 fragColor;
void main() {
    vec3 albedo = texture(g_Texture0, v_Uv - g_TexelSize).rgb
        + texture(g_Texture0, v_Uv + g_TexelSize).rgb
        + texture(g_Texture0, v_Uv + vec2(-g_TexelSize.x, g_TexelSize.y)).rgb
        + texture(g_Texture0, v_Uv + vec2(g_TexelSize.x, -g_TexelSize.y)).rgb;
    albedo *= 0.25;
    float scale = max(max(albedo.x, albedo.y), albedo.z);
    albedo *= clamp(scale - g_BloomThreshold, 0.0, 1.0);
    albedo = albedo * 2.0 - dot(vec3(0.2989, 0.5870, 0.1140), albedo);
    fragColor = vec4(max(vec3(0.0), albedo * g_BloomStrength * g_BloomTint), 1.0);
}
"#;

const BUILTIN_BLOOM_BLUR_FRAG: &str = r#"#version 450 core
in vec2 v_Uv;
uniform sampler2D g_Texture0;
uniform vec2 u_TexelDir;
layout(location = 0) out vec4 fragColor;
const float W[7] = float[](0.171834, 0.156756, 0.119007, 0.075189, 0.039533, 0.017298, 0.006299);
void main() {
    vec3 sum = texture(g_Texture0, v_Uv).rgb * W[0];
    for (int i = 1; i < 7; i++) {
        sum += (texture(g_Texture0, v_Uv + u_TexelDir * i).rgb
            + texture(g_Texture0, v_Uv - u_TexelDir * i).rgb) * W[i];
    }
    fragColor = vec4(sum, 1.0);
}
"#;

const BUILTIN_BLOOM_COMBINE_FRAG: &str = r#"#version 450 core
in vec2 v_Uv;
uniform sampler2D g_Texture0;
layout(location = 0) out vec4 fragColor;
void main() {
    fragColor = vec4(texture(g_Texture0, v_Uv).rgb, 0.0);
}
"#;

// ============================================================================
// Internal GPU mesh & resource types
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QuadVertex {
    pos: [f32; 3],
    uv: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PuppetStaticVertex {
    uv: [f32; 2],
    normal: [f32; 3],
    tangent: [f32; 4],
    blend_indices: [u32; 4],
    blend_weights: [f32; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlendMode {
    Normal,
    Translucent,
    Additive,
    Multiply,
    Screen,
    Lighten,
    Darken,
}

impl BlendMode {
    fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "translucent" | "alpha" | "alphablend" => Self::Translucent,
            "additive" | "add" | "additivelight" => Self::Additive,
            "multiply" | "multiplicative" => Self::Multiply,
            "screen" => Self::Screen,
            "lighten" | "max" => Self::Lighten,
            "darken" | "min" => Self::Darken,
            _ => Self::Normal,
        }
    }

    fn apply(self, gl: &glow::Context) {
        unsafe {
            match self {
                Self::Normal => {
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.disable(glow::BLEND);
                }
                Self::Translucent => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.blend_func_separate(
                        glow::SRC_ALPHA,
                        glow::ONE_MINUS_SRC_ALPHA,
                        glow::ONE,
                        glow::ONE_MINUS_SRC_ALPHA,
                    );
                }
                Self::Additive => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE, glow::ZERO, glow::ONE);
                }
                Self::Multiply => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.blend_func_separate(
                        glow::DST_COLOR,
                        glow::ONE_MINUS_SRC_ALPHA,
                        glow::ZERO,
                        glow::ONE,
                    );
                }
                Self::Screen => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation(glow::FUNC_ADD);
                    gl.blend_func_separate(
                        glow::ONE,
                        glow::ONE_MINUS_SRC_COLOR,
                        glow::ZERO,
                        glow::ONE,
                    );
                }
                Self::Lighten => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation_separate(glow::MAX, glow::FUNC_ADD);
                    gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE, glow::ZERO, glow::ONE);
                }
                Self::Darken => {
                    gl.enable(glow::BLEND);
                    gl.blend_equation_separate(glow::MIN, glow::FUNC_ADD);
                    gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE, glow::ZERO, glow::ONE);
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TexBinding {
    Unbound,
    Asset(usize),
    Previous,
    FullFrameBuffer,
    NamedFbo(String),
}

struct TexStore {
    textures: Vec<GpuTexture>,
    by_key: AHashMap<String, usize>,
    white: usize,
    transparent: usize,
    black: usize,
    flat_normal: usize,
    soft_radial_glow: usize,
    dmabuf_importer: Option<EglDmaBufImporter>,
    max_video_size: Option<(u32, u32)>,
    /// Texture indices bound to `$mediaThumbnail` / `$mediaPreviousThumbnail`.
    media_slots: AHashMap<usize, MediaSlot>,
    /// Video textures scripts control, by texture index.
    video_controls: AHashMap<usize, video_control::VideoControl>,
    media_cover: Option<GpuTexture>,
    media_previous_cover: Option<GpuTexture>,
    /// Only set while a scene is loading.
    loader: Option<TexLoader>,
}

/// Album cover slot, shows the material's own texture while there is no cover.
struct MediaSlot {
    previous: bool,
    placeholder: Option<usize>,
}

impl TexStore {
    fn new(
        gl: &glow::Context,
        dmabuf_importer: Option<EglDmaBufImporter>,
        max_video_size: Option<(u32, u32)>,
    ) -> Result<Self> {
        let white_tex = GpuTexture::create_solid_rgba(gl, [255, 255, 255, 255])?;
        let trans_tex = GpuTexture::create_solid_rgba(gl, [0, 0, 0, 0])?;
        let black_tex = GpuTexture::create_solid_rgba(gl, [0, 0, 0, 255])?;
        let flat_tex = GpuTexture::create_solid_rgba(gl, [128, 128, 255, 255])?;
        let glow_tex = create_soft_radial_glow(gl)?;
        Ok(Self {
            textures: vec![white_tex, trans_tex, black_tex, flat_tex, glow_tex],
            by_key: AHashMap::new(),
            white: 0,
            transparent: 1,
            black: 2,
            flat_normal: 3,
            soft_radial_glow: 4,
            dmabuf_importer,
            max_video_size,
            media_slots: AHashMap::new(),
            video_controls: AHashMap::new(),
            media_cover: None,
            media_previous_cover: None,
            loader: None,
        })
    }

    fn add_media_slot(
        &mut self,
        gl: &glow::Context,
        previous: bool,
        placeholder: Option<usize>,
    ) -> Option<usize> {
        let idx = self.textures.len();
        self.textures.push(GpuTexture::create_solid_rgba(gl, [0, 0, 0, 0]).ok()?);
        self.media_slots.insert(idx, MediaSlot { previous, placeholder });
        Some(idx)
    }

    fn set_media_cover(&mut self, gl: &glow::Context, cover: Option<&MediaCover>) {
        let next = cover.and_then(|c| {
            GpuTexture::from_cover(gl, c)
                .map_err(|e| warn!(error = %e, "failed uploading album cover"))
                .ok()
        });
        if let Some(old) = std::mem::replace(&mut self.media_cover, next)
            && let Some(mut older) = self.media_previous_cover.replace(old)
        {
            older.destroy(gl);
        }
    }

    /// Whether `idx` is an album cover slot that has a cover right now.
    fn shows_cover(&self, idx: usize) -> bool {
        self.media_slots.get(&idx).is_some_and(|slot| {
            if slot.previous { self.media_previous_cover.is_some() } else { self.media_cover.is_some() }
        })
    }

    /// Lets an animated placeholder play whenever the slot showing it is visible.
    fn mark_media_placeholders(&self, active_mask: &mut [bool]) {
        for (idx, slot) in &self.media_slots {
            if active_mask[*idx]
                && let Some(p) = slot.placeholder
            {
                active_mask[p] = true;
            }
        }
    }

    fn len(&self) -> usize {
        self.textures.len()
    }

    fn load_asset(
        &mut self,
        gl: &glow::Context,
        resolver: &AssetResolver,
        effect_dir: Option<&str>,
        name: &str,
        prefer_vaapi: bool,
    ) -> Option<usize> {
        // Preserve meaningful leading/trailing spaces in Workshop filenames (only strip CR/LF/TAB)
        let cleaned = name.trim_matches(|ch| matches!(ch, '\r' | '\n' | '\t'));
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            return None;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower == "util/white" || lower == "white" || lower == "materials/util/white" {
            return Some(self.white);
        }
        if lower == "util/black" || lower == "black" || lower == "materials/util/black" {
            return Some(self.black);
        }
        if lower == "util/flatnormal" || lower == "materials/util/flatnormal" {
            return Some(self.flat_normal);
        }

        let norm = normalize_asset_path(cleaned);
        let norm_trimmed = normalize_asset_path(trimmed);
        let cache_key = format!("asset:{}", norm.to_ascii_lowercase());
        if let Some(&idx) = self.by_key.get(&cache_key) {
            return Some(idx);
        }

        let mut candidates = Vec::with_capacity(12);
        let mut push_variants = |n: &str| {
            if n.to_ascii_lowercase().ends_with(".tex") {
                candidates.push(n.to_string());
            } else {
                candidates.push(format!("{n}.tex"));
                candidates.push(format!("materials/{n}.tex"));
                candidates.push(format!("textures/{n}.tex"));
                candidates.push(n.to_string());
                candidates.push(format!("materials/{n}"));
            }
            if let Some(ed) = effect_dir {
                candidates.push(format!("{ed}/materials/{n}.tex"));
                candidates.push(format!("{ed}/{n}.tex"));
            }
        };
        push_variants(&norm);
        if norm_trimmed != norm {
            push_variants(&norm_trimmed);
        }

        self.upload_decoded(gl, false);
        for cand in &candidates {
            if let Ok(bytes) = resolver.open_asset(cand) {
                let file_key = format!("file:{}:{}", bytes.file.display(), bytes.range.start);
                if let Some(&idx) = self.by_key.get(&file_key) {
                    self.by_key.insert(cache_key, idx);
                    return Some(idx);
                }
                match TexLayout::parse(&bytes) {
                    Ok(layout) => match self.add_tex(gl, layout, bytes, prefer_vaapi) {
                        Ok(idx) => {
                            self.by_key.insert(cache_key, idx);
                            self.by_key.insert(file_key, idx);
                            return Some(idx);
                        }
                        Err(e) => {
                            warn!(asset = %cand, error = %e, "failed uploading TEX to GL");
                            return None;
                        }
                    },
                    Err(_) => {
                        // Some loose assets may be PNG/JPG/GIF directly.
                        if let Ok(img) = wpe_video::AnimatedImage::from_bytes(&bytes) {
                            if let Ok(gpu_tex) = upload_animated_image_direct(gl, img) {
                                let idx = self.textures.len();
                                self.textures.push(gpu_tex);
                                self.by_key.insert(cache_key, idx);
                                return Some(idx);
                            }
                        }
                    }
                }
            }
        }

        debug!(asset = %name, "texture asset not found");
        None
    }

    fn add_tex(
        &mut self,
        gl: &glow::Context,
        layout: TexLayout,
        bytes: AssetBytes,
        prefer_vaapi: bool,
    ) -> Result<usize> {
        let idx = self.textures.len();
        if layout.is_video {
            let importer = self.dmabuf_importer.clone();
            self.textures.push(GpuTexture::from_video_layout(
                gl, &layout, &bytes, prefer_vaapi, importer, self.max_video_size,
            )?);
            return Ok(idx);
        }
        let loader = match &mut self.loader {
            Some(loader) => loader,
            none => none.insert(TexLoader::start()?),
        };
        self.textures.push(GpuTexture::pending(self.textures[self.transparent].tex, &layout));
        loader.submit(idx, layout, bytes);
        Ok(idx)
    }

    /// Uploads textures the background threads are done with, all of them with `wait`.
    fn upload_decoded(&mut self, gl: &glow::Context, wait: bool) {
        let Some(loader) = &mut self.loader else {
            return;
        };
        while let Some((idx, decoded)) = loader.next_decoded(wait) {
            let uploaded = decoded.and_then(|file| GpuTexture::upload_tex_file(gl, &file, false, None, None));
            match uploaded.or_else(|e| {
                warn!(error = %e, "failed loading TEX");
                GpuTexture::create_solid_rgba(gl, [0, 0, 0, 0])
            }) {
                Ok(tex) => self.textures[idx] = tex,
                Err(e) => warn!(error = %e, "failed creating fallback texture"),
            }
        }
        if wait {
            self.loader = None;
        }
    }

    fn load_external(
        &mut self,
        gl: &glow::Context,
        path: &Path,
        prefer_vaapi: bool,
    ) -> Option<usize> {
        let key = format!("ext:{}", path.display());
        if let Some(&idx) = self.by_key.get(&key) {
            return Some(idx);
        }
        match GpuTexture::load_external_file(
            gl,
            path,
            prefer_vaapi,
            self.dmabuf_importer.clone(),
            self.max_video_size,
        ) {
            Ok(gpu_tex) => {
                let idx = self.textures.len();
                self.textures.push(gpu_tex);
                self.by_key.insert(key, idx);
                Some(idx)
            }
            Err(e) => {
                warn!(path = %path.display(), error = %e, "failed loading external preset texture");
                None
            }
        }
    }

    /// Update ONLY animated textures whose index is marked active in `active_mask`,
    /// and release idle hidden video decoders back to lazy state after 2s of invisibility.
    fn update_active(&mut self, gl: &glow::Context, dt: f32, active_mask: &[bool]) -> bool {
        let mut any = false;
        for (tex, _) in self.textures.iter_mut().zip(active_mask).filter(|(_, active)| **active) {
            tex.prepare();
        }
        for (idx, tex) in self.textures.iter_mut().enumerate() {
            if active_mask.get(idx).copied().unwrap_or(false) {
                any |= match self.video_controls.get_mut(&idx) {
                    Some(control) => control.update(tex, gl, dt),
                    None => tex.update(gl, dt),
                };
            } else {
                tex.tick_inactive(gl, dt);
            }
        }
        any
    }

    fn active_dmabuf_count(&self) -> usize {
        self.textures.iter().filter(|t| t.is_dmabuf_active()).count()
    }

    fn get(&self, idx: usize) -> &GpuTexture {
        if let Some(slot) = self.media_slots.get(&idx) {
            let cover = if slot.previous { &self.media_previous_cover } else { &self.media_cover };
            return cover
                .as_ref()
                .unwrap_or_else(|| &self.textures[slot.placeholder.unwrap_or(self.transparent)]);
        }
        self.textures.get(idx).unwrap_or(&self.textures[self.transparent])
    }

    fn destroy_all(&mut self, gl: &glow::Context) {
        let covers = [self.media_cover.take(), self.media_previous_cover.take()];
        for mut tex in self.textures.drain(..).chain(covers.into_iter().flatten()) {
            tex.destroy(gl);
        }
    }
}

fn create_soft_radial_glow(gl: &glow::Context) -> Result<GpuTexture> {
    let mut rgba = vec![0u8; 64 * 64 * 4];
    for y in 0..64usize {
        for x in 0..64usize {
            let dx = (x as f32 + 0.5) / 32.0 - 1.0;
            let dy = (y as f32 + 0.5) / 32.0 - 1.0;
            let d2 = dx * dx + dy * dy;
            let a = if d2 >= 1.0 {
                0.0
            } else {
                (-d2 * 3.2).exp() * (1.0 - d2)
            };
            let idx = (y * 64 + x) * 4;
            rgba[idx] = 255;
            rgba[idx + 1] = 255;
            rgba[idx + 2] = 255;
            rgba[idx + 3] = (a.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let tf = TexFile {
        format: TexFormat::Rgba8888,
        flags: wpe_formats::TexFlags::CLAMP_UVS,
        tex_width: 64,
        tex_height: 64,
        img_width: 64,
        img_height: 64,
        unk0: 0,
        container_version: 3,
        free_image_format: 0,
        payload: wpe_formats::TexPayload::Rgba8 {
            width: 64,
            height: 64,
            data: rgba,
        },
        extra_pages: Vec::new(),
        sprite_frames: Vec::new(),
        gif_width: 64,
        gif_height: 64,
    };
    GpuTexture::upload_tex_file(gl, &tf, false, None, None)
}

fn upload_animated_image_direct(
    gl: &glow::Context,
    img: wpe_video::AnimatedImage,
) -> Result<GpuTexture> {
    let w = img.width;
    let h = img.height;
    let tf = TexFile {
        format: TexFormat::Rgba8888,
        flags: wpe_formats::TexFlags::CLAMP_UVS,
        tex_width: w,
        tex_height: h,
        img_width: w,
        img_height: h,
        unk0: 0,
        container_version: 3,
        free_image_format: 0,
        payload: wpe_formats::TexPayload::Rgba8 {
            width: w,
            height: h,
            data: img.frames[0].rgba.clone(),
        },
        extra_pages: Vec::new(),
        sprite_frames: Vec::new(),
        gif_width: w,
        gif_height: h,
    };
    let mut gpu = GpuTexture::upload_tex_file(gl, &tf, false, None, None)?;
    if img.is_animated() {
        let total = img.total_duration_sec().max(0.01);
        gpu.animated = crate::gpu_tex::AnimatedTexSource::Gif {
            image: img,
            elapsed_sec: 0.0,
            last_frame_idx: 0,
            total_duration_sec: total,
        };
    }
    Ok(gpu)
}

/// Pre-indexed official WE `assets/effects/<eff>/` files for fast effect material & shader lookup.
struct EffectAssetIndex {
    files: AHashMap<String, PathBuf>,
}

impl EffectAssetIndex {
    fn build(assets_dir: &Path) -> Self {
        let mut files = AHashMap::new();
        let eff_root = assets_dir.join("effects");
        let Ok(rd) = std::fs::read_dir(&eff_root) else {
            return Self { files };
        };
        for ent in rd.flatten() {
            let eff_dir = ent.path();
            if !eff_dir.is_dir() {
                continue;
            }
            for sub in ["materials", "shaders"] {
                let sub_dir = eff_dir.join(sub);
                if sub_dir.is_dir() {
                    collect_recursive(&eff_dir, &sub_dir, &mut files);
                }
            }
        }
        Self { files }
    }

    fn read_string(&self, rel_path: &str) -> Option<String> {
        let key = normalize_asset_path(rel_path).to_ascii_lowercase();
        let path = self.files.get(&key)?;
        std::fs::read_to_string(path).ok()
    }
}

fn collect_recursive(base: &Path, dir: &Path, out: &mut AHashMap<String, PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_dir() {
            collect_recursive(base, &p, out);
        } else if let Ok(rel) = p.strip_prefix(base) {
            let key = rel.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
            out.entry(key).or_insert(p);
        }
    }
}

struct PuppetMeshGpu {
    mdl: MdlFile,
    vao: glow::VertexArray,
    pos_vbo: glow::Buffer,
    static_vbo: glow::Buffer,
    ibo: glow::Buffer,
    index_count: i32,
    cpu_skinned_pos: Vec<[f32; 3]>,
    bone_alphas: Vec<f32>,
    blend_weights: Vec<f32>,
}

impl PuppetMeshGpu {
    fn new(gl: &glow::Context, mdl: MdlFile) -> Result<Self> {
        let mut positions: Vec<[f32; 3]> = Vec::with_capacity(mdl.vertices.len());
        let mut statics: Vec<PuppetStaticVertex> = Vec::with_capacity(mdl.vertices.len());
        for v in &mdl.vertices {
            positions.push([v.pos.x, v.pos.y, v.pos.z]);
            statics.push(PuppetStaticVertex {
                uv: [v.uv.x, v.uv.y],
                normal: [v.normal.x, v.normal.y, v.normal.z],
                tangent: [v.tangent.x, v.tangent.y, v.tangent.z, v.tangent.w],
                blend_indices: v.blend_indices,
                blend_weights: v.blend_weights,
            });
        }

        let (vao, pos_vbo, static_vbo, ibo) = unsafe {
            let vao = gl
                .create_vertex_array()
                .map_err(|e| anyhow!("create puppet VAO failed: {e}"))?;
            let pos_vbo = gl
                .create_buffer()
                .map_err(|e| anyhow!("create puppet pos VBO failed: {e}"))?;
            let static_vbo = gl
                .create_buffer()
                .map_err(|e| anyhow!("create puppet static VBO failed: {e}"))?;
            let ibo = gl
                .create_buffer()
                .map_err(|e| anyhow!("create puppet IBO failed: {e}"))?;

            gl.bind_vertex_array(Some(vao));

            // Dynamic position buffer (supports fast in-place CPU skinning when shader lacks SKINNING)
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(pos_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&positions),
                glow::DYNAMIC_DRAW,
            );
            gl.enable_vertex_attrib_array(ATTR_POSITION);
            gl.vertex_attrib_pointer_f32(ATTR_POSITION, 3, glow::FLOAT, false, 12, 0);

            // Static attributes buffer (uv, normal, tangent, blend_indices, blend_weights)
            let stride = std::mem::size_of::<PuppetStaticVertex>() as i32;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(static_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&statics),
                glow::STATIC_DRAW,
            );
            gl.enable_vertex_attrib_array(ATTR_TEXCOORD);
            gl.vertex_attrib_pointer_f32(ATTR_TEXCOORD, 2, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(ATTR_NORMAL);
            gl.vertex_attrib_pointer_f32(ATTR_NORMAL, 3, glow::FLOAT, false, stride, 8);
            gl.enable_vertex_attrib_array(ATTR_TANGENT);
            gl.vertex_attrib_pointer_f32(ATTR_TANGENT, 4, glow::FLOAT, false, stride, 20);
            gl.enable_vertex_attrib_array(ATTR_BLEND_INDICES);
            gl.vertex_attrib_pointer_i32(ATTR_BLEND_INDICES, 4, glow::UNSIGNED_INT, stride, 36);
            gl.enable_vertex_attrib_array(ATTR_BLEND_WEIGHTS);
            gl.vertex_attrib_pointer_f32(ATTR_BLEND_WEIGHTS, 4, glow::FLOAT, false, stride, 52);

            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ibo));
            gl.buffer_data_u8_slice(
                glow::ELEMENT_ARRAY_BUFFER,
                bytemuck::cast_slice(&mdl.indices),
                glow::STATIC_DRAW,
            );

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);
            (vao, pos_vbo, static_vbo, ibo)
        };

        let index_count = mdl.indices.len() as i32;
        let bone_count = mdl.bones.len();
        Ok(Self {
            mdl,
            vao,
            pos_vbo,
            static_vbo,
            ibo,
            index_count,
            cpu_skinned_pos: positions,
            bone_alphas: vec![1.0; bone_count],
            blend_weights: Vec::new(),
        })
    }

    /// Fast zero-allocation CPU position skinning into persistent VBO (used when shader doesn't
    /// declare `g_Bones` / `SKINNING` combo).
    fn upload_cpu_skinned_positions(&mut self, gl: &glow::Context, skin_mats: &[Mat4]) {
        if skin_mats.is_empty() {
            return;
        }
        let max_b = skin_mats.len() - 1;
        for (dst, v) in self.cpu_skinned_pos.iter_mut().zip(self.mdl.vertices.iter()) {
            let mut acc = Vec3::ZERO;
            let mut w_sum = 0.0f32;
            for k in 0..4 {
                let w = v.blend_weights[k];
                if w > 1e-6 {
                    let b = (v.blend_indices[k] as usize).min(max_b);
                    acc += skin_mats[b].transform_point3(v.pos) * w;
                    w_sum += w;
                }
            }
            let p = if w_sum > 1e-4 { acc } else { v.pos };
            *dst = [p.x, p.y, p.z];
        }
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.pos_vbo));
            gl.buffer_sub_data_u8_slice(
                glow::ARRAY_BUFFER,
                0,
                bytemuck::cast_slice(&self.cpu_skinned_pos),
            );
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
    }

    fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_vertex_array(self.vao);
            gl.delete_buffer(self.pos_vbo);
            gl.delete_buffer(self.static_vbo);
            gl.delete_buffer(self.ibo);
        }
    }
}

struct CompiledEffectPass {
    command: Option<String>,
    source: Option<String>,
    target: Option<String>,
    program: Option<Rc<GlProgram>>,
    blending: BlendMode,
    alpha_writing_disabled: bool,
    textures: [TexBinding; 9],
    constants: AHashMap<String, ShaderValue>,
    animated_constants: Vec<(String, DynamicVal<ShaderValue>)>,
    has_animated_tex: bool,
    uses_full_framebuffer: bool,
    uses_composite_fbo: bool,
    is_blur_or_bloom: bool,
}

struct CompiledEffect {
    name: String,
    visible_default: bool,
    fbo_specs: Vec<wpe_formats::EffectFbo>,
    passes: Vec<CompiledEffectPass>,
    persistent_fbos: AHashMap<String, Fbo>,
    uses_full_framebuffer: bool,
    uses_composite_fbo: bool,
    has_animated_tex: bool,
}

impl CompiledEffect {
    fn destroy(&mut self, gl: &glow::Context) {
        for (_, fbo) in self.persistent_fbos.drain() {
            fbo.destroy(gl);
        }
    }
}

struct ImageLayerRuntime {
    solid_layer: bool,
    has_user_texture: bool,
    size: Vec2,
    alignment: String,
    fullscreen: bool,
    passthrough: bool,
    copy_background: bool,
    alpha_writing_disabled: bool,
    is_sprite: bool,
    camera_relative: bool,
    color_blend_mode: i32,
    brightness_default: f32,
    blending: BlendMode,
    program: Rc<GlProgram>,
    using_fallback_shader: bool,
    textures: [TexBinding; 9],
    constants: AHashMap<String, ShaderValue>,
    animated_constants: Vec<(String, DynamicVal<ShaderValue>)>,
    puppet: Option<PuppetMeshGpu>,
    puppet_composite: Option<puppet::PuppetComposite>,
    effects: Vec<CompiledEffect>,
    bake_once: bool,
    baked_fbo: Option<Fbo>,
    sprite_time: f32,
    sprite_frame_idx: usize,
    has_animated_tex: bool,
    has_blendmode_screen_read: bool,
    uses_composite_fbo: bool,
}

struct TextLayerRuntime {
    renderer: TextRenderer,
    font: String,
    style: TextStyle,
    color_blend_mode: i32,
    brightness_default: f32,
    effects: Vec<CompiledEffect>,
    bake_once: bool,
    baked_fbo: Option<Fbo>,
}

enum LayerPayload {
    Image(ImageLayerRuntime),
    Particle(Option<particles::ParticleLayer>),
    Text(TextLayerRuntime),
    Group,
}

impl LayerPayload {
    fn destroy(&mut self, gl: &glow::Context) {
        match self {
            Self::Image(img) => {
                if let Some(ref puppet) = img.puppet {
                    puppet.destroy(gl);
                }
                if let Some(fbo) = img.baked_fbo.take() {
                    fbo.destroy(gl);
                }
                for eff in &mut img.effects {
                    eff.destroy(gl);
                }
            }
            Self::Text(t) => {
                t.renderer.destroy(gl);
                if let Some(fbo) = t.baked_fbo.take() {
                    fbo.destroy(gl);
                }
                for eff in &mut t.effects {
                    eff.destroy(gl);
                }
            }
            Self::Particle(_) | Self::Group => {}
        }
    }
}

struct RuntimeLayer {
    parent_idx: Option<usize>,
    attachment: Option<String>,
    payload: LayerPayload,
    world_mat: Mat4,
    effective_visible: bool,
}

// ============================================================================
// Core SceneRenderer
// ============================================================================

/// High-performance OpenGL 4.5+ Core Wallpaper Engine scene renderer.
/// Renders once per frame into an internal master FBO and blits to any number
/// of monitor surfaces with static layer baking, pooled FBOs, compressed textures,
/// and adaptive GPU frame budget scaling.
pub struct SceneRenderer {
    gl: Arc<glow::Context>,
    perf: PerfConfig,
    opts: RenderOptions,
    user_props: UserProperties,
    scene: SceneData,
    render_w: u32,
    render_h: u32,
    ortho_w: f32,
    ortho_h: f32,
    clear_color: Vec3,
    bloom_enabled: bool,
    bloom_strength: f32,
    bloom_threshold: f32,
    bloom_tint: Vec3,
    parallax_enabled: bool,
    parallax_amount: f32,
    parallax_delay: f32,
    parallax_mouse_influence: f32,
    shake_enabled: bool,
    shake_amplitude: f32,
    shake_roughness: f32,
    shake_speed: f32,

    // Runtime state
    runtime_sec: f32,
    last_dt: f32,
    frame_count: u64,
    pointer_norm: Vec2,
    prev_pointer_norm: Vec2,
    pointer_left_down: bool,
    pointer_left_clicked: bool,
    pointer_initialized: bool,
    parallax_pos: Vec2,
    dynamic_effect_scale: f32,
    last_frame_skipped: bool,
    stats: RenderStats,

    // GPU infrastructure
    fbo_pool: FboPool,
    master_fbo: Fbo,
    bg_copy_fbo: Option<Fbo>,
    scene_composite_fbos: AHashMap<String, Fbo>,
    composite_capture_targets: AHashMap<usize, Vec<String>>,
    /// Composition layer each layer is drawn into, `None` for the scene itself.
    compose_group: Vec<Option<usize>>,
    /// Children of the composition layer being drawn right now.
    compose_source: Option<Fbo>,
    tex_store: TexStore,
    program_cache: ProgramCache,
    builtin_quad: GlProgram,
    particle_gpu: particles::ParticleGpu,
    builtin_blit: GlProgram,
    builtin_bloom_thresh: GlProgram,
    builtin_bloom_blur: GlProgram,
    builtin_bloom_combine: GlProgram,
    unit_quad_vao: glow::VertexArray,
    unit_quad_vbo: glow::Buffer,
    effect_quad_vao: glow::VertexArray,
    effect_quad_vbo: glow::Buffer,
    pixel_quad_vao: glow::VertexArray,
    pixel_quad_vbo: glow::Buffer,
    pixel_quad_size: (u32, u32),
    empty_vao: glow::VertexArray,
    timer_queries: [Option<glow::Query>; 2],
    timer_query_started: [bool; 2],

    // Scene layers, scripts, audio, media
    layers: Vec<RuntimeLayer>,
    topo_order: Vec<usize>,
    script_engine: ScriptEngine,
    loader: scripts::LayerLoader,
    storage_saved_at: f32,
    cursor_inside: AHashSet<usize>,
    cursor_pressed: AHashSet<usize>,
    audio_capture: AudioCapture,
    sound_player: Option<SceneSoundPlayer>,
    mpris_monitor: Option<MprisMonitor>,
    last_mpris_rev: u64,
    media: MprisSnapshot,
    bone_scratch: Vec<f32>,
    draw_order_scratch: Vec<usize>,
    active_tex_mask: Vec<bool>,
    motion: motion::MotionState,
    effect_budget: budget::EffectBudget,
}

impl SceneRenderer {
    /// Load a Wallpaper Engine scene, compile/cache shaders, upload compressed textures,
    /// initialize SceneScripts & particle systems, and prepare static layer baking.
    pub fn load(
        gl: Arc<glow::Context>,
        project: &ProjectInfo,
        resolver: &AssetResolver,
        perf: PerfConfig,
        render_w: u32,
        render_h: u32,
        opts: RenderOptions,
    ) -> Result<Self> {
        let load_start = Instant::now();

        let scene_file = if project.file.is_empty() {
            "scene.json"
        } else {
            project.file.as_str()
        };
        let scene_bytes = resolver
            .read_bytes(scene_file)
            .with_context(|| format!("failed to read {scene_file}"))?;
        let scene = SceneData::parse_bytes(&scene_bytes)
            .with_context(|| format!("failed to parse {scene_file}"))?;

        let props = &project.properties;
        let (ortho_w, ortho_h) = resolve_ortho_size(&scene, render_w.max(1), render_h.max(1));
        // Preserve exact scene `ortho_w / ortho_h` aspect ratio on master FBO (prevents ultrawide
        // or portrait scenes from being squished into 16:9 before blitting!).
        let (rw, rh) = compute_master_fbo_size(
            render_w.max(1),
            render_h.max(1),
            ortho_w,
            ortho_h,
            perf.max_render_height,
        );
        let clear_color = scene.general.clear_color.resolve(props);
        let bloom_enabled = !perf.disable_bloom && scene.general.bloom.resolve(props);
        let bloom_strength = scene.general.bloom_strength.resolve(props);
        let bloom_threshold = scene.general.bloom_threshold.resolve(props);
        let bloom_tint = scene.general.bloom_tint.resolve(props);
        let parallax_enabled = !opts.disable_parallax && scene.general.camera_parallax.resolve(props);
        let parallax_amount = scene.general.camera_parallax_amount.resolve(props);
        let parallax_delay = scene.general.camera_parallax_delay.resolve(props);
        let parallax_mouse_influence = scene.general.camera_parallax_mouse_influence.resolve(props);
        let shake_enabled = scene.general.camera_shake.resolve(props);
        let shake_amplitude = scene.general.camera_shake_amplitude.resolve(props);
        let shake_roughness = scene.general.camera_shake_roughness.resolve(props);
        let shake_speed = scene.general.camera_shake_speed.resolve(props);

        // Built-in core shaders & geometry
        let builtin_quad = GlProgram::compile_builtin(&gl, BUILTIN_QUAD_VERT, BUILTIN_QUAD_FRAG)?;
        let particle_gpu = particles::ParticleGpu::new(&gl)?;
        let builtin_blit = GlProgram::compile_builtin(&gl, BUILTIN_BLIT_VERT, BUILTIN_BLIT_FRAG)?;
        let builtin_bloom_thresh =
            GlProgram::compile_builtin(&gl, BUILTIN_BLIT_VERT, BUILTIN_BLOOM_THRESH_FRAG)?;
        let builtin_bloom_blur =
            GlProgram::compile_builtin(&gl, BUILTIN_BLIT_VERT, BUILTIN_BLOOM_BLUR_FRAG)?;
        let builtin_bloom_combine =
            GlProgram::compile_builtin(&gl, BUILTIN_BLIT_VERT, BUILTIN_BLOOM_COMBINE_FRAG)?;

        // Unit quad centered at origin [-0.5..+0.5] with WE top-down UV (top +0.5 -> v=0, bot -0.5 -> v=1)
        let (unit_quad_vao, unit_quad_vbo) = create_quad_vao(
            &gl,
            &[
                QuadVertex { pos: [-0.5, -0.5, 0.0], uv: [0.0, 1.0] },
                QuadVertex { pos: [ 0.5, -0.5, 0.0], uv: [1.0, 1.0] },
                QuadVertex { pos: [ 0.5,  0.5, 0.0], uv: [1.0, 0.0] },
                QuadVertex { pos: [-0.5, -0.5, 0.0], uv: [0.0, 1.0] },
                QuadVertex { pos: [ 0.5,  0.5, 0.0], uv: [1.0, 0.0] },
                QuadVertex { pos: [-0.5,  0.5, 0.0], uv: [0.0, 0.0] },
            ],
        )?;

        // Effect fullscreen NDC quad preserving top-down FBO orientation (NDC -1 -> v=0, NDC +1 -> v=1)
        let (effect_quad_vao, effect_quad_vbo) = create_quad_vao(
            &gl,
            &[
                QuadVertex { pos: [-1.0, -1.0, 0.0], uv: [0.0, 0.0] },
                QuadVertex { pos: [ 1.0, -1.0, 0.0], uv: [1.0, 0.0] },
                QuadVertex { pos: [ 1.0,  1.0, 0.0], uv: [1.0, 1.0] },
                QuadVertex { pos: [-1.0, -1.0, 0.0], uv: [0.0, 0.0] },
                QuadVertex { pos: [ 1.0,  1.0, 0.0], uv: [1.0, 1.0] },
                QuadVertex { pos: [-1.0,  1.0, 0.0], uv: [0.0, 1.0] },
            ],
        )?;

        // Dynamic pixel-space quad [-w/2..+w/2, -h/2..+h/2] for WE effect passes (e.g. vertex-mode skew/perspective)
        let (pixel_quad_vao, pixel_quad_vbo) = create_dynamic_quad_vao(
            &gl,
            &[
                QuadVertex { pos: [-1.0,  1.0, 0.0], uv: [0.0, 0.0] },
                QuadVertex { pos: [ 1.0,  1.0, 0.0], uv: [1.0, 0.0] },
                QuadVertex { pos: [ 1.0, -1.0, 0.0], uv: [1.0, 1.0] },
                QuadVertex { pos: [-1.0,  1.0, 0.0], uv: [0.0, 0.0] },
                QuadVertex { pos: [ 1.0, -1.0, 0.0], uv: [1.0, 1.0] },
                QuadVertex { pos: [-1.0, -1.0, 0.0], uv: [0.0, 1.0] },
            ],
        )?;

        let empty_vao = unsafe {
            gl.create_vertex_array()
                .map_err(|e| anyhow!("create empty VAO failed: {e}"))?
        };

        #[cfg(target_os = "macos")]
        let timer_queries: [Option<glow::Query>; 2] = [None, None];
        #[cfg(not(target_os = "macos"))]
        let timer_queries = unsafe {
            [gl.create_query().ok(), gl.create_query().ok()]
        };

        let master_fbo = Fbo::allocate(&gl, rw, rh, scene.general.hdr)?;
        let mut tex_store = TexStore::new(&gl, opts.dmabuf_importer.clone(), Some((rw, rh)))?;
        let mut program_cache = ProgramCache::new();
        let disk_cache = ShaderDiskCache::open_default();
        let effect_index = EffectAssetIndex::build(&resolver.assets_dir);
        let fallback_quad_rc = Rc::new(GlProgram::compile_builtin(
            &gl,
            BUILTIN_QUAD_VERT,
            BUILTIN_QUAD_FRAG,
        )?);

        // Build object ID -> index map for parent resolution
        let mut id_to_idx: AHashMap<i32, usize> = AHashMap::with_capacity(scene.objects.len());
        for (idx, obj) in scene.objects.iter().enumerate() {
            id_to_idx.insert(obj.id, idx);
        }

        let mut layers: Vec<RuntimeLayer> = Vec::with_capacity(scene.objects.len());
        let mut script_layers: Vec<ScriptLayerState> = Vec::with_capacity(scene.objects.len());
        let mut shader_errors: u32 = 0;
        let mut scene_uses_audio = false;

        // Pass 1: Load every scene object & build initial ScriptLayerState
        for (idx, obj) in scene.objects.iter().enumerate() {
            let parent_idx = obj
                .parent
                .and_then(|pid| id_to_idx.get(&pid).copied())
                .filter(|&p| p != idx);

            let origin = obj.origin.resolve(props);
            let scale = obj.scale.resolve(props);
            let angles = obj.angles.resolve(props);
            let visible = obj.visible.resolve(props);
            let parallax_depth = obj.parallax_depth.resolve(props);

            let mut sl = ScriptLayerState {
                id: obj.id as i64,
                name: obj.name.clone(),
                parent_index: parent_idx,
                visible,
                alpha: 1.0,
                origin,
                scale,
                angles,
                size: Vec2::ZERO,
                color: Vec3::ONE,
                text: String::new(),
                parallax_depth,
                sort_order: idx as i32,
                ..Default::default()
            };

            let mut payload = match &obj.kind {
                ObjectKind::Image(img) => {
                    let img_rt = load_image_layer(
                        &gl,
                        project,
                        resolver,
                        &effect_index,
                        &disk_cache,
                        &mut tex_store,
                        &mut program_cache,
                        &fallback_quad_rc,
                        img,
                        ortho_w,
                        ortho_h,
                        opts.prefer_vaapi,
                        &mut shader_errors,
                        &mut scene_uses_audio,
                    );
                    sl.alpha = img.alpha.resolve(props);
                    sl.color = img.color.resolve(props);
                    sl.size = img_rt.size;

                    // Populate puppet bones & animation layers in ScriptLayerState
                    if let Some(ref puppet) = img_rt.puppet {
                        sl.bone_names = puppet.mdl.bones.iter().map(|b| b.name.clone()).collect();
                        sl.bone_world_matrices =
                            puppet.mdl.bones.iter().map(|b| b.bind_world).collect();
                        for al in &img.animation_layers {
                            let clip = puppet.mdl.find_clip_by_id(al.animation);
                            let (frame_count, fps, loop_mode) = if let Some(c) = clip {
                                let mode_str = match c.mode {
                                    wpe_formats::ClipMode::Loop => "loop",
                                    wpe_formats::ClipMode::Mirror => "mirror",
                                    wpe_formats::ClipMode::Single => "single",
                                };
                                (c.length.max(1) as f32, c.fps.max(1.0), mode_str.to_string())
                            } else {
                                (30.0, 30.0, "loop".to_string())
                            };
                            sl.anim_layers.push(ScriptAnimLayerState {
                                id: al.id as i64,
                                name: al.name.clone(),
                                animation_id: al.animation as i64,
                                visible: al.visible.resolve(props),
                                rate: al.rate.resolve(props),
                                blend: al.blend.resolve(props),
                                frame: 0.0,
                                frame_count,
                                fps,
                                playing: true,
                                additive: al.additive,
                                loop_mode,
                                ended_triggered: false,
                                remove_at_end: false,
                            });
                        }
                    }

                    // Populate sprite texture animation state if slot 0 has sprite frames
                    if let TexBinding::Asset(t0) = img_rt.textures[0] {
                        let gtex = tex_store.get(t0);
                        if !gtex.sprite_frames.is_empty() {
                            let avg_ft = gtex
                                .sprite_frames
                                .iter()
                                .map(|f| f.frametime.max(0.001))
                                .sum::<f32>()
                                / (gtex.sprite_frames.len() as f32);
                            sl.tex_anim = Some(ScriptTexAnimState {
                                rate: 1.0,
                                frame: 0.0,
                                frame_count: gtex.sprite_frames.len() as f32,
                                fps: (1.0 / avg_ft).clamp(1.0, 120.0),
                                playing: true,
                            });
                        }
                    }

                    for eff in &img_rt.effects {
                        sl.effects.push(ScriptEffectState {
                            name: eff.name.clone(),
                            visible: eff.visible_default,
                            pass_count: eff.passes.len(),
                            uniforms: AHashMap::new(),
                        });
                    }

                    LayerPayload::Image(img_rt)
                }
                ObjectKind::Particle(pobj) => {
                    let loader = particles::ParticleLoader {
                        gl: &gl,
                        resolver,
                        props,
                        perf: &perf,
                        effect_index: &effect_index,
                        disk_cache: &disk_cache,
                        tex_store: &mut tex_store,
                        program_cache: &mut program_cache,
                        prefer_vaapi: opts.prefer_vaapi,
                        shader_errors: &mut shader_errors,
                        uses_audio: &mut scene_uses_audio,
                    };
                    LayerPayload::Particle(if opts.disable_particles { None } else { loader.load(pobj) })
                }
                ObjectKind::Text(tobj) => {
                    let text_rt = load_text_layer(
                        &gl,
                        project,
                        resolver,
                        &effect_index,
                        &disk_cache,
                        &mut tex_store,
                        &mut program_cache,
                        &fallback_quad_rc,
                        tobj,
                        opts.prefer_vaapi,
                        &mut shader_errors,
                        &mut scene_uses_audio,
                    )?;
                    sl.text = tobj.text.resolve(props);
                    sl.color = tobj.color.resolve(props);
                    sl.alpha = tobj.alpha.resolve(props);
                    sl.horizontal_align = tobj.horizontal_align.clone();
                    sl.vertical_align = tobj.vertical_align.clone();
                    for eff in &text_rt.effects {
                        sl.effects.push(ScriptEffectState {
                            name: eff.name.clone(),
                            visible: eff.visible_default,
                            pass_count: eff.passes.len(),
                            uniforms: AHashMap::new(),
                        });
                    }
                    LayerPayload::Text(text_rt)
                }
                ObjectKind::Sound(_) | ObjectKind::Group => LayerPayload::Group,
            };
            scripts::init_layer_state(&mut sl, obj, &payload, props);
            if let LayerPayload::Text(t) = &mut payload {
                scripts::init_text(&gl, t, &mut sl);
            }

            script_layers.push(sl);
            layers.push(RuntimeLayer {
                parent_idx,
                attachment: obj.attachment.clone(),
                payload,
                world_mat: Mat4::IDENTITY,
                effective_visible: visible,
            });
        }

        // Build topological evaluation order (parents always before children, cycle-safe).
        let topo_order = build_topo_order(&layers);

        let needle = b"getVideoTexture";
        if scene_bytes.windows(needle.len()).any(|w| w == needle) {
            Self::init_video_states(&layers, &mut script_layers, &mut tex_store);
        }

        // Initialize SceneScript engine & register all scripts from scene.json
        let mut script_state = ScriptSceneState {
            canvas_size: Vec2::new(ortho_w, ortho_h),
            screen_size: Vec2::new(render_w.max(1) as f32, render_h.max(1) as f32),
            layers: script_layers,
            scene_props: scripts::scene_props(&scene, props),
            local_storage: script_storage::load(&project.id),
            ..Default::default()
        };
        let needle = b"getInitialLayerConfig";
        if scene_bytes.windows(needle.len()).any(|w| w == needle) {
            script_state.initial_configs = scripts::initial_configs(&scene_bytes);
        }
        script_state.set_user_properties(props);

        let mut script_engine = ScriptEngine::new(&resolver.assets_dir, script_state)?;
        let mut scene_uses_media = false;
        register_scene_scripts(&mut script_engine, &scene.objects, props, &mut scene_uses_audio, &mut scene_uses_media);
        if let Some(sb) = &scene.general.zoom.script {
            let zoom = ScriptValue::Float(scene.general.zoom.resolve(props));
            script_engine.register_script(ScriptTarget::SceneProp("zoom".into()), &sb.source, &sb.properties, zoom);
        }
        script_engine.init_all();
        script_engine.apply_all_user_properties();
        script_engine.apply_general_settings();

        // Discover cross-layer `_rt_imageLayerComposite_<id>_a/b` targets referenced by any effect/material.
        let mut composite_capture_targets: AHashMap<usize, Vec<String>> = AHashMap::new();
        {
            let mut register_composite_ref = |reader: usize, binding: &TexBinding| {
                if let TexBinding::NamedFbo(name) = binding
                    && let Some(src_id) = parse_layer_composite_id(name)
                    && let Some(&src_idx) = id_to_idx.get(&src_id)
                    // its own composite is what an effect already gets as `previous`
                    && src_idx != reader
                {
                    let list = composite_capture_targets.entry(src_idx).or_default();
                    if !list.iter().any(|n| n == name) {
                        list.push(name.clone());
                    }
                }
            };
            for (idx, layer) in layers.iter().enumerate() {
                match &layer.payload {
                    LayerPayload::Image(img_rt) => {
                        for b in &img_rt.textures {
                            register_composite_ref(idx, b);
                        }
                        for eff in &img_rt.effects {
                            for pass in &eff.passes {
                                for b in &pass.textures {
                                    register_composite_ref(idx, b);
                                }
                            }
                        }
                    }
                    LayerPayload::Text(text_rt) => {
                        for eff in &text_rt.effects {
                            for pass in &eff.passes {
                                for b in &pass.textures {
                                    register_composite_ref(idx, b);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Mark eligible static-effect layers for one-time baking (invalidated automatically if a
        // script mutates color/alpha/effects via LayerDirtyFlags!).
        if perf.cache_static_layers {
            let mouse_active = !opts.disable_mouse;
            let camera_parallax_active = parallax_enabled && !opts.disable_parallax;
            for (idx, layer) in layers.iter_mut().enumerate() {
                let is_scripted = script_engine.is_layer_scripted(idx);
                let layer_parallax_depth = script_engine
                    .state()
                    .layers
                    .get(idx)
                    .map(|l| l.parallax_depth)
                    .unwrap_or(Vec2::ONE);
                let parallax_active_for_layer =
                    camera_parallax_active && layer_parallax_depth.length_squared() > 1e-6;
                let captures_composite = composite_capture_targets.contains_key(&idx);

                let obj_ref = scene.objects.get(idx);
                let obj_has_anim = obj_ref.is_some_and(|o| {
                    o.origin.has_animation()
                        || o.scale.has_animation()
                        || o.angles.has_animation()
                        || o.visible.has_animation()
                });

                match &mut layer.payload {
                    LayerPayload::Image(img_rt) => {
                        let effects_static = img_rt.effects.iter().all(|e| {
                            !e.uses_full_framebuffer
                                && !e.uses_composite_fbo
                                && !e.has_animated_tex
                                && !e.fbo_specs.iter().any(|f| f.unique)
                                && e.passes.iter().all(|p| {
                                    !p.has_animated_tex
                                        && !p.uses_full_framebuffer
                                        && !p.uses_composite_fbo
                                        && p.animated_constants.is_empty()
                                        && p.program.as_ref().is_none_or(|prog| {
                                            is_shader_static_for_layer(
                                                &prog.deps,
                                                parallax_active_for_layer,
                                                mouse_active,
                                            )
                                        })
                                })
                        });
                        // Also allow baking if only transform/visibility scripts exist (no dynamic effect scripts)
                        let (has_effect_script, has_img_anim) =
                            obj_ref.map_or((false, false), |o| match &o.kind {
                                ObjectKind::Image(im) => {
                                    let eff_script = im.alpha.is_scripted()
                                        || im.color.is_scripted()
                                        || im.brightness.is_scripted()
                                        || im.effects.iter().any(|e| {
                                            e.visible.is_scripted()
                                                || e.passes.iter().any(|p| {
                                                    p.constant_shader_values
                                                        .values()
                                                        .any(|v| v.is_scripted())
                                                })
                                        });
                                    let img_anim = im.alpha.has_animation()
                                        || im.color.has_animation()
                                        || im.brightness.has_animation()
                                        || im.effects.iter().any(|e| {
                                            e.visible.has_animation()
                                                || e.passes.iter().any(|p| {
                                                    p.constant_shader_values
                                                        .values()
                                                        .any(|v| v.has_animation())
                                                })
                                        });
                                    (eff_script, img_anim)
                                }
                                _ => (false, false),
                            });
                        let base_shader_static = is_shader_static_for_layer(
                            &img_rt.program.deps,
                            parallax_active_for_layer,
                            mouse_active,
                        );
                        if !img_rt.effects.is_empty()
                            && (!is_scripted || !has_effect_script)
                            && !obj_has_anim
                            && !has_img_anim
                            && img_rt.animated_constants.is_empty()
                            && (img_rt.puppet.is_none() || img_rt.puppet_composite.is_some())
                            && !img_rt.has_animated_tex
                            && !img_rt.passthrough
                            && !img_rt.has_blendmode_screen_read
                            && !img_rt.uses_composite_fbo
                            && !captures_composite
                            && base_shader_static
                            && effects_static
                        {
                            img_rt.bake_once = true;
                        }
                    }
                    LayerPayload::Text(text_rt) => {
                        let (has_text_effect_script, has_text_anim) =
                            obj_ref.map_or((false, false), |o| match &o.kind {
                                ObjectKind::Text(t) => {
                                    let eff_script = t.alpha.is_scripted()
                                        || t.color.is_scripted()
                                        || t.brightness.is_scripted()
                                        || t.effects.iter().any(|e| {
                                            e.visible.is_scripted()
                                                || e.passes.iter().any(|p| {
                                                    p.constant_shader_values
                                                        .values()
                                                        .any(|v| v.is_scripted())
                                                })
                                        });
                                    let anim = t.text.has_animation()
                                        || t.alpha.has_animation()
                                        || t.color.has_animation()
                                        || t.brightness.has_animation()
                                        || t.pointsize.has_animation()
                                        || t.effects.iter().any(|e| {
                                            e.visible.has_animation()
                                                || e.passes.iter().any(|p| {
                                                    p.constant_shader_values
                                                        .values()
                                                        .any(|v| v.has_animation())
                                                })
                                        });
                                    (eff_script, anim)
                                }
                                _ => (false, false),
                            });
                        // TextRenderer automatically invalidates `baked_fbo` whenever text content changes,
                        // so text layers whose scripts only update text/origin/visibility can safely bake
                        // static effects (like tint/shadow/glow) between text updates!
                        if !text_rt.effects.is_empty()
                            && (!is_scripted || !has_text_effect_script)
                            && !obj_has_anim
                            && !has_text_anim
                            && !captures_composite
                            && text_rt.effects.iter().all(|e| {
                                !e.uses_full_framebuffer
                                    && !e.uses_composite_fbo
                                    && !e.has_animated_tex
                                    && !e.fbo_specs.iter().any(|f| f.unique)
                                    && e.passes.iter().all(|p| {
                                        !p.has_animated_tex
                                            && !p.uses_full_framebuffer
                                            && !p.uses_composite_fbo
                                            && p.animated_constants.is_empty()
                                            && p.program.as_ref().is_none_or(|prog| {
                                                is_shader_static_for_layer(
                                                    &prog.deps,
                                                    parallax_active_for_layer,
                                                    mouse_active,
                                                )
                                            })
                                    })
                            })
                        {
                            text_rt.bake_once = true;
                        }
                    }
                    _ => {}
                }
            }
        }

        let audio_capture = AudioCapture::new(!opts.silent && scene_uses_audio);

        // Load ambient `kind=Sound` layers into SceneSoundPlayer (graceful no-op if silent or no sounds)
        let mut sound_specs = Vec::new();
        for (idx, obj) in scene.objects.iter().enumerate() {
            let visible = obj.visible.resolve(props);
            if let ObjectKind::Sound(sobj) = &obj.kind
                && (visible || script_engine.script_count() > 0)
                && !sobj.sounds.is_empty()
            {
                let mut tracks = Vec::new();
                for sf in &sobj.sounds {
                    if let Ok(bytes) = resolver.read_bytes(sf) {
                        tracks.push(bytes);
                    }
                }
                if !tracks.is_empty() {
                    sound_specs.push(SoundLayerSpec {
                        layer: idx,
                        name: obj.name.clone(),
                        tracks,
                        mode: SoundPlaybackMode::parse_str(Some(&sobj.playback_mode)),
                        volume: sobj.volume.resolve(props).clamp(0.0, 2.0),
                        start_silent: sobj.start_silent || !visible,
                    });
                }
            }
        }
        let sound_player = if !sound_specs.is_empty() {
            let p = SceneSoundPlayer::start(sound_specs, opts.volume.clamp(0.0, 1.0), opts.silent);
            Some(p)
        } else {
            None
        };

        // Start MPRIS media monitor lazily ONLY when the scene listens to media events or shows covers
        let mpris_monitor = if scene_uses_media || !tex_store.media_slots.is_empty() {
            let monitor = MprisMonitor::start();
            // WE replays the current state after init, but a stopped playback state is never sent
            script_engine.dispatch_media_status(monitor.is_active());
            script_engine.dispatch_media_properties(&MediaInfo::default());
            script_engine.dispatch_media_thumbnail(&MediaThumbnail::default());
            Some(monitor)
        } else {
            None
        };

        let total_layers = layers.len();

        info!(
            id = %project.id,
            title = %project.title,
            render_size = format!("{rw}x{rh}"),
            ortho_size = format!("{ortho_w:.0}x{ortho_h:.0}"),
            layers = total_layers,
            programs = program_cache.len(),
            scripts = script_engine.script_count(),
            shader_errors,
            audio = audio_capture.is_active(),
            sounds = sound_player.as_ref().map(|p| p.active_layer_count()).unwrap_or(0),
            mpris = mpris_monitor.as_ref().map(|m| m.is_active()).unwrap_or(false),
            load_ms = format!("{:.1}", load_start.elapsed().as_secs_f64() * 1000.0),
            "SceneRenderer loaded"
        );

        let default_dt = 1.0 / (perf.fps.max(1) as f32);
        tex_store.upload_decoded(&gl, true);
        let active_tex_mask = vec![false; tex_store.len()];
        let motion = motion::MotionState::new(
            &layers,
            &composite_capture_targets,
            parallax_enabled || script_engine.script_count() > 0,
        );
        let effect_budget = budget::EffectBudget::new(perf.gpu_budget_ms, perf.fps);

        Ok(Self {
            gl,
            perf,
            opts,
            user_props: props.clone(),
            scene,
            render_w: rw,
            render_h: rh,
            ortho_w,
            ortho_h,
            clear_color,
            bloom_enabled,
            bloom_strength,
            bloom_threshold,
            bloom_tint,
            parallax_enabled,
            parallax_amount,
            parallax_delay,
            parallax_mouse_influence,
            shake_enabled,
            shake_amplitude,
            shake_roughness,
            shake_speed,
            runtime_sec: 0.0,
            last_dt: default_dt,
            frame_count: 0,
            pointer_norm: Vec2::splat(0.5),
            prev_pointer_norm: Vec2::splat(0.5),
            pointer_left_down: false,
            pointer_left_clicked: false,
            pointer_initialized: false,
            parallax_pos: Vec2::splat(0.5),
            dynamic_effect_scale: 1.0,
            last_frame_skipped: false,
            stats: RenderStats {
                shader_errors,
                total_layers,
                dynamic_effect_scale: 1.0,
                ..Default::default()
            },
            fbo_pool: FboPool::new(),
            master_fbo,
            bg_copy_fbo: None,
            scene_composite_fbos: AHashMap::new(),
            composite_capture_targets,
            compose_group: Vec::new(),
            compose_source: None,
            tex_store,
            program_cache,
            builtin_quad,
            particle_gpu,
            builtin_blit,
            builtin_bloom_thresh,
            builtin_bloom_blur,
            builtin_bloom_combine,
            unit_quad_vao,
            unit_quad_vbo,
            effect_quad_vao,
            effect_quad_vbo,
            pixel_quad_vao,
            pixel_quad_vbo,
            pixel_quad_size: (0, 0),
            empty_vao,
            timer_queries,
            timer_query_started: [false; 2],
            layers,
            topo_order,
            script_engine,
            loader: scripts::LayerLoader {
                project: project.clone(),
                resolver: resolver.clone(),
                effect_index,
                disk_cache,
                fallback_quad: fallback_quad_rc,
            },
            storage_saved_at: 0.0,
            cursor_inside: AHashSet::new(),
            cursor_pressed: AHashSet::new(),
            audio_capture,
            sound_player,
            mpris_monitor,
            last_mpris_rev: 0,
            media: MprisSnapshot::default(),
            bone_scratch: Vec::with_capacity(128 * 12),
            draw_order_scratch: Vec::with_capacity(total_layers),
            active_tex_mask,
            motion,
            effect_budget,
        })
    }

    /// Number of video textures currently receiving zero-copy VA-API DMABUF EGLImages.
    pub fn active_dmabuf_video_count(&self) -> usize {
        self.tex_store.active_dmabuf_count()
    }

    /// Internal render resolution `(width, height)`.
    pub fn render_size(&self) -> (u32, u32) {
        (self.render_w, self.render_h)
    }

    /// Scene orthogonal projection coordinate space `(ortho_w, ortho_h)`.
    pub fn ortho_size(&self) -> (f32, f32) {
        (self.ortho_w, self.ortho_h)
    }

    /// Exact aspect ratio (`master_w / master_h`) of the internal master FBO (matches `ortho_w / ortho_h`).
    pub fn master_aspect(&self) -> f32 {
        (self.render_w.max(1) as f32) / (self.render_h.max(1) as f32)
    }

    /// Update pointer normalized coordinates (`[0..1]`, top-down Y) and primary mouse button state
    /// for interactive shaders (`g_PointerPosition`, `g_PointerState`) and SceneScripts.
    pub fn set_pointer_state(&mut self, pointer_norm: Vec2, left_down: bool) {
        if !self.opts.disable_mouse && pointer_norm.is_finite() {
            self.pointer_norm = pointer_norm.clamp(Vec2::ZERO, Vec2::ONE);
            if !self.pointer_initialized {
                self.prev_pointer_norm = self.pointer_norm;
                self.pointer_initialized = true;
            }
        }
        self.pointer_left_down = left_down;
        self.script_engine.state_mut().cursor_left_down = left_down;
    }

    /// Whether the scene plays sounds of its own.
    pub fn has_sound(&self) -> bool {
        self.sound_player.is_some()
    }

    /// Pause or resume ambient scene sound playback and audio capture (e.g. during fullscreen pause).
    pub fn set_audio_paused(&mut self, paused: bool) {
        self.audio_capture.set_paused(paused);
        if let Some(ref mut p) = self.sound_player {
            p.set_paused(paused);
        }
    }

    /// Mute or unmute ambient scene sound playback (e.g. when another app outputs audio).
    pub fn set_audio_muted(&mut self, muted: bool) {
        if let Some(ref mut p) = self.sound_player {
            p.set_muted(muted || self.opts.silent);
        }
    }

    /// Dispatch a pointer event (`Down`, `Up`, `Move`, `Click`, `Enter`, `Leave`) in scene world
    /// coordinates (`0..ortho_w`, `0..ortho_h`, Y-up) into all SceneScripts (e.g. draggable windows).
    pub fn dispatch_cursor_event(&mut self, kind: CursorEventKind, world_pos: Vec2) {
        if self.opts.disable_mouse || !world_pos.is_finite() {
            return;
        }
        match kind {
            CursorEventKind::Down => {
                self.pointer_left_down = true;
                self.pointer_left_clicked = true;
                self.script_engine.state_mut().cursor_left_down = true;
            }
            CursorEventKind::Click => {
                self.pointer_left_clicked = true;
            }
            CursorEventKind::Up => {
                self.pointer_left_down = false;
                self.script_engine.state_mut().cursor_left_down = false;
            }
            _ => {}
        }
        self.dispatch_layer_cursor_event(kind, world_pos);
    }

    /// Update simulation (scripts, animations, animated textures, particles, parallax) and
    /// render the entire scene ONCE into the master FBO, returning its color texture.
    pub fn update_and_render(&mut self, dt: f32, pointer_norm: Vec2) -> Result<glow::Texture> {
        let wall_start = Instant::now();
        let raw_dt = if dt.is_finite() {
            dt.clamp(0.0, 0.1)
        } else {
            1.0 / 60.0
        };
        let dt = raw_dt * self.perf.playback_speed.clamp(0.25, 2.0);
        self.runtime_sec += dt;
        self.last_dt = if dt > 1e-4 {
            dt.clamp(1.0 / 240.0, 1.0 / 15.0)
        } else {
            1.0 / (self.perf.fps.max(1) as f32)
        };
        self.fbo_pool.next_frame();

        // Update pointer & smoothed parallax
        let ptr = if self.opts.disable_mouse || !pointer_norm.is_finite() {
            Vec2::splat(0.5)
        } else {
            pointer_norm.clamp(Vec2::ZERO, Vec2::ONE)
        };
        if !self.pointer_initialized {
            self.prev_pointer_norm = ptr;
            self.pointer_initialized = true;
        } else {
            self.prev_pointer_norm = self.pointer_norm;
        }
        self.pointer_norm = ptr;
        if self.frame_count == 0 {
            // the first script update already reads world and bone transforms
            self.evaluate_scene_graph(0.0, Vec2::ZERO, &AudioSpectrum::default());
        }

        if self.parallax_enabled {
            let target = self.parallax_target();
            let delay = self.parallax_delay.max(0.01);
            let alpha = (dt / delay).clamp(0.0, 1.0);
            self.parallax_pos = self.parallax_pos.lerp(target, alpha);
            // the easing never quite arrives, end it once the rest is far below a pixel
            if (target - self.parallax_pos).length() * self.ortho_w * self.parallax_amount < 0.05 {
                self.parallax_pos = target;
            }
        } else {
            self.parallax_pos = Vec2::splat(0.5);
        }

        // Snapshot audio spectrum (zero cost when disabled)
        let audio = self.audio_capture.snapshot();

        self.poll_media();

        // Advance SceneScripts (timers, animation layers, update() hooks)
        let cursor_world = Vec2::new(ptr.x * self.ortho_w, (1.0 - ptr.y) * self.ortho_h);
        self.script_engine.set_cursor_screen_position(ptr);
        self.script_engine.begin_frame(dt, self.runtime_sec, cursor_world);
        self.apply_timelines();
        self.script_engine.run_scripts([
            (&audio.left_16, &audio.right_16),
            (&audio.left_32, &audio.right_32),
            (&audio.left_64, &audio.right_64),
        ]);
        self.apply_script_changes();
        self.sync_video_controls();
        self.save_script_storage();

        // Evaluate parent->child world transforms, puppet bone worlds, and visibility
        self.evaluate_scene_graph(dt, cursor_world, &audio);

        // Visibility-gated animated texture updates (AFTER scripts & timelines update visible/alpha!):
        // Only decode/upload video & GIF textures actually referenced by currently visible layers!
        let textures_changed = self.update_visible_animated_textures(dt);

        self.last_frame_skipped = !self.frame_differs(&audio, textures_changed);
        if self.last_frame_skipped {
            self.script_engine.state_mut().clear_dirty_flags();
            self.pointer_left_clicked = false;
            return Ok(self.master_fbo.tex);
        }

        // Begin non-blocking double-buffered OpenGL timer query
        let q_cur = (self.frame_count % 2) as usize;
        let q_prev = 1 - q_cur;
        self.poll_timer_query(q_prev);
        self.poll_timer_query(q_cur);
        // a query the GPU has not finished yet is left alone, restarting it would drop its result
        let time_frame = !self.timer_query_started[q_cur];
        if let Some(q) = self.timer_queries[q_cur].filter(|_| time_frame) {
            unsafe {
                self.gl.begin_query(glow::TIME_ELAPSED, q);
            }
            self.timer_query_started[q_cur] = true;
        }

        // Reset per-frame telemetry
        self.stats.draw_calls = 0;
        self.stats.effect_passes = 0;
        self.stats.baked_static_layers = 0;
        self.stats.active_particles = 0;
        self.stats.visible_layers = 0;
        self.upload_particles();

        // Bind & clear master scene FBO
        unsafe {
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl
                .viewport(0, 0, self.render_w as i32, self.render_h as i32);
            self.gl.disable(glow::DEPTH_TEST);
            self.gl.disable(glow::CULL_FACE);
            if self.scene.general.clear_enabled {
                self.gl.clear_color(
                    self.clear_color.x,
                    self.clear_color.y,
                    self.clear_color.z,
                    1.0,
                );
                self.gl.clear(glow::COLOR_BUFFER_BIT);
            }
        }

        // Build draw order (respecting script sort_order changes if any)
        {
            let st = self.script_engine.state();
            self.draw_order_scratch.clear();
            self.draw_order_scratch.extend(0..self.layers.len());
            self.draw_order_scratch.sort_by_key(|&i| {
                st.layers
                    .get(i)
                    .map(|l| (l.sort_order, i))
                    .unwrap_or((i as i32, i))
            });
        }

        // Compute base camera view-projection matrix (with optional zoom & camera shake)
        let base_vp = self.compute_camera_vp();
        let (camera_center, _) = self.camera_view();

        // scripts create and reparent layers, so this cant be settled at load
        compose::compose_groups(&self.layers, &mut self.compose_group);

        // Render all visible layers in order
        let draw_count = self.draw_order_scratch.len();
        for di in 0..draw_count {
            let layer_idx = self.draw_order_scratch[di];
            if self.compose_group[layer_idx].is_none() {
                self.draw_layer_tree(layer_idx, base_vp, camera_center, &audio);
            }
        }

        // Optional lightweight quarter-res Bloom post-process
        if self.bloom_enabled && self.bloom_strength > 0.01 {
            self.apply_bloom_pass();
        }

        // End timer query & adapt dynamic effect scale toward GPU budget
        if time_frame && self.timer_query_started[q_cur] {
            unsafe {
                self.gl.end_query(glow::TIME_ELAPSED);
            }
        }
        let wall_ms = wall_start.elapsed().as_secs_f32() * 1000.0;
        if self.timer_queries[q_cur].is_none() && self.frame_count > 0 {
            self.stats.gpu_time_ms = if self.stats.gpu_time_ms <= 0.0 {
                wall_ms
            } else {
                self.stats.gpu_time_ms * 0.8 + wall_ms * 0.2
            };
        }
        // Periodically garbage-collect unused pooled FBOs
        if self.frame_count.is_multiple_of(120) {
            self.fbo_pool.gc_unused(&self.gl, 180);
        }
        self.stats.fbo_pool_count = self.fbo_pool.pooled_count();
        self.stats.dynamic_effect_scale = self.dynamic_effect_scale;
        self.script_engine.state_mut().clear_dirty_flags();
        self.pointer_left_clicked = false;
        self.frame_count += 1;

        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            self.gl.flush();
        }
        Ok(self.master_fbo.tex)
    }

    /// Whether the last `update_and_render` found nothing to redraw, so nothing has to be presented.
    pub fn last_frame_skipped(&self) -> bool {
        self.last_frame_skipped
    }

    /// Change the power dependent quality without reloading the scene.
    pub fn set_power_profile(&mut self, effect_fbo_scale: f32, gpu_budget_ms: f32) {
        self.perf.effect_fbo_scale = effect_fbo_scale.clamp(0.25, 1.0);
        self.perf.gpu_budget_ms = gpu_budget_ms.max(1.0);
        self.effect_budget = budget::EffectBudget::new(self.perf.gpu_budget_ms, self.perf.fps);
        self.dynamic_effect_scale = 1.0;
    }

    /// Blit the rendered master FBO texture to any monitor's backbuffer (`dst_w x dst_h`)
    /// in ONE single fullscreen triangle draw call with exact aspect scaling & clamp mode.
    pub fn blit_to_screen(&self, dst_w: u32, dst_h: u32, scaling: ScalingMode, clamp: ClampMode) {
        self.blit_to_fbo(None, dst_w, dst_h, scaling, clamp, false);
    }

    /// Same blit into any framebuffer. `flip_y` is for top-down targets such as an `IOSurface`.
    pub fn blit_to_fbo(
        &self,
        target_fbo: Option<glow::Framebuffer>,
        dst_w: u32,
        dst_h: u32,
        scaling: ScalingMode,
        clamp: ClampMode,
        flip_y: bool,
    ) {
        let dw = dst_w.max(1) as f32;
        let dh = dst_h.max(1) as f32;
        let src_aspect = (self.render_w.max(1) as f32) / (self.render_h.max(1) as f32);
        let dst_aspect = dw / dh;

        let (uv_scale, clip_outside) = match scaling {
            ScalingMode::Stretch => (Vec2::ONE, false),
            ScalingMode::Fit => {
                if dst_aspect > src_aspect {
                    (Vec2::new(dst_aspect / src_aspect, 1.0), true)
                } else {
                    (Vec2::new(1.0, src_aspect / dst_aspect), true)
                }
            }
            ScalingMode::Fill | ScalingMode::Default => {
                if dst_aspect > src_aspect {
                    (Vec2::new(1.0, src_aspect / dst_aspect), false)
                } else {
                    (Vec2::new(dst_aspect / src_aspect, 1.0), false)
                }
            }
        };

        let gl_wrap = match clamp {
            ClampMode::Clamp => glow::CLAMP_TO_EDGE as i32,
            ClampMode::Border => glow::CLAMP_TO_BORDER as i32,
            ClampMode::Repeat => glow::REPEAT as i32,
        };

        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, target_fbo);
            self.gl.viewport(0, 0, dst_w as i32, dst_h as i32);
            self.gl.disable(glow::BLEND);
            self.gl.disable(glow::DEPTH_TEST);
            self.gl.active_texture(glow::TEXTURE0);
            self.gl
                .bind_texture(glow::TEXTURE_2D, Some(self.master_fbo.tex));
            self.gl
                .tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, gl_wrap);
            self.gl
                .tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, gl_wrap);

            self.builtin_blit.bind(&self.gl);
            self.builtin_blit.set_vec2(&self.gl, "u_UvScale", uv_scale);
            self.builtin_blit
                .set_vec2(&self.gl, "u_UvOffset", Vec2::ZERO);
            self.builtin_blit.set_i32(
                &self.gl,
                "u_ClipOutside",
                if clip_outside && clamp == ClampMode::Border {
                    1
                } else {
                    0
                },
            );
            self.builtin_blit.set_i32(&self.gl, "u_FlipY", flip_y as i32);
            self.builtin_blit
                .set_vec3(&self.gl, "u_ClearColor", self.clear_color);

            self.gl.bind_vertex_array(Some(self.empty_vao));
            self.gl.draw_arrays(glow::TRIANGLES, 0, 3);
            self.gl.bind_vertex_array(None);
            self.gl.bind_texture(glow::TEXTURE_2D, None);
        }
    }

    /// Read the master FBO pixels as top-down tightly packed RGBA8 bytes (`render_w * render_h * 4`)
    /// ready for PNG encoding or headless verification tests.
    pub fn read_master_rgba(&self) -> Vec<u8> {
        let w = self.render_w as usize;
        let h = self.render_h as usize;
        let mut raw = vec![0u8; w * h * 4];
        unsafe {
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 1);
            self.gl.read_pixels(
                0,
                0,
                self.render_w as i32,
                self.render_h as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut raw)),
            );
            self.gl.pixel_store_i32(glow::PACK_ALIGNMENT, 4);
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }

        // Flip rows bottom-up (OpenGL) -> top-down (PNG)
        let row_bytes = w * 4;
        let mut flipped = vec![0u8; raw.len()];
        for y in 0..h {
            let src_off = (h - 1 - y) * row_bytes;
            let dst_off = y * row_bytes;
            flipped[dst_off..dst_off + row_bytes]
                .copy_from_slice(&raw[src_off..src_off + row_bytes]);
        }
        flipped
    }

    /// Latest per-frame render & optimization statistics.
    pub fn stats(&self) -> RenderStats {
        self.stats
    }

    fn solid_shows_user_texture(&self, layer_idx: usize) -> bool {
        let LayerPayload::Image(ref img) = self.layers[layer_idx].payload else {
            return false;
        };
        let cover = match img.textures[0] {
            TexBinding::Asset(idx) => self.tex_store.shows_cover(idx),
            _ => false,
        };
        img.solid_layer && (img.has_user_texture || cover)
    }

    /// Pushes media session changes into the cover textures and SceneScripts.
    fn poll_media(&mut self) {
        let Some(next) = self
            .mpris_monitor
            .as_ref()
            .and_then(|m| m.snapshot_if_changed(&mut self.last_mpris_rev))
        else {
            return;
        };
        let prev = std::mem::replace(&mut self.media, next);
        let now = &self.media;

        if now.playback != prev.playback {
            self.script_engine.dispatch_media_playback(now.playback as i32);
        }
        if !now.same_properties(&prev) {
            self.script_engine.dispatch_media_properties(&MediaInfo {
                title: now.title.clone(),
                artist: now.artist.clone(),
                album_title: now.album.clone(),
                album_artist: now.album_artist.clone(),
                genres: now.genres.clone(),
            });
        }
        if !now.same_cover(&prev) {
            self.tex_store.set_media_cover(&self.gl, now.cover.as_deref());
            for layer in &mut self.layers {
                let baked = match &mut layer.payload {
                    LayerPayload::Image(i) => i.baked_fbo.take(),
                    LayerPayload::Text(t) => t.baked_fbo.take(),
                    _ => None,
                };
                if let Some(old) = baked {
                    self.fbo_pool.release(old);
                }
            }
            let thumb = now.cover.as_ref().map_or_else(MediaThumbnail::default, |c| MediaThumbnail {
                has_thumbnail: true,
                primary: c.colors.primary,
                secondary: c.colors.secondary,
                tertiary: c.colors.tertiary,
                text: c.colors.text,
                high_contrast: c.colors.high_contrast,
            });
            self.script_engine.dispatch_media_thumbnail(&thumb);
        }
        if !now.same_timeline(&prev) {
            self.script_engine.dispatch_media_timeline(now.position_sec, now.duration_sec);
        }
    }

    /// Build a visibility mask of texture indices referenced by currently visible
    /// (`effective_visible && alpha > 0.001`) layers (base material + visible effect passes +
    /// particle emitters), and update ONLY those animated textures.
    fn update_visible_animated_textures(&mut self, dt: f32) -> bool {
        let tex_count = self.tex_store.len();
        self.active_tex_mask.resize(tex_count, false);
        self.active_tex_mask.fill(false);

        {
            let st = self.script_engine.state();
            for (layer_idx, layer) in self.layers.iter().enumerate() {
                if !layer.effective_visible {
                    continue;
                }
                let sl = st.layers.get(layer_idx);
                let alpha = sl.map(|s| s.alpha).unwrap_or(1.0);
                if alpha <= 0.001 {
                    continue;
                }

                match &layer.payload {
                    LayerPayload::Image(img_rt) => {
                        for b in &img_rt.textures {
                            if let TexBinding::Asset(idx) = *b
                                && idx < tex_count
                            {
                                self.active_tex_mask[idx] = true;
                            }
                        }
                        for (ei, eff) in img_rt.effects.iter().enumerate() {
                            let eff_vis = sl
                                .and_then(|s| s.effects.get(ei))
                                .map(|e| e.visible)
                                .unwrap_or(eff.visible_default);
                            if !eff_vis {
                                continue;
                            }
                            for pass in &eff.passes {
                                for b in &pass.textures {
                                    if let TexBinding::Asset(idx) = *b
                                        && idx < tex_count
                                    {
                                        self.active_tex_mask[idx] = true;
                                    }
                                }
                            }
                        }
                    }
                    LayerPayload::Text(text_rt) => {
                        for (ei, eff) in text_rt.effects.iter().enumerate() {
                            let eff_vis = sl
                                .and_then(|s| s.effects.get(ei))
                                .map(|e| e.visible)
                                .unwrap_or(eff.visible_default);
                            if !eff_vis {
                                continue;
                            }
                            for pass in &eff.passes {
                                for b in &pass.textures {
                                    if let TexBinding::Asset(idx) = *b
                                        && idx < tex_count
                                    {
                                        self.active_tex_mask[idx] = true;
                                    }
                                }
                            }
                        }
                    }
                    LayerPayload::Particle(Some(p)) => p.mark_textures(&mut self.active_tex_mask),
                    LayerPayload::Particle(None) | LayerPayload::Group => {}
                }
            }
        }

        self.tex_store.mark_media_placeholders(&mut self.active_tex_mask);
        self.tex_store
            .update_active(&self.gl, dt, &self.active_tex_mask)
    }

    // ------------------------------------------------------------------------
    // Scene graph, timeline animations, puppet skinning, and particle simulation
    // ------------------------------------------------------------------------

    fn evaluate_scene_graph(&mut self, dt: f32, cursor_world: Vec2, audio: &AudioSpectrum) {
        let topo_len = self.topo_order.len();
        for ti in 0..topo_len {
            let idx = self.topo_order[ti];
            let (local_visible, origin, scale, angles) = {
                let st = self.script_engine.state();
                if let Some(sl) = st.layers.get(idx) {
                    (sl.visible, sl.origin, sl.scale, sl.angles)
                } else {
                    (false, Vec3::ZERO, Vec3::ONE, Vec3::ZERO)
                }
            };

            let parent_idx = self.layers[idx].parent_idx;
            let parent_vis = parent_idx
                .map(|p| self.layers[p].effective_visible)
                .unwrap_or(true);
            let effective_visible = local_visible && parent_vis;
            self.layers[idx].effective_visible = effective_visible;

            let q = Quat::from_euler(EulerRot::ZYX, angles.z, angles.y, angles.x);
            let local_mat = Mat4::from_scale_rotation_translation(scale, q, origin);

            let world_mat = if let Some(pidx) = parent_idx {
                let mut parent_world = self.layers[pidx].world_mat;
                // Optional puppet bone attachment
                if let Some(ref att_name) = self.layers[idx].attachment {
                    if let LayerPayload::Image(ref pimg) = self.layers[pidx].payload {
                        if let Some(ref puppet) = pimg.puppet {
                            if let Some(att) = puppet.mdl.attachments.iter().find(|a| &a.name == att_name) {
                                let st = self.script_engine.state();
                                if let Some(bw) = st
                                    .layers
                                    .get(pidx)
                                    .and_then(|pl| pl.bone_world_matrices.get(att.bone_index as usize))
                                {
                                    parent_world = parent_world * (*bw) * att.local_mat;
                                }
                            }
                        }
                    }
                }
                parent_world * local_mat
            } else {
                local_mat
            };

            self.layers[idx].world_mat = world_mat;
            if let Some(sl) = self.script_engine.state_mut().layers.get_mut(idx) {
                sl.transform_matrix = world_mat;
            }

            // Evaluate puppet bone world matrices & feed them back to ScriptSceneState
            if effective_visible || self.composite_capture_targets.contains_key(&idx) {
                if let LayerPayload::Image(ref mut img_rt) = self.layers[idx].payload {
                    // Advance spritesheet frame index
                    if let TexBinding::Asset(t0) = img_rt.textures[0] {
                        let frames = &self.tex_store.get(t0).sprite_frames;
                        if !frames.is_empty() {
                            let st_tex_anim = self
                                .script_engine
                                .state()
                                .layers
                                .get(idx)
                                .and_then(|l| l.tex_anim.clone());
                            if let Some(ta) = st_tex_anim {
                                img_rt.sprite_frame_idx =
                                    (ta.frame.floor().max(0.0) as usize) % frames.len();
                            } else {
                                img_rt.sprite_time += dt;
                                let ft = frames[img_rt.sprite_frame_idx].frametime.max(0.01);
                                if img_rt.sprite_time >= ft {
                                    img_rt.sprite_time -= ft;
                                    img_rt.sprite_frame_idx =
                                        (img_rt.sprite_frame_idx + 1) % frames.len();
                                }
                            }
                        }
                    }

                    // Evaluate puppet bones, bone alphas & blend channel weights from live ScriptAnimLayerState
                    if let Some(ref mut puppet) = img_rt.puppet {
                        if !puppet.mdl.bones.is_empty() {
                            let (eval_layers, track_samples): (
                                Vec<(i32, f32, f32, f32, bool)>,
                                Vec<(usize, f32, f32)>,
                            ) = {
                                let st = self.script_engine.state();
                                let mut ev = Vec::new();
                                let mut ts = Vec::new();
                                if let Some(sl) = st.layers.get(idx) {
                                    for a in sl.anim_layers.iter().filter(|a| a.visible && a.blend.abs() > 1e-5) {
                                        let t_off = if a.fps > 0.0 { a.frame / a.fps } else { 0.0 };
                                        ev.push((a.animation_id as i32, 0.0, a.blend, t_off, a.additive));
                                        if let Some(clip_idx) = puppet.mdl.clips.iter().position(|c| c.id == a.animation_id as u32) {
                                            ts.push((clip_idx, t_off, a.blend));
                                        }
                                    }
                                }
                                (ev, ts)
                            };
                            let bone_worlds =
                                puppet.mdl.evaluate_bone_worlds_layered(&eval_layers, 0.0);
                            puppet.bone_alphas = puppet.mdl.evaluate_bone_alphas(&track_samples);
                            puppet.blend_weights = puppet.mdl.evaluate_blend_weights(&track_samples);
                            if let Some(sl) = self.script_engine.state_mut().layers.get_mut(idx) {
                                sl.bone_world_matrices = bone_worlds;
                            }
                        }
                    }
                } else if let LayerPayload::Particle(Some(ref mut particles)) = self.layers[idx].payload {
                    let ctx = UpdateContext {
                        dt,
                        pointer: cursor_world,
                        scene_size: Vec2::new(self.ortho_w, self.ortho_h),
                        audio_left: &audio.left_16,
                        audio_right: &audio.right_16,
                    };
                    let st = self.script_engine.state();
                    if let Some(sl) = st.layers.get(idx) {
                        particles.update(&ctx, world_mat, &sl.particle_overrides, &self.user_props, self.runtime_sec);
                    }
                }
            }
        }
    }

    fn compute_camera_vp(&self) -> Mat4 {
        if self.scene.general.is_3d_perspective {
            let aspect = (self.render_w.max(1) as f32) / (self.render_h.max(1) as f32);
            let fov_rad = self.scene.general.fov.clamp(10.0, 140.0).to_radians();
            let near_z = self.scene.general.nearz.max(0.01);
            let far_z = self.scene.general.farz.max(near_z + 10.0);
            let mut eye = self.scene.camera.eye;
            let center = self.scene.camera.center;
            let up = if self.scene.camera.up.length_squared() > 1e-5 {
                self.scene.camera.up.normalize()
            } else {
                Vec3::Y
            };
            if self.parallax_enabled {
                eye.x += (self.parallax_pos.x - 0.5) * 40.0;
                eye.y -= (self.parallax_pos.y - 0.5) * 40.0;
            }
            let view = Mat4::look_at_rh(eye, center, up);
            let proj = Mat4::perspective_rh_gl(fov_rad, aspect, near_z, far_z);
            return proj * view;
        }

        let mut proj = Mat4::orthographic_rh_gl(
            0.0,
            self.ortho_w,
            0.0,
            self.ortho_h,
            -10000.0,
            10000.0,
        );

        let (center, zoom) = self.camera_view();
        proj *= Mat4::from_translation(Vec3::new(self.ortho_w * 0.5, self.ortho_h * 0.5, 0.0))
            * Mat4::from_scale(Vec3::new(zoom, zoom, 1.0))
            * Mat4::from_translation(-center.extend(0.0));

        if self.shake_enabled && self.shake_amplitude > 1e-4 {
            let t = self.runtime_sec * self.shake_speed.max(0.1);
            let r = self.shake_roughness.max(0.1);
            let sx = ((t * 1.13).sin() + 0.5 * (t * 2.71 * r).sin())
                * self.shake_amplitude
                * (self.ortho_w * 0.004);
            let sy = ((t * 0.97 + 1.4).cos() + 0.5 * (t * 2.33 * r + 0.7).cos())
                * self.shake_amplitude
                * (self.ortho_h * 0.004);
            proj *= Mat4::from_translation(Vec3::new(sx, sy, 0.0));
        }

        proj
    }

    // ------------------------------------------------------------------------
    // Layer rendering dispatch
    // ------------------------------------------------------------------------

    fn render_single_layer(
        &mut self,
        layer_idx: usize,
        vp: Mat4,
        audio: &AudioSpectrum,
        capture_only: bool,
    ) {
        let (alpha, color, text_str, halign, valign) = {
            let st = self.script_engine.state();
            if let Some(sl) = st.layers.get(layer_idx) {
                (
                    sl.alpha.clamp(0.0, 4.0),
                    sl.color,
                    sl.text.clone(),
                    sl.horizontal_align.clone(),
                    sl.vertical_align.clone(),
                )
            } else {
                (1.0, Vec3::ONE, String::new(), "center".into(), "center".into())
            }
        };

        if alpha <= 0.001 {
            return;
        }

        let is_image = matches!(self.layers[layer_idx].payload, LayerPayload::Image(_));
        let is_particle = matches!(self.layers[layer_idx].payload, LayerPayload::Particle(_));
        let is_text = matches!(self.layers[layer_idx].payload, LayerPayload::Text(_));

        if is_image {
            self.render_image_layer(layer_idx, vp, color, alpha, audio, capture_only);
        } else if capture_only {
        } else if is_particle {
            self.render_particle_layer(layer_idx, vp, audio);
        } else if is_text {
            self.render_text_layer(layer_idx, vp, &text_str, &halign, &valign, color, alpha, audio);
        }
    }

    fn ensure_background_snapshot(&mut self) -> glow::Texture {
        let need_alloc = match self.bg_copy_fbo {
            Some(f) => f.width != self.render_w || f.height != self.render_h,
            None => true,
        };
        if need_alloc {
            if let Some(old) = self.bg_copy_fbo.take() {
                old.destroy(&self.gl);
            }
            if let Ok(fbo) = Fbo::allocate(&self.gl, self.render_w, self.render_h, false) {
                self.bg_copy_fbo = Some(fbo);
            }
        }
        let Some(dst) = self.bg_copy_fbo else {
            return self.tex_store.get(self.tex_store.black).tex;
        };
        unsafe {
            // The levels of an earlier reflection are stale now.
            self.gl.bind_texture(glow::TEXTURE_2D, Some(dst.tex));
            self.gl
                .tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            self.gl
                .bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl
                .bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(dst.fbo));
            self.gl.blit_framebuffer(
                0,
                0,
                self.render_w as i32,
                self.render_h as i32,
                0,
                0,
                dst.width as i32,
                dst.height as i32,
                glow::COLOR_BUFFER_BIT,
                glow::LINEAR,
            );
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
        }
        dst.tex
    }

    fn capture_master_region_to_fbo(&mut self, dst: Fbo, mvp: Mat4, alpha: f32) {
        // Project unit-quad corners into master_fbo UV space (OpenGL bottom-up: NDC [-1..1] -> [0..1]).
        let p_tl = mvp.project_point3(Vec3::new(-0.5, 0.5, 0.0));
        let p_tr = mvp.project_point3(Vec3::new(0.5, 0.5, 0.0));
        let p_bl = mvp.project_point3(Vec3::new(-0.5, -0.5, 0.0));
        let uv_tl = p_tl.truncate() * 0.5 + Vec2::splat(0.5);
        let uv_tr = p_tr.truncate() * 0.5 + Vec2::splat(0.5);
        let uv_bl = p_bl.truncate() * 0.5 + Vec2::splat(0.5);

        let rot = Vec4::new(
            uv_tr.x - uv_tl.x,
            uv_tr.y - uv_tl.y,
            uv_bl.x - uv_tl.x,
            uv_bl.y - uv_tl.y,
        );

        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(dst.fbo));
            self.gl
                .viewport(0, 0, dst.width as i32, dst.height as i32);
            self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(
                glow::TEXTURE_2D,
                Some(self.compose_source.unwrap_or(self.master_fbo).tex),
            );
        }

        self.builtin_quad.bind(&self.gl);
        BlendMode::Normal.apply(&self.gl);
        self.builtin_quad
            .set_mat4(&self.gl, "g_ModelViewProjectionMatrix", &Mat4::IDENTITY);
        self.builtin_quad
            .set_vec2(&self.gl, "g_Texture0Translation", uv_tl);
        self.builtin_quad
            .set_vec4(&self.gl, "g_Texture0Rotation", rot);
        self.builtin_quad.set_i32(&self.gl, "u_UseSpriteXform", 1);
        self.builtin_quad
            .set_vec4(&self.gl, "g_Color4", Vec4::new(1.0, 1.0, 1.0, alpha));
        self.builtin_quad.set_i32(&self.gl, "u_TexFormat", 0);
        self.builtin_quad.set_i32(&self.gl, "u_BlendMode", 0);

        unsafe {
            self.gl.bind_vertex_array(Some(self.effect_quad_vao));
            self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
            self.gl.bind_vertex_array(None);
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl
                .viewport(0, 0, self.render_w as i32, self.render_h as i32);
        }
        self.stats.draw_calls += 1;
    }

    fn ensure_scene_composite_fbo(&mut self, name: &str, w: u32, h: u32) -> Option<Fbo> {
        let w = w.clamp(1, self.render_w.max(1));
        let h = h.clamp(1, self.render_h.max(1));
        if let Some(&existing) = self.scene_composite_fbos.get(name) {
            if existing.width == w && existing.height == h {
                return Some(existing);
            }
            if let Some(old) = self.scene_composite_fbos.remove(name) {
                old.destroy(&self.gl);
            }
        }
        match Fbo::allocate(&self.gl, w, h, false) {
            Ok(fbo) => {
                self.scene_composite_fbos.insert(name.to_string(), fbo);
                Some(fbo)
            }
            Err(e) => {
                warn!(fbo = %name, error = %e, "failed allocating scene composite FBO");
                None
            }
        }
    }

    fn store_composite_capture(&mut self, names: &[String], src_fbo: Fbo) {
        for name in names {
            let Some(dst) = self.ensure_scene_composite_fbo(name, src_fbo.width, src_fbo.height)
            else {
                continue;
            };
            unsafe {
                self.gl
                    .bind_framebuffer(glow::READ_FRAMEBUFFER, Some(src_fbo.fbo));
                self.gl
                    .bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(dst.fbo));
                self.gl.blit_framebuffer(
                    0,
                    0,
                    src_fbo.width as i32,
                    src_fbo.height as i32,
                    0,
                    0,
                    dst.width as i32,
                    dst.height as i32,
                    glow::COLOR_BUFFER_BIT,
                    glow::LINEAR,
                );
                self.gl
                    .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            }
        }
    }

    fn ensure_pixel_quad(&mut self, w: u32, h: u32) {
        let w = w.max(1);
        let h = h.max(1);
        if self.pixel_quad_size == (w, h) {
            return;
        }
        let hw = (w as f32) * 0.5;
        let hh = (h as f32) * 0.5;
        let verts = [
            QuadVertex { pos: [-hw,  hh, 0.0], uv: [0.0, 0.0] },
            QuadVertex { pos: [ hw,  hh, 0.0], uv: [1.0, 0.0] },
            QuadVertex { pos: [ hw, -hh, 0.0], uv: [1.0, 1.0] },
            QuadVertex { pos: [-hw,  hh, 0.0], uv: [0.0, 0.0] },
            QuadVertex { pos: [ hw, -hh, 0.0], uv: [1.0, 1.0] },
            QuadVertex { pos: [-hw, -hh, 0.0], uv: [0.0, 1.0] },
        ];
        unsafe {
            self.gl
                .bind_buffer(glow::ARRAY_BUFFER, Some(self.pixel_quad_vbo));
            self.gl
                .buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytemuck::cast_slice(&verts));
            self.gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
        self.pixel_quad_size = (w, h);
    }

    fn render_image_layer(
        &mut self,
        layer_idx: usize,
        vp: Mat4,
        color: Vec3,
        alpha: f32,
        audio: &AudioSpectrum,
        capture_only: bool,
    ) {
        // Gather live effect visibility, dirty flags, & uniform overrides from ScriptSceneState
        let (eff_vis_list, eff_uniforms_list, bone_worlds, dirty_effects) = {
            let st = self.script_engine.state();
            if let Some(sl) = st.layers.get(layer_idx) {
                let vis: Vec<bool> = sl.effects.iter().map(|e| e.visible).collect();
                let unis: Vec<AHashMap<String, ScriptValue>> =
                    sl.effects.iter().map(|e| e.uniforms.clone()).collect();
                let dirty_fx = sl.dirty.contains(wpe_script::LayerDirtyFlags::EFFECTS)
                    || sl.dirty.contains(wpe_script::LayerDirtyFlags::COLOR)
                    || sl.dirty.contains(wpe_script::LayerDirtyFlags::ALPHA);
                (vis, unis, sl.bone_world_matrices.clone(), dirty_fx)
            } else {
                (Vec::new(), Vec::new(), Vec::new(), false)
            }
        };

        if dirty_effects {
            if let LayerPayload::Image(ref mut img_rt) = self.layers[layer_idx].payload {
                if let Some(old) = img_rt.baked_fbo.take() {
                    self.fbo_pool.release(old);
                }
            }
        }

        let world_mat = self.layers[layer_idx].world_mat;

        // Inspect image runtime metadata without holding mutable borrow across helper calls
        let (
            size,
            alignment,
            fullscreen,
            passthrough,
            copy_background,
            is_sprite,
            camera_relative,
            color_blend_mode,
            blending,
            brightness,
            has_visible_effects,
            bake_once,
            has_baked,
            has_blendmode_screen,
        ) = {
            let LayerPayload::Image(ref img_rt) = self.layers[layer_idx].payload else {
                return;
            };
            let any_vis_eff = img_rt
                .effects
                .iter()
                .enumerate()
                .any(|(ei, _)| eff_vis_list.get(ei).copied().unwrap_or(true));
            (
                img_rt.size,
                img_rt.alignment.clone(),
                img_rt.fullscreen,
                img_rt.passthrough,
                img_rt.copy_background,
                img_rt.is_sprite,
                img_rt.camera_relative,
                img_rt.color_blend_mode,
                img_rt.blending,
                img_rt.brightness_default,
                any_vis_eff,
                img_rt.bake_once,
                img_rt.baked_fbo.is_some(),
                img_rt.has_blendmode_screen_read,
            )
        };

        if size.x <= 0.0 || size.y <= 0.0 {
            return;
        }

        // the colour of a solid layer belongs to its placeholder, covers and user textures are not tinted
        let color = if self.solid_shows_user_texture(layer_idx) { Vec3::ONE } else { color };
        let color4 = Vec4::new(
            color.x * brightness,
            color.y * brightness,
            color.z * brightness,
            alpha,
        );

        let effective_world_mat = if is_sprite && self.scene.general.is_3d_perspective {
            let pos = world_mat.col(3).truncate()
                + if camera_relative {
                    self.scene.camera.eye
                } else {
                    Vec3::ZERO
                };
            let scale = Vec3::new(
                world_mat.col(0).truncate().length().max(1e-4),
                world_mat.col(1).truncate().length().max(1e-4),
                world_mat.col(2).truncate().length().max(1e-4),
            );
            let fwd = (self.scene.camera.center - self.scene.camera.eye).normalize_or_zero();
            let up_hint = self.scene.camera.up.normalize_or_zero();
            let right = fwd.cross(up_hint).normalize_or_zero();
            let up = right.cross(fwd).normalize_or_zero();
            let rot = if right.length_squared() > 0.5 && up.length_squared() > 0.5 {
                Mat4::from_cols(
                    right.extend(0.0),
                    up.extend(0.0),
                    (-fwd).extend(0.0),
                    Vec4::W,
                )
            } else {
                Mat4::IDENTITY
            };
            Mat4::from_translation(pos) * rot * Mat4::from_scale(scale)
        } else {
            world_mat
        };

        let quad_model = build_quad_model_matrix(
            effective_world_mat,
            size,
            &alignment,
            fullscreen,
            self.ortho_w,
            self.ortho_h,
        );

        let capture_names = self.composite_capture_targets.get(&layer_idx).cloned();

        let (puppet_sheet, plain_sheet, blends_in_base) = match &self.layers[layer_idx].payload {
            LayerPayload::Image(i) => (
                i.puppet_composite.is_some(),
                match i.textures {
                    [TexBinding::Asset(t), ref rest @ ..] => {
                        let t = self.tex_store.get(t);
                        let plain = t.sprite_frames.is_empty()
                            && rest.iter().all(|b| matches!(b, TexBinding::Unbound));
                        plain.then_some(t.tex)
                    }
                    _ => None,
                },
                i.effects.is_empty(),
            ),
            _ => return,
        };

        // Passthrough fullscreen/compose layers that change nothing are a no-op UNLESS
        // another layer references their `_rt_imageLayerComposite_<id>_a/b` snapshot!
        if passthrough
            && !has_visible_effects
            && color_blend_mode == 0
            && color4 == Vec4::ONE
            && self.compose_source.is_none()
        {
            if let Some(ref names) = capture_names {
                let cw = size.x.round().max(1.0) as u32;
                let ch = size.y.round().max(1.0) as u32;
                let mvp = vp * quad_model;
                for name in names {
                    if let Some(dst) = self.ensure_scene_composite_fbo(name, cw, ch) {
                        self.capture_master_region_to_fbo(dst, mvp, 1.0);
                    }
                }
            }
            return;
        }

        // FAST PATH 1: Static Baked Layer Cache Hit! (Skips ALL effect passes -> 1 draw call!)
        if has_visible_effects && bake_once && has_baked {
            let baked_tex = {
                let LayerPayload::Image(ref img_rt) = self.layers[layer_idx].payload else {
                    return;
                };
                img_rt.baked_fbo.unwrap().tex
            };
            self.stats.baked_static_layers += 1;
            if puppet_sheet {
                let mvp = vp * world_mat;
                self.draw_puppet(layer_idx, baked_tex, mvp, Vec4::ONE, blending, color_blend_mode, &bone_worlds);
                return;
            }
            self.draw_textured_quad_to_master(
                baked_tex,
                vp * quad_model,
                Vec4::ONE,
                blending,
                color_blend_mode,
            );
            return;
        }

        // Snapshot background BEFORE drawing if layer reads _rt_FullFrameBuffer
        let bg_tex = if passthrough || has_blendmode_screen {
            Some(self.ensure_background_snapshot())
        } else {
            None
        };

        if let Some(tex) = plain_sheet
            && puppet_sheet
            && !has_visible_effects
            && capture_names.is_none()
        {
            self.draw_puppet(layer_idx, tex, vp * world_mat, color4, blending, color_blend_mode, &bone_worlds);
            return;
        }

        // FAST PATH 2: Direct render to master FBO when no visible effects (and no composite capture)!
        if !has_visible_effects
            && capture_names.is_none()
            && !passthrough
            && !puppet_sheet
            && (color_blend_mode == 0 || blends_in_base)
        {
            self.draw_image_base(
                layer_idx,
                vp,
                world_mat,
                quad_model,
                color4,
                blending,
                &bone_worlds,
                bg_tex,
                audio,
                None,
            );
            return;
        }

        // EFFECT PIPELINE: Render base into pooled offscreen FBO A (top-down .tex orientation!)
        // Keep main layer FBO sharp (`is_blur_or_bloom = false`); only internal blur/bloom scratch
        // FBOs inside `run_effects_on_fbo` downsample!
        let has_puppet = matches!(
            &self.layers[layer_idx].payload,
            LayerPayload::Image(img_rt) if img_rt.puppet.is_some() && !puppet_sheet
        );

        let (mut eff_w, mut eff_h) = compute_effect_fbo_size(
            size.x.round().max(1.0) as u32,
            size.y.round().max(1.0) as u32,
            self.render_w,
            self.render_h,
            1.0,
            self.perf.effect_fbo_scale,
            false,
            self.dynamic_effect_scale,
        );

        if puppet_sheet {
            // the parts of a sheet are spread out, so its size on screen says nothing about how
            // large each one is drawn
            let density = world_mat.x_axis.truncate().length() * self.render_h as f32 / self.ortho_h;
            let scale = density.min(1.0) * self.dynamic_effect_scale;
            eff_w = ((size.x * scale) as u32).clamp(1, 4096);
            eff_h = ((size.y * scale) as u32).clamp(1, 4096);
        }

        let Ok(mut ping) = self.fbo_pool.acquire(&self.gl, eff_w, eff_h, false) else {
            // Fallback to direct render if FBO alloc fails
            self.draw_image_base(
                layer_idx,
                vp,
                world_mat,
                quad_model,
                color4,
                blending,
                &bone_worlds,
                bg_tex,
                audio,
                None,
            );
            return;
        };

        // Render base layer into `ping` using Y-flipped ortho so row 0 = TOP (matching .tex!)
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(ping.fbo));
            self.gl.viewport(0, 0, ping.width as i32, ping.height as i32);
            self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
        }

        if passthrough {
            if fullscreen && copy_background {
                // Fullscreen passthrough layers start from a Y-flipped copy of Master Scene FBO (row 0 = TOP).
                unsafe {
                    self.gl
                        .bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.master_fbo.fbo));
                    self.gl
                        .bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(ping.fbo));
                    self.gl.blit_framebuffer(
                        0,
                        0,
                        self.render_w as i32,
                        self.render_h as i32,
                        0,
                        ping.height as i32,
                        ping.width as i32,
                        0,
                        glow::COLOR_BUFFER_BIT,
                        glow::LINEAR,
                    );
                    self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(ping.fbo));
                }
            } else {
                // Partial-region composelayer captures its exact screen-space region into `ping`.
                // Without `copybackground` the colors are still there but transparent, like the
                // stock composelayer shader does with CLEARALPHA.
                // Attached layers already sit on the right background in `compose_source`.
                let alpha = if copy_background || self.compose_source.is_some() { 1.0 } else { 0.0 };
                self.capture_master_region_to_fbo(ping, vp * quad_model, alpha);
                unsafe {
                    self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(ping.fbo));
                    self.gl.viewport(0, 0, ping.width as i32, ping.height as i32);
                }
            }
        } else {
            let half_w = size.x.max(1.0) * 0.5;
            let half_h = size.y.max(1.0) * 0.5;
            // Y-flipped ortho: top (+half_h) -> NDC -1 (FBO row 0 = v=0), bot (-half_h) -> NDC +1 (v=1)
            let base_ortho =
                Mat4::orthographic_rh_gl(-half_w, half_w, half_h, -half_h, -10000.0, 10000.0);
            let unit_scaled = Mat4::from_scale(Vec3::new(size.x.max(1.0), size.y.max(1.0), 1.0));
            // For single quads, write straight un-premultiplied RGBA (`BlendMode::Normal`).
            // For multi-part puppet meshes (overlapping hair/eyes/body/dress sub-parts), enable
            // `blending` (typically `Translucent`) so transparent padding on front sub-parts never
            // overwrites and erases underlying body/face triangles!
            let base_blend = if has_puppet {
                blending
            } else {
                BlendMode::Normal
            };
            self.draw_image_base(
                layer_idx,
                base_ortho,
                Mat4::IDENTITY,
                unit_scaled,
                color4,
                base_blend,
                &bone_worlds,
                bg_tex,
                audio,
                Some((vp, quad_model)),
            );
        }

        // Run all visible effects sequentially on `ping`
        if has_visible_effects {
            ping = self.run_effects_on_fbo(
                layer_idx,
                ping,
                size,
                vp,
                world_mat,
                quad_model,
                &eff_vis_list,
                &eff_uniforms_list,
                color4,
                audio,
            );
        }

        // Save cross-layer composite snapshot if another layer depends on `_rt_imageLayerComposite_<id>_*`
        if let Some(ref names) = capture_names {
            self.store_composite_capture(names, ping);
        }
        if capture_only {
            self.fbo_pool.release(ping);
            return;
        }

        // Composite final effect output back onto master scene FBO
        unsafe {
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl
                .viewport(0, 0, self.render_w as i32, self.render_h as i32);
        }
        let final_tex = ping.tex;
        let composite_color = if passthrough { color4 } else { Vec4::ONE };
        if puppet_sheet {
            let mvp = vp * world_mat;
            self.draw_puppet(layer_idx, final_tex, mvp, Vec4::ONE, blending, color_blend_mode, &bone_worlds);
        } else {
            self.draw_textured_quad_to_master(
                final_tex,
                vp * quad_model,
                composite_color,
                blending,
                color_blend_mode,
            );
        }

        // If static baking is enabled for this layer, store `ping` permanently and skip effects forever!
        if bake_once {
            if let LayerPayload::Image(ref mut img_rt) = self.layers[layer_idx].payload {
                if let Some(old) = img_rt.baked_fbo.replace(ping) {
                    self.fbo_pool.release(old);
                }
                self.stats.baked_static_layers += 1;
            } else {
                self.fbo_pool.release(ping);
            }
        } else {
            self.fbo_pool.release(ping);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_image_base(
        &mut self,
        layer_idx: usize,
        vp: Mat4,
        world_mat: Mat4,
        quad_model: Mat4,
        color4: Vec4,
        blending: BlendMode,
        bone_worlds: &[Mat4],
        bg_tex: Option<glow::Texture>,
        audio: &AudioSpectrum,
        // view and model matrix in the scene, when drawing into an effect FBO
        scene_xform: Option<(Mat4, Mat4)>,
    ) {
        let LayerPayload::Image(ref mut img_rt) = self.layers[layer_idx].payload else {
            return;
        };

        let prog = img_rt.program.clone();
        let has_puppet = img_rt.puppet.is_some() && img_rt.puppet_composite.is_none();

        // Prepare skinning matrices if this is a puppet
        let mut skin_mats: Vec<Mat4> = Vec::new();
        if let Some(ref mut puppet) = img_rt.puppet
            && has_puppet
        {
            if !puppet.mdl.bones.is_empty() && bone_worlds.len() == puppet.mdl.bones.len() {
                skin_mats.reserve(puppet.mdl.bones.len());
                for (w, b) in bone_worlds.iter().zip(puppet.mdl.bones.iter()) {
                    skin_mats.push(*w * b.bind_inverse);
                }
                // If shader doesn't perform GPU skinning, skin vertices on CPU into persistent VBO!
                if !prog.deps.reads_bones {
                    puppet.upload_cpu_skinned_positions(&self.gl, &skin_mats);
                }
            }
        }

        // Model matrix: puppets already have vertex coordinates in pixel units; quads are [-0.5..+0.5]
        let model_mat = if has_puppet {
            if scene_xform.is_some() {
                Mat4::IDENTITY
            } else {
                world_mat
            }
        } else {
            quad_model
        };
        let mvp = vp * model_mat;
        let normal_mat = Mat3::from_mat4(model_mat).inverse().transpose();
        let (scene_vp, scene_model) = scene_xform.unwrap_or((vp, model_mat));
        let scene_normal_mat = Mat3::from_mat4(scene_model).inverse().transpose();

        prog.bind(&self.gl);
        prog.apply_defaults(&self.gl);
        blending.apply(&self.gl);

        // Bind texture slots 0..8 and set g_TextureNResolution / g_TextureNTexel
        let mut slot0_tex_fmt: i32 = 0;
        let mut slot0_sprite_xform: Option<(Vec2, Vec4)> = None;

        for slot in 0..9usize {
            let (gl_tex, res, texel, fmt_id) = match &img_rt.textures[slot] {
                TexBinding::Asset(idx) => {
                    let t = self.tex_store.get(*idx);
                    if slot == 0 && !t.sprite_frames.is_empty() {
                        slot0_sprite_xform = Some(t.sprite_frame_transform(img_rt.sprite_frame_idx));
                    }
                    (t.tex, t.resolution_vec4(), t.texel_vec4(), t.format as i32)
                }
                TexBinding::FullFrameBuffer => {
                    let t = bg_tex.unwrap_or_else(|| self.tex_store.get(self.tex_store.black).tex);
                    let w = self.render_w.max(1) as f32;
                    let h = self.render_h.max(1) as f32;
                    (t, Vec4::new(w, h, w, h), Vec4::new(1.0 / w, 1.0 / h, w, h), 0)
                }
                TexBinding::NamedFbo(n) => {
                    if let Some(&f) = self.scene_composite_fbos.get(n) {
                        let w = f.width.max(1) as f32;
                        let h = f.height.max(1) as f32;
                        (f.tex, Vec4::new(w, h, w, h), Vec4::new(1.0 / w, 1.0 / h, w, h), 0)
                    } else {
                        let fb = self.tex_store.get(self.tex_store.transparent);
                        (fb.tex, fb.resolution_vec4(), fb.texel_vec4(), 0)
                    }
                }
                _ => {
                    let fb = self.tex_store.get(self.tex_store.transparent);
                    (fb.tex, fb.resolution_vec4(), fb.texel_vec4(), 0)
                }
            };
            if slot == 0 {
                slot0_tex_fmt = fmt_id;
            }
            unsafe {
                self.gl.active_texture(glow::TEXTURE0 + slot as u32);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(gl_tex));
            }
            let res_name = TEX_RES_NAMES[slot];
            let texel_name = TEX_TEXEL_NAMES[slot];
            prog.set_vec4(&self.gl, res_name, res);
            prog.set_vec4(&self.gl, texel_name, texel);
            if matches!(img_rt.textures[slot], TexBinding::FullFrameBuffer) {
                let info = format!("g_Texture{slot}MipMapInfo");
                if prog.has_uniform(&info) {
                    // rough surfaces reflect a blurrier level of the frame
                    unsafe {
                        self.gl.generate_mipmap(glow::TEXTURE_2D);
                        self.gl.tex_parameter_i32(
                            glow::TEXTURE_2D,
                            glow::TEXTURE_MIN_FILTER,
                            glow::LINEAR_MIPMAP_LINEAR as i32,
                        );
                    }
                    prog.set_f32(&self.gl, &info, res.x.max(res.y).log2().floor());
                }
            }
        }

        // Standard WE matrices & uniforms
        prog.set_mat4(&self.gl, "g_ModelViewProjectionMatrix", &mvp);
        prog.set_mat4(&self.gl, "g_ModelMatrix", &model_mat);
        prog.set_mat4(&self.gl, "g_AltModelMatrix", &scene_model);
        prog.set_mat4(&self.gl, "g_ViewProjectionMatrix", &vp);
        prog.set_mat4(&self.gl, "g_AltViewProjectionMatrix", &scene_vp);
        prog.set_mat3(&self.gl, "g_NormalModelMatrix", &normal_mat);
        prog.set_mat3(&self.gl, "g_AltNormalModelMatrix", &scene_normal_mat);
        let eye_pos = if self.scene.general.is_3d_perspective {
            self.scene.camera.eye
        } else {
            Vec3::new(self.ortho_w * 0.5, self.ortho_h * 0.5, 1000.0)
        };
        prog.set_vec3(&self.gl, "g_EyePosition", eye_pos);

        let (sp_trans, sp_rot) = slot0_sprite_xform.unwrap_or((Vec2::ZERO, Vec4::new(1.0, 0.0, 0.0, 1.0)));
        prog.set_vec2(&self.gl, "g_Texture0Translation", sp_trans);
        prog.set_vec4(&self.gl, "g_Texture0Rotation", sp_rot);

        if img_rt.using_fallback_shader {
            prog.set_i32(&self.gl, "u_TexFormat", slot0_tex_fmt);
            prog.set_i32(
                &self.gl,
                "u_UseSpriteXform",
                if slot0_sprite_xform.is_some() { 1 } else { 0 },
            );
        }

        prog.set_vec4(&self.gl, "g_Color4", color4);
        prog.set_vec3(&self.gl, "g_Color", color4.truncate());
        prog.set_f32(&self.gl, "g_Alpha", color4.w);
        prog.set_f32(&self.gl, "g_UserAlpha", color4.w);
        prog.set_f32(&self.gl, "g_Brightness", img_rt.brightness_default);
        prog.set_f32(&self.gl, "g_Time", self.runtime_sec);
        prog.set_f32(&self.gl, "g_Frametime", self.last_dt);
        prog.set_vec3(
            &self.gl,
            "g_Screen",
            Vec3::new(
                self.render_w as f32,
                self.render_h as f32,
                (self.render_w as f32) / (self.render_h.max(1) as f32),
            ),
        );
        prog.set_vec2(&self.gl, "g_PointerPosition", self.pointer_norm);
        prog.set_vec2(&self.gl, "g_PointerPositionLast", self.prev_pointer_norm);
        prog.set_vec4(
            &self.gl,
            "g_PointerState",
            Vec4::new(
                self.pointer_norm.x,
                self.pointer_norm.y,
                if self.pointer_left_down { 1.0 } else { 0.0 },
                if self.pointer_left_clicked { 1.0 } else { 0.0 },
            ),
        );
        prog.set_vec2(&self.gl, "g_ParallaxPosition", self.parallax_pos);
        lights::bind_lights(&self.gl, &prog, &self.scene, &self.user_props, self.runtime_sec);

        if prog.deps.reads_bones && !skin_mats.is_empty() {
            prog.set_mat4x3_array(&self.gl, "g_Bones", &skin_mats, &mut self.bone_scratch);
            if prog.has_uniform("g_BonesAlpha") {
                if let Some(ref puppet) = img_rt.puppet
                    && puppet.bone_alphas.len() == skin_mats.len()
                {
                    prog.set_f32_array(&self.gl, "g_BonesAlpha", &puppet.bone_alphas);
                } else {
                    let ones = vec![1.0f32; skin_mats.len()];
                    prog.set_f32_array(&self.gl, "g_BonesAlpha", &ones);
                }
            }
        }
        if prog.has_uniform("g_BlendMap")
            && let Some(ref puppet) = img_rt.puppet
            && !puppet.blend_weights.is_empty()
        {
            let rows = puppet.blend_weights.len().div_ceil(4);
            let mut packed = vec![Vec4::ZERO; rows];
            for (wi, &w) in puppet.blend_weights.iter().enumerate() {
                match wi % 4 {
                    0 => packed[wi / 4].x = w,
                    1 => packed[wi / 4].y = w,
                    2 => packed[wi / 4].z = w,
                    _ => packed[wi / 4].w = w,
                }
            }
            prog.set_vec4_array(&self.gl, "g_BlendMap", &packed);
        }
        if prog.deps.reads_audio {
            bind_audio_uniforms(&self.gl, &prog, audio);
        }

        for (k, v) in &img_rt.constants {
            prog.set_shader_value(&self.gl, k, v);
        }
        for (k, dv) in &img_rt.animated_constants {
            let val = dv.resolve_at(&self.user_props, self.runtime_sec);
            prog.set_shader_value(&self.gl, k, &val);
        }

        // Draw geometry (puppet indexed mesh OR unit quad)
        unsafe {
            if img_rt.alpha_writing_disabled {
                self.gl.color_mask(true, true, true, false);
            }
            if let Some(ref puppet) = img_rt.puppet
                && has_puppet
            {
                self.gl.bind_vertex_array(Some(puppet.vao));
                self.gl
                    .draw_elements(glow::TRIANGLES, puppet.index_count, glow::UNSIGNED_SHORT, 0);
            } else {
                self.gl.bind_vertex_array(Some(self.unit_quad_vao));
                self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
            }
            if img_rt.alpha_writing_disabled {
                self.gl.color_mask(true, true, true, true);
            }
            self.gl.bind_vertex_array(None);
        }
        self.stats.draw_calls += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn run_effects_on_fbo(
        &mut self,
        layer_idx: usize,
        mut ping: Fbo,
        layer_size: Vec2,
        vp: Mat4,
        world_mat: Mat4,
        quad_model: Mat4,
        eff_vis_list: &[bool],
        eff_uniforms_list: &[AHashMap<String, ScriptValue>],
        color4: Vec4,
        audio: &AudioSpectrum,
    ) -> Fbo {
        let effect_count = match &self.layers[layer_idx].payload {
            LayerPayload::Image(i) => i.effects.len(),
            LayerPayload::Text(t) => t.effects.len(),
            _ => 0,
        };

        for ei in 0..effect_count {
            if !eff_vis_list.get(ei).copied().unwrap_or(true) {
                continue;
            }

            let needs_bg = match &self.layers[layer_idx].payload {
                LayerPayload::Image(i) => i.effects[ei].uses_full_framebuffer,
                LayerPayload::Text(t) => t.effects[ei].uses_full_framebuffer,
                _ => false,
            };
            let bg_tex = if needs_bg {
                Some(self.ensure_background_snapshot())
            } else {
                None
            };

            let (fbo_specs, pass_count) = match &self.layers[layer_idx].payload {
                LayerPayload::Image(i) => (i.effects[ei].fbo_specs.clone(), i.effects[ei].passes.len()),
                LayerPayload::Text(t) => (t.effects[ei].fbo_specs.clone(), t.effects[ei].passes.len()),
                _ => continue,
            };

            // Acquire temporary or persistent named FBOs declared by this effect
            let mut temp_fbos: AHashMap<String, Fbo> = AHashMap::new();
            // Size WE gives each buffer. Shaders derive blur radii and texel offsets from it, so
            // they get this one even when ours is smaller.
            let mut nominal: AHashMap<String, Vec2> = AHashMap::new();
            for spec in &fbo_specs {
                let is_float = spec.format.to_ascii_lowercase().contains("16f")
                    || spec.format.to_ascii_lowercase().contains("rgba16");
                let (fw, fh) = if let (Some(w), Some(h)) = (spec.width, spec.height) {
                    (w.max(1), h.max(1))
                } else if let Some(fit) = spec.fit
                    && fit.is_finite()
                    && fit > 1.0
                {
                    let lw = layer_size.x.max(1.0);
                    let lh = layer_size.y.max(1.0);
                    let scale = fit / lw.max(lh);
                    ((lw * scale).round().max(1.0) as u32, (lh * scale).round().max(1.0) as u32)
                } else {
                    let size = (layer_size / spec.scale.max(1.0)).round().max(Vec2::ONE);
                    nominal.insert(spec.name.clone(), size);
                    if spec.scale > 1.0 {
                        // Half the screen is as sharp as a downsampled buffer has to be.
                        let cap = Vec2::new(self.render_w as f32, self.render_h as f32) * 0.5;
                        let fit = (cap / size).min_element().min(1.0) * self.dynamic_effect_scale;
                        let size = (size * fit).round().max(Vec2::ONE);
                        (size.x as u32, size.y as u32)
                    } else {
                        compute_effect_fbo_size(
                            layer_size.x.round().max(1.0) as u32,
                            layer_size.y.round().max(1.0) as u32,
                            self.render_w,
                            self.render_h,
                            1.0,
                            self.perf.effect_fbo_scale,
                            false,
                            self.dynamic_effect_scale,
                        )
                    }
                };

                if spec.unique {
                    // Persistent feedback FBO (e.g. cursor ripple / fluid simulation)
                    let persistent = match &mut self.layers[layer_idx].payload {
                        LayerPayload::Image(i) => &mut i.effects[ei].persistent_fbos,
                        LayerPayload::Text(t) => &mut t.effects[ei].persistent_fbos,
                        _ => continue,
                    };
                    if !persistent.contains_key(&spec.name) {
                        if let Ok(fbo) = Fbo::allocate(&self.gl, fw, fh, is_float) {
                            unsafe {
                                self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo.fbo));
                                self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
                                self.gl.clear(glow::COLOR_BUFFER_BIT);
                            }
                            persistent.insert(spec.name.clone(), fbo);
                        }
                    }
                } else if let Ok(fbo) = self.fbo_pool.acquire(&self.gl, fw, fh, is_float) {
                    // Always clear recycled FBOs from pool so stale pixels cannot bleed through!
                    unsafe {
                        self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo.fbo));
                        self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
                        self.gl.clear(glow::COLOR_BUFFER_BIT);
                    }
                    if spec.repeat {
                        fbo.set_wrap(&self.gl, glow::REPEAT);
                    }
                    temp_fbos.insert(spec.name.clone(), fbo);
                }
            }

            // Execute passes in order
            for pi in 0..pass_count {
                // Borrow pass fields by cloning lightweight handles so we can freely use self.fbo_pool
                let (
                    cmd,
                    src_name,
                    tgt_name,
                    prog_opt,
                    blending,
                    alpha_writing_disabled,
                    tex_bindings,
                    pass_consts,
                    pass_anim_consts,
                    is_blur,
                ) = {
                    let pass = match &self.layers[layer_idx].payload {
                        LayerPayload::Image(i) => &i.effects[ei].passes[pi],
                        LayerPayload::Text(t) => &t.effects[ei].passes[pi],
                        _ => continue,
                    };
                    (
                        pass.command.clone(),
                        pass.source.clone(),
                        pass.target.clone(),
                        pass.program.clone(),
                        pass.blending,
                        pass.alpha_writing_disabled,
                        pass.textures.clone(),
                        pass.constants.clone(),
                        pass.animated_constants.clone(),
                        pass.is_blur_or_bloom,
                    )
                };

                // Command passes: "copy" or "swap"
                if let Some(ref c) = cmd {
                    let cl = c.to_ascii_lowercase();
                    if cl == "swap" {
                        if let (Some(sn), Some(tn)) = (src_name.as_deref(), tgt_name.as_deref()) {
                            let persistent = match &mut self.layers[layer_idx].payload {
                                LayerPayload::Image(i) => &mut i.effects[ei].persistent_fbos,
                                LayerPayload::Text(t) => &mut t.effects[ei].persistent_fbos,
                                _ => continue,
                            };
                            if persistent.contains_key(sn) && persistent.contains_key(tn) {
                                let a = persistent.remove(sn).unwrap();
                                let b = persistent.remove(tn).unwrap();
                                persistent.insert(sn.to_string(), b);
                                persistent.insert(tn.to_string(), a);
                            } else if temp_fbos.contains_key(sn) && temp_fbos.contains_key(tn) {
                                let a = temp_fbos.remove(sn).unwrap();
                                let b = temp_fbos.remove(tn).unwrap();
                                temp_fbos.insert(sn.to_string(), b);
                                temp_fbos.insert(tn.to_string(), a);
                            }
                        }
                    } else if cl == "copy" {
                        let persistent = match &self.layers[layer_idx].payload {
                            LayerPayload::Image(i) => &i.effects[ei].persistent_fbos,
                            LayerPayload::Text(t) => &t.effects[ei].persistent_fbos,
                            _ => continue,
                        };
                        let resolve_fbo = |name: Option<&str>, fallback: Fbo| -> Fbo {
                            match name {
                                Some("previous") | None => fallback,
                                Some(n) => persistent
                                    .get(n)
                                    .or_else(|| temp_fbos.get(n))
                                    .or_else(|| self.scene_composite_fbos.get(n))
                                    .copied()
                                    .unwrap_or(fallback),
                            }
                        };
                        let src_f = resolve_fbo(src_name.as_deref(), ping);
                        let dst_f = resolve_fbo(tgt_name.as_deref(), ping);
                        if src_f.fbo != dst_f.fbo {
                            unsafe {
                                self.gl
                                    .bind_framebuffer(glow::READ_FRAMEBUFFER, Some(src_f.fbo));
                                self.gl
                                    .bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(dst_f.fbo));
                                self.gl.blit_framebuffer(
                                    0,
                                    0,
                                    src_f.width as i32,
                                    src_f.height as i32,
                                    0,
                                    0,
                                    dst_f.width as i32,
                                    dst_f.height as i32,
                                    glow::COLOR_BUFFER_BIT,
                                    glow::LINEAR,
                                );
                            }
                        }
                    }
                    continue;
                }

                let Some(prog) = prog_opt else {
                    continue;
                };

                // Determine output target FBO (named FBO vs pooled pong FBO)
                let mut pooled_pong: Option<Fbo> = None;
                let mut clear_target = false;
                let target_fbo = if let Some(ref tn) = tgt_name {
                    if tn == "previous" {
                        let Ok(p) = self.fbo_pool.acquire(&self.gl, ping.width, ping.height, ping.is_float) else {
                            continue;
                        };
                        pooled_pong = Some(p);
                        clear_target = true;
                        p
                    } else {
                        let persistent = match &self.layers[layer_idx].payload {
                            LayerPayload::Image(i) => &i.effects[ei].persistent_fbos,
                            LayerPayload::Text(t) => &t.effects[ei].persistent_fbos,
                            _ => continue,
                        };
                        if let Some(&f) = persistent.get(tn).or_else(|| temp_fbos.get(tn)) {
                            f
                        } else {
                            let (pw, ph) = compute_effect_fbo_size(
                                layer_size.x.round().max(1.0) as u32,
                                layer_size.y.round().max(1.0) as u32,
                                self.render_w,
                                self.render_h,
                                1.0,
                                self.perf.effect_fbo_scale,
                                is_blur,
                                self.dynamic_effect_scale,
                            );
                            let Ok(f) = self.fbo_pool.acquire(&self.gl, pw, ph, false) else {
                                continue;
                            };
                            clear_target = true;
                            temp_fbos.insert(tn.clone(), f);
                            f
                        }
                    }
                } else {
                    let Ok(p) = self.fbo_pool.acquire(&self.gl, ping.width, ping.height, ping.is_float) else {
                        continue;
                    };
                    pooled_pong = Some(p);
                    clear_target = true;
                    p
                };

                // Use pixel-space quad [-w/2..+w/2, -h/2..+h/2] when the vertex shader consumes
                // `g_ModelViewProjectionMatrix` (e.g. skew/perspective/clipping_mask/shine_combine),
                // and NDC [-1..+1] `effect_quad_vao` when the shader writes `gl_Position = vec4(a_Position, 1.0)`
                // directly (e.g. blur/shine/godrays downsample & gaussian passes)!
                let uses_mvp = prog.has_uniform("g_ModelViewProjectionMatrix");
                let qw = layer_size.x.round().max(1.0) as u32;
                let qh = layer_size.y.round().max(1.0) as u32;
                if uses_mvp {
                    self.ensure_pixel_quad(qw, qh);
                }

                unsafe {
                    self.gl
                        .bind_framebuffer(glow::FRAMEBUFFER, Some(target_fbo.fbo));
                    self.gl
                        .viewport(0, 0, target_fbo.width as i32, target_fbo.height as i32);
                    if clear_target {
                        self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
                        self.gl.clear(glow::COLOR_BUFFER_BIT);
                    }
                }

                prog.bind(&self.gl);
                prog.apply_defaults(&self.gl);
                blending.apply(&self.gl);

                let persistent = match &self.layers[layer_idx].payload {
                    LayerPayload::Image(i) => &i.effects[ei].persistent_fbos,
                    LayerPayload::Text(t) => &t.effects[ei].persistent_fbos,
                    _ => continue,
                };

                // Bind textures 0..8
                let with_size = |tex: glow::Texture, size: Vec2| {
                    (tex, Vec4::new(size.x, size.y, size.x, size.y), Vec4::new(1.0 / size.x, 1.0 / size.y, size.x, size.y))
                };
                let previous = with_size(ping.tex, layer_size.round().max(Vec2::ONE));
                for slot in 0..9usize {
                    let (gl_tex, res, texel) = match &tex_bindings[slot] {
                        TexBinding::Previous => previous,
                        TexBinding::NamedFbo(n) => {
                            if let Some(&f) = persistent
                                .get(n)
                                .or_else(|| temp_fbos.get(n))
                                .or_else(|| self.scene_composite_fbos.get(n))
                            {
                                let own = Vec2::new(f.width.max(1) as f32, f.height.max(1) as f32);
                                with_size(f.tex, nominal.get(n).copied().unwrap_or(own))
                            } else {
                                previous
                            }
                        }
                        TexBinding::FullFrameBuffer => {
                            let t = bg_tex
                                .unwrap_or_else(|| self.tex_store.get(self.tex_store.black).tex);
                            let w = self.render_w.max(1) as f32;
                            let h = self.render_h.max(1) as f32;
                            (t, Vec4::new(w, h, w, h), Vec4::new(1.0 / w, 1.0 / h, w, h))
                        }
                        TexBinding::Asset(idx) => {
                            let t = self.tex_store.get(*idx);
                            (t.tex, t.resolution_vec4(), t.texel_vec4())
                        }
                        TexBinding::Unbound => {
                            if slot == 0 {
                                previous
                            } else {
                                let fb = self.tex_store.get(self.tex_store.transparent);
                                (fb.tex, fb.resolution_vec4(), fb.texel_vec4())
                            }
                        }
                    };
                    unsafe {
                        self.gl.active_texture(glow::TEXTURE0 + slot as u32);
                        self.gl.bind_texture(glow::TEXTURE_2D, Some(gl_tex));
                    }
                    prog.set_vec4(&self.gl, TEX_RES_NAMES[slot], res);
                    prog.set_vec4(&self.gl, TEX_TEXEL_NAMES[slot], texel);
                }

                // Set standard effect pass matrices & uniforms in pixel space [-w/2..+w/2, -h/2..+h/2]
                let wf = qw as f32;
                let hf = qh as f32;
                let effect_proj = Mat4::orthographic_rh_gl(
                    -wf * 0.5,
                    wf * 0.5,
                    hf * 0.5,
                    -hf * 0.5,
                    -10.0,
                    10.0,
                );
                let effect_mvp = if uses_mvp {
                    (vp * quad_model) * Mat4::from_scale(Vec3::new(1.0 / wf, 1.0 / hf, 1.0))
                } else {
                    (vp * quad_model) * Mat4::from_scale(Vec3::new(0.5, -0.5, 1.0))
                };
                let effect_tex_proj =
                    (vp * quad_model) * Mat4::from_scale(Vec3::new(0.5, 0.5, 1.0));
                let effect_tex_proj_inv = effect_tex_proj.inverse();
                prog.set_mat4(&self.gl, "g_ModelViewProjectionMatrix", &effect_proj);
                prog.set_mat4(
                    &self.gl,
                    "g_ModelViewProjectionMatrixInverse",
                    &effect_proj.inverse(),
                );
                prog.set_mat4(&self.gl, "g_EffectModelViewProjectionMatrix", &effect_mvp);
                prog.set_mat4(
                    &self.gl,
                    "g_EffectModelViewProjectionMatrixInverse",
                    &effect_mvp.inverse(),
                );
                prog.set_mat4(&self.gl, "g_ModelMatrix", &world_mat);
                prog.set_mat4(&self.gl, "g_ModelMatrixInverse", &world_mat.inverse());
                prog.set_mat4(&self.gl, "g_LayerModelMatrix", &world_mat);
                prog.set_mat4(
                    &self.gl,
                    "g_EffectModelMatrix",
                    &(quad_model * Mat4::from_scale(Vec3::new(1.0 / wf, 1.0 / hf, 1.0))),
                );
                prog.set_mat3(
                    &self.gl,
                    "g_NormalModelMatrix",
                    &Mat3::from_mat4(world_mat).inverse().transpose(),
                );
                prog.set_mat4(&self.gl, "g_ViewProjectionMatrix", &vp);
                prog.set_mat4(
                    &self.gl,
                    "g_EffectTextureProjectionMatrix",
                    &effect_tex_proj,
                );
                prog.set_mat4(
                    &self.gl,
                    "g_EffectTextureProjectionMatrixInverse",
                    &effect_tex_proj_inv,
                );
                prog.set_f32(&self.gl, "g_TextureReductionScale", 1.0);
                // One screen pixel, whatever the size of the target (see the stock bloom shaders).
                let tw = self.render_w.max(1) as f32;
                let th = self.render_h.max(1) as f32;
                prog.set_vec2(&self.gl, "g_TexelSize", Vec2::new(1.0 / tw, 1.0 / th));
                prog.set_vec2(&self.gl, "g_TexelSizeHalf", Vec2::new(0.5 / tw, 0.5 / th));
                prog.set_f32(&self.gl, "g_Time", self.runtime_sec);
                prog.set_f32(&self.gl, "g_Frametime", self.last_dt);
                prog.set_f32(&self.gl, "g_Daytime", self.script_engine.state().time_of_day);
                prog.set_vec3(
                    &self.gl,
                    "g_Screen",
                    Vec3::new(
                        self.render_w as f32,
                        self.render_h as f32,
                        (self.render_w as f32) / (self.render_h.max(1) as f32),
                    ),
                );
                prog.set_vec2(&self.gl, "g_PointerPosition", self.pointer_norm);
                prog.set_vec2(&self.gl, "g_PointerPositionLast", self.prev_pointer_norm);
                prog.set_vec4(
                    &self.gl,
                    "g_PointerState",
                    Vec4::new(
                        self.pointer_norm.x,
                        self.pointer_norm.y,
                        if self.pointer_left_down { 1.0 } else { 0.0 },
                        if self.pointer_left_clicked { 1.0 } else { 0.0 },
                    ),
                );
                prog.set_vec2(&self.gl, "g_ParallaxPosition", self.parallax_pos);
                let eye_pos = if self.scene.general.is_3d_perspective {
                    self.scene.camera.eye
                } else {
                    Vec3::new(self.ortho_w * 0.5, self.ortho_h * 0.5, 1000.0)
                };
                prog.set_vec4(&self.gl, "g_Color4", color4);
                prog.set_vec3(&self.gl, "g_Color", color4.truncate());
                prog.set_f32(&self.gl, "g_Alpha", color4.w);
                prog.set_vec3(&self.gl, "g_EyePosition", eye_pos);
                lights::bind_lights(&self.gl, &prog, &self.scene, &self.user_props, self.runtime_sec);

                if prog.deps.reads_audio {
                    bind_audio_uniforms(&self.gl, &prog, audio);
                }

                for (k, v) in &pass_consts {
                    prog.set_shader_value(&self.gl, k, v);
                }
                for (k, dv) in &pass_anim_consts {
                    let val = dv.resolve_at(&self.user_props, self.runtime_sec);
                    prog.set_shader_value(&self.gl, k, &val);
                }
                if let Some(script_unis) = eff_uniforms_list.get(ei) {
                    for (k, v) in script_unis {
                        prog.set_script_value(&self.gl, k, v);
                    }
                }

                unsafe {
                    if alpha_writing_disabled {
                        self.gl.color_mask(true, true, true, false);
                    }
                    let vao = if uses_mvp {
                        self.pixel_quad_vao
                    } else {
                        self.effect_quad_vao
                    };
                    self.gl.bind_vertex_array(Some(vao));
                    self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
                    if alpha_writing_disabled {
                        self.gl.color_mask(true, true, true, true);
                    }
                    self.gl.bind_vertex_array(None);
                }
                self.stats.draw_calls += 1;
                self.stats.effect_passes += 1;

                // If this pass wrote into `pooled_pong`, advance `ping` and release old `ping`
                if let Some(next_ping) = pooled_pong {
                    self.fbo_pool.release(ping);
                    ping = next_ping;
                }
            }

            // Release all temporary named FBOs back to pool immediately after this effect!
            for spec in fbo_specs.iter().filter(|s| s.repeat) {
                if let Some(fbo) = temp_fbos.get(&spec.name) {
                    fbo.set_wrap(&self.gl, glow::CLAMP_TO_EDGE);
                }
            }
            for (_, fbo) in temp_fbos.drain() {
                self.fbo_pool.release(fbo);
            }
        }

        ping
    }

    fn draw_textured_quad_to_master(
        &mut self,
        tex: glow::Texture,
        mvp: Mat4,
        color4: Vec4,
        blending: BlendMode,
        color_blend_mode: i32,
    ) {
        let screen_bg = if color_blend_mode > 0 {
            Some(self.ensure_background_snapshot())
        } else {
            None
        };

        self.builtin_quad.bind(&self.gl);
        if color_blend_mode > 0 {
            BlendMode::Normal.apply(&self.gl);
        } else {
            blending.apply(&self.gl);
        }
        unsafe {
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(tex));
            if let Some(bg) = screen_bg {
                self.gl.active_texture(glow::TEXTURE4);
                self.gl.bind_texture(glow::TEXTURE_2D, Some(bg));
            }
        }
        self.builtin_quad
            .set_mat4(&self.gl, "g_ModelViewProjectionMatrix", &mvp);
        self.builtin_quad.set_vec4(&self.gl, "g_Color4", color4);
        self.builtin_quad.set_i32(&self.gl, "u_TexFormat", 0);
        self.builtin_quad.set_i32(&self.gl, "u_UseSpriteXform", 0);
        self.builtin_quad
            .set_i32(&self.gl, "u_BlendMode", color_blend_mode.max(0));
        self.builtin_quad.set_vec2(
            &self.gl,
            "u_ScreenInv",
            Vec2::new(
                1.0 / (self.render_w.max(1) as f32),
                1.0 / (self.render_h.max(1) as f32),
            ),
        );
        unsafe {
            self.gl.bind_vertex_array(Some(self.unit_quad_vao));
            self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
            self.gl.bind_vertex_array(None);
        }
        self.stats.draw_calls += 1;
    }

    #[allow(clippy::too_many_arguments)]
    fn render_text_layer(
        &mut self,
        layer_idx: usize,
        vp: Mat4,
        text_str: &str,
        halign: &str,
        valign: &str,
        color: Vec3,
        alpha: f32,
        audio: &AudioSpectrum,
    ) {
        let world_mat = self.layers[layer_idx].world_mat;
        let (eff_vis_list, eff_uniforms_list, dirty_effects) = {
            let st = self.script_engine.state();
            if let Some(sl) = st.layers.get(layer_idx) {
                let dirty_fx = sl.dirty.contains(wpe_script::LayerDirtyFlags::EFFECTS)
                    || sl.dirty.contains(wpe_script::LayerDirtyFlags::COLOR)
                    || sl.dirty.contains(wpe_script::LayerDirtyFlags::ALPHA);
                (
                    sl.effects.iter().map(|e| e.visible).collect::<Vec<_>>(),
                    sl.effects
                        .iter()
                        .map(|e| e.uniforms.clone())
                        .collect::<Vec<_>>(),
                    dirty_fx,
                )
            } else {
                (Vec::new(), Vec::new(), false)
            }
        };

        if dirty_effects {
            if let LayerPayload::Text(ref mut text_rt) = self.layers[layer_idx].payload {
                if let Some(old) = text_rt.baked_fbo.take() {
                    self.fbo_pool.release(old);
                }
            }
        }

        let world_scale = Vec2::new(
            world_mat.col(0).truncate().length(),
            world_mat.col(1).truncate().length(),
        );
        let (tex, quad_size, inner, blend, tex_px_size, brightness, has_vis_eff, bake_once, has_baked) = {
            let LayerPayload::Text(ref mut text_rt) = self.layers[layer_idx].payload else {
                return;
            };
            let changed = text_rt.renderer.update(&self.gl, text_str, &text_rt.style, world_scale);
            if changed {
                if let Some(old) = text_rt.baked_fbo.take() {
                    self.fbo_pool.release(old);
                }
            }
            let sz = text_rt.renderer.quad;
            let any_vis = text_rt
                .effects
                .iter()
                .enumerate()
                .any(|(ei, _)| eff_vis_list.get(ei).copied().unwrap_or(true));
            (
                text_rt.renderer.tex,
                sz,
                text_rt.renderer.inner,
                text_rt.color_blend_mode,
                (text_rt.renderer.tex_width, text_rt.renderer.tex_height),
                text_rt.brightness_default,
                any_vis,
                text_rt.bake_once,
                text_rt.baked_fbo.is_some(),
            )
        };

        let color4 = Vec4::new(
            color.x * brightness,
            color.y * brightness,
            color.z * brightness,
            alpha,
        );
        let quad_model = world_mat
            * Mat4::from_translation(scripts::text_quad_offset(halign, valign, inner))
            * Mat4::from_scale(Vec3::new(quad_size.x, quad_size.y, 1.0));

        if has_vis_eff && bake_once && has_baked {
            let baked_tex = {
                let LayerPayload::Text(ref text_rt) = self.layers[layer_idx].payload else {
                    return;
                };
                text_rt.baked_fbo.unwrap().tex
            };
            self.stats.baked_static_layers += 1;
            self.draw_textured_quad_to_master(
                baked_tex,
                vp * quad_model,
                Vec4::new(brightness, brightness, brightness, alpha),
                BlendMode::Translucent,
                blend,
            );
            return;
        }

        if !has_vis_eff {
            self.draw_textured_quad_to_master(
                tex,
                vp * quad_model,
                color4,
                BlendMode::Translucent,
                blend,
            );
            return;
        }

        // Run effects on text layer FBO at full supersampled text resolution (capped to master FBO)
        let (eff_w, eff_h) = compute_effect_fbo_size(
            tex_px_size.0.max(quad_size.x.round().max(1.0) as u32),
            tex_px_size.1.max(quad_size.y.round().max(1.0) as u32),
            self.render_w,
            self.render_h,
            1.0,
            self.perf.effect_fbo_scale,
            false,
            self.dynamic_effect_scale,
        );
        let Ok(mut ping) = self.fbo_pool.acquire(&self.gl, eff_w, eff_h, false) else {
            self.draw_textured_quad_to_master(
                tex,
                vp * quad_model,
                color4,
                BlendMode::Translucent,
                blend,
            );
            return;
        };

        // Blit text texture into `ping` (both top-down orientation!)
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(ping.fbo));
            self.gl.viewport(0, 0, ping.width as i32, ping.height as i32);
            self.gl.clear_color(0.0, 0.0, 0.0, 0.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
        }
        self.builtin_quad.bind(&self.gl);
        BlendMode::Normal.apply(&self.gl);
        unsafe {
            self.gl.active_texture(glow::TEXTURE0);
            self.gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        }
        self.builtin_quad
            .set_mat4(&self.gl, "g_ModelViewProjectionMatrix", &Mat4::IDENTITY);
        self.builtin_quad
            .set_vec4(&self.gl, "g_Color4", Vec4::new(color.x, color.y, color.z, 1.0));
        self.builtin_quad.set_i32(&self.gl, "u_TexFormat", 0);
        self.builtin_quad.set_i32(&self.gl, "u_UseSpriteXform", 0);
        self.builtin_quad.set_i32(&self.gl, "u_BlendMode", 0);
        unsafe {
            self.gl.bind_vertex_array(Some(self.effect_quad_vao));
            self.gl.draw_arrays(glow::TRIANGLES, 0, 6);
            self.gl.bind_vertex_array(None);
        }
        self.stats.draw_calls += 1;

        ping = self.run_effects_on_fbo(
            layer_idx,
            ping,
            quad_size,
            vp,
            world_mat,
            quad_model,
            &eff_vis_list,
            &eff_uniforms_list,
            color4,
            audio,
        );

        unsafe {
            self.gl
                .bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo));
            self.gl
                .viewport(0, 0, self.render_w as i32, self.render_h as i32);
        }
        self.draw_textured_quad_to_master(
            ping.tex,
            vp * quad_model,
            Vec4::new(brightness, brightness, brightness, alpha),
            BlendMode::Translucent,
            blend,
        );

        if bake_once {
            if let LayerPayload::Text(ref mut text_rt) = self.layers[layer_idx].payload {
                if let Some(old) = text_rt.baked_fbo.replace(ping) {
                    self.fbo_pool.release(old);
                }
                self.stats.baked_static_layers += 1;
            } else {
                self.fbo_pool.release(ping);
            }
        } else {
            self.fbo_pool.release(ping);
        }
    }

    // ------------------------------------------------------------------------
    // Bloom Post-Process
    // ------------------------------------------------------------------------

    fn apply_bloom_pass(&mut self) {
        let (qw, qh) = ((self.render_w / 4).max(1), (self.render_h / 4).max(1));
        let (ew, eh) = ((self.render_w / 8).max(1), (self.render_h / 8).max(1));
        let Ok(quarter) = self.fbo_pool.acquire(&self.gl, qw, qh, false) else {
            return;
        };
        let Ok(eighth_a) = self.fbo_pool.acquire(&self.gl, ew, eh, false) else {
            self.fbo_pool.release(quarter);
            return;
        };
        let Ok(eighth_b) = self.fbo_pool.acquire(&self.gl, ew, eh, false) else {
            self.fbo_pool.release(quarter);
            self.fbo_pool.release(eighth_a);
            return;
        };
        let texel = Vec2::new(1.0 / self.render_w as f32, 1.0 / self.render_h as f32);
        let gl = &self.gl;
        let draw = |src: glow::Texture, dst: Fbo| unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(dst.fbo));
            gl.viewport(0, 0, dst.width as i32, dst.height as i32);
            gl.bind_texture(glow::TEXTURE_2D, Some(src));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);
        };

        unsafe {
            gl.disable(glow::BLEND);
            gl.bind_vertex_array(Some(self.empty_vao));
            gl.active_texture(glow::TEXTURE0);

            let bright = &self.builtin_bloom_thresh;
            bright.bind(gl);
            bright.set_vec2(gl, "g_TexelSize", texel);
            bright.set_f32(gl, "g_BloomStrength", self.bloom_strength);
            bright.set_f32(gl, "g_BloomThreshold", self.bloom_threshold);
            bright.set_vec3(gl, "g_BloomTint", self.bloom_tint);
            draw(self.master_fbo.tex, quarter);

            let blur = &self.builtin_bloom_blur;
            blur.bind(gl);
            blur.set_vec2(gl, "u_TexelDir", Vec2::new(texel.x * 8.0, 0.0));
            draw(quarter.tex, eighth_a);
            blur.set_vec2(gl, "u_TexelDir", Vec2::new(0.0, texel.y * 8.0));
            draw(eighth_a.tex, eighth_b);

            gl.enable(glow::BLEND);
            gl.blend_func(glow::ONE, glow::ONE);
            self.builtin_bloom_combine.bind(gl);
            draw(eighth_b.tex, self.master_fbo);
            gl.bind_vertex_array(None);
            gl.disable(glow::BLEND);
        }

        self.stats.draw_calls += 4;
        self.stats.effect_passes += 4;
        self.fbo_pool.release(quarter);
        self.fbo_pool.release(eighth_a);
        self.fbo_pool.release(eighth_b);
    }

    // ------------------------------------------------------------------------
    // Non-blocking GPU Timer Query + Adaptive Budget Control
    // ------------------------------------------------------------------------

    fn poll_timer_query(&mut self, slot: usize) {
        if !self.timer_query_started[slot] {
            return;
        }
        let Some(q) = self.timer_queries[slot] else {
            return;
        };
        unsafe {
            let avail = self
                .gl
                .get_query_parameter_u32(q, glow::QUERY_RESULT_AVAILABLE);
            if avail != 0 {
                let ns = self.gl.get_query_parameter_u32(q, glow::QUERY_RESULT);
                let ms = (ns as f64 / 1_000_000.0) as f32;
                if ms.is_finite() && ms >= 0.0 {
                    self.dynamic_effect_scale = self.effect_budget.sample(ms);
                    if self.stats.gpu_time_ms <= 0.0 {
                        self.stats.gpu_time_ms = ms;
                    } else {
                        self.stats.gpu_time_ms = self.stats.gpu_time_ms * 0.8 + ms * 0.2;
                    }
                }
                self.timer_query_started[slot] = false;
            }
        }
    }
}

impl Drop for SceneRenderer {
    fn drop(&mut self) {
        for layer in &mut self.layers {
            layer.payload.destroy(&self.gl);
        }
        self.fbo_pool.destroy_all(&self.gl);
        self.master_fbo.destroy(&self.gl);
        if let Some(bg) = self.bg_copy_fbo.take() {
            bg.destroy(&self.gl);
        }
        for (_, fbo) in self.scene_composite_fbos.drain() {
            fbo.destroy(&self.gl);
        }
        self.tex_store.destroy_all(&self.gl);
        self.program_cache.destroy_all(&self.gl);
        self.builtin_quad.destroy(&self.gl);
        self.particle_gpu.destroy(&self.gl);
        self.builtin_blit.destroy(&self.gl);
        self.builtin_bloom_thresh.destroy(&self.gl);
        self.builtin_bloom_blur.destroy(&self.gl);
        self.builtin_bloom_combine.destroy(&self.gl);
        unsafe {
            self.gl.delete_vertex_array(self.unit_quad_vao);
            self.gl.delete_buffer(self.unit_quad_vbo);
            self.gl.delete_vertex_array(self.effect_quad_vao);
            self.gl.delete_buffer(self.effect_quad_vbo);
            self.gl.delete_vertex_array(self.pixel_quad_vao);
            self.gl.delete_buffer(self.pixel_quad_vbo);
            self.gl.delete_vertex_array(self.empty_vao);
            for q in self.timer_queries.into_iter().flatten() {
                self.gl.delete_query(q);
            }
        }
    }
}

// ============================================================================
// Loading & helper functions
// ============================================================================

const TEX_RES_NAMES: [&str; 9] = [
    "g_Texture0Resolution",
    "g_Texture1Resolution",
    "g_Texture2Resolution",
    "g_Texture3Resolution",
    "g_Texture4Resolution",
    "g_Texture5Resolution",
    "g_Texture6Resolution",
    "g_Texture7Resolution",
    "g_Texture8Resolution",
];

const TEX_TEXEL_NAMES: [&str; 9] = [
    "g_Texture0Texel",
    "g_Texture1Texel",
    "g_Texture2Texel",
    "g_Texture3Texel",
    "g_Texture4Texel",
    "g_Texture5Texel",
    "g_Texture6Texel",
    "g_Texture7Texel",
    "g_Texture8Texel",
];

fn compute_master_fbo_size(
    render_w: u32,
    render_h: u32,
    ortho_w: f32,
    ortho_h: f32,
    max_render_height: u32,
) -> (u32, u32) {
    let aspect = (ortho_w.max(1.0) as f64) / (ortho_h.max(1.0) as f64);
    let cap_h = if max_render_height >= 360 {
        render_h.max(1).min(max_render_height)
    } else {
        render_h.max(1)
    } as f64;
    let cap_w = (max_render_height.max(render_h).max(360).saturating_mul(3)).min(4096) as f64;

    let mut h = cap_h;
    let mut w = h * aspect;
    if w > cap_w {
        let s = cap_w / w;
        w = cap_w;
        h *= s;
    }
    let _ = render_w;
    (w.round().max(1.0) as u32, h.round().max(1.0) as u32)
}

fn resolve_ortho_size(scene: &SceneData, rw: u32, rh: u32) -> (f32, f32) {
    let op = scene.general.orthogonal_projection;
    if op.width > 1.0 && op.height > 1.0 {
        (op.width, op.height)
    } else {
        let aspect = (rw as f32) / (rh.max(1) as f32);
        (1080.0 * aspect, 1080.0)
    }
}

fn build_quad_model_matrix(
    world_mat: Mat4,
    size: Vec2,
    alignment: &str,
    fullscreen: bool,
    ortho_w: f32,
    ortho_h: f32,
) -> Mat4 {
    if fullscreen {
        return Mat4::from_translation(Vec3::new(ortho_w * 0.5, ortho_h * 0.5, 0.0))
            * Mat4::from_scale(Vec3::new(ortho_w, ortho_h, 1.0));
    }
    let w = size.x.max(1.0);
    let h = size.y.max(1.0);
    let al = alignment.to_ascii_lowercase();
    let ox = if al.contains("left") {
        w * 0.5
    } else if al.contains("right") {
        -w * 0.5
    } else {
        0.0
    };
    let oy = if al.contains("top") {
        -h * 0.5
    } else if al.contains("bottom") {
        h * 0.5
    } else {
        0.0
    };
    world_mat * Mat4::from_translation(Vec3::new(ox, oy, 0.0)) * Mat4::from_scale(Vec3::new(w, h, 1.0))
}

fn create_quad_vao(
    gl: &glow::Context,
    verts: &[QuadVertex; 6],
) -> Result<(glow::VertexArray, glow::Buffer)> {
    create_quad_vao_with_usage(gl, verts, glow::STATIC_DRAW)
}

fn create_dynamic_quad_vao(
    gl: &glow::Context,
    verts: &[QuadVertex; 6],
) -> Result<(glow::VertexArray, glow::Buffer)> {
    create_quad_vao_with_usage(gl, verts, glow::DYNAMIC_DRAW)
}

fn create_quad_vao_with_usage(
    gl: &glow::Context,
    verts: &[QuadVertex; 6],
    usage: u32,
) -> Result<(glow::VertexArray, glow::Buffer)> {
    unsafe {
        let vao = gl
            .create_vertex_array()
            .map_err(|e| anyhow!("create quad VAO failed: {e}"))?;
        let vbo = gl
            .create_buffer()
            .map_err(|e| anyhow!("create quad VBO failed: {e}"))?;
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, bytemuck::cast_slice(verts), usage);
        let stride = std::mem::size_of::<QuadVertex>() as i32;
        gl.enable_vertex_attrib_array(ATTR_POSITION);
        gl.vertex_attrib_pointer_f32(ATTR_POSITION, 3, glow::FLOAT, false, stride, 0);
        gl.enable_vertex_attrib_array(ATTR_TEXCOORD);
        gl.vertex_attrib_pointer_f32(ATTR_TEXCOORD, 2, glow::FLOAT, false, stride, 12);
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        Ok((vao, vbo))
    }
}

fn is_shader_static_for_layer(
    deps: &wpe_shader::ShaderDeps,
    parallax_active_for_layer: bool,
    mouse_active: bool,
) -> bool {
    !deps.reads_time
        && !deps.reads_frametime
        && !deps.reads_audio
        && !deps.reads_bones
        && !(deps.reads_parallax && parallax_active_for_layer)
        && !(deps.reads_pointer && mouse_active)
}

fn parse_layer_composite_id(name: &str) -> Option<i32> {
    let lower = name.trim().to_ascii_lowercase();
    let rest = lower.strip_prefix("_rt_imagelayercomposite_")?;
    let id_part = rest.split('_').next()?;
    id_part.parse::<i32>().ok()
}

fn bind_audio_uniforms(gl: &glow::Context, prog: &GlProgram, audio: &AudioSpectrum) {
    prog.set_f32_array(gl, "g_AudioSpectrum16Left", &audio.left_16);
    prog.set_f32_array(gl, "g_AudioSpectrum16Right", &audio.right_16);
    prog.set_f32_array(gl, "g_AudioSpectrum32Left", &audio.left_32);
    prog.set_f32_array(gl, "g_AudioSpectrum32Right", &audio.right_32);
    prog.set_f32_array(gl, "g_AudioSpectrum64Left", &audio.left_64);
    prog.set_f32_array(gl, "g_AudioSpectrum64Right", &audio.right_64);
}

fn build_topo_order(layers: &[RuntimeLayer]) -> Vec<usize> {
    let n = layers.len();
    let mut order = Vec::with_capacity(n);
    let mut state = vec![0u8; n]; // 0 = unvisited, 1 = visiting, 2 = visited

    fn visit(idx: usize, layers: &[RuntimeLayer], state: &mut [u8], order: &mut Vec<usize>) {
        if state[idx] != 0 {
            return;
        }
        state[idx] = 1;
        if let Some(p) = layers[idx].parent_idx {
            if p < layers.len() {
                visit(p, layers, state, order);
            }
        }
        state[idx] = 2;
        order.push(idx);
    }

    for i in 0..n {
        visit(i, layers, &mut state, &mut order);
    }
    order
}

fn load_shader_sources(
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    effect_dir: Option<&str>,
    shader_name: &str,
) -> Option<(String, String)> {
    let norm = normalize_asset_path(shader_name);
    let vert_rel = format!("shaders/{norm}.vert");
    let frag_rel = format!("shaders/{norm}.frag");

    let try_pair = |v: &str, f: &str| -> Option<(String, String)> {
        let vs = resolver
            .read_string(v)
            .ok()
            .or_else(|| effect_index.read_string(v))?;
        let fs = resolver
            .read_string(f)
            .ok()
            .or_else(|| effect_index.read_string(f))?;
        Some((vs, fs))
    };

    // A wallpaper ships the effect shaders it was published with as `shaders/effects/*`, and its
    // constants only fit those. The stock copy inside the effect folder comes second.
    if let (Ok(vs), Ok(fs)) = (resolver.read_string(&vert_rel), resolver.read_string(&frag_rel)) {
        return Some((vs, fs));
    }
    if let Some(ed) = effect_dir {
        let ed_v = format!("{ed}/{vert_rel}");
        let ed_f = format!("{ed}/{frag_rel}");
        if let Some(pair) = try_pair(&ed_v, &ed_f) {
            return Some(pair);
        }
    }
    if let Some(pair) = try_pair(&vert_rel, &frag_rel) {
        return Some(pair);
    }

    // Check bare shader path (e.g. if shader_name already starts with "shaders/")
    if norm.starts_with("shaders/") {
        if let Some(pair) = try_pair(&format!("{norm}.vert"), &format!("{norm}.frag")) {
            return Some(pair);
        }
    }

    None
}

fn load_material_data(
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    effect_dir: Option<&str>,
    path: &str,
) -> Option<MaterialData> {
    if path.is_empty() {
        return None;
    }
    if let Ok(m) = MaterialData::load(resolver, path) {
        return Some(m);
    }
    if let Some(ed) = effect_dir {
        let p2 = format!("{ed}/{path}");
        if let Ok(m) = MaterialData::load(resolver, &p2) {
            return Some(m);
        }
    }
    if let Some(raw) = effect_index.read_string(path) {
        if let Ok(m) = MaterialData::parse_str(&raw) {
            return Some(m);
        }
    }
    None
}

fn resolve_user_texture_path(
    project: &ProjectInfo,
    val: &JsonValue,
) -> Option<PathBuf> {
    let prop_name = if let Some(s) = val.as_str() {
        s
    } else if let Some(obj) = val.as_object() {
        obj.get("name")
            .or_else(|| obj.get("user"))
            .and_then(|v| v.as_str())?
    } else {
        return None;
    };
    let pv = project.properties.get(prop_name)?;
    let raw_path = pv.as_string();
    if raw_path.trim().is_empty() {
        return None;
    }
    project.resolve_external_file(raw_path.trim())
}

fn resolve_tex_slot(
    gl: &glow::Context,
    project: &ProjectInfo,
    resolver: &AssetResolver,
    effect_dir: Option<&str>,
    tex_store: &mut TexStore,
    tex_name: Option<&str>,
    user_tex: Option<&JsonValue>,
    prefer_vaapi: bool,
) -> TexBinding {
    let system_tex = user_tex
        .filter(|ut| ut.get("type").and_then(|v| v.as_str()) == Some("system"))
        .and_then(|ut| ut.get("name")?.as_str());
    let media_previous = match system_tex {
        Some("$mediaThumbnail") => Some(false),
        Some("$mediaPreviousThumbnail") => Some(true),
        _ => None,
    };
    if let Some(previous) = media_previous {
        let own = resolve_tex_slot(
            gl, project, resolver, effect_dir, tex_store, tex_name, None, prefer_vaapi,
        );
        let placeholder = match own {
            TexBinding::Asset(idx) => Some(idx),
            _ => None,
        };
        return tex_store
            .add_media_slot(gl, previous, placeholder)
            .map_or(own, TexBinding::Asset);
    }

    // 1. Preset / user custom texture override takes highest priority when non-empty & present on disk!
    if let Some(ut) = user_tex {
        if let Some(ext_path) = resolve_user_texture_path(project, ut) {
            if let Some(idx) = tex_store.load_external(gl, &ext_path, prefer_vaapi) {
                return TexBinding::Asset(idx);
            }
        }
    }

    let Some(raw_name) = tex_name.map(|s| s.trim_matches(|ch| matches!(ch, '\r' | '\n' | '\t')))
        .filter(|s| !s.trim().is_empty())
    else {
        return TexBinding::Unbound;
    };
    let name_trimmed = raw_name.trim();

    if name_trimmed.eq_ignore_ascii_case("previous") {
        return TexBinding::Previous;
    }
    if name_trimmed.eq_ignore_ascii_case("_rt_FullFrameBuffer")
        || name_trimmed.eq_ignore_ascii_case("_rt_MipMappedFrameBuffer")
    {
        return TexBinding::FullFrameBuffer;
    }
    if name_trimmed.starts_with("_rt_") {
        return TexBinding::NamedFbo(name_trimmed.to_string());
    }

    if let Some(idx) = tex_store.load_asset(gl, resolver, effect_dir, raw_name, prefer_vaapi) {
        TexBinding::Asset(idx)
    } else {
        TexBinding::Unbound
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_we_shader(
    gl: &glow::Context,
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    disk_cache: &ShaderDiskCache,
    program_cache: &mut ProgramCache,
    tex_store: &mut TexStore,
    effect_dir: Option<&str>,
    shader_name: &str,
    combos: AHashMap<String, i32>,
    tex_bindings: &mut [TexBinding; 9],
    prefer_vaapi: bool,
    shader_errors: &mut u32,
    scene_uses_audio: &mut bool,
) -> Option<Rc<GlProgram>> {
    let Some((vert_src, frag_src)) =
        load_shader_sources(resolver, effect_index, effect_dir, shader_name)
    else {
        warn!(shader = %shader_name, "shader sources not found");
        *shader_errors += 1;
        return None;
    };

    // Normalize all combo keys to UPPERCASE (WE shaders expect uppercase macros, while some
    // materials like `solidlayer_instance.json` write lowercase `"version": 2`).
    let mut combos: AHashMap<String, i32> = combos
        .into_iter()
        .map(|(k, v)| (k.to_ascii_uppercase(), v))
        .collect();

    // Inspect metadata for texture_combos and texture_defaults (e.g. _rt_FullFrameBuffer)
    let meta = extract_pair_metadata(&vert_src, &frag_src, Some(resolver));

    // Apply default textures declared by shader when slot is currently Unbound
    let mut combo_slot_defaults = Vec::new();
    for (slot, def_tex) in &meta.texture_defaults {
        if let Some(TexBinding::Asset(idx)) = tex_bindings.get(*slot)
            && tex_store.media_slots.get(idx).is_some_and(|m| m.placeholder.is_none())
        {
            let own = tex_store.load_asset(gl, resolver, effect_dir, def_tex, prefer_vaapi);
            if let Some(m) = tex_store.media_slots.get_mut(idx) {
                m.placeholder = own;
            }
        } else if *slot < 9 && matches!(tex_bindings[*slot], TexBinding::Unbound) {
            if def_tex.eq_ignore_ascii_case("_rt_FullFrameBuffer")
                || def_tex.eq_ignore_ascii_case("_rt_MipMappedFrameBuffer")
            {
                tex_bindings[*slot] = TexBinding::FullFrameBuffer;
            } else if def_tex.starts_with("_rt_") {
                tex_bindings[*slot] = TexBinding::NamedFbo(def_tex.clone());
            } else if let Some(idx) =
                tex_store.load_asset(gl, resolver, effect_dir, def_tex, prefer_vaapi)
            {
                // A default texture must not switch on the combo of its slot, but some shaders
                // sample the slot anyway, so those are bound once the combos are settled.
                if meta.texture_combos.iter().any(|(s, _)| s == slot) {
                    combo_slot_defaults.push((*slot, idx));
                } else {
                    tex_bindings[*slot] = TexBinding::Asset(idx);
                }
            }
        }
    }

    // Enable texture combos ONLY for slots that have an actual bound texture!
    for (slot, combo_name) in &meta.texture_combos {
        if *slot < 9 && !matches!(tex_bindings[*slot], TexBinding::Unbound) {
            combos
                .entry(combo_name.to_ascii_uppercase())
                .or_insert(1);
        }
    }
    for (slot, idx) in combo_slot_defaults {
        tex_bindings[slot] = TexBinding::Asset(idx);
    }

    for (slot, components) in &meta.texture_components {
        if let Some(TexBinding::Asset(idx)) = tex_bindings.get(*slot) {
            let flags = tex_store.get(*idx).flags;
            for (channel, combo) in components.iter().enumerate() {
                if !combo.is_empty() && flags.contains(wpe_formats::TexFlags::component(channel)) {
                    combos.entry(combo.clone()).or_insert(1);
                }
            }
        }
    }

    // Build TEXnFORMAT array from actual uploaded textures
    let mut tex_formats = [0i32; 9];
    for slot in 0..9 {
        if let TexBinding::Asset(idx) = tex_bindings[slot] {
            tex_formats[slot] = tex_store.get(idx).format as i32;
        }
    }

    let input = ShaderInput {
        shader_name,
        vertex_src: &vert_src,
        fragment_src: &frag_src,
        combos: &combos,
        tex_formats,
    };

    let transpiled = match transpile_cached(&input, Some(resolver), disk_cache) {
        Ok(t) => t,
        Err(e) => {
            warn!(shader = %shader_name, error = %e, "shader transpile failed");
            *shader_errors += 1;
            return None;
        }
    };

    if transpiled.deps.reads_audio {
        *scene_uses_audio = true;
    }

    match program_cache.compile_or_get(gl, &transpiled) {
        Ok(prog) => Some(prog),
        Err(e) => {
            warn!(shader = %shader_name, error = %e, "GL shader compile/link failed");
            *shader_errors += 1;
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_image_layer(
    gl: &glow::Context,
    project: &ProjectInfo,
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    disk_cache: &ShaderDiskCache,
    tex_store: &mut TexStore,
    program_cache: &mut ProgramCache,
    fallback_quad: &Rc<GlProgram>,
    img: &ImageObject,
    ortho_w: f32,
    ortho_h: f32,
    prefer_vaapi: bool,
    shader_errors: &mut u32,
    scene_uses_audio: &mut bool,
) -> ImageLayerRuntime {
    let props = &project.properties;
    let model = if img.model_path.to_ascii_lowercase().ends_with(".mdl") {
        ModelData {
            puppet: Some(img.model_path.clone()),
            ..Default::default()
        }
    } else {
        ModelData::load(resolver, &img.model_path).unwrap_or_default()
    };

    // Load puppet mesh if present
    let mut puppet_gpu: Option<PuppetMeshGpu> = None;
    let mut mdl_material = String::new();
    if let Some(ref puppet_path) = model.puppet {
        if let Ok(bytes) = resolver.read_bytes(puppet_path) {
            match MdlFile::parse(&bytes) {
                Ok(mdl) => {
                    mdl_material = mdl.material_path.clone();
                    match PuppetMeshGpu::new(gl, mdl) {
                        Ok(pg) => puppet_gpu = Some(pg),
                        Err(e) => warn!(puppet = %puppet_path, error = %e, "failed creating puppet GPU mesh"),
                    }
                }
                Err(e) => warn!(puppet = %puppet_path, error = %e, "failed parsing MDL puppet"),
            }
        }
    }

    let mat_path = if !model.material.is_empty() {
        model.material.as_str()
    } else {
        mdl_material.as_str()
    };

    let mat_data = load_material_data(resolver, effect_index, None, mat_path).unwrap_or_default();
    let mat_pass = mat_data.passes.first().cloned().unwrap_or_else(|| MaterialPass {
        shader: "genericimage2".to_string(),
        blending: "translucent".to_string(),
        ..Default::default()
    });

    // Resolve textures (material pass -> instance_textures -> usertextures)
    let mut tex_bindings: [TexBinding; 9] = std::array::from_fn(|_| TexBinding::Unbound);
    let inst_user_textures: Vec<Option<JsonValue>> = img
        .instance_override
        .as_ref()
        .and_then(|v| v.get("usertextures"))
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .map(|x| if x.is_null() { None } else { Some(x.clone()) })
                .collect()
        })
        .unwrap_or_default();

    let mut has_user_texture = false;
    for slot in 0..9usize {
        let tex_name = img
            .instance_textures
            .get(slot)
            .and_then(|o| o.as_deref())
            .or_else(|| mat_pass.textures.get(slot).and_then(|o| o.as_deref()));
        let user_tex = inst_user_textures
            .get(slot)
            .and_then(|o| o.as_ref())
            .or_else(|| mat_pass.usertextures.get(slot).and_then(|o| o.as_ref()));
        if slot == 0 {
            has_user_texture = user_tex.and_then(|ut| resolve_user_texture_path(project, ut)).is_some();
        }
        tex_bindings[slot] = resolve_tex_slot(
            gl,
            project,
            resolver,
            None,
            tex_store,
            tex_name,
            user_tex,
            prefer_vaapi,
        );
    }

    let is_quad_shape = img
        .shape
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("quad"));
    let is_passthrough = model.passthrough || model.fullscreen;
    let copy_background = img.copy_background;
    let alpha_writing_disabled = mat_pass
        .alphawriting
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("disabled"));
    // a quad shape has no material, its effect draws light straight into the scene
    let default_blending = if is_quad_shape {
        BlendMode::Additive
    } else {
        BlendMode::from_str(&mat_pass.blending)
    };
    if is_quad_shape && matches!(tex_bindings[0], TexBinding::Unbound) {
        tex_bindings[0] = TexBinding::Asset(tex_store.transparent);
    }

    // Determine layer pixel size
    let size = if model.fullscreen || model.passthrough {
        if img.size.x > 0.0 && img.size.y > 0.0 && !model.fullscreen {
            img.size
        } else {
            Vec2::new(ortho_w, ortho_h)
        }
    } else if (img.size.x > 0.0 && img.size.y > 0.0) || model.solid_layer {
        // creators hide helper solid layers by giving them a zero size
        img.size
    } else if let (Some(w), Some(h)) = (model.width, model.height)
        && w > 0.0
        && h > 0.0
    {
        Vec2::new(w, h)
    } else if is_quad_shape {
        Vec2::new(1000.0, 1000.0)
    } else if let TexBinding::Asset(t0) = tex_bindings[0] {
        let t = tex_store.get(t0);
        if t.gif_width > 0 && t.gif_height > 0 && !t.sprite_frames.is_empty() {
            Vec2::new(t.gif_width as f32, t.gif_height as f32)
        } else {
            Vec2::new(t.native_width.max(1) as f32, t.native_height.max(1) as f32)
        }
    } else {
        Vec2::new(256.0, 256.0)
    };

    // Build shader combos
    let mut combos = mat_pass.combos.clone();
    if let Some(ov) = img
        .instance_override
        .as_ref()
        .and_then(|v| v.get("combos"))
        .and_then(|v| v.as_object())
    {
        combos.extend(ov.iter().filter_map(|(k, v)| Some((k.clone(), v.as_i64()? as i32))));
    }
    if let TexBinding::Asset(t0) = tex_bindings[0] {
        if !tex_store.get(t0).sprite_frames.is_empty() {
            combos.entry("SPRITESHEET".into()).or_insert(1);
        }
    }
    let puppet_composite = puppet_gpu
        .as_ref()
        .filter(|p| !img.effects.is_empty() || !p.mdl.clip_masks.is_empty())
        .and_then(|p| {
            let tex_store = std::cell::RefCell::new(&mut *tex_store);
            puppet::PuppetComposite::new(
                &p.mdl,
                img.color_blend_mode,
                |shader, combos| {
                    compile_we_shader(
                        gl,
                        resolver,
                        effect_index,
                        disk_cache,
                        program_cache,
                        &mut tex_store.borrow_mut(),
                        None,
                        shader,
                        combos,
                        &mut std::array::from_fn(|_| TexBinding::Unbound),
                        prefer_vaapi,
                        shader_errors,
                        scene_uses_audio,
                    )
                },
                |mask| tex_store.borrow_mut().load_asset(gl, resolver, None, mask, prefer_vaapi),
            )
        });
    if let Some(ref puppet) = puppet_gpu
        && puppet_composite.is_none()
    {
        combos.extend(puppet::skinning_combos(&puppet.mdl));
    }
    if !img.effects.is_empty() {
        combos.insert("PRELIGHTING".into(), 1);
    }
    // Only apply BLENDMODE in the base shader when there are NO attached effects;
    // when effects are present, BLENDMODE is applied at the final composite onto master FBO!
    if img.color_blend_mode > 0 && img.effects.is_empty() {
        combos.insert("BLENDMODE".into(), img.color_blend_mode);
    }

    // Compile base material shader (fallback to built-in textured quad on missing/error)
    let shader_name = if mat_pass.shader.is_empty() {
        "genericimage2"
    } else {
        mat_pass.shader.as_str()
    };
    let (program, using_fallback_shader) = match compile_we_shader(
        gl,
        resolver,
        effect_index,
        disk_cache,
        program_cache,
        tex_store,
        None,
        shader_name,
        combos,
        &mut tex_bindings,
        prefer_vaapi,
        shader_errors,
        scene_uses_audio,
    ) {
        Some(p) => (p, false),
        None => (fallback_quad.clone(), true),
    };

    let has_blendmode_screen_read = img.color_blend_mode > 0
        || tex_bindings
            .iter()
            .any(|b| matches!(b, TexBinding::FullFrameBuffer));

    let uses_composite_fbo = tex_bindings
        .iter()
        .any(|b| matches!(b, TexBinding::NamedFbo(n) if parse_layer_composite_id(n).is_some()));

    let has_animated_tex = tex_bindings.iter().any(|b| match *b {
        TexBinding::Asset(idx) => tex_store.get(idx).is_animated(),
        _ => false,
    });

    // Resolve material constants (and retain timeline-animated constants for per-frame evaluation)
    let mut constants = AHashMap::new();
    let mut animated_constants = Vec::new();
    for (k, dv) in &mat_pass.constantshadervalues {
        constants.insert(k.clone(), dv.resolve(props));
        if dv.has_animation() && !dv.is_scripted() {
            animated_constants.push((k.clone(), dv.clone()));
        }
    }

    // Compile attached effects
    let effects = load_object_effects(
        gl,
        project,
        resolver,
        effect_index,
        disk_cache,
        tex_store,
        program_cache,
        &img.effects,
        prefer_vaapi,
        shader_errors,
        scene_uses_audio,
    );

    ImageLayerRuntime {
        solid_layer: model.solid_layer,
        has_user_texture,
        size,
        alignment: img.alignment.clone(),
        fullscreen: model.fullscreen,
        passthrough: is_passthrough,
        copy_background,
        alpha_writing_disabled,
        is_sprite: img.sprite,
        camera_relative: img.camera_relative,
        color_blend_mode: img.color_blend_mode,
        brightness_default: img.brightness.resolve(props),
        blending: default_blending,
        program,
        using_fallback_shader,
        textures: tex_bindings,
        constants,
        animated_constants,
        puppet: puppet_gpu,
        puppet_composite,
        effects,
        bake_once: false,
        baked_fbo: None,
        sprite_time: 0.0,
        sprite_frame_idx: 0,
        has_animated_tex,
        has_blendmode_screen_read,
        uses_composite_fbo,
    }
}

#[allow(clippy::too_many_arguments)]
fn load_object_effects(
    gl: &glow::Context,
    project: &ProjectInfo,
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    disk_cache: &ShaderDiskCache,
    tex_store: &mut TexStore,
    program_cache: &mut ProgramCache,
    obj_effects: &[ObjectEffect],
    prefer_vaapi: bool,
    shader_errors: &mut u32,
    scene_uses_audio: &mut bool,
) -> Vec<CompiledEffect> {
    let props = &project.properties;
    let mut out = Vec::with_capacity(obj_effects.len());

    for eff in obj_effects {
        let eff_norm = normalize_asset_path(&eff.file);
        let eff_dir = Path::new(&eff_norm)
            .parent()
            .and_then(|p| p.to_str())
            .filter(|s| !s.is_empty());

        let mut eff_data = EffectData::load(resolver, &eff_norm).unwrap_or_default();
        // Combos are set per pass but `conditions` look at the whole effect.
        let effect_combos: AHashMap<String, i32> = eff_data
            .passes
            .iter()
            .map(|p| &p.combos)
            .chain(eff.passes.iter().map(|p| &p.combos))
            .flatten()
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        eff_data.fbos.retain(|f| f.conditions.hold(&effect_combos));
        for pass in &mut eff_data.passes {
            pass.bind.retain(|b| b.conditions.hold(&effect_combos));
            if !pass.conditions.hold(&effect_combos) {
                // Overrides and scripts address passes by index, so a pass is never removed.
                pass.command = Some("skip".to_string());
            }
        }
        let mut compiled_passes = Vec::with_capacity(eff_data.passes.len());
        let mut eff_uses_full_fb = false;
        let mut eff_uses_composite_fbo = false;
        let mut eff_has_anim_tex = false;

        for (pi, ep) in eff_data.passes.iter().enumerate() {
            let ov = eff.passes.get(pi);
            if ep.command.is_some() {
                compiled_passes.push(CompiledEffectPass {
                    command: ep.command.clone(),
                    source: ep.source.clone(),
                    target: ep.target.clone(),
                    program: None,
                    blending: BlendMode::Normal,
                    alpha_writing_disabled: false,
                    textures: std::array::from_fn(|_| TexBinding::Unbound),
                    constants: AHashMap::new(),
                    animated_constants: Vec::new(),
                    has_animated_tex: false,
                    uses_full_framebuffer: false,
                    uses_composite_fbo: false,
                    is_blur_or_bloom: false,
                });
                continue;
            }

            let mat_data = ep
                .material
                .as_deref()
                .and_then(|mp| load_material_data(resolver, effect_index, eff_dir, mp))
                .unwrap_or_default();
            let mat_pass = mat_data.passes.first().cloned().unwrap_or_default();

            // Merge combos: material <- effect pass <- scene object pass override
            let mut combos = mat_pass.combos.clone();
            for (k, &v) in &ep.combos {
                combos.insert(k.clone(), v);
            }
            if let Some(o) = ov {
                for (k, &v) in &o.combos {
                    combos.insert(k.clone(), v);
                }
            }

            // Merge texture slots: material <- effect pass <- scene object pass override <- explicit bind[]
            let mut tex_bindings: [TexBinding; 9] = std::array::from_fn(|_| TexBinding::Unbound);
            for slot in 0..9usize {
                let tex_name = ov
                    .and_then(|o| o.textures.get(slot).and_then(|x| x.as_deref()))
                    .or_else(|| ep.textures.get(slot).and_then(|x| x.as_deref()))
                    .or_else(|| mat_pass.textures.get(slot).and_then(|x| x.as_deref()));
                let user_tex = ov
                    .and_then(|o| o.user_textures.get(slot).and_then(|x| x.as_ref()))
                    .or_else(|| ep.usertextures.get(slot).and_then(|x| x.as_ref()))
                    .or_else(|| mat_pass.usertextures.get(slot).and_then(|x| x.as_ref()));
                tex_bindings[slot] = resolve_tex_slot(
                    gl,
                    project,
                    resolver,
                    eff_dir,
                    tex_store,
                    tex_name,
                    user_tex,
                    prefer_vaapi,
                );
            }
            apply_effect_binds(&mut tex_bindings, ep);

            // Merge shader constants: material <- effect pass <- scene object pass override
            let mut constants = AHashMap::new();
            let mut anim_const_map: AHashMap<String, DynamicVal<ShaderValue>> = AHashMap::new();
            for (k, dv) in &mat_pass.constantshadervalues {
                constants.insert(k.clone(), dv.resolve(props));
                if dv.has_animation() && !dv.is_scripted() {
                    anim_const_map.insert(k.clone(), dv.clone());
                } else {
                    anim_const_map.remove(k);
                }
            }
            for (k, dv) in &ep.constantshadervalues {
                constants.insert(k.clone(), dv.resolve(props));
                if dv.has_animation() && !dv.is_scripted() {
                    anim_const_map.insert(k.clone(), dv.clone());
                } else {
                    anim_const_map.remove(k);
                }
            }
            if let Some(o) = ov {
                for (k, dv) in &o.constant_shader_values {
                    constants.insert(k.clone(), dv.resolve(props));
                    if dv.has_animation() && !dv.is_scripted() {
                        anim_const_map.insert(k.clone(), dv.clone());
                    } else {
                        anim_const_map.remove(k);
                    }
                }
            }
            let animated_constants: Vec<(String, DynamicVal<ShaderValue>)> =
                anim_const_map.into_iter().collect();

            let prog = if !mat_pass.shader.is_empty() {
                compile_we_shader(
                    gl,
                    resolver,
                    effect_index,
                    disk_cache,
                    program_cache,
                    tex_store,
                    eff_dir,
                    &mat_pass.shader,
                    combos,
                    &mut tex_bindings,
                    prefer_vaapi,
                    shader_errors,
                    scene_uses_audio,
                )
            } else {
                None
            };

            let uses_fb = tex_bindings
                .iter()
                .any(|b| matches!(b, TexBinding::FullFrameBuffer));
            let uses_comp = tex_bindings.iter().any(|b| {
                matches!(b, TexBinding::NamedFbo(n) if parse_layer_composite_id(n).is_some())
            });
            let has_anim = tex_bindings.iter().any(|b| match *b {
                TexBinding::Asset(idx) => tex_store.get(idx).is_animated(),
                _ => false,
            });
            let is_blur = prog
                .as_ref()
                .map(|p| p.deps.is_blur_or_bloom)
                .unwrap_or(false);

            eff_uses_full_fb |= uses_fb;
            eff_uses_composite_fbo |= uses_comp;
            eff_has_anim_tex |= has_anim;

            compiled_passes.push(CompiledEffectPass {
                command: None,
                source: ep.source.clone(),
                target: ep.target.clone(),
                program: prog,
                blending: BlendMode::from_str(&mat_pass.blending),
                alpha_writing_disabled: mat_pass
                    .alphawriting
                    .as_deref()
                    .is_some_and(|s| s.eq_ignore_ascii_case("disabled")),
                textures: tex_bindings,
                constants,
                animated_constants,
                has_animated_tex: has_anim,
                uses_full_framebuffer: uses_fb,
                uses_composite_fbo: uses_comp,
                is_blur_or_bloom: is_blur,
            });
        }

        let name = if !eff.name.is_empty() {
            eff.name.clone()
        } else {
            eff_data.name.clone()
        };

        // Auto-detect persistent feedback FBOs (e.g. `cursorripple`'s `_rt_EightBuffer1/2`):
        // any declared effect FBO that is read BEFORE any earlier pass in this effect writes to it,
        // or participates in a `swap` command, MUST persist across frames (never cleared or pooled!).
        let mut fbo_specs = eff_data.fbos;
        if !fbo_specs.is_empty() {
            let declared: AHashSet<String> = fbo_specs.iter().map(|f| f.name.clone()).collect();
            let mut written: AHashSet<String> = AHashSet::new();
            let mut feedback_names: AHashSet<String> = AHashSet::new();

            for pass in &compiled_passes {
                if let Some(ref cmd) = pass.command {
                    let cl = cmd.to_ascii_lowercase();
                    if cl == "swap" {
                        if let Some(ref s) = pass.source
                            && declared.contains(s)
                        {
                            feedback_names.insert(s.clone());
                        }
                        if let Some(ref t) = pass.target
                            && declared.contains(t)
                        {
                            feedback_names.insert(t.clone());
                        }
                    } else if cl == "copy" {
                        if let Some(ref s) = pass.source
                            && declared.contains(s)
                            && !written.contains(s)
                        {
                            feedback_names.insert(s.clone());
                        }
                        if let Some(ref t) = pass.target
                            && declared.contains(t)
                        {
                            written.insert(t.clone());
                        }
                    }
                    continue;
                }
                for tb in &pass.textures {
                    if let TexBinding::NamedFbo(n) = tb
                        && declared.contains(n)
                        && !written.contains(n)
                    {
                        feedback_names.insert(n.clone());
                    }
                }
                if let Some(ref t) = pass.target
                    && declared.contains(t)
                {
                    written.insert(t.clone());
                }
            }

            if !feedback_names.is_empty() {
                for spec in &mut fbo_specs {
                    if feedback_names.contains(&spec.name) {
                        spec.unique = true;
                    }
                }
            }
        }

        out.push(CompiledEffect {
            name,
            visible_default: eff.visible.resolve(props),
            fbo_specs,
            passes: compiled_passes,
            persistent_fbos: AHashMap::new(),
            uses_full_framebuffer: eff_uses_full_fb,
            uses_composite_fbo: eff_uses_composite_fbo,
            has_animated_tex: eff_has_anim_tex,
        });
    }

    out
}

fn apply_effect_binds(slots: &mut [TexBinding; 9], ep: &EffectPass) {
    for b in &ep.bind {
        if b.index >= 9 {
            continue;
        }
        let n = b.name.trim();
        if n.eq_ignore_ascii_case("previous") {
            slots[b.index] = TexBinding::Previous;
        } else if n.eq_ignore_ascii_case("_rt_FullFrameBuffer")
            || n.eq_ignore_ascii_case("_rt_MipMappedFrameBuffer")
        {
            slots[b.index] = TexBinding::FullFrameBuffer;
        } else if !n.is_empty() {
            slots[b.index] = TexBinding::NamedFbo(n.to_string());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn load_text_layer(
    gl: &glow::Context,
    project: &ProjectInfo,
    resolver: &AssetResolver,
    effect_index: &EffectAssetIndex,
    disk_cache: &ShaderDiskCache,
    tex_store: &mut TexStore,
    program_cache: &mut ProgramCache,
    _fallback_quad: &Rc<GlProgram>,
    tobj: &TextObject,
    prefer_vaapi: bool,
    shader_errors: &mut u32,
    scene_uses_audio: &mut bool,
) -> Result<TextLayerRuntime> {
    let props = &project.properties;
    let renderer = TextRenderer::new(gl, resolver, &tobj.font)?;
    let effects = load_object_effects(
        gl,
        project,
        resolver,
        effect_index,
        disk_cache,
        tex_store,
        program_cache,
        &tobj.effects,
        prefer_vaapi,
        shader_errors,
        scene_uses_audio,
    );

    Ok(TextLayerRuntime {
        renderer,
        font: tobj.font.clone(),
        // filled in by `scripts::init_text`
        style: TextStyle::default(),
        color_blend_mode: tobj.color_blend_mode,
        brightness_default: tobj.brightness.resolve(props),
        effects,
        bake_once: false,
        baked_fbo: None,
    })
}

fn register_scene_scripts(
    engine: &mut ScriptEngine,
    objects: &[SceneObject],
    props: &UserProperties,
    scene_uses_audio: &mut bool,
    scene_uses_media: &mut bool,
) {
    let mut check_audio = |src: &str| {
        if src.contains("registerAudioBuffers") {
            *scene_uses_audio = true;
        }
        if src.contains("mediaPropertiesChanged")
            || src.contains("mediaPlaybackChanged")
            || src.contains("mediaTimelineChanged")
            || src.contains("mediaThumbnailChanged")
            || src.contains("mediaStatusChanged")
        {
            *scene_uses_media = true;
        }
    };

    for (idx, obj) in objects.iter().enumerate() {
        if let Some(ref sb) = obj.visible.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::LayerVisible(idx),
                &sb.source,
                &sb.properties,
                ScriptValue::Bool(obj.visible.resolve(props)),
            );
        }
        if let Some(ref sb) = obj.origin.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::LayerOrigin(idx),
                &sb.source,
                &sb.properties,
                ScriptValue::Vec3(obj.origin.resolve(props)),
            );
        }
        if let Some(ref sb) = obj.scale.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::LayerScale(idx),
                &sb.source,
                &sb.properties,
                ScriptValue::Vec3(obj.scale.resolve(props)),
            );
        }
        if let Some(ref sb) = obj.angles.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::LayerAngles(idx),
                &sb.source,
                &sb.properties,
                ScriptValue::Vec3(obj.angles.resolve(props) * (180.0 / std::f32::consts::PI)),
            );
        }
        scripts::register_property_scripts(engine, idx, obj, props, &mut check_audio);
        if let Some(ref sb) = obj.parallax_depth.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::LayerParallaxDepth(idx),
                &sb.source,
                &sb.properties,
                ScriptValue::Vec2(obj.parallax_depth.resolve(props)),
            );
        }

        match &obj.kind {
            ObjectKind::Image(img) => {
                if let Some(ref sb) = img.alpha.script {
                    check_audio(&sb.source);
                    engine.register_script(
                        ScriptTarget::LayerAlpha(idx),
                        &sb.source,
                        &sb.properties,
                        ScriptValue::Float(img.alpha.resolve(props)),
                    );
                }
                if let Some(ref sb) = img.color.script {
                    check_audio(&sb.source);
                    engine.register_script(
                        ScriptTarget::LayerColor(idx),
                        &sb.source,
                        &sb.properties,
                        ScriptValue::Vec3(img.color.resolve(props)),
                    );
                }
                register_effect_scripts(engine, idx, &img.effects, props, &mut check_audio);
                for (ai, al) in img.animation_layers.iter().enumerate() {
                    if let Some(ref sb) = al.visible.script {
                        check_audio(&sb.source);
                        engine.register_script(
                            ScriptTarget::AnimLayerVisible {
                                layer_idx: idx,
                                anim_idx: ai,
                            },
                            &sb.source,
                            &sb.properties,
                            ScriptValue::Bool(al.visible.resolve(props)),
                        );
                    }
                    if let Some(ref sb) = al.rate.script {
                        check_audio(&sb.source);
                        engine.register_script(
                            ScriptTarget::AnimLayerRate {
                                layer_idx: idx,
                                anim_idx: ai,
                            },
                            &sb.source,
                            &sb.properties,
                            ScriptValue::Float(al.rate.resolve(props)),
                        );
                    }
                    if let Some(ref sb) = al.blend.script {
                        check_audio(&sb.source);
                        engine.register_script(
                            ScriptTarget::AnimLayerBlend {
                                layer_idx: idx,
                                anim_idx: ai,
                            },
                            &sb.source,
                            &sb.properties,
                            ScriptValue::Float(al.blend.resolve(props)),
                        );
                    }
                }
            }
            ObjectKind::Text(tobj) => {
                if let Some(ref sb) = tobj.text.script {
                    check_audio(&sb.source);
                    engine.register_script(
                        ScriptTarget::LayerText(idx),
                        &sb.source,
                        &sb.properties,
                        ScriptValue::String(tobj.text.resolve(props)),
                    );
                }
                if let Some(ref sb) = tobj.alpha.script {
                    check_audio(&sb.source);
                    engine.register_script(
                        ScriptTarget::LayerAlpha(idx),
                        &sb.source,
                        &sb.properties,
                        ScriptValue::Float(tobj.alpha.resolve(props)),
                    );
                }
                if let Some(ref sb) = tobj.color.script {
                    check_audio(&sb.source);
                    engine.register_script(
                        ScriptTarget::LayerColor(idx),
                        &sb.source,
                        &sb.properties,
                        ScriptValue::Vec3(tobj.color.resolve(props)),
                    );
                }
                register_effect_scripts(engine, idx, &tobj.effects, props, &mut check_audio);
            }
            ObjectKind::Particle(pobj) => {
                let ov = &pobj.instance_override;
                let pairs: [(&str, Option<&DynamicVal<f32>>); 6] = [
                    ("alpha", ov.alpha.as_ref()),
                    ("count", ov.count.as_ref()),
                    ("lifetime", ov.lifetime.as_ref()),
                    ("rate", ov.rate.as_ref()),
                    ("size", ov.size.as_ref()),
                    ("speed", ov.speed.as_ref()),
                ];
                for (name, dv_opt) in pairs {
                    if let Some(dv) = dv_opt {
                        if let Some(ref sb) = dv.script {
                            check_audio(&sb.source);
                            engine.register_script(
                                ScriptTarget::ParticleOverride {
                                    layer_idx: idx,
                                    property: name.to_string(),
                                },
                                &sb.source,
                                &sb.properties,
                                ScriptValue::Float(dv.resolve(props)),
                            );
                        }
                    }
                }
                if let Some(ref dv) = ov.color {
                    if let Some(ref sb) = dv.script {
                        check_audio(&sb.source);
                        engine.register_script(
                            ScriptTarget::ParticleOverride {
                                layer_idx: idx,
                                property: "color".to_string(),
                            },
                            &sb.source,
                            &sb.properties,
                            ScriptValue::Vec3(dv.resolve(props)),
                        );
                    }
                }
                if let Some(ref dv) = ov.colorn {
                    if let Some(ref sb) = dv.script {
                        check_audio(&sb.source);
                        engine.register_script(
                            ScriptTarget::ParticleOverride {
                                layer_idx: idx,
                                property: "colorn".to_string(),
                            },
                            &sb.source,
                            &sb.properties,
                            ScriptValue::Vec3(dv.resolve(props)),
                        );
                    }
                }
            }
            _ => {}
        }
    }
}

fn register_effect_scripts(
    engine: &mut ScriptEngine,
    layer_idx: usize,
    effects: &[ObjectEffect],
    props: &UserProperties,
    check_audio: &mut impl FnMut(&str),
) {
    for (ei, eff) in effects.iter().enumerate() {
        if let Some(ref sb) = eff.visible.script {
            check_audio(&sb.source);
            engine.register_script(
                ScriptTarget::EffectVisible {
                    layer_idx,
                    effect_idx: ei,
                },
                &sb.source,
                &sb.properties,
                ScriptValue::Bool(eff.visible.resolve(props)),
            );
        }
        for (pi, pass) in eff.passes.iter().enumerate() {
            for (uname, dv) in &pass.constant_shader_values {
                if let Some(ref sb) = dv.script {
                    check_audio(&sb.source);
                    let init_sv = scripts::shader_value_to_script_value(&dv.resolve(props));
                    engine.register_script(
                        ScriptTarget::ShaderUniform {
                            layer_idx,
                            effect_idx: ei,
                            pass_idx: pi,
                            uniform: uname.clone(),
                        },
                        &sb.source,
                        &sb.properties,
                        init_sv,
                    );
                }
            }
        }
    }
}

#[allow(dead_code)]
fn _unused_hashset(_: AHashSet<usize>) {}
