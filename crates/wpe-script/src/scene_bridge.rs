//! Rust <-> QuickJS scene state model and host bridge.
//!
//! All script execution runs single-threaded inside QuickJS, so `ScriptSceneState` is shared
//! via `Rc<RefCell<ScriptSceneState>>` with zero mutex overhead.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use ahash::AHashMap;
use anyhow::{Context as AnyhowContext, Result};
use glam::{Mat4, Vec2, Vec3, Vec4};
use rquickjs::{Array, Ctx, Function, Object, Value as JsValue};
use serde_json::Value as JsonValue;
use wpe_core::{UserPropValue, UserProperties, parse_vec2, parse_vec3, parse_vec4};

use crate::transform::transform_module;

/// Typed value exchanged between Rust scene data and SceneScript JS.
#[derive(Debug, Clone, PartialEq)]
pub enum ScriptValue {
    Null,
    Bool(bool),
    Float(f32),
    Int(i64),
    Vec2(Vec2),
    Vec3(Vec3),
    Vec4(Vec4),
    String(String),
}

impl Default for ScriptValue {
    fn default() -> Self {
        Self::Null
    }
}

impl ScriptValue {
    pub fn from_user_prop(v: &UserPropValue) -> Self {
        match v {
            UserPropValue::Bool(b) => Self::Bool(*b),
            UserPropValue::Float(f) => Self::Float(*f),
            UserPropValue::Int(i) => Self::Int(*i),
            UserPropValue::Color(c) => Self::Vec3(*c),
            UserPropValue::String(s) => Self::String(s.clone()),
        }
    }

    pub fn from_json(v: &JsonValue) -> Self {
        match v {
            JsonValue::Null => Self::Null,
            JsonValue::Bool(b) => Self::Bool(*b),
            JsonValue::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Self::Int(i)
                } else {
                    Self::Float(n.as_f64().unwrap_or(0.0) as f32)
                }
            }
            JsonValue::String(s) => Self::String(s.clone()),
            JsonValue::Array(arr) => {
                let nums: Vec<f32> = arr
                    .iter()
                    .filter_map(|x| x.as_f64().map(|f| f as f32))
                    .collect();
                match nums.len() {
                    2 => Self::Vec2(Vec2::new(nums[0], nums[1])),
                    3 => Self::Vec3(Vec3::new(nums[0], nums[1], nums[2])),
                    4 => Self::Vec4(Vec4::new(nums[0], nums[1], nums[2], nums[3])),
                    _ => Self::String(v.to_string()),
                }
            }
            JsonValue::Object(_) => Self::String(v.to_string()),
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Float(f) => *f != 0.0 && !f.is_nan(),
            Self::Int(i) => *i != 0,
            Self::String(s) => {
                let t = s.trim();
                !t.is_empty() && !t.eq_ignore_ascii_case("false") && t != "0"
            }
            Self::Vec2(v) => v.length_squared() > 0.0,
            Self::Vec3(v) => v.length_squared() > 0.0,
            Self::Vec4(v) => v.length_squared() > 0.0,
            Self::Null => false,
        }
    }

    pub fn as_f32(&self) -> f32 {
        match self {
            Self::Float(f) => *f,
            Self::Int(i) => *i as f32,
            Self::Bool(b) => {
                if *b {
                    1.0
                } else {
                    0.0
                }
            }
            Self::String(s) => s.trim().parse::<f32>().unwrap_or(0.0),
            Self::Vec2(v) => v.x,
            Self::Vec3(v) => v.x,
            Self::Vec4(v) => v.x,
            Self::Null => 0.0,
        }
    }

    pub fn as_vec2(&self) -> Vec2 {
        match self {
            Self::Vec2(v) => *v,
            Self::Vec3(v) => Vec2::new(v.x, v.y),
            Self::Vec4(v) => Vec2::new(v.x, v.y),
            Self::Float(f) => Vec2::splat(*f),
            Self::Int(i) => Vec2::splat(*i as f32),
            Self::Bool(b) => Vec2::splat(if *b { 1.0 } else { 0.0 }),
            Self::String(s) => parse_vec2(s, Vec2::ZERO),
            Self::Null => Vec2::ZERO,
        }
    }

    pub fn as_vec3(&self) -> Vec3 {
        match self {
            Self::Vec3(v) => *v,
            Self::Vec2(v) => Vec3::new(v.x, v.y, 0.0),
            Self::Vec4(v) => Vec3::new(v.x, v.y, v.z),
            Self::Float(f) => Vec3::splat(*f),
            Self::Int(i) => Vec3::splat(*i as f32),
            Self::Bool(b) => Vec3::splat(if *b { 1.0 } else { 0.0 }),
            Self::String(s) => parse_vec3(s, Vec3::ZERO),
            Self::Null => Vec3::ZERO,
        }
    }

    pub fn as_vec4(&self) -> Vec4 {
        match self {
            Self::Vec4(v) => *v,
            Self::Vec3(v) => Vec4::new(v.x, v.y, v.z, 1.0),
            Self::Vec2(v) => Vec4::new(v.x, v.y, 0.0, 1.0),
            Self::Float(f) => Vec4::splat(*f),
            Self::Int(i) => Vec4::splat(*i as f32),
            Self::Bool(b) => Vec4::splat(if *b { 1.0 } else { 0.0 }),
            Self::String(s) => parse_vec4(s, Vec4::ZERO),
            Self::Null => Vec4::ZERO,
        }
    }

    pub fn as_string(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Float(f) => format!("{f}"),
            Self::Int(i) => format!("{i}"),
            Self::Vec2(v) => format!("{} {}", v.x, v.y),
            Self::Vec3(v) => format!("{} {} {}", v.x, v.y, v.z),
            Self::Vec4(v) => format!("{} {} {} {}", v.x, v.y, v.z, v.w),
            Self::Null => String::new(),
        }
    }
}

/// Property binding target for a registered SceneScript.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ScriptTarget {
    LayerVisible(usize),
    LayerOrigin(usize),
    LayerScale(usize),
    LayerAngles(usize),
    LayerAlpha(usize),
    LayerColor(usize),
    LayerText(usize),
    LayerParallaxDepth(usize),
    EffectVisible {
        layer_idx: usize,
        effect_idx: usize,
    },
    ShaderUniform {
        layer_idx: usize,
        effect_idx: usize,
        pass_idx: usize,
        uniform: String,
    },
    AnimLayerVisible {
        layer_idx: usize,
        anim_idx: usize,
    },
    AnimLayerRate {
        layer_idx: usize,
        anim_idx: usize,
    },
    AnimLayerBlend {
        layer_idx: usize,
        anim_idx: usize,
    },
    ParticleOverride {
        layer_idx: usize,
        property: String,
    },
    Custom {
        layer_idx: Option<usize>,
        key: String,
    },
}

impl ScriptTarget {
    pub fn layer_idx(&self) -> Option<usize> {
        match self {
            Self::LayerVisible(i)
            | Self::LayerOrigin(i)
            | Self::LayerScale(i)
            | Self::LayerAngles(i)
            | Self::LayerAlpha(i)
            | Self::LayerColor(i)
            | Self::LayerText(i)
            | Self::LayerParallaxDepth(i)
            | Self::EffectVisible { layer_idx: i, .. }
            | Self::ShaderUniform { layer_idx: i, .. }
            | Self::AnimLayerVisible { layer_idx: i, .. }
            | Self::AnimLayerRate { layer_idx: i, .. }
            | Self::AnimLayerBlend { layer_idx: i, .. }
            | Self::ParticleOverride { layer_idx: i, .. } => Some(*i),
            Self::Custom { layer_idx, .. } => *layer_idx,
        }
    }

    pub fn anim_layer_target(&self) -> Option<(usize, usize)> {
        match self {
            Self::AnimLayerVisible {
                layer_idx,
                anim_idx,
            }
            | Self::AnimLayerRate {
                layer_idx,
                anim_idx,
            }
            | Self::AnimLayerBlend {
                layer_idx,
                anim_idx,
            } => Some((*layer_idx, *anim_idx)),
            _ => None,
        }
    }
}

/// Compact bitflags indicating which properties on a layer were mutated by scripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LayerDirtyFlags(pub u32);

impl LayerDirtyFlags {
    pub const NONE: u32 = 0;
    pub const VISIBLE: u32 = 1 << 0;
    pub const ALPHA: u32 = 1 << 1;
    pub const TRANSFORM: u32 = 1 << 2;
    pub const COLOR: u32 = 1 << 3;
    pub const TEXT: u32 = 1 << 4;
    pub const EFFECTS: u32 = 1 << 5;
    pub const ANIM_LAYERS: u32 = 1 << 6;
    pub const TEX_ANIM: u32 = 1 << 7;
    pub const VIDEO: u32 = 1 << 8;
    pub const PARALLAX: u32 = 1 << 9;
    pub const PARTICLE_OVERRIDE: u32 = 1 << 10;
    pub const ORDER: u32 = 1 << 11;
    pub const BONES: u32 = 1 << 12;

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn contains(&self, bit: u32) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    pub fn insert(&mut self, bit: u32) {
        self.0 |= bit;
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0 = 0;
    }
}

#[derive(Debug, Clone, Default)]
pub struct ScriptEffectState {
    pub name: String,
    pub visible: bool,
    pub uniforms: AHashMap<String, ScriptValue>,
}

#[derive(Debug, Clone)]
pub struct ScriptAnimLayerState {
    pub id: i64,
    pub name: String,
    pub animation_id: i64,
    pub visible: bool,
    pub rate: f32,
    pub blend: f32,
    pub frame: f32,
    pub frame_count: f32,
    pub fps: f32,
    pub playing: bool,
    pub additive: bool,
    pub loop_mode: String,
    pub ended_triggered: bool,
}

impl Default for ScriptAnimLayerState {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            animation_id: 0,
            visible: true,
            rate: 1.0,
            blend: 1.0,
            frame: 0.0,
            frame_count: 30.0,
            fps: 30.0,
            playing: true,
            additive: true,
            loop_mode: "loop".to_string(),
            ended_triggered: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScriptTexAnimState {
    pub rate: f32,
    pub frame: f32,
    pub frame_count: f32,
    pub fps: f32,
    pub playing: bool,
}

impl Default for ScriptTexAnimState {
    fn default() -> Self {
        Self {
            rate: 1.0,
            frame: 0.0,
            frame_count: 1.0,
            fps: 30.0,
            playing: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScriptVideoState {
    pub playing: bool,
    pub rate: f32,
    pub current_time: f32,
    pub duration: f32,
    pub loop_video: bool,
}

impl Default for ScriptVideoState {
    fn default() -> Self {
        Self {
            playing: true,
            rate: 1.0,
            current_time: 0.0,
            duration: 0.0,
            loop_video: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ScriptLayerState {
    pub id: i64,
    pub name: String,
    pub parent_index: Option<usize>,
    pub visible: bool,
    pub alpha: f32,
    pub origin: Vec3,
    pub original_origin: Vec3,
    pub scale: Vec3,
    pub angles: Vec3,
    pub size: Vec2,
    pub color: Vec3,
    pub text: String,
    pub parallax_depth: Vec2,
    pub horizontal_align: String,
    pub vertical_align: String,
    pub effects: Vec<ScriptEffectState>,
    pub anim_layers: Vec<ScriptAnimLayerState>,
    pub tex_anim: Option<ScriptTexAnimState>,
    pub video: Option<ScriptVideoState>,
    pub bone_names: Vec<String>,
    pub bone_world_matrices: Vec<Mat4>,
    pub transform_matrix: Mat4,
    pub particle_overrides: AHashMap<String, ScriptValue>,
    pub sort_order: i32,
    pub created_by_script: bool,
    pub source_asset: Option<String>,
    pub dirty: LayerDirtyFlags,
}

impl Default for ScriptLayerState {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            parent_index: None,
            visible: true,
            alpha: 1.0,
            origin: Vec3::ZERO,
            original_origin: Vec3::ZERO,
            scale: Vec3::ONE,
            angles: Vec3::ZERO,
            size: Vec2::ZERO,
            color: Vec3::ONE,
            text: String::new(),
            parallax_depth: Vec2::ONE,
            horizontal_align: "center".to_string(),
            vertical_align: "center".to_string(),
            effects: Vec::new(),
            anim_layers: Vec::new(),
            tex_anim: None,
            video: None,
            bone_names: Vec::new(),
            bone_world_matrices: Vec::new(),
            transform_matrix: Mat4::IDENTITY,
            particle_overrides: AHashMap::new(),
            sort_order: 0,
            created_by_script: false,
            source_asset: None,
            dirty: LayerDirtyFlags::default(),
        }
    }
}

/// Live scene state shared between Rust (`wpe-render`) and the single-threaded QuickJS context.
#[derive(Debug, Clone)]
pub struct ScriptSceneState {
    pub frametime: f32,
    pub runtime: f32,
    pub time_of_day: f32,
    pub canvas_size: Vec2,
    pub cursor_world: Vec2,
    pub cursor_left_down: bool,
    /// `(left, right, average)` 16-band audio spectrum.
    pub audio_16: ([f32; 16], [f32; 16], [f32; 16]),
    pub user_properties: AHashMap<String, ScriptValue>,
    pub layers: Vec<ScriptLayerState>,
    pub local_storage: AHashMap<String, String>,
    pub custom_values: AHashMap<String, ScriptValue>,
}

impl Default for ScriptSceneState {
    fn default() -> Self {
        Self {
            frametime: 1.0 / 60.0,
            runtime: 0.0,
            time_of_day: 0.5,
            canvas_size: Vec2::new(1920.0, 1080.0),
            cursor_world: Vec2::ZERO,
            cursor_left_down: false,
            audio_16: ([0.0; 16], [0.0; 16], [0.0; 16]),
            user_properties: AHashMap::new(),
            layers: Vec::new(),
            local_storage: AHashMap::new(),
            custom_values: AHashMap::new(),
        }
    }
}

impl ScriptSceneState {
    pub fn set_user_properties(&mut self, props: &UserProperties) {
        self.user_properties.clear();
        for (k, v) in &props.values {
            self.user_properties
                .insert(k.clone(), ScriptValue::from_user_prop(v));
        }
    }

    pub fn find_layer_by_name(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name == name)
    }

    pub fn find_layer_by_id(&self, id: i64) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }

    pub fn clear_dirty_flags(&mut self) {
        for layer in &mut self.layers {
            layer.dirty.clear();
        }
    }

    /// Read the current value for a `ScriptTarget`.
    pub fn read_target(&self, target: &ScriptTarget) -> ScriptValue {
        match target {
            ScriptTarget::LayerVisible(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Bool(l.visible))
                .unwrap_or(ScriptValue::Bool(true)),
            ScriptTarget::LayerOrigin(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Vec3(l.origin))
                .unwrap_or(ScriptValue::Vec3(Vec3::ZERO)),
            ScriptTarget::LayerScale(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Vec3(l.scale))
                .unwrap_or(ScriptValue::Vec3(Vec3::ONE)),
            ScriptTarget::LayerAngles(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Vec3(l.angles * (180.0 / std::f32::consts::PI)))
                .unwrap_or(ScriptValue::Vec3(Vec3::ZERO)),
            ScriptTarget::LayerAlpha(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Float(l.alpha))
                .unwrap_or(ScriptValue::Float(1.0)),
            ScriptTarget::LayerColor(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Vec3(l.color))
                .unwrap_or(ScriptValue::Vec3(Vec3::ONE)),
            ScriptTarget::LayerText(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::String(l.text.clone()))
                .unwrap_or_else(|| ScriptValue::String(String::new())),
            ScriptTarget::LayerParallaxDepth(i) => self
                .layers
                .get(*i)
                .map(|l| ScriptValue::Vec2(l.parallax_depth))
                .unwrap_or(ScriptValue::Vec2(Vec2::ONE)),
            ScriptTarget::EffectVisible {
                layer_idx,
                effect_idx,
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.effects.get(*effect_idx))
                .map(|e| ScriptValue::Bool(e.visible))
                .unwrap_or(ScriptValue::Bool(true)),
            ScriptTarget::ShaderUniform {
                layer_idx,
                effect_idx,
                uniform,
                ..
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.effects.get(*effect_idx))
                .and_then(|e| e.uniforms.get(uniform))
                .cloned()
                .unwrap_or(ScriptValue::Float(0.0)),
            ScriptTarget::AnimLayerVisible {
                layer_idx,
                anim_idx,
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.anim_layers.get(*anim_idx))
                .map(|a| ScriptValue::Bool(a.visible))
                .unwrap_or(ScriptValue::Bool(true)),
            ScriptTarget::AnimLayerRate {
                layer_idx,
                anim_idx,
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.anim_layers.get(*anim_idx))
                .map(|a| ScriptValue::Float(a.rate))
                .unwrap_or(ScriptValue::Float(1.0)),
            ScriptTarget::AnimLayerBlend {
                layer_idx,
                anim_idx,
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.anim_layers.get(*anim_idx))
                .map(|a| ScriptValue::Float(a.blend))
                .unwrap_or(ScriptValue::Float(1.0)),
            ScriptTarget::ParticleOverride {
                layer_idx,
                property,
            } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.particle_overrides.get(property))
                .cloned()
                .unwrap_or(ScriptValue::Float(1.0)),
            ScriptTarget::Custom { key, .. } => self
                .custom_values
                .get(key)
                .cloned()
                .unwrap_or(ScriptValue::Null),
        }
    }

    /// Write a returned script value back into the corresponding `ScriptTarget`.
    pub fn write_target(&mut self, target: &ScriptTarget, val: ScriptValue) {
        if matches!(val, ScriptValue::Null) {
            return;
        }
        match target {
            ScriptTarget::LayerVisible(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let b = val.as_bool();
                    if l.visible != b {
                        l.visible = b;
                        l.dirty.insert(LayerDirtyFlags::VISIBLE);
                    }
                }
            }
            ScriptTarget::LayerOrigin(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let v = val.as_vec3();
                    if v.is_finite() && l.origin != v {
                        l.origin = v;
                        l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                    }
                }
            }
            ScriptTarget::LayerScale(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let v = val.as_vec3();
                    if v.is_finite() && l.scale != v {
                        l.scale = v;
                        l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                    }
                }
            }
            ScriptTarget::LayerAngles(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let v = val.as_vec3() * (std::f32::consts::PI / 180.0);
                    if v.is_finite() && l.angles != v {
                        l.angles = v;
                        l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                    }
                }
            }
            ScriptTarget::LayerAlpha(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let a = val.as_f32();
                    if a.is_finite() && l.alpha != a {
                        l.alpha = a;
                        l.dirty.insert(LayerDirtyFlags::ALPHA);
                    }
                }
            }
            ScriptTarget::LayerColor(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let c = val.as_vec3();
                    if c.is_finite() && l.color != c {
                        l.color = c;
                        l.dirty.insert(LayerDirtyFlags::COLOR);
                    }
                }
            }
            ScriptTarget::LayerText(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let s = val.as_string();
                    if l.text != s {
                        l.text = s;
                        l.dirty.insert(LayerDirtyFlags::TEXT);
                    }
                }
            }
            ScriptTarget::LayerParallaxDepth(i) => {
                if let Some(l) = self.layers.get_mut(*i) {
                    let p = val.as_vec2();
                    if p.is_finite() && l.parallax_depth != p {
                        l.parallax_depth = p;
                        l.dirty.insert(LayerDirtyFlags::PARALLAX);
                    }
                }
            }
            ScriptTarget::EffectVisible {
                layer_idx,
                effect_idx,
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    if let Some(e) = l.effects.get_mut(*effect_idx) {
                        let b = val.as_bool();
                        if e.visible != b {
                            e.visible = b;
                            l.dirty.insert(LayerDirtyFlags::EFFECTS);
                        }
                    }
                }
            }
            ScriptTarget::ShaderUniform {
                layer_idx,
                effect_idx,
                uniform,
                ..
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    if let Some(e) = l.effects.get_mut(*effect_idx) {
                        e.uniforms.insert(uniform.clone(), val);
                        l.dirty.insert(LayerDirtyFlags::EFFECTS);
                    }
                }
            }
            ScriptTarget::AnimLayerVisible {
                layer_idx,
                anim_idx,
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    if let Some(a) = l.anim_layers.get_mut(*anim_idx) {
                        let b = val.as_bool();
                        if a.visible != b {
                            a.visible = b;
                            l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                        }
                    }
                }
            }
            ScriptTarget::AnimLayerRate {
                layer_idx,
                anim_idx,
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    if let Some(a) = l.anim_layers.get_mut(*anim_idx) {
                        let f = val.as_f32();
                        if f.is_finite() && a.rate != f {
                            a.rate = f;
                            l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                        }
                    }
                }
            }
            ScriptTarget::AnimLayerBlend {
                layer_idx,
                anim_idx,
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    if let Some(a) = l.anim_layers.get_mut(*anim_idx) {
                        let f = val.as_f32();
                        if f.is_finite() && a.blend != f {
                            a.blend = f;
                            l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                        }
                    }
                }
            }
            ScriptTarget::ParticleOverride {
                layer_idx,
                property,
            } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    l.particle_overrides.insert(property.clone(), val);
                    l.dirty.insert(LayerDirtyFlags::PARTICLE_OVERRIDE);
                }
            }
            ScriptTarget::Custom { key, .. } => {
                self.custom_values.insert(key.clone(), val);
            }
        }
    }

    /// Advance playing animation layers & texture animations by `dt` seconds.
    /// Returns `(layer_idx, anim_idx)` pairs for animation layers that reached an end boundary.
    pub fn advance_animations(&mut self, dt: f32) -> Vec<(usize, usize)> {
        let mut ended = Vec::new();
        if dt <= 0.0 || !dt.is_finite() {
            return ended;
        }
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            for (anim_idx, anim) in layer.anim_layers.iter_mut().enumerate() {
                if !anim.playing || anim.frame_count <= 0.0 || anim.fps <= 0.0 {
                    continue;
                }
                let delta_frames = dt * anim.fps * anim.rate;
                if delta_frames == 0.0 {
                    continue;
                }
                let next = anim.frame + delta_frames;
                let max_frame = anim.frame_count;
                let is_single = anim.loop_mode.eq_ignore_ascii_case("single");
                let is_mirror = anim.loop_mode.eq_ignore_ascii_case("mirror");

                if next >= max_frame {
                    if is_single {
                        anim.frame = max_frame;
                        anim.playing = false;
                        anim.ended_triggered = true;
                        ended.push((layer_idx, anim_idx));
                    } else if is_mirror {
                        anim.frame = (2.0 * max_frame - next).clamp(0.0, max_frame);
                        anim.rate = -anim.rate.abs();
                        ended.push((layer_idx, anim_idx));
                    } else {
                        anim.frame = next.rem_euclid(max_frame);
                        ended.push((layer_idx, anim_idx));
                    }
                } else if next < 0.0 {
                    if is_single {
                        anim.frame = 0.0;
                        anim.playing = false;
                        anim.ended_triggered = true;
                        ended.push((layer_idx, anim_idx));
                    } else if is_mirror {
                        anim.frame = (-next).clamp(0.0, max_frame);
                        anim.rate = anim.rate.abs();
                        ended.push((layer_idx, anim_idx));
                    } else {
                        anim.frame = next.rem_euclid(max_frame);
                        ended.push((layer_idx, anim_idx));
                    }
                } else {
                    anim.frame = next;
                }
                layer.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
            }

            if let Some(tex) = layer.tex_anim.as_mut() {
                if tex.playing && tex.frame_count > 0.0 && tex.fps > 0.0 {
                    tex.frame = (tex.frame + dt * tex.fps * tex.rate).rem_euclid(tex.frame_count);
                    layer.dirty.insert(LayerDirtyFlags::TEX_ANIM);
                }
            }
        }
        ended
    }
}

/// Convert a Rust `ScriptValue` into a JS value (creating `Vec2`/`Vec3`/`Vec4` instances via global constructors).
pub fn script_value_to_js<'js>(ctx: &Ctx<'js>, val: &ScriptValue) -> rquickjs::Result<JsValue<'js>> {
    match val {
        ScriptValue::Null => Ok(JsValue::new_null(ctx.clone())),
        ScriptValue::Bool(b) => Ok(JsValue::new_bool(ctx.clone(), *b)),
        ScriptValue::Float(f) => Ok(JsValue::new_float(ctx.clone(), *f as f64)),
        ScriptValue::Int(i) => Ok(JsValue::new_number(ctx.clone(), *i as f64)),
        ScriptValue::String(s) => Ok(rquickjs::String::from_str(ctx.clone(), s)?.into_value()),
        ScriptValue::Vec2(v) => {
            let ctor: Function = ctx.globals().get("__wpe_mkVec2")?;
            ctor.call((v.x as f64, v.y as f64))
        }
        ScriptValue::Vec3(v) => {
            let ctor: Function = ctx.globals().get("__wpe_mkVec3")?;
            ctor.call((v.x as f64, v.y as f64, v.z as f64))
        }
        ScriptValue::Vec4(v) => {
            let ctor: Function = ctx.globals().get("__wpe_mkVec4")?;
            ctor.call((v.x as f64, v.y as f64, v.z as f64, v.w as f64))
        }
    }
}

/// Convert a JS return value back into a Rust `ScriptValue`.
pub fn js_to_script_value<'js>(val: &JsValue<'js>) -> ScriptValue {
    if val.is_undefined() || val.is_null() {
        return ScriptValue::Null;
    }
    if let Some(b) = val.as_bool() {
        return ScriptValue::Bool(b);
    }
    if let Some(i) = val.as_int() {
        return ScriptValue::Float(i as f32);
    }
    if let Some(f) = val.as_float() {
        return ScriptValue::Float(f as f32);
    }
    if let Some(s) = val.as_string() {
        if let Ok(rs) = s.to_string() {
            return ScriptValue::String(rs);
        }
    }
    if let Some(obj) = val.as_object() {
        // Check Vec4 / Vec3 / Vec2 duck typing (`x`, `y`, optional `z`, optional `w`).
        let x: Option<f64> = obj.get("x").ok();
        let y: Option<f64> = obj.get("y").ok();
        if let (Some(x), Some(y)) = (x, y) {
            let z: Option<f64> = obj.get("z").ok();
            let w: Option<f64> = obj.get("w").ok();
            if let (Some(z), Some(w)) = (z, w) {
                return ScriptValue::Vec4(Vec4::new(x as f32, y as f32, z as f32, w as f32));
            } else if let Some(z) = z {
                return ScriptValue::Vec3(Vec3::new(x as f32, y as f32, z as f32));
            } else {
                return ScriptValue::Vec2(Vec2::new(x as f32, y as f32));
            }
        }
    }
    ScriptValue::Null
}

/// Install Wallpaper Engine's `baseclasses.js`, `jsmodules/*`, Rust host callbacks, and JS proxy
/// wrappers (`engine`, `input`, `thisScene`, `ILayer`, `IEffect`, `IAnimationLayer`, `IAnimation`,
/// `ITextureAnimation`, `IVideoTexture`, `localStorage`, `console`, `shared`, timers, audio buffers).
pub fn install_environment<'js>(
    ctx: &Ctx<'js>,
    assets_dir: &Path,
    state: Rc<RefCell<ScriptSceneState>>,
) -> Result<()> {
    // 1. Load official WE baseclasses.js if present, else fallback.
    let baseclasses_path = assets_dir.join("scripts/jsclasses/baseclasses.js");
    if let Ok(src) = std::fs::read_to_string(&baseclasses_path) {
        let src = wpe_core::strip_bom(&src);
        ctx.eval::<(), _>(src)
            .map_err(|e| anyhow::anyhow!("eval baseclasses.js failed: {e}"))?;
        // Ensure constructors are also attached on globalThis (lexical class bindings are already visible).
        ctx.eval::<(), _>(
            "globalThis.Vec2 = Vec2; globalThis.Vec3 = Vec3; globalThis.Vec4 = Vec4;\
             globalThis.Mat3 = Mat3; globalThis.Mat4 = Mat4;\
             globalThis.MediaPlaybackEvent = MediaPlaybackEvent;",
        )
        .map_err(|e| anyhow::anyhow!("bind baseclasses globals failed: {e}"))?;
    } else {
        ctx.eval::<(), _>(FALLBACK_BASECLASSES_JS)
            .map_err(|e| anyhow::anyhow!("eval fallback baseclasses failed: {e}"))?;
    }

    // Patch createScriptProperties to be resilient to edge cases (empty combo options, extra helpers).
    ctx.eval::<(), _>(SCRIPT_PROPERTIES_PATCH_JS)
        .map_err(|e| anyhow::anyhow!("patch createScriptProperties failed: {e}"))?;

    // 2. Load WE JS modules (`WEMath`, `WEVector`, `WEColor`) in dependency order.
    ctx.eval::<(), _>("globalThis.__wpe_modules = {};")
        .map_err(|e| anyhow::anyhow!("init __wpe_modules failed: {e}"))?;

    let modules: &[(&str, &str, &str)] = &[
        ("WEMath", "scripts/jsmodules/wemath.js", FALLBACK_WEMATH_JS),
        (
            "WEVector",
            "scripts/jsmodules/wevector.js",
            FALLBACK_WEVECTOR_JS,
        ),
        (
            "WEColor",
            "scripts/jsmodules/wecolor.js",
            FALLBACK_WECOLOR_JS,
        ),
    ];

    for &(mod_name, rel_path, fallback_src) in modules {
        let disk_path = assets_dir.join(rel_path);
        let raw = std::fs::read_to_string(&disk_path).unwrap_or_else(|_| fallback_src.to_string());
        let wrapped = transform_module(&raw);
        let assign = format!(
            "globalThis.__wpe_modules['{mod_name}'] = globalThis['{mod_name}'] = {wrapped};"
        );
        ctx.eval::<(), _>(assign.as_str())
            .with_context(|| format!("failed to load JS module {mod_name}"))?;
    }

    // 3. Register fast Rust host callbacks on `globalThis.__wpe`.
    register_host_callbacks(ctx, state)?;

    // 4. Install JS proxy classes (`ILayer`, `IEffect`, `IAnimationLayer`, `IAnimation`,
    //    `ITextureAnimation`, `IVideoTexture`, `thisScene`, `engine`, `input`, `localStorage`,
    //    `console`, `shared`, `setTimeout`, `clearTimeout`, audio buffers).
    ctx.eval::<(), _>(BRIDGE_RUNTIME_JS)
        .map_err(|e| anyhow::anyhow!("eval bridge runtime JS failed: {e}"))?;

    Ok(())
}

fn register_host_callbacks<'js>(
    ctx: &Ctx<'js>,
    state: Rc<RefCell<ScriptSceneState>>,
) -> Result<()> {
    let wpe = Object::new(ctx.clone())?;

    // --- Layer lookups & scene ops ---
    {
        let st = state.clone();
        wpe.set(
            "layerCount",
            Function::new(ctx.clone(), move || -> i32 { st.borrow().layers.len() as i32 })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "findLayer",
            Function::new(ctx.clone(), move |name: String| -> i32 {
                st.borrow()
                    .find_layer_by_name(&name)
                    .map(|i| i as i32)
                    .unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "findLayerById",
            Function::new(ctx.clone(), move |id: f64| -> i32 {
                st.borrow()
                    .find_layer_by_id(id as i64)
                    .map(|i| i as i32)
                    .unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "createLayer",
            Function::new(ctx.clone(), move |asset: String| -> i32 {
                let mut s = st.borrow_mut();
                let idx = s.layers.len();
                let next_id = s.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1;
                let mut layer = ScriptLayerState::default();
                layer.id = next_id;
                layer.name = if asset.is_empty() {
                    format!("script_layer_{idx}")
                } else {
                    asset.clone()
                };
                layer.sort_order = idx as i32;
                layer.created_by_script = true;
                layer.source_asset = if asset.is_empty() { None } else { Some(asset) };
                layer.dirty.insert(LayerDirtyFlags::VISIBLE);
                s.layers.push(layer);
                idx as i32
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "destroyLayer",
            Function::new(ctx.clone(), move |idx: i32| {
                if idx >= 0 {
                    if let Some(l) = st.borrow_mut().layers.get_mut(idx as usize) {
                        l.visible = false;
                        l.dirty.insert(LayerDirtyFlags::VISIBLE);
                    }
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "sortLayer",
            Function::new(ctx.clone(), move |idx: i32, order: i32| {
                if idx >= 0 {
                    if let Some(l) = st.borrow_mut().layers.get_mut(idx as usize) {
                        l.sort_order = order;
                        l.dirty.insert(LayerDirtyFlags::ORDER);
                    }
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getLayerOrder",
            Function::new(ctx.clone(), move |idx: i32| -> i32 {
                if idx < 0 {
                    return -1;
                }
                st.borrow()
                    .layers
                    .get(idx as usize)
                    .map(|l| l.sort_order)
                    .unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getChildIndices",
            Function::new(ctx.clone(), move |parent_idx: i32| -> Vec<i32> {
                if parent_idx < 0 {
                    return Vec::new();
                }
                let p = parent_idx as usize;
                st.borrow()
                    .layers
                    .iter()
                    .enumerate()
                    .filter_map(|(i, l)| (l.parent_index == Some(p)).then_some(i as i32))
                    .collect()
            })?,
        )?;
    }

    // --- Layer property get / set ---
    {
        let st = state.clone();
        wpe.set(
            "getLayerProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, idx: i32, prop: String| -> rquickjs::Result<JsValue<'js>> {
                    if idx < 0 {
                        return Ok(JsValue::new_undefined(ctx));
                    }
                    let s = st.borrow();
                    let Some(l) = s.layers.get(idx as usize) else {
                        return Ok(JsValue::new_undefined(ctx));
                    };
                    match prop.as_str() {
                        "id" => Ok(JsValue::new_number(ctx, l.id as f64)),
                        "name" => Ok(rquickjs::String::from_str(ctx, &l.name)?.into_value()),
                        "parentIndex" => Ok(JsValue::new_int(
                            ctx,
                            l.parent_index.map(|p| p as i32).unwrap_or(-1),
                        )),
                        "visible" => Ok(JsValue::new_bool(ctx, l.visible)),
                        "alpha" => Ok(JsValue::new_float(ctx, l.alpha as f64)),
                        "origin" => vec3_to_js_array(&ctx, l.origin),
                        "originalOrigin" => vec3_to_js_array(&ctx, l.original_origin),
                        "scale" => vec3_to_js_array(&ctx, l.scale),
                        "angles" => vec3_to_js_array(&ctx, l.angles * (180.0 / std::f32::consts::PI)),
                        "size" => vec2_to_js_array(&ctx, l.size),
                        "color" => vec3_to_js_array(&ctx, l.color),
                        "text" => Ok(rquickjs::String::from_str(ctx, &l.text)?.into_value()),
                        "parallaxDepth" => vec2_to_js_array(&ctx, l.parallax_depth),
                        "horizontalalign" => {
                            Ok(rquickjs::String::from_str(ctx, &l.horizontal_align)?.into_value())
                        }
                        "verticalalign" => {
                            Ok(rquickjs::String::from_str(ctx, &l.vertical_align)?.into_value())
                        }
                        "transformMatrix" => mat4_to_js_array(&ctx, l.transform_matrix),
                        "effectCount" => Ok(JsValue::new_int(ctx, l.effects.len() as i32)),
                        "animLayerCount" => Ok(JsValue::new_int(ctx, l.anim_layers.len() as i32)),
                        "boneCount" => Ok(JsValue::new_int(ctx, l.bone_names.len() as i32)),
                        _ => {
                            if let Some(v) = l.particle_overrides.get(&prop) {
                                script_value_to_js(&ctx, v)
                            } else {
                                Ok(JsValue::new_undefined(ctx))
                            }
                        }
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setLayerProp",
            Function::new(
                ctx.clone(),
                move |idx: i32, prop: String, val: JsValue<'js>| {
                    if idx < 0 {
                        return;
                    }
                    let sv = js_to_script_value(&val);
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(idx as usize) else {
                        return;
                    };
                    match prop.as_str() {
                        "visible" => {
                            let b = sv.as_bool();
                            if l.visible != b {
                                l.visible = b;
                                l.dirty.insert(LayerDirtyFlags::VISIBLE);
                            }
                        }
                        "alpha" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                l.alpha = f;
                                l.dirty.insert(LayerDirtyFlags::ALPHA);
                            }
                        }
                        "origin" => {
                            let v = sv.as_vec3();
                            if v.is_finite() {
                                l.origin = v;
                                l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                            }
                        }
                        "scale" => {
                            let v = sv.as_vec3();
                            if v.is_finite() {
                                l.scale = v;
                                l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                            }
                        }
                        "angles" => {
                            let v = sv.as_vec3() * (std::f32::consts::PI / 180.0);
                            if v.is_finite() {
                                l.angles = v;
                                l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                            }
                        }
                        "size" => {
                            let v = sv.as_vec2();
                            if v.is_finite() {
                                l.size = v;
                                l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                            }
                        }
                        "color" => {
                            let v = sv.as_vec3();
                            if v.is_finite() {
                                l.color = v;
                                l.dirty.insert(LayerDirtyFlags::COLOR);
                            }
                        }
                        "text" => {
                            let t = sv.as_string();
                            if l.text != t {
                                l.text = t;
                                l.dirty.insert(LayerDirtyFlags::TEXT);
                            }
                        }
                        "parallaxDepth" => {
                            let v = sv.as_vec2();
                            if v.is_finite() {
                                l.parallax_depth = v;
                                l.dirty.insert(LayerDirtyFlags::PARALLAX);
                            }
                        }
                        "horizontalalign" => {
                            l.horizontal_align = sv.as_string();
                            l.dirty.insert(LayerDirtyFlags::TEXT);
                        }
                        "verticalalign" => {
                            l.vertical_align = sv.as_string();
                            l.dirty.insert(LayerDirtyFlags::TEXT);
                        }
                        "name" => {
                            l.name = sv.as_string();
                        }
                        _ => {
                            l.particle_overrides.insert(prop, sv);
                            l.dirty.insert(LayerDirtyFlags::PARTICLE_OVERRIDE);
                        }
                    }
                },
            )?,
        )?;
    }

    // --- Bone ops ---
    {
        let st = state.clone();
        wpe.set(
            "getBoneIndex",
            Function::new(ctx.clone(), move |layer_idx: i32, name: String| -> i32 {
                if layer_idx < 0 {
                    return -1;
                }
                let s = st.borrow();
                let Some(l) = s.layers.get(layer_idx as usize) else {
                    return -1;
                };
                l.bone_names
                    .iter()
                    .position(|b| b == &name)
                    .map(|i| i as i32)
                    .unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getBoneName",
            Function::new(ctx.clone(), move |layer_idx: i32, bone_idx: i32| -> String {
                if layer_idx < 0 || bone_idx < 0 {
                    return String::new();
                }
                let s = st.borrow();
                s.layers
                    .get(layer_idx as usize)
                    .and_then(|l| l.bone_names.get(bone_idx as usize))
                    .cloned()
                    .unwrap_or_default()
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getBoneTransform",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, layer_idx: i32, bone_idx: i32| -> rquickjs::Result<JsValue<'js>> {
                    let s = st.borrow();
                    let mat = if layer_idx >= 0 && bone_idx >= 0 {
                        s.layers
                            .get(layer_idx as usize)
                            .and_then(|l| l.bone_world_matrices.get(bone_idx as usize).copied())
                            .unwrap_or_else(|| {
                                s.layers
                                    .get(layer_idx as usize)
                                    .map(|l| Mat4::from_translation(l.origin))
                                    .unwrap_or(Mat4::IDENTITY)
                            })
                    } else if layer_idx >= 0 {
                        s.layers
                            .get(layer_idx as usize)
                            .map(|l| Mat4::from_translation(l.origin))
                            .unwrap_or(Mat4::IDENTITY)
                    } else {
                        Mat4::IDENTITY
                    };
                    mat4_to_js_array(&ctx, mat)
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setBoneTransform",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, bone_idx: i32, elems: Vec<f64>| {
                    if layer_idx < 0 || bone_idx < 0 || elems.len() != 16 {
                        return;
                    }
                    let mut arr = [0.0f32; 16];
                    for (i, v) in elems.iter().enumerate() {
                        arr[i] = *v as f32;
                    }
                    let mut s = st.borrow_mut();
                    if let Some(l) = s.layers.get_mut(layer_idx as usize) {
                        if let Some(slot) = l.bone_world_matrices.get_mut(bone_idx as usize) {
                            *slot = Mat4::from_cols_array(&arr);
                            l.dirty.insert(LayerDirtyFlags::BONES);
                        }
                    }
                },
            )?,
        )?;
    }

    // --- Effect ops ---
    {
        let st = state.clone();
        wpe.set(
            "findEffect",
            Function::new(ctx.clone(), move |layer_idx: i32, name: String| -> i32 {
                if layer_idx < 0 {
                    return -1;
                }
                let s = st.borrow();
                let Some(l) = s.layers.get(layer_idx as usize) else {
                    return -1;
                };
                l.effects
                    .iter()
                    .position(|e| e.name == name)
                    .or_else(|| {
                        l.effects
                            .iter()
                            .position(|e| e.name.eq_ignore_ascii_case(&name))
                    })
                    .map(|i| i as i32)
                    .unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getEffectProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      layer_idx: i32,
                      eff_idx: i32,
                      prop: String|
                      -> rquickjs::Result<JsValue<'js>> {
                    if layer_idx < 0 || eff_idx < 0 {
                        return Ok(JsValue::new_undefined(ctx));
                    }
                    let s = st.borrow();
                    let Some(e) = s
                        .layers
                        .get(layer_idx as usize)
                        .and_then(|l| l.effects.get(eff_idx as usize))
                    else {
                        return Ok(JsValue::new_undefined(ctx));
                    };
                    match prop.as_str() {
                        "name" => Ok(rquickjs::String::from_str(ctx, &e.name)?.into_value()),
                        "visible" => Ok(JsValue::new_bool(ctx, e.visible)),
                        other => {
                            if let Some(v) = e.uniforms.get(other) {
                                script_value_to_js(&ctx, v)
                            } else {
                                Ok(JsValue::new_undefined(ctx))
                            }
                        }
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setEffectProp",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, eff_idx: i32, prop: String, val: JsValue<'js>| {
                    if layer_idx < 0 || eff_idx < 0 {
                        return;
                    }
                    let sv = js_to_script_value(&val);
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                        return;
                    };
                    let Some(e) = l.effects.get_mut(eff_idx as usize) else {
                        return;
                    };
                    if prop == "visible" {
                        e.visible = sv.as_bool();
                    } else if prop == "name" {
                        e.name = sv.as_string();
                    } else {
                        e.uniforms.insert(prop, sv);
                    }
                    l.dirty.insert(LayerDirtyFlags::EFFECTS);
                },
            )?,
        )?;
    }

    // --- AnimationLayer ops ---
    {
        let st = state.clone();
        wpe.set(
            "findAnimLayer",
            Function::new(ctx.clone(), move |layer_idx: i32, name: String| -> i32 {
                if layer_idx < 0 {
                    return -1;
                }
                let s = st.borrow();
                let Some(l) = s.layers.get(layer_idx as usize) else {
                    return -1;
                };
                if let Some(pos) = l.anim_layers.iter().position(|a| a.name == name) {
                    return pos as i32;
                }
                if let Ok(idx) = name.parse::<usize>() {
                    if idx < l.anim_layers.len() {
                        return idx as i32;
                    }
                }
                -1
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getAnimProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>,
                      layer_idx: i32,
                      anim_idx: i32,
                      prop: String|
                      -> rquickjs::Result<JsValue<'js>> {
                    if layer_idx < 0 || anim_idx < 0 {
                        return Ok(JsValue::new_undefined(ctx));
                    }
                    let s = st.borrow();
                    let Some(a) = s
                        .layers
                        .get(layer_idx as usize)
                        .and_then(|l| l.anim_layers.get(anim_idx as usize))
                    else {
                        return Ok(JsValue::new_undefined(ctx));
                    };
                    match prop.as_str() {
                        "id" => Ok(JsValue::new_number(ctx, a.id as f64)),
                        "name" => Ok(rquickjs::String::from_str(ctx, &a.name)?.into_value()),
                        "visible" => Ok(JsValue::new_bool(ctx, a.visible)),
                        "rate" => Ok(JsValue::new_float(ctx, a.rate as f64)),
                        "blend" => Ok(JsValue::new_float(ctx, a.blend as f64)),
                        "frame" => Ok(JsValue::new_float(ctx, a.frame as f64)),
                        "frameCount" => Ok(JsValue::new_float(ctx, a.frame_count as f64)),
                        "fps" => Ok(JsValue::new_float(ctx, a.fps as f64)),
                        "duration" => {
                            let d = if a.fps > 0.0 { a.frame_count / a.fps } else { 0.0 };
                            Ok(JsValue::new_float(ctx, d as f64))
                        }
                        "playing" => Ok(JsValue::new_bool(ctx, a.playing)),
                        _ => Ok(JsValue::new_undefined(ctx)),
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setAnimProp",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, anim_idx: i32, prop: String, val: JsValue<'js>| {
                    if layer_idx < 0 || anim_idx < 0 {
                        return;
                    }
                    let sv = js_to_script_value(&val);
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                        return;
                    };
                    let Some(a) = l.anim_layers.get_mut(anim_idx as usize) else {
                        return;
                    };
                    match prop.as_str() {
                        "visible" => a.visible = sv.as_bool(),
                        "rate" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                a.rate = f;
                            }
                        }
                        "blend" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                a.blend = f;
                            }
                        }
                        "frame" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                a.frame = if a.frame_count > 0.0 {
                                    f.rem_euclid(a.frame_count)
                                } else {
                                    f.max(0.0)
                                };
                            }
                        }
                        "playing" => a.playing = sv.as_bool(),
                        _ => {}
                    }
                    l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "animControl",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, anim_idx: i32, cmd: String| {
                    if layer_idx < 0 || anim_idx < 0 {
                        return;
                    }
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                        return;
                    };
                    let Some(a) = l.anim_layers.get_mut(anim_idx as usize) else {
                        return;
                    };
                    match cmd.as_str() {
                        "play" => {
                            a.playing = true;
                            a.ended_triggered = false;
                        }
                        "pause" => a.playing = false,
                        "stop" => {
                            a.playing = false;
                            a.frame = 0.0;
                            a.ended_triggered = false;
                        }
                        _ => {}
                    }
                    l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                },
            )?,
        )?;
    }

    // --- TextureAnimation ops ---
    {
        let st = state.clone();
        wpe.set(
            "getTexAnimProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, layer_idx: i32, prop: String| -> rquickjs::Result<JsValue<'js>> {
                    if layer_idx < 0 {
                        return Ok(JsValue::new_undefined(ctx));
                    }
                    let s = st.borrow();
                    let tex = s
                        .layers
                        .get(layer_idx as usize)
                        .and_then(|l| l.tex_anim.as_ref());
                    let default_tex = ScriptTexAnimState::default();
                    let t = tex.unwrap_or(&default_tex);
                    match prop.as_str() {
                        "rate" => Ok(JsValue::new_float(ctx, t.rate as f64)),
                        "frame" => Ok(JsValue::new_float(ctx, t.frame as f64)),
                        "frameCount" => Ok(JsValue::new_float(ctx, t.frame_count as f64)),
                        "fps" => Ok(JsValue::new_float(ctx, t.fps as f64)),
                        "duration" => {
                            let d = if t.fps > 0.0 { t.frame_count / t.fps } else { 0.0 };
                            Ok(JsValue::new_float(ctx, d as f64))
                        }
                        "playing" => Ok(JsValue::new_bool(ctx, t.playing)),
                        _ => Ok(JsValue::new_undefined(ctx)),
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setTexAnimProp",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, prop: String, val: JsValue<'js>| {
                    if layer_idx < 0 {
                        return;
                    }
                    let sv = js_to_script_value(&val);
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                        return;
                    };
                    let t = l.tex_anim.get_or_insert_with(ScriptTexAnimState::default);
                    match prop.as_str() {
                        "rate" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                t.rate = f;
                            }
                        }
                        "frame" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                t.frame = f;
                            }
                        }
                        "playing" => t.playing = sv.as_bool(),
                        _ => {}
                    }
                    l.dirty.insert(LayerDirtyFlags::TEX_ANIM);
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "texAnimControl",
            Function::new(ctx.clone(), move |layer_idx: i32, cmd: String| {
                if layer_idx < 0 {
                    return;
                }
                let mut s = st.borrow_mut();
                let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                    return;
                };
                let t = l.tex_anim.get_or_insert_with(ScriptTexAnimState::default);
                match cmd.as_str() {
                    "play" => t.playing = true,
                    "pause" => t.playing = false,
                    "stop" => {
                        t.playing = false;
                        t.frame = 0.0;
                    }
                    _ => {}
                }
                l.dirty.insert(LayerDirtyFlags::TEX_ANIM);
            })?,
        )?;
    }

    // --- VideoTexture ops ---
    {
        let st = state.clone();
        wpe.set(
            "getVideoProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, layer_idx: i32, prop: String| -> rquickjs::Result<JsValue<'js>> {
                    if layer_idx < 0 {
                        return Ok(JsValue::new_undefined(ctx));
                    }
                    let s = st.borrow();
                    let vid = s
                        .layers
                        .get(layer_idx as usize)
                        .and_then(|l| l.video.as_ref());
                    let default_v = ScriptVideoState::default();
                    let v = vid.unwrap_or(&default_v);
                    match prop.as_str() {
                        "playing" => Ok(JsValue::new_bool(ctx, v.playing)),
                        "rate" => Ok(JsValue::new_float(ctx, v.rate as f64)),
                        "currentTime" => Ok(JsValue::new_float(ctx, v.current_time as f64)),
                        "duration" => Ok(JsValue::new_float(ctx, v.duration as f64)),
                        "loop" => Ok(JsValue::new_bool(ctx, v.loop_video)),
                        _ => Ok(JsValue::new_undefined(ctx)),
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setVideoProp",
            Function::new(
                ctx.clone(),
                move |layer_idx: i32, prop: String, val: JsValue<'js>| {
                    if layer_idx < 0 {
                        return;
                    }
                    let sv = js_to_script_value(&val);
                    let mut s = st.borrow_mut();
                    let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                        return;
                    };
                    let v = l.video.get_or_insert_with(ScriptVideoState::default);
                    match prop.as_str() {
                        "rate" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                v.rate = f;
                            }
                        }
                        "currentTime" => {
                            let f = sv.as_f32();
                            if f.is_finite() {
                                v.current_time = f;
                            }
                        }
                        "loop" => v.loop_video = sv.as_bool(),
                        "playing" => v.playing = sv.as_bool(),
                        _ => {}
                    }
                    l.dirty.insert(LayerDirtyFlags::VIDEO);
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "videoControl",
            Function::new(ctx.clone(), move |layer_idx: i32, cmd: String| {
                if layer_idx < 0 {
                    return;
                }
                let mut s = st.borrow_mut();
                let Some(l) = s.layers.get_mut(layer_idx as usize) else {
                    return;
                };
                let v = l.video.get_or_insert_with(ScriptVideoState::default);
                match cmd.as_str() {
                    "play" => v.playing = true,
                    "pause" => v.playing = false,
                    "stop" => {
                        v.playing = false;
                        v.current_time = 0.0;
                    }
                    _ => {}
                }
                l.dirty.insert(LayerDirtyFlags::VIDEO);
            })?,
        )?;
    }

    // --- LocalStorage ops ---
    {
        let st = state.clone();
        wpe.set(
            "storageGet",
            Function::new(ctx.clone(), move |key: String| -> Option<String> {
                st.borrow().local_storage.get(&key).cloned()
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "storageSet",
            Function::new(ctx.clone(), move |key: String, val: String| {
                st.borrow_mut().local_storage.insert(key, val);
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "storageRemove",
            Function::new(ctx.clone(), move |key: String| {
                st.borrow_mut().local_storage.remove(&key);
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "storageClear",
            Function::new(ctx.clone(), move || {
                st.borrow_mut().local_storage.clear();
            })?,
        )?;
    }

    // --- Console log sink ---
    wpe.set(
        "log",
        Function::new(ctx.clone(), move |level: i32, msg: String| match level {
            0 => tracing::debug!(target: "wpe_script::js", "{msg}"),
            1 => tracing::info!(target: "wpe_script::js", "{msg}"),
            2 => tracing::warn!(target: "wpe_script::js", "{msg}"),
            _ => tracing::error!(target: "wpe_script::js", "{msg}"),
        })?,
    )?;

    ctx.globals().set("__wpe", wpe)?;
    Ok(())
}

fn vec2_to_js_array<'js>(ctx: &Ctx<'js>, v: Vec2) -> rquickjs::Result<JsValue<'js>> {
    let arr = Array::new(ctx.clone())?;
    arr.set(0, v.x as f64)?;
    arr.set(1, v.y as f64)?;
    Ok(arr.into_value())
}

fn vec3_to_js_array<'js>(ctx: &Ctx<'js>, v: Vec3) -> rquickjs::Result<JsValue<'js>> {
    let arr = Array::new(ctx.clone())?;
    arr.set(0, v.x as f64)?;
    arr.set(1, v.y as f64)?;
    arr.set(2, v.z as f64)?;
    Ok(arr.into_value())
}

fn mat4_to_js_array<'js>(ctx: &Ctx<'js>, m: Mat4) -> rquickjs::Result<JsValue<'js>> {
    let arr = Array::new(ctx.clone())?;
    for (i, &c) in m.to_cols_array().iter().enumerate() {
        arr.set(i, c as f64)?;
    }
    Ok(arr.into_value())
}

const SCRIPT_PROPERTIES_PATCH_JS: &str = r#"
(function() {
  const orig = globalThis.createScriptProperties;
  globalThis.createScriptProperties = function() {
    const vars = {};
    const obj = {
      order: 0,
      addSlider(options) {
        if (options && options.name) {
          vars[options.name] = options.value;
          vars[options.name + '_config'] = { order: obj.order++, label: options.label, min: options.min, max: options.max, mode: options.integer === true ? 'int' : undefined };
        }
        return obj;
      },
      addCheckbox(options) {
        if (options && options.name) {
          vars[options.name] = options.value;
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      addText(options) {
        if (options && options.name) {
          vars[options.name] = options.value;
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      addCombo(options) {
        if (options && options.name) {
          const def = (options.options && options.options.length > 0) ? options.options[0].value : options.value;
          vars[options.name] = def;
          vars[options.name + '_config'] = { order: obj.order++, label: options.label, options: options.options || [], mode: 'combo' };
        }
        return obj;
      },
      addColor(options) {
        if (options && options.name) {
          vars[options.name] = (typeof options.value === 'string') ? new Vec3(options.value) : options.value;
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      addFile(options) {
        if (options && options.name) {
          vars[options.name] = options.value || '';
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      addVector2(options) {
        if (options && options.name) {
          vars[options.name] = (options.value instanceof Vec2) ? options.value : new Vec2(options.value);
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      addVector3(options) {
        if (options && options.name) {
          vars[options.name] = (options.value instanceof Vec3) ? options.value : new Vec3(options.value);
          vars[options.name + '_config'] = { order: obj.order++, label: options.label };
        }
        return obj;
      },
      finish() { return vars; }
    };
    return obj;
  };
  void orig;
})();
"#;

const BRIDGE_RUNTIME_JS: &str = r#"
(function() {
  const __wpe = globalThis.__wpe;

  globalThis.__wpe_mkVec2 = (x, y) => new Vec2(x, y);
  globalThis.__wpe_mkVec3 = (x, y, z) => new Vec3(x, y, z);
  globalThis.__wpe_mkVec4 = (x, y, z, w) => new Vec4(x, y, z, w);

  // Per-frame cached values pushed from Rust once per tick (zero FFI overhead per read).
  const frame = globalThis.__wpe_frame = {
    frametime: 1 / 60,
    runtime: 0,
    timeOfDay: 0.5,
    canvasW: 1920,
    canvasH: 1080,
    cursorX: 0,
    cursorY: 0,
    cursorDown: false
  };

  // --- Audio buffer registry (16 / 32 / 64 bands, updated in-place every frame) ---
  const audioBuffers = [];
  function makeAudioBuffer(res) {
    const len = (res === 32 || res === 64) ? res : 16;
    const buf = {
      left: new Array(len).fill(0),
      right: new Array(len).fill(0),
      average: new Array(len).fill(0),
      _res: len
    };
    audioBuffers.push(buf);
    return buf;
  }
  globalThis.__wpe_updateAudio = function(left16, right16, avg16) {
    for (let b = 0; b < audioBuffers.length; b++) {
      const buf = audioBuffers[b];
      const len = buf._res;
      if (len === 16) {
        for (let i = 0; i < 16; i++) {
          buf.left[i] = left16[i];
          buf.right[i] = right16[i];
          buf.average[i] = avg16[i];
        }
      } else {
        const scale = 15 / (len - 1);
        for (let i = 0; i < len; i++) {
          const pos = i * scale;
          const i0 = Math.floor(pos);
          const i1 = Math.min(15, i0 + 1);
          const t = pos - i0;
          buf.left[i] = left16[i0] + (left16[i1] - left16[i0]) * t;
          buf.right[i] = right16[i0] + (right16[i1] - right16[i0]) * t;
          buf.average[i] = avg16[i0] + (avg16[i1] - avg16[i0]) * t;
        }
      }
    }
  };

  // --- Timer queue (supports both WE's cancel-fn return AND clearTimeout(id/fn)) ---
  let nextTimerId = 1;
  const timers = [];
  function scheduleTimeout(fn, delayMs) {
    if (typeof fn !== 'function') return function() {};
    const id = nextTimerId++;
    const entry = {
      id: id,
      fn: fn,
      remaining: Math.max(0, Number(delayMs) || 0),
      canceled: false
    };
    timers.push(entry);
    const cancel = function() { entry.canceled = true; };
    cancel._timerId = id;
    return cancel;
  }
  function cancelTimeout(handle) {
    if (typeof handle === 'function') {
      handle();
      return;
    }
    for (let i = 0; i < timers.length; i++) {
      if (timers[i].id === handle) {
        timers[i].canceled = true;
      }
    }
  }
  globalThis.__wpe_tickTimers = function(dtMs) {
    if (timers.length === 0) return;
    const due = [];
    let write = 0;
    for (let i = 0; i < timers.length; i++) {
      const t = timers[i];
      if (t.canceled) continue;
      t.remaining -= dtMs;
      if (t.remaining <= 0) {
        due.push(t);
      } else {
        timers[write++] = t;
      }
    }
    timers.length = write;
    for (let i = 0; i < due.length; i++) {
      if (!due[i].canceled) {
        try { due[i].fn(); } catch (e) {
          __wpe.log(2, 'timer error: ' + (e && e.message ? e.message : String(e)));
        }
      }
    }
  };
  globalThis.setTimeout = scheduleTimeout;
  globalThis.clearTimeout = cancelTimeout;

  // --- Animation ended-callback registry ---
  const animEndedCallbacks = new Map(); // key: "layerIdx:animIdx" -> Set<fn>
  globalThis.__wpe_fireAnimEnded = function(layerIdx, animIdx) {
    const key = layerIdx + ':' + animIdx;
    const cbs = animEndedCallbacks.get(key);
    if (!cbs || cbs.size === 0) return;
    for (const fn of Array.from(cbs)) {
      try { fn(); } catch (e) {
        __wpe.log(2, 'anim ended callback error: ' + (e && e.message ? e.message : String(e)));
      }
    }
  };

  // --- Standalone property keyframe IAnimation controller ---
  class IAnimation {
    constructor(name) {
      this._name = name || '';
      this._rate = 1;
      this._frame = 0;
      this._frameCount = 30;
      this._fps = 30;
      this._playing = false;
      this._ended = new Set();
    }
    get name() { return this._name; }
    get rate() { return this._rate; }
    set rate(v) { this._rate = Number(v) || 0; }
    get frameCount() { return this._frameCount; }
    get fps() { return this._fps; }
    get duration() { return this._fps > 0 ? this._frameCount / this._fps : 0; }
    play() { this._playing = true; }
    pause() { this._playing = false; }
    stop() { this._playing = false; this._frame = 0; }
    isPlaying() { return this._playing; }
    getFrame() { return this._frame; }
    setFrame(f) { this._frame = Number(f) || 0; }
    addEndedCallback(fn) { if (typeof fn === 'function') this._ended.add(fn); }
    removeEndedCallback(fn) { this._ended.delete(fn); }
    getAnimation() { return this; }
  }

  // --- IAnimationLayer proxy ---
  const animLayerCache = new Map();
  class IAnimationLayer {
    constructor(layerIdx, animIdx) {
      this._layerIdx = layerIdx;
      this._animIdx = animIdx;
      this._key = layerIdx + ':' + animIdx;
    }
    get id() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'id'); }
    get name() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'name'); }
    get visible() { return !!__wpe.getAnimProp(this._layerIdx, this._animIdx, 'visible'); }
    set visible(v) { __wpe.setAnimProp(this._layerIdx, this._animIdx, 'visible', !!v); }
    get rate() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'rate'); }
    set rate(v) { __wpe.setAnimProp(this._layerIdx, this._animIdx, 'rate', Number(v)); }
    get blend() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'blend'); }
    set blend(v) { __wpe.setAnimProp(this._layerIdx, this._animIdx, 'blend', Number(v)); }
    get frameCount() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'frameCount'); }
    get fps() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'fps'); }
    get duration() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'duration'); }
    getFrame() { return __wpe.getAnimProp(this._layerIdx, this._animIdx, 'frame'); }
    setFrame(f) { __wpe.setAnimProp(this._layerIdx, this._animIdx, 'frame', Number(f)); }
    isPlaying() { return !!__wpe.getAnimProp(this._layerIdx, this._animIdx, 'playing'); }
    play() { __wpe.animControl(this._layerIdx, this._animIdx, 'play'); }
    pause() { __wpe.animControl(this._layerIdx, this._animIdx, 'pause'); }
    stop() { __wpe.animControl(this._layerIdx, this._animIdx, 'stop'); }
    addEndedCallback(fn) {
      if (typeof fn !== 'function') return;
      let set = animEndedCallbacks.get(this._key);
      if (!set) { set = new Set(); animEndedCallbacks.set(this._key, set); }
      set.add(fn);
    }
    removeEndedCallback(fn) {
      const set = animEndedCallbacks.get(this._key);
      if (set) set.delete(fn);
    }
    getAnimation() { return this; }
  }
  function getAnimLayerWrapper(layerIdx, animIdx) {
    const key = layerIdx + ':' + animIdx;
    let w = animLayerCache.get(key);
    if (!w) {
      w = new IAnimationLayer(layerIdx, animIdx);
      animLayerCache.set(key, w);
    }
    return w;
  }

  // --- ITextureAnimation proxy ---
  class ITextureAnimation {
    constructor(layerIdx) { this._layerIdx = layerIdx; }
    get rate() { return __wpe.getTexAnimProp(this._layerIdx, 'rate'); }
    set rate(v) { __wpe.setTexAnimProp(this._layerIdx, 'rate', Number(v)); }
    get frameCount() { return __wpe.getTexAnimProp(this._layerIdx, 'frameCount'); }
    get fps() { return __wpe.getTexAnimProp(this._layerIdx, 'fps'); }
    get duration() { return __wpe.getTexAnimProp(this._layerIdx, 'duration'); }
    getFrame() { return __wpe.getTexAnimProp(this._layerIdx, 'frame'); }
    setFrame(f) { __wpe.setTexAnimProp(this._layerIdx, 'frame', Number(f)); }
    isPlaying() { return !!__wpe.getTexAnimProp(this._layerIdx, 'playing'); }
    play() { __wpe.texAnimControl(this._layerIdx, 'play'); }
    pause() { __wpe.texAnimControl(this._layerIdx, 'pause'); }
    stop() { __wpe.texAnimControl(this._layerIdx, 'stop'); }
  }

  // --- IVideoTexture proxy ---
  class IVideoTexture {
    constructor(layerIdx) { this._layerIdx = layerIdx; }
    get rate() { return __wpe.getVideoProp(this._layerIdx, 'rate'); }
    set rate(v) { __wpe.setVideoProp(this._layerIdx, 'rate', Number(v)); }
    get duration() { return __wpe.getVideoProp(this._layerIdx, 'duration'); }
    get loop() { return !!__wpe.getVideoProp(this._layerIdx, 'loop'); }
    set loop(v) { __wpe.setVideoProp(this._layerIdx, 'loop', !!v); }
    isPlaying() { return !!__wpe.getVideoProp(this._layerIdx, 'playing'); }
    getCurrentTime() { return __wpe.getVideoProp(this._layerIdx, 'currentTime'); }
    setCurrentTime(t) { __wpe.setVideoProp(this._layerIdx, 'currentTime', Number(t)); }
    play() { __wpe.videoControl(this._layerIdx, 'play'); }
    pause() { __wpe.videoControl(this._layerIdx, 'pause'); }
    stop() { __wpe.videoControl(this._layerIdx, 'stop'); }
  }

  // --- IEffect proxy (supports dynamic shader uniform properties) ---
  function makeEffectWrapper(layerIdx, effIdx) {
    const target = { _layerIdx: layerIdx, _effIdx: effIdx };
    return new Proxy(target, {
      get(t, prop) {
        if (typeof prop === 'symbol') return undefined;
        if (prop === '_layerIdx') return layerIdx;
        if (prop === '_effIdx') return effIdx;
        if (prop === 'name') return __wpe.getEffectProp(layerIdx, effIdx, 'name');
        if (prop === 'visible') return !!__wpe.getEffectProp(layerIdx, effIdx, 'visible');
        return __wpe.getEffectProp(layerIdx, effIdx, prop);
      },
      set(t, prop, value) {
        if (typeof prop === 'symbol') return false;
        __wpe.setEffectProp(layerIdx, effIdx, prop, value);
        return true;
      }
    });
  }

  // --- ILayer proxy ---
  const layerCache = new Map();
  class ILayer {
    constructor(idx) {
      this._idx = idx;
      this._defaultAnim = null;
      this._texAnim = null;
      this._videoTex = null;
    }
    get id() { return __wpe.getLayerProp(this._idx, 'id'); }
    get name() { return __wpe.getLayerProp(this._idx, 'name'); }
    set name(v) { __wpe.setLayerProp(this._idx, 'name', String(v)); }
    get visible() { return !!__wpe.getLayerProp(this._idx, 'visible'); }
    set visible(v) { __wpe.setLayerProp(this._idx, 'visible', !!v); }
    get alpha() { return __wpe.getLayerProp(this._idx, 'alpha'); }
    set alpha(v) { __wpe.setLayerProp(this._idx, 'alpha', Number(v)); }
    get origin() {
      const a = __wpe.getLayerProp(this._idx, 'origin');
      return a ? new Vec3(a[0], a[1], a[2]) : new Vec3(0, 0, 0);
    }
    set origin(v) { __wpe.setLayerProp(this._idx, 'origin', v); }
    get originalOrigin() {
      const a = __wpe.getLayerProp(this._idx, 'originalOrigin');
      return a ? new Vec3(a[0], a[1], a[2]) : new Vec3(0, 0, 0);
    }
    get scale() {
      const a = __wpe.getLayerProp(this._idx, 'scale');
      return a ? new Vec3(a[0], a[1], a[2]) : new Vec3(1, 1, 1);
    }
    set scale(v) { __wpe.setLayerProp(this._idx, 'scale', v); }
    get angles() {
      const a = __wpe.getLayerProp(this._idx, 'angles');
      return a ? new Vec3(a[0], a[1], a[2]) : new Vec3(0, 0, 0);
    }
    set angles(v) { __wpe.setLayerProp(this._idx, 'angles', v); }
    get size() {
      const a = __wpe.getLayerProp(this._idx, 'size');
      return a ? new Vec2(a[0], a[1]) : new Vec2(0, 0);
    }
    set size(v) { __wpe.setLayerProp(this._idx, 'size', v); }
    get color() {
      const a = __wpe.getLayerProp(this._idx, 'color');
      return a ? new Vec3(a[0], a[1], a[2]) : new Vec3(1, 1, 1);
    }
    set color(v) { __wpe.setLayerProp(this._idx, 'color', v); }
    get text() { return __wpe.getLayerProp(this._idx, 'text') || ''; }
    set text(v) { __wpe.setLayerProp(this._idx, 'text', String(v)); }
    get parallaxDepth() {
      const a = __wpe.getLayerProp(this._idx, 'parallaxDepth');
      return a ? new Vec2(a[0], a[1]) : new Vec2(1, 1);
    }
    set parallaxDepth(v) { __wpe.setLayerProp(this._idx, 'parallaxDepth', v); }
    get horizontalalign() { return __wpe.getLayerProp(this._idx, 'horizontalalign') || 'center'; }
    set horizontalalign(v) { __wpe.setLayerProp(this._idx, 'horizontalalign', String(v)); }
    get verticalalign() { return __wpe.getLayerProp(this._idx, 'verticalalign') || 'center'; }
    set verticalalign(v) { __wpe.setLayerProp(this._idx, 'verticalalign', String(v)); }
    get solid() { return true; }
    set solid(v) { void v; }
    getParent() {
      const p = __wpe.getLayerProp(this._idx, 'parentIndex');
      return p >= 0 ? getLayerWrapper(p) : null;
    }
    getChildren() {
      const indices = __wpe.getChildIndices(this._idx);
      return indices.map(i => getLayerWrapper(i));
    }
    getTransformMatrix() {
      const m = __wpe.getLayerProp(this._idx, 'transformMatrix');
      return new Mat4(m);
    }
    getEffectCount() { return __wpe.getLayerProp(this._idx, 'effectCount') || 0; }
    getEffect(idxOrName) {
      let idx = -1;
      if (typeof idxOrName === 'number') {
        idx = idxOrName | 0;
      } else if (typeof idxOrName === 'string') {
        idx = __wpe.findEffect(this._idx, idxOrName);
      }
      const count = this.getEffectCount();
      if (idx < 0 || idx >= count) return null;
      return makeEffectWrapper(this._idx, idx);
    }
    getAnimationLayerCount() { return __wpe.getLayerProp(this._idx, 'animLayerCount') || 0; }
    getAnimationLayer(idxOrName) {
      let idx = -1;
      if (typeof idxOrName === 'number') {
        idx = idxOrName | 0;
      } else if (typeof idxOrName === 'string') {
        idx = __wpe.findAnimLayer(this._idx, idxOrName);
      }
      const count = this.getAnimationLayerCount();
      if (idx < 0 || idx >= count) return null;
      return getAnimLayerWrapper(this._idx, idx);
    }
    getAnimation(name) {
      if (typeof name === 'string' || typeof name === 'number') {
        const al = this.getAnimationLayer(name);
        if (al) return al;
      }
      if (!this._defaultAnim) this._defaultAnim = new IAnimation(this.name);
      return this._defaultAnim;
    }
    getTextureAnimation() {
      if (!this._texAnim) this._texAnim = new ITextureAnimation(this._idx);
      return this._texAnim;
    }
    getVideoTexture() {
      if (!this._videoTex) this._videoTex = new IVideoTexture(this._idx);
      return this._videoTex;
    }
    getBoneCount() { return __wpe.getLayerProp(this._idx, 'boneCount') || 0; }
    getBoneIndex(name) { return __wpe.getBoneIndex(this._idx, String(name)); }
    getBoneName(idx) { return __wpe.getBoneName(this._idx, idx | 0); }
    getBoneTransform(idx) {
      const m = __wpe.getBoneTransform(this._idx, idx | 0);
      return new Mat4(m);
    }
    setBoneTransform(idx, mat) {
      if (mat && Array.isArray(mat.m) && mat.m.length === 16) {
        __wpe.setBoneTransform(this._idx, idx | 0, mat.m);
      }
    }
    getBoneParentIndex() { return -1; }
    play() { /* sound/video no-op fallback */ }
    pause() {}
    stop() {}
    isPlaying() { return false; }
  }

  function getLayerWrapper(idx) {
    if (idx < 0 || idx >= __wpe.layerCount()) return null;
    let w = layerCache.get(idx);
    if (!w) {
      w = new ILayer(idx);
      layerCache.set(idx, w);
    }
    return w;
  }

  globalThis.__wpe_getLayer = getLayerWrapper;
  globalThis.__wpe_getAnimLayer = getAnimLayerWrapper;
  globalThis.__wpe_makePropObject = function(layerIdx, animIdx) {
    if (layerIdx >= 0 && animIdx >= 0) {
      return getAnimLayerWrapper(layerIdx, animIdx);
    }
    if (layerIdx >= 0) {
      return getLayerWrapper(layerIdx);
    }
    const anim = new IAnimation('');
    return { name: '', getAnimation() { return anim; } };
  };

  // --- thisScene ---
  globalThis.thisScene = {
    getLayer(nameOrIdx) {
      if (typeof nameOrIdx === 'number') {
        const direct = getLayerWrapper(nameOrIdx | 0);
        if (direct) return direct;
        const byId = __wpe.findLayerById(nameOrIdx);
        return byId >= 0 ? getLayerWrapper(byId) : null;
      }
      if (typeof nameOrIdx === 'string') {
        const idx = __wpe.findLayer(nameOrIdx);
        return idx >= 0 ? getLayerWrapper(idx) : null;
      }
      return null;
    },
    enumerateLayers() {
      const n = __wpe.layerCount();
      const out = new Array(n);
      for (let i = 0; i < n; i++) out[i] = getLayerWrapper(i);
      return out;
    },
    getLayerIndex(layerOrName) {
      if (layerOrName && typeof layerOrName._idx === 'number') return layerOrName._idx;
      if (typeof layerOrName === 'string') return __wpe.findLayer(layerOrName);
      return -1;
    },
    sortLayer(layerOrName, index) {
      const idx = this.getLayerIndex(layerOrName);
      if (idx >= 0) __wpe.sortLayer(idx, index | 0);
    },
    createLayer(assetOrConfig) {
      const asset = (typeof assetOrConfig === 'string')
        ? assetOrConfig
        : (assetOrConfig && typeof assetOrConfig.name === 'string' ? assetOrConfig.name : '');
      const idx = __wpe.createLayer(asset);
      const layer = getLayerWrapper(idx);
      if (assetOrConfig && typeof assetOrConfig === 'object') {
        if (assetOrConfig.origin !== undefined) layer.origin = assetOrConfig.origin;
        if (assetOrConfig.scale !== undefined) layer.scale = assetOrConfig.scale;
        if (assetOrConfig.angles !== undefined) layer.angles = assetOrConfig.angles;
        if (assetOrConfig.visible !== undefined) layer.visible = assetOrConfig.visible;
        if (assetOrConfig.alpha !== undefined) layer.alpha = assetOrConfig.alpha;
        if (assetOrConfig.color !== undefined) layer.color = assetOrConfig.color;
      }
      return layer;
    },
    destroyLayer(layer) {
      const idx = this.getLayerIndex(layer);
      if (idx >= 0) __wpe.destroyLayer(idx);
    },
    getInitialLayerConfig(name) {
      const l = this.getLayer(name);
      if (!l) return null;
      return {
        name: l.name,
        origin: l.originalOrigin,
        scale: l.scale,
        angles: l.angles,
        visible: l.visible,
        alpha: l.alpha,
        color: l.color,
        size: l.size
      };
    },
    camera: {
      origin: new Vec3(0, 0, 0),
      center: new Vec3(0, 0, 0),
      up: new Vec3(0, 1, 0)
    },
    ambientColor: new Vec3(1, 1, 1),
    clearColor: new Vec3(0, 0, 0),
    bloom: true,
    fov: 50,
    parallax: true
  };

  // --- engine ---
  globalThis.engine = {
    AUDIO_RESOLUTION_16: 16,
    AUDIO_RESOLUTION_32: 32,
    AUDIO_RESOLUTION_64: 64,
    userProperties: {},
    get frametime() { return frame.frametime; },
    get runtime() { return frame.runtime; },
    get timeOfDay() { return frame.timeOfDay; },
    get canvasSize() { return new Vec2(frame.canvasW, frame.canvasH); },
    get screenResolution() { return new Vec2(frame.canvasW, frame.canvasH); },
    isRunningInEditor() { return false; },
    isDesktopDevice() { return true; },
    isMobileDevice() { return false; },
    isWallpaper() { return true; },
    isScreensaver() { return false; },
    isPortrait() { return frame.canvasH > frame.canvasW; },
    isLandscape() { return frame.canvasW >= frame.canvasH; },
    registerAudioBuffers(res) { return makeAudioBuffer(res); },
    setTimeout(fn, ms) { return scheduleTimeout(fn, ms); },
    openUserShortcut() {}
  };

  // --- input ---
  globalThis.input = {
    get cursorWorldPosition() { return new Vec2(frame.cursorX, frame.cursorY); },
    get cursorScreenPosition() {
      return new Vec2(
        frame.canvasW > 0 ? frame.cursorX / frame.canvasW : 0,
        frame.canvasH > 0 ? frame.cursorY / frame.canvasH : 0
      );
    },
    get cursorLeftDown() { return !!frame.cursorDown; }
  };

  // --- localStorage (preserves Vec2/Vec3/Vec4 round-tripping!) ---
  function serializeStorageVal(v) {
    if (v instanceof Vec4) return JSON.stringify({ __wpe_t: 'v4', v: [v.x, v.y, v.z, v.w] });
    if (v instanceof Vec3) return JSON.stringify({ __wpe_t: 'v3', v: [v.x, v.y, v.z] });
    if (v instanceof Vec2) return JSON.stringify({ __wpe_t: 'v2', v: [v.x, v.y] });
    return JSON.stringify(v);
  }
  function deserializeStorageVal(raw) {
    if (raw === null || raw === undefined) return undefined;
    try {
      const parsed = JSON.parse(raw);
      if (parsed && typeof parsed === 'object' && parsed.__wpe_t) {
        if (parsed.__wpe_t === 'v2') return new Vec2(parsed.v[0], parsed.v[1]);
        if (parsed.__wpe_t === 'v3') return new Vec3(parsed.v[0], parsed.v[1], parsed.v[2]);
        if (parsed.__wpe_t === 'v4') return new Vec4(parsed.v[0], parsed.v[1], parsed.v[2], parsed.v[3]);
      }
      return parsed;
    } catch (_) {
      return raw;
    }
  }
  globalThis.localStorage = {
    LOCATION_SCREEN: 0,
    LOCATION_GLOBAL: 1,
    get(key) { return deserializeStorageVal(__wpe.storageGet(String(key))); },
    set(key, val) {
      if (val === undefined) { __wpe.storageRemove(String(key)); return; }
      __wpe.storageSet(String(key), serializeStorageVal(val));
    },
    remove(key) { __wpe.storageRemove(String(key)); },
    delete(key) { __wpe.storageRemove(String(key)); },
    clear() { __wpe.storageClear(); },
    getItem(key) { return this.get(key); },
    setItem(key, val) { this.set(key, val); },
    removeItem(key) { this.remove(key); }
  };

  // --- console ---
  function fmtArgs(args) {
    const parts = [];
    for (let i = 0; i < args.length; i++) {
      const a = args[i];
      if (typeof a === 'string') { parts.push(a); continue; }
      try { parts.push(a && typeof a.toString === 'function' && a.toString !== Object.prototype.toString ? a.toString() : JSON.stringify(a)); }
      catch (_) { parts.push(String(a)); }
    }
    return parts.join(' ');
  }
  globalThis.console = {
    log(...args) { __wpe.log(0, fmtArgs(args)); },
    debug(...args) { __wpe.log(0, fmtArgs(args)); },
    info(...args) { __wpe.log(1, fmtArgs(args)); },
    warn(...args) { __wpe.log(2, fmtArgs(args)); },
    error(...args) { __wpe.log(3, fmtArgs(args)); }
  };

  if (!globalThis.shared || typeof globalThis.shared !== 'object') {
    globalThis.shared = {};
  }
})();
"#;

const FALLBACK_BASECLASSES_JS: &str = r#"
const _Epsilon = 0.00001;
const deg2rad = Math.PI / 180;
const rad2deg = 180 / Math.PI;
class Vec2 {
  constructor(x, y) {
    if (typeof x === 'string') { const p = x.trim().split(/\s+/); this.x = parseFloat(p[0]) || 0; this.y = parseFloat(p[1]) || 0; }
    else if (x instanceof Vec3 || x instanceof Vec2) { this.x = x.x; this.y = x.y; }
    else if (typeof x === 'number') { this.x = x; this.y = (typeof y === 'number') ? y : x; }
    else { this.x = 0; this.y = 0; }
  }
  length() { return Math.hypot(this.x, this.y); }
  lengthSqr() { return this.x * this.x + this.y * this.y; }
  distance(v) { return Math.hypot(this.x - v.x, this.y - v.y); }
  normalize() { const l = this.length(); return l > 0 ? this.divide(l) : new Vec2(0, 0); }
  copy() { return new Vec2(this.x, this.y); }
  equals(v) { return v instanceof Vec2 && Math.abs(this.x - v.x) < _Epsilon && Math.abs(this.y - v.y) < _Epsilon; }
  negate() { return new Vec2(-this.x, -this.y); }
  add(f) { return typeof f === 'number' ? new Vec2(this.x + f, this.y + f) : new Vec2(this.x + f.x, this.y + f.y); }
  subtract(f) { return typeof f === 'number' ? new Vec2(this.x - f, this.y - f) : new Vec2(this.x - f.x, this.y - f.y); }
  multiply(f) { return typeof f === 'number' ? new Vec2(this.x * f, this.y * f) : new Vec2(this.x * f.x, this.y * f.y); }
  divide(f) { return typeof f === 'number' ? new Vec2(this.x / f, this.y / f) : new Vec2(this.x / f.x, this.y / f.y); }
  dot(f) { return this.x * f.x + this.y * f.y; }
  mix(v, a) { const ax = typeof a === 'number' ? a : a.x, ay = typeof a === 'number' ? a : a.y; return new Vec2(this.x + (v.x - this.x) * ax, this.y + (v.y - this.y) * ay); }
  toString() { return this.x + ' ' + this.y; }
  toConfigString() { return this.toString(); }
}
class Vec3 {
  constructor(x, y, z) {
    if (typeof x === 'string') { const p = x.trim().split(/\s+/); this.x = parseFloat(p[0]) || 0; this.y = parseFloat(p[1]) || 0; this.z = parseFloat(p[2]) || 0; }
    else if (x instanceof Vec3) { this.x = x.x; this.y = x.y; this.z = x.z; }
    else if (x instanceof Vec2) { this.x = x.x; this.y = x.y; this.z = 0; }
    else if (typeof x === 'number') { this.x = x; this.y = (typeof y === 'number') ? y : x; this.z = (typeof z === 'number') ? z : ((typeof y === 'number') ? 0 : x); }
    else { this.x = 0; this.y = 0; this.z = 0; }
  }
  length() { return Math.sqrt(this.x * this.x + this.y * this.y + this.z * this.z); }
  lengthSqr() { return this.x * this.x + this.y * this.y + this.z * this.z; }
  distance(v) { return Math.hypot(this.x - v.x, this.y - v.y, this.z - v.z); }
  normalize() { const l = this.length(); return l > 0 ? this.divide(l) : new Vec3(0, 0, 0); }
  copy() { return new Vec3(this.x, this.y, this.z); }
  equals(v) { return v instanceof Vec3 && Math.abs(this.x - v.x) < _Epsilon && Math.abs(this.y - v.y) < _Epsilon && Math.abs(this.z - v.z) < _Epsilon; }
  negate() { return new Vec3(-this.x, -this.y, -this.z); }
  add(f) { return typeof f === 'number' ? new Vec3(this.x + f, this.y + f, this.z + f) : new Vec3(this.x + f.x, this.y + f.y, this.z + (f.z || 0)); }
  subtract(f) { return typeof f === 'number' ? new Vec3(this.x - f, this.y - f, this.z - f) : new Vec3(this.x - f.x, this.y - f.y, this.z - (f.z || 0)); }
  multiply(f) { return typeof f === 'number' ? new Vec3(this.x * f, this.y * f, this.z * f) : new Vec3(this.x * f.x, this.y * f.y, this.z * (f.z !== undefined ? f.z : 1)); }
  divide(f) { return typeof f === 'number' ? new Vec3(this.x / f, this.y / f, this.z / f) : new Vec3(this.x / f.x, this.y / f.y, this.z / (f.z !== undefined ? f.z : 1)); }
  cross(f) { return new Vec3(this.y * f.z - this.z * f.y, this.z * f.x - this.x * f.z, this.x * f.y - this.y * f.x); }
  dot(f) { return this.x * f.x + this.y * f.y + this.z * f.z; }
  mix(v, a) { const ax = typeof a === 'number' ? a : a.x, ay = typeof a === 'number' ? a : a.y, az = typeof a === 'number' ? a : a.z; return new Vec3(this.x + (v.x - this.x) * ax, this.y + (v.y - this.y) * ay, this.z + (v.z - this.z) * az); }
  toString() { return this.x + ' ' + this.y + ' ' + this.z; }
  toConfigString() { return this.toString(); }
}
class Vec4 {
  constructor(x, y, z, w) {
    if (typeof x === 'string') { const p = x.trim().split(/\s+/); this.x = parseFloat(p[0]) || 0; this.y = parseFloat(p[1]) || 0; this.z = parseFloat(p[2]) || 0; this.w = parseFloat(p[3]) || 0; }
    else if (x instanceof Vec4) { this.x = x.x; this.y = x.y; this.z = x.z; this.w = x.w; }
    else if (x instanceof Vec3) { this.x = x.x; this.y = x.y; this.z = x.z; this.w = 0; }
    else if (x instanceof Vec2) { this.x = x.x; this.y = x.y; this.z = 0; this.w = 0; }
    else if (typeof x === 'number') { this.x = x; this.y = typeof y === 'number' ? y : x; this.z = typeof z === 'number' ? z : 0; this.w = typeof w === 'number' ? w : 0; }
    else { this.x = 0; this.y = 0; this.z = 0; this.w = 0; }
  }
  copy() { return new Vec4(this.x, this.y, this.z, this.w); }
  toString() { return this.x + ' ' + this.y + ' ' + this.z + ' ' + this.w; }
  toConfigString() { return this.toString(); }
}
class Mat3 {
  constructor(arg) {
    if (arg instanceof Mat3) this.m = arg.m.slice();
    else if (Array.isArray(arg) && arg.length === 9) this.m = arg.slice();
    else this.m = [1,0,0, 0,1,0, 0,0,1];
  }
  static identity() { return new Mat3(); }
  translation(v) { if (v instanceof Vec2) { this.m[6] = v.x; this.m[7] = v.y; return this; } return new Vec2(this.m[6], this.m[7]); }
  copy() { return new Mat3(this); }
}
class Mat4 {
  constructor(arg) {
    if (arg instanceof Mat4) this.m = arg.m.slice();
    else if (Array.isArray(arg) && arg.length === 16) this.m = arg.slice();
    else this.m = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  }
  static identity() { return new Mat4(); }
  static fromTranslation(v) { const r = new Mat4(); r.m[12] = v.x || 0; r.m[13] = v.y || 0; r.m[14] = v.z || 0; return r; }
  translation(v) {
    if (v instanceof Vec3) { this.m[12] = v.x; this.m[13] = v.y; this.m[14] = v.z; return this; }
    if (v instanceof Vec2) { this.m[12] = v.x; this.m[13] = v.y; this.m[14] = 0; return this; }
    return new Vec3(this.m[12], this.m[13], this.m[14]);
  }
  right() { return new Vec3(this.m[0], this.m[1], this.m[2]); }
  up() { return new Vec3(this.m[4], this.m[5], this.m[6]); }
  forward() { return new Vec3(this.m[8], this.m[9], this.m[10]); }
  copy() { return new Mat4(this); }
}
class MediaPlaybackEvent {
  static PLAYBACK_STOPPED = 0;
  static PLAYBACK_PLAYING = 1;
  static PLAYBACK_PAUSED = 2;
}
globalThis.Vec2 = Vec2; globalThis.Vec3 = Vec3; globalThis.Vec4 = Vec4;
globalThis.Mat3 = Mat3; globalThis.Mat4 = Mat4;
globalThis.MediaPlaybackEvent = MediaPlaybackEvent;
globalThis.shared = {};
"#;

const FALLBACK_WEMATH_JS: &str = r#"
'use strict';
export let deg2rad = Math.PI / 180;
export let rad2deg = 180 / Math.PI;
export function smoothStep(min, max, v) {
  let x = Math.max(0, Math.min(1, (v - min) / (max - min)));
  return x * x * (3 - 2 * x);
}
export function mix(a, b, v) { return a + (b - a) * v; }
"#;

const FALLBACK_WEVECTOR_JS: &str = r#"
'use strict';
import * as WEMath from 'WEMath';
export function angleVector2(angle) {
  angle = angle * WEMath.deg2rad;
  return new Vec2(Math.cos(angle), Math.sin(angle));
}
export function vectorAngle2(direction) {
  return Math.atan2(direction.y, direction.x) * WEMath.rad2deg;
}
"#;

const FALLBACK_WECOLOR_JS: &str = r#"
'use strict';
export function rgb2hsv(r) {
  var g = r.y, b = r.z; r = r.x;
  var max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min, h, s = (max === 0 ? 0 : d / max), v = max;
  switch (max) {
    case min: h = 0; break;
    case r: h = (g - b) + d * (g < b ? 6 : 0); h /= 6 * d; break;
    case g: h = (b - r) + d * 2; h /= 6 * d; break;
    case b: h = (r - g) + d * 4; h /= 6 * d; break;
  }
  return new Vec3(h, s, v);
}
export function hsv2rgb(h) {
  var r, g, b, i, f, p, q, t, s = h.y, v = h.z; h = h.x;
  i = Math.floor(h * 6); f = h * 6 - i; p = v * (1 - s); q = v * (1 - f * s); t = v * (1 - (1 - f) * s);
  switch (i % 6) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
  }
  return new Vec3(r, g, b);
}
export function normalizeColor(color) { return new Vec3(color.x / 255, color.y / 255, color.z / 255); }
export function expandColor(color) { return new Vec3(color.x * 255, color.y * 255, color.z * 255); }
"#;
