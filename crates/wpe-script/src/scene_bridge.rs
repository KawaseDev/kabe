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

use crate::timeline::ScriptTimeline;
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

    /// Present and free of NaN or infinity.
    pub fn is_usable(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Float(f) => f.is_finite(),
            Self::Vec2(v) => v.is_finite(),
            Self::Vec3(v) => v.is_finite(),
            Self::Vec4(v) => v.is_finite(),
            _ => true,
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
    /// Any other scripted layer property, named as in scene.json (`maxwidth`, `volume`, `brightness`, ...).
    LayerProp {
        layer_idx: usize,
        property: String,
    },
    /// Scripted property of the scene's `general` block.
    SceneProp(String),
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
            | Self::ParticleOverride { layer_idx: i, .. }
            | Self::LayerProp { layer_idx: i, .. } => Some(*i),
            Self::SceneProp(_) => None,
            Self::Custom { layer_idx, .. } => *layer_idx,
        }
    }

    /// What `thisObject` is for a script bound here: `(kind, index, sub index, property name)`.
    pub(crate) fn bound_object(&self) -> (&'static str, i32, i32, &str) {
        match self {
            Self::LayerVisible(_) => ("layer", 0, 0, "visible"),
            Self::LayerOrigin(_) => ("layer", 0, 0, "origin"),
            Self::LayerScale(_) => ("layer", 0, 0, "scale"),
            Self::LayerAngles(_) => ("layer", 0, 0, "angles"),
            Self::LayerAlpha(_) => ("layer", 0, 0, "alpha"),
            Self::LayerColor(_) => ("layer", 0, 0, "color"),
            Self::LayerText(_) => ("layer", 0, 0, "text"),
            Self::LayerParallaxDepth(_) => ("layer", 0, 0, "parallaxDepth"),
            Self::LayerProp { property, .. } => ("layer", 0, 0, property),
            Self::EffectVisible { effect_idx, .. } => ("effect", *effect_idx as i32, 0, "visible"),
            Self::ShaderUniform { effect_idx, pass_idx, uniform, .. } => {
                ("material", *effect_idx as i32, *pass_idx as i32, uniform)
            }
            Self::AnimLayerVisible { anim_idx, .. } => ("animation", *anim_idx as i32, 0, "visible"),
            Self::AnimLayerRate { anim_idx, .. } => ("animation", *anim_idx as i32, 0, "rate"),
            Self::AnimLayerBlend { anim_idx, .. } => ("animation", *anim_idx as i32, 0, "blend"),
            Self::ParticleOverride { property, .. } => ("particle", 0, 0, property),
            Self::SceneProp(property) => ("scene", 0, 0, property),
            Self::Custom { key, .. } => ("layer", 0, 0, key),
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
    /// A value in [`ScriptLayerState::props`] changed.
    pub const PROPS: u32 = 1 << 13;
    /// The layer got another parent or attachment.
    pub const PARENT: u32 = 1 << 14;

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
    pub pass_count: usize,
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
    /// Created by `playSingleAnimation`, gone when it ends.
    pub remove_at_end: bool,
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
            remove_at_end: false,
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
    /// `current_time` was set by a script since the renderer last looked.
    pub seek: bool,
}

impl Default for ScriptVideoState {
    fn default() -> Self {
        Self {
            playing: true,
            rate: 1.0,
            current_time: 0.0,
            duration: 0.0,
            loop_video: true,
            seek: false,
        }
    }
}

/// Kind of scene object behind a layer, decides which members scripts see on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScriptLayerKind {
    Image,
    Text,
    Particle,
    Sound,
    #[default]
    Group,
}

impl ScriptLayerKind {
    fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Text => "text",
            Self::Particle => "particle",
            Self::Sound => "sound",
            Self::Group => "group",
        }
    }
}

/// Puppet animation a script can start by name.
#[derive(Debug, Clone, Default)]
pub struct ScriptClip {
    pub id: i64,
    pub name: String,
    pub frame_count: f32,
    pub fps: f32,
    pub loop_mode: String,
}

/// Puppet attachment point: bone index and transform relative to that bone.
#[derive(Debug, Clone, Default)]
pub struct ScriptAttachment {
    pub name: String,
    pub bone: usize,
    pub local: Mat4,
}

#[derive(Debug, Clone)]
pub struct ScriptLayerState {
    pub id: i64,
    pub name: String,
    pub kind: ScriptLayerKind,
    pub parent_index: Option<usize>,
    /// Attachment of the parent set by `setParent`.
    pub parent_attachment: Option<usize>,
    pub visible: bool,
    pub alpha: f32,
    pub origin: Vec3,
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
    /// Everything without a field of its own, by scene.json name. The renderer fills in the initial values.
    pub props: AHashMap<String, ScriptValue>,
    pub timelines: Vec<ScriptTimeline>,
    pub clips: Vec<ScriptClip>,
    pub attachments: Vec<ScriptAttachment>,
    pub bone_parents: Vec<i32>,
    pub sort_order: i32,
    /// scene.json style description of a layer made by `createLayer`.
    pub create_config: Option<JsonValue>,
    /// Workshop item the creating script came from, its assets live in `workshop/<id>` folders.
    pub workshop_id: String,
    pub destroyed: bool,
    pub dirty: LayerDirtyFlags,
}

impl Default for ScriptLayerState {
    fn default() -> Self {
        Self {
            id: 0,
            name: String::new(),
            kind: ScriptLayerKind::default(),
            parent_index: None,
            parent_attachment: None,
            visible: true,
            alpha: 1.0,
            origin: Vec3::ZERO,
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
            props: AHashMap::new(),
            timelines: Vec::new(),
            clips: Vec::new(),
            attachments: Vec::new(),
            bone_parents: Vec::new(),
            sort_order: 0,
            create_config: None,
            workshop_id: String::new(),
            destroyed: false,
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
    /// Output resolution in pixels.
    pub screen_size: Vec2,
    pub cursor_world: Vec2,
    pub cursor_left_down: bool,
    pub user_properties: AHashMap<String, ScriptValue>,
    pub layers: Vec<ScriptLayerState>,
    /// scene.json objects by id, only filled when a script asks for initial configs.
    pub initial_configs: AHashMap<i64, JsonValue>,
    /// `general` and camera values by scene.json name, plus which of them scripts wrote since the last frame.
    pub scene_props: AHashMap<String, ScriptValue>,
    pub scene_props_dirty: bool,
    pub local_storage: AHashMap<String, String>,
    pub local_storage_dirty: bool,
    pub custom_values: AHashMap<String, ScriptValue>,
    /// Bit per audio resolution (16, 32, 64) a script registered buffers for.
    pub audio_resolutions: u32,
}

impl Default for ScriptSceneState {
    fn default() -> Self {
        Self {
            frametime: 1.0 / 60.0,
            runtime: 0.0,
            time_of_day: 0.5,
            canvas_size: Vec2::new(1920.0, 1080.0),
            screen_size: Vec2::new(1920.0, 1080.0),
            cursor_world: Vec2::ZERO,
            cursor_left_down: false,
            user_properties: AHashMap::new(),
            layers: Vec::new(),
            initial_configs: AHashMap::new(),
            scene_props: AHashMap::new(),
            scene_props_dirty: false,
            local_storage: AHashMap::new(),
            local_storage_dirty: false,
            custom_values: AHashMap::new(),
            audio_resolutions: 0,
        }
    }
}

impl ScriptLayerState {
    pub fn set_prop(&mut self, name: &str, val: ScriptValue) {
        match self.props.get_mut(name) {
            Some(old) if *old == val => return,
            Some(old) => *old = val,
            None => {
                self.props.insert(name.to_string(), val);
            }
        }
        self.dirty.insert(LayerDirtyFlags::PROPS);
    }
}

impl ScriptSceneState {
    fn set_scene_prop(&mut self, name: &str, val: ScriptValue) {
        if self.scene_props.get(name) != Some(&val) {
            self.scene_props.insert(name.to_string(), val);
            self.scene_props_dirty = true;
        }
    }

    pub fn set_user_properties(&mut self, props: &UserProperties) {
        self.user_properties.clear();
        for (k, v) in &props.values {
            self.user_properties
                .insert(k.clone(), ScriptValue::from_user_prop(v));
        }
    }

    pub fn find_layer_by_name(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name == name && !l.destroyed)
    }

    pub fn find_layer_by_id(&self, id: i64) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id && !l.destroyed)
    }

    /// Slots of all living layers in draw order. Slots never move, scripts address layers by position in this list.
    pub fn layer_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.layers.len()).filter(|&i| !self.layers[i].destroyed).collect();
        order.sort_by_key(|&i| self.layers[i].sort_order);
        order
    }

    /// Move a layer to `index` in the draw order.
    pub fn sort_layer(&mut self, slot: usize, index: usize) {
        let mut order = self.layer_order();
        order.retain(|&i| i != slot);
        order.insert(index.min(order.len()), slot);
        for (position, &i) in order.iter().enumerate() {
            let layer = &mut self.layers[i];
            if layer.sort_order != position as i32 {
                layer.sort_order = position as i32;
                layer.dirty.insert(LayerDirtyFlags::ORDER);
            }
        }
    }

    /// Timeline by animation or property name. `effect` limits the search to one effect, `None` to the layer's own
    /// properties, and children of a group resolve to the animation that drives them.
    fn find_timeline(&self, layer: usize, effect: Option<usize>, name: &str) -> Option<usize> {
        let timelines = &self.layers.get(layer)?.timelines;
        let found = timelines
            .iter()
            .position(|t| t.key.effect == effect && t.name == name && !name.is_empty())
            .or_else(|| timelines.iter().position(|t| t.key.effect == effect && t.key.property == name))?;
        Some(timelines[found].owner)
    }

    /// World transform of a bone, or of the layer itself when there is no such bone.
    fn bone_world(&self, layer: usize, bone: i32) -> Mat4 {
        let Some(l) = self.layers.get(layer) else {
            return Mat4::IDENTITY;
        };
        match usize::try_from(bone).ok().and_then(|b| l.bone_world_matrices.get(b)) {
            Some(m) => l.transform_matrix * *m,
            None => l.transform_matrix,
        }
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
            ScriptTarget::LayerProp { layer_idx, property } => self
                .layers
                .get(*layer_idx)
                .and_then(|l| l.props.get(property))
                .cloned()
                .unwrap_or(ScriptValue::Null),
            ScriptTarget::SceneProp(property) => {
                self.scene_props.get(property).cloned().unwrap_or(ScriptValue::Null)
            }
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
            ScriptTarget::LayerProp { layer_idx, property } => {
                if let Some(l) = self.layers.get_mut(*layer_idx) {
                    l.set_prop(property, val);
                }
            }
            ScriptTarget::SceneProp(property) => {
                self.set_scene_prop(property, val);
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
            for (i, t) in layer.timelines.iter_mut().enumerate() {
                if t.owner == i {
                    t.advance(dt);
                }
            }
            for i in 0..layer.timelines.len() {
                let owner = layer.timelines[i].owner;
                if owner != i && layer.timelines[owner].moved {
                    layer.timelines[i].frame = layer.timelines[owner].frame;
                    layer.timelines[i].moved = true;
                }
            }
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
                        anim.visible &= !anim.remove_at_end;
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
        ctx.eval::<(), _>(FALLBACK_SCRIPT_PROPERTIES_JS)
            .map_err(|e| anyhow::anyhow!("eval fallback createScriptProperties failed: {e}"))?;
    }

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

    // Patch standard WE helpers that may be absent from older on-disk JS module files.
    ctx.eval::<(), _>(MODULE_EXTENSIONS_PATCH_JS)
        .map_err(|e| anyhow::anyhow!("patch WEMath/WEVector extensions failed: {e}"))?;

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
            Function::new(ctx.clone(), move |config: String, workshop_id: String| -> i32 {
                let Ok(config) = serde_json::from_str::<JsonValue>(&config) else {
                    return -1;
                };
                let kind = ["image", "text", "particle", "sound"]
                    .into_iter()
                    .find(|k| config.get(k).is_some_and(|v| !v.is_null()));
                let kind = match kind {
                    Some("image") => ScriptLayerKind::Image,
                    Some("text") => ScriptLayerKind::Text,
                    Some("particle") => ScriptLayerKind::Particle,
                    Some("sound") => ScriptLayerKind::Sound,
                    _ => ScriptLayerKind::Group,
                };
                let mut s = st.borrow_mut();
                let slot = s.layers.len();
                let id = s.layers.iter().map(|l| l.id).max().unwrap_or(0) + 1;
                let field = |name: &str| match config.get(name) {
                    Some(JsonValue::Object(o)) => o.get("value").map(ScriptValue::from_json),
                    other => other.map(ScriptValue::from_json),
                };
                let layer = ScriptLayerState {
                    id,
                    name: field("name").map(|v| v.as_string()).unwrap_or_default(),
                    kind,
                    visible: field("visible").is_none_or(|v| v.as_bool()),
                    alpha: field("alpha").map_or(1.0, |v| v.as_f32()),
                    origin: field("origin").map_or(Vec3::ZERO, |v| v.as_vec3()),
                    scale: field("scale").map_or(Vec3::ONE, |v| v.as_vec3()),
                    angles: field("angles").map_or(Vec3::ZERO, |v| v.as_vec3()),
                    size: field("size").map_or(Vec2::ZERO, |v| v.as_vec2()),
                    color: field("color").map_or(Vec3::ONE, |v| v.as_vec3()),
                    text: field("text").map(|v| v.as_string()).unwrap_or_default(),
                    parallax_depth: field("parallaxDepth").map_or(Vec2::ONE, |v| v.as_vec2()),
                    parent_index: config
                        .get("parent")
                        .and_then(|p| p.as_i64())
                        .and_then(|p| s.find_layer_by_id(p)),
                    sort_order: s.layers.iter().map(|l| l.sort_order).max().unwrap_or(-1) + 1,
                    create_config: Some(config.clone()),
                    workshop_id,
                    ..Default::default()
                };
                s.layers.push(layer);
                slot as i32
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "destroyLayer",
            Function::new(ctx.clone(), move |slot: i32| -> bool {
                match st.borrow_mut().layers.get_mut(slot as usize) {
                    Some(l) if !l.destroyed => {
                        l.destroyed = true;
                        l.visible = false;
                        l.dirty.insert(LayerDirtyFlags::VISIBLE);
                        true
                    }
                    _ => false,
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "sortLayer",
            Function::new(ctx.clone(), move |slot: i32, index: i32| -> bool {
                let mut s = st.borrow_mut();
                let alive = s.layers.get(slot as usize).is_some_and(|l| !l.destroyed);
                if alive {
                    s.sort_layer(slot as usize, index.max(0) as usize);
                }
                alive
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "layerOrder",
            Function::new(ctx.clone(), move || -> Vec<i32> {
                st.borrow().layer_order().into_iter().map(|i| i as i32).collect()
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "layerAt",
            Function::new(ctx.clone(), move |index: i32| -> i32 {
                let order = st.borrow().layer_order();
                usize::try_from(index).ok().and_then(|i| order.get(i)).map_or(-1, |&i| i as i32)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getInitialConfig",
            Function::new(ctx.clone(), move |slot: i32| -> String {
                let s = st.borrow();
                let Some(l) = s.layers.get(slot as usize) else {
                    return "null".into();
                };
                let config = s.initial_configs.get(&l.id).or(l.create_config.as_ref());
                config.unwrap_or(&JsonValue::Null).to_string()
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setParent",
            Function::new(ctx.clone(), move |slot: i32, parent: i32, attachment: i32, keep_in_place: bool| {
                let mut s = st.borrow_mut();
                let parent = usize::try_from(parent).ok().filter(|p| *p < s.layers.len());
                // refuse cycles, the scene graph is evaluated parents first
                let mut up = parent;
                while let Some(p) = up {
                    if p as i32 == slot {
                        return;
                    }
                    up = s.layers[p].parent_index;
                }
                let attachment = usize::try_from(attachment).ok();
                let parent_world = match (parent, attachment) {
                    (Some(p), Some(a)) => match s.layers[p].attachments.get(a) {
                        Some(att) => s.bone_world(p, att.bone as i32) * att.local,
                        None => s.layers[p].transform_matrix,
                    },
                    (Some(p), None) => s.layers[p].transform_matrix,
                    (None, _) => Mat4::IDENTITY,
                };
                let Some(l) = s.layers.get_mut(slot as usize) else {
                    return;
                };
                l.parent_index = parent;
                l.parent_attachment = attachment;
                l.dirty.insert(LayerDirtyFlags::PARENT);
                if keep_in_place && attachment.is_some() {
                    l.origin = Vec3::ZERO;
                    l.angles = Vec3::ZERO;
                } else if keep_in_place {
                    let (scale, rotation, origin) =
                        (parent_world.inverse() * l.transform_matrix).to_scale_rotation_translation();
                    let (z, y, x) = rotation.to_euler(glam::EulerRot::ZYX);
                    l.origin = origin;
                    l.scale = scale;
                    l.angles = Vec3::new(x, y, z);
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "rotateObjectSpace",
            Function::new(ctx.clone(), move |slot: i32, x: f64, y: f64, z: f64| {
                if let Some(l) = st.borrow_mut().layers.get_mut(slot as usize) {
                    let order = glam::EulerRot::ZYX;
                    let current = glam::Quat::from_euler(order, l.angles.z, l.angles.y, l.angles.x);
                    let turn = glam::Quat::from_euler(order, z as f32, y as f32, x as f32);
                    let (z, y, x) = (current * turn).to_euler(order);
                    l.angles = Vec3::new(x, y, z);
                    l.dirty.insert(LayerDirtyFlags::TRANSFORM);
                }
            })?,
        )?;
    }

    // --- Property timelines ---
    {
        let st = state.clone();
        wpe.set(
            "findTimeline",
            // effect: index, -1 for the layer's own properties, -2 for all of them
            Function::new(ctx.clone(), move |slot: i32, effect: i32, name: String| -> i32 {
                let s = st.borrow();
                let slot = slot as usize;
                let own = usize::try_from(effect).ok();
                let mut found = s.find_timeline(slot, own, &name);
                if found.is_none() && effect < 0 {
                    let effects = s.layers.get(slot).map_or(0, |l| l.effects.len());
                    found = (0..effects).find_map(|e| s.find_timeline(slot, Some(e), &name));
                }
                found.map_or(-1, |i| i as i32)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getTimelineProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, slot: i32, idx: i32, prop: String| -> rquickjs::Result<JsValue<'js>> {
                    let s = st.borrow();
                    let Some(t) = s.layers.get(slot as usize).and_then(|l| l.timelines.get(idx as usize)) else {
                        return Ok(JsValue::new_undefined(ctx));
                    };
                    Ok(match prop.as_str() {
                        "name" => rquickjs::String::from_str(ctx, &t.name)?.into_value(),
                        "fps" => JsValue::new_float(ctx, t.fps as f64),
                        "frameCount" => JsValue::new_float(ctx, t.frame_count as f64),
                        "rate" => JsValue::new_float(ctx, t.rate as f64),
                        "frame" => JsValue::new_float(ctx, t.frame as f64),
                        "playing" => JsValue::new_bool(ctx, t.playing),
                        _ => JsValue::new_undefined(ctx),
                    })
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "timelineControl",
            Function::new(ctx.clone(), move |slot: i32, idx: i32, cmd: String, value: f64| {
                let mut s = st.borrow_mut();
                let Some(t) = s.layers.get_mut(slot as usize).and_then(|l| l.timelines.get_mut(idx as usize)) else {
                    return;
                };
                match cmd.as_str() {
                    "play" => t.play(),
                    "pause" => t.playing = false,
                    "stop" => t.stop(),
                    "rate" if value.is_finite() => t.rate = value as f32,
                    "frame" if value.is_finite() => t.set_frame(value as f32),
                    _ => {}
                }
            })?,
        )?;
    }

    // --- Scene properties ---
    {
        let st = state.clone();
        wpe.set(
            "getSceneProp",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, name: String| -> rquickjs::Result<JsValue<'js>> {
                prop_to_js(&ctx, st.borrow().scene_props.get(&name))
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setSceneProp",
            Function::new(ctx.clone(), move |name: String, val: JsValue<'js>| {
                let val = js_to_script_value(&val);
                if val.is_usable() {
                    st.borrow_mut().set_scene_prop(&name, val);
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "audioRegistered",
            Function::new(ctx.clone(), move |bands: u32| {
                st.borrow_mut().audio_resolutions |= bands;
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
                        "kind" => Ok(rquickjs::String::from_str(ctx, l.kind.name())?.into_value()),
                        "sortorder" => Ok(JsValue::new_int(ctx, l.sort_order)),
                        "hasTextureAnimation" => Ok(JsValue::new_bool(ctx, l.tex_anim.is_some())),
                        "hasVideo" => Ok(JsValue::new_bool(ctx, l.video.is_some())),
                        "parentIndex" => Ok(JsValue::new_int(
                            ctx,
                            l.parent_index.map(|p| p as i32).unwrap_or(-1),
                        )),
                        "visible" => Ok(JsValue::new_bool(ctx, l.visible)),
                        "alpha" => Ok(JsValue::new_float(ctx, l.alpha as f64)),
                        "origin" => vec3_to_js_array(&ctx, l.origin),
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
                        _ => prop_to_js(&ctx, l.props.get(&prop)),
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
                    let sv = if prop == "text" { js_to_text(&val) } else { js_to_script_value(&val) };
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
                        "sortorder" => {
                            l.sort_order = sv.as_f32() as i32;
                            l.dirty.insert(LayerDirtyFlags::ORDER);
                        }
                        "name" => {
                            l.name = sv.as_string();
                        }
                        _ if sv.is_usable() => l.set_prop(&prop, sv),
                        _ => {}
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getParticleProp",
            Function::new(
                ctx.clone(),
                move |ctx: Ctx<'js>, slot: i32, prop: String| -> rquickjs::Result<JsValue<'js>> {
                    let s = st.borrow();
                    match s.layers.get(slot as usize).and_then(|l| l.particle_overrides.get(&prop)) {
                        Some(v) => script_value_to_js(&ctx, v),
                        None if prop == "colorn" => script_value_to_js(&ctx, &ScriptValue::Vec3(Vec3::ONE)),
                        None => Ok(JsValue::new_float(ctx, 1.0)),
                    }
                },
            )?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "setParticleProp",
            Function::new(ctx.clone(), move |slot: i32, prop: String, val: JsValue<'js>| {
                let val = js_to_script_value(&val);
                let mut s = st.borrow_mut();
                if let Some(l) = s.layers.get_mut(slot as usize).filter(|_| val.is_usable()) {
                    l.particle_overrides.insert(prop, val);
                    l.dirty.insert(LayerDirtyFlags::PARTICLE_OVERRIDE);
                }
            })?,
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
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, slot: i32, bone: i32| -> rquickjs::Result<JsValue<'js>> {
                mat4_to_js_array(&ctx, st.borrow().bone_world(slot as usize, bone))
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getBoneParentIndex",
            Function::new(ctx.clone(), move |slot: i32, bone: i32| -> i32 {
                let s = st.borrow();
                let parents = s.layers.get(slot as usize).map(|l| l.bone_parents.as_slice()).unwrap_or_default();
                usize::try_from(bone).ok().and_then(|b| parents.get(b)).copied().unwrap_or(-1)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getAttachmentIndex",
            Function::new(ctx.clone(), move |slot: i32, name: String| -> i32 {
                let s = st.borrow();
                let list = s.layers.get(slot as usize).map(|l| l.attachments.as_slice()).unwrap_or_default();
                list.iter()
                    .position(|a| a.name == name)
                    .or_else(|| name.parse().ok().filter(|i| *i < list.len()))
                    .map_or(-1, |i| i as i32)
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "getAttachmentMatrix",
            Function::new(ctx.clone(), move |ctx: Ctx<'js>, slot: i32, idx: i32| -> rquickjs::Result<JsValue<'js>> {
                let s = st.borrow();
                let slot = slot as usize;
                let attachment = usize::try_from(idx).ok().and_then(|i| s.layers.get(slot)?.attachments.get(i));
                let world = match attachment {
                    Some(a) => s.bone_world(slot, a.bone as i32) * a.local,
                    None => s.bone_world(slot, -1),
                };
                mat4_to_js_array(&ctx, world)
            })?,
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
                        "passCount" => Ok(JsValue::new_int(ctx, e.pass_count as i32)),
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
                        "additive" => Ok(JsValue::new_bool(ctx, a.additive)),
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
                        "additive" => a.additive = sv.as_bool(),
                        "name" => a.name = sv.as_string(),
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
                            // a finished single shot animation starts over
                            if a.ended_triggered {
                                a.frame = if a.rate < 0.0 { a.frame_count } else { 0.0 };
                            }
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

    {
        let st = state.clone();
        wpe.set(
            "createAnimLayer",
            Function::new(ctx.clone(), move |slot: i32, animation: String, once: bool| -> i32 {
                let mut s = st.borrow_mut();
                let Some(l) = s.layers.get_mut(slot as usize) else {
                    return -1;
                };
                let Some(clip) = l.clips.iter().find(|c| c.name == animation || c.id.to_string() == animation) else {
                    return -1;
                };
                let layer = ScriptAnimLayerState {
                    name: clip.name.clone(),
                    animation_id: clip.id,
                    frame_count: clip.frame_count,
                    fps: clip.fps,
                    additive: false,
                    loop_mode: if once { "single".into() } else { clip.loop_mode.clone() },
                    remove_at_end: once,
                    ..Default::default()
                };
                // reuse the slot of a single shot that already ended, indices of live layers have to stay
                let free = l.anim_layers.iter().position(|a| a.remove_at_end && a.ended_triggered && !a.visible);
                l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                match free {
                    Some(i) => {
                        l.anim_layers[i] = layer;
                        i as i32
                    }
                    None => {
                        l.anim_layers.push(layer);
                        l.anim_layers.len() as i32 - 1
                    }
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "destroyAnimLayer",
            Function::new(ctx.clone(), move |slot: i32, idx: i32| -> bool {
                let mut s = st.borrow_mut();
                let Some(l) = s.layers.get_mut(slot as usize) else {
                    return false;
                };
                let Some(a) = l.anim_layers.get_mut(idx as usize) else {
                    return false;
                };
                a.visible = false;
                a.playing = false;
                a.ended_triggered = true;
                a.remove_at_end = true;
                a.name.clear();
                l.dirty.insert(LayerDirtyFlags::ANIM_LAYERS);
                true
            })?,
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
                    "join" => {
                        t.playing = true;
                        t.rate = 1.0;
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
                                v.seek = true;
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
                        v.seek = true;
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
                let mut s = st.borrow_mut();
                if s.local_storage.get(&key) != Some(&val) {
                    s.local_storage.insert(key, val);
                    s.local_storage_dirty = true;
                }
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "storageRemove",
            Function::new(ctx.clone(), move |key: String| -> bool {
                let mut s = st.borrow_mut();
                let removed = s.local_storage.remove(&key).is_some();
                s.local_storage_dirty |= removed;
                removed
            })?,
        )?;
    }
    {
        let st = state.clone();
        wpe.set(
            "storageClear",
            Function::new(ctx.clone(), move |prefix: String| -> bool {
                let mut s = st.borrow_mut();
                s.local_storage.retain(|k, _| !k.starts_with(&prefix));
                s.local_storage_dirty = true;
                true
            })?,
        )?;
    }

    wpe.set(
        "testClock",
        Function::new(ctx.clone(), || std::env::var("WPE_FAKE_CLOCK").unwrap_or_default())?,
    )?;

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

/// Vectors travel as arrays, the accessors in bridge.js wrap them.
fn prop_to_js<'js>(ctx: &Ctx<'js>, val: Option<&ScriptValue>) -> rquickjs::Result<JsValue<'js>> {
    match val {
        Some(ScriptValue::Vec2(v)) => vec2_to_js_array(ctx, *v),
        Some(ScriptValue::Vec3(v)) => vec3_to_js_array(ctx, *v),
        Some(v) => script_value_to_js(ctx, v),
        None => Ok(JsValue::new_undefined(ctx.clone())),
    }
}

/// Text layers show whatever `String(value)` gives in JS.
pub(crate) fn js_to_text<'js>(val: &JsValue<'js>) -> ScriptValue {
    if val.is_undefined() || val.is_null() {
        return ScriptValue::Null;
    }
    match val.get::<rquickjs::Coerced<String>>() {
        Ok(text) => ScriptValue::String(text.0),
        Err(_) => ScriptValue::Null,
    }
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

const FALLBACK_SCRIPT_PROPERTIES_JS: &str = r#"
(function() {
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
})();
"#;

const BRIDGE_RUNTIME_JS: &str = include_str!("bridge.js");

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

const MODULE_EXTENSIONS_PATCH_JS: &str = r#"
(function() {
  const wm = globalThis.__wpe_modules && globalThis.__wpe_modules.WEMath;
  if (wm) {
    if (typeof wm.fract !== 'function') wm.fract = function(x) { return x - Math.floor(x); };
    if (typeof wm.mod !== 'function') wm.mod = function(x, y) { return y !== 0 ? ((x % y) + y) % y : 0; };
    if (typeof wm.step !== 'function') wm.step = function(edge, x) { return x < edge ? 0.0 : 1.0; };
  }
  const wv = globalThis.__wpe_modules && globalThis.__wpe_modules.WEVector;
  if (wv) {
    if (typeof wv.angleVector3 !== 'function') {
      wv.angleVector3 = function(angles) {
        const pitch = ((angles && angles.x) || 0) * (Math.PI / 180.0);
        const yaw = ((angles && angles.y) || 0) * (Math.PI / 180.0);
        const cp = Math.cos(pitch);
        return new Vec3(cp * Math.cos(yaw), Math.sin(pitch), cp * Math.sin(yaw));
      };
    }
    if (typeof wv.vectorAngle3 !== 'function') {
      wv.vectorAngle3 = function(v) {
        const vx = (v && v.x) || 0;
        const vy = (v && v.y) || 0;
        const vz = (v && v.z) || 0;
        const horiz = Math.hypot(vx, vz);
        return new Vec3(
          Math.atan2(vy, horiz) * (180.0 / Math.PI),
          Math.atan2(vz, vx) * (180.0 / Math.PI),
          0
        );
      };
    }
  }
})();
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
export function fract(x) { return x - Math.floor(x); }
export function mod(x, y) { return y !== 0 ? ((x % y) + y) % y : 0; }
export function step(edge, x) { return x < edge ? 0.0 : 1.0; }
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
export function angleVector3(angles) {
  const pitch = ((angles && angles.x) || 0) * WEMath.deg2rad;
  const yaw = ((angles && angles.y) || 0) * WEMath.deg2rad;
  const cp = Math.cos(pitch);
  return new Vec3(cp * Math.cos(yaw), Math.sin(pitch), cp * Math.sin(yaw));
}
export function vectorAngle3(v) {
  const vx = (v && v.x) || 0;
  const vy = (v && v.y) || 0;
  const vz = (v && v.z) || 0;
  const horiz = Math.hypot(vx, vz);
  return new Vec3(
    Math.atan2(vy, horiz) * WEMath.rad2deg,
    Math.atan2(vz, vx) * WEMath.rad2deg,
    0
  );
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
