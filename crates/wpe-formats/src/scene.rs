use ahash::AHashMap;
use anyhow::{Context, Result};
use glam::{Vec2, Vec3, Vec4};
use serde_json::{Map, Value};
use wpe_core::{UserPropValue, UserProperties, parse_vec2, parse_vec3, parse_vec4, sanitize_jsonc};

/// User-property binding on a dynamic Wallpaper Engine scene/material value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserBinding {
    pub name: String,
    pub condition: Option<String>,
}

/// SceneScript binding on a dynamic Wallpaper Engine value.
#[derive(Debug, Clone)]
pub struct ScriptBinding {
    pub source: String,
    pub properties: Map<String, Value>,
}

/// Typed shader uniform constant value (float, vec2, vec3, vec4, or int).
#[derive(Debug, Clone, PartialEq)]
pub enum ShaderValue {
    Float(f32),
    Vec2(Vec2),
    Vec3(Vec3),
    Vec4(Vec4),
    Int(i32),
}

impl ShaderValue {
    pub fn as_f32(&self) -> f32 {
        match *self {
            Self::Float(v) => v,
            Self::Int(v) => v as f32,
            Self::Vec2(v) => v.x,
            Self::Vec3(v) => v.x,
            Self::Vec4(v) => v.x,
        }
    }

    pub fn as_vec2(&self) -> Vec2 {
        match *self {
            Self::Vec2(v) => v,
            Self::Vec3(v) => v.truncate(),
            Self::Vec4(v) => Vec2::new(v.x, v.y),
            Self::Float(v) => Vec2::splat(v),
            Self::Int(v) => Vec2::splat(v as f32),
        }
    }

    pub fn as_vec3(&self) -> Vec3 {
        match *self {
            Self::Vec3(v) => v,
            Self::Vec4(v) => v.truncate(),
            Self::Vec2(v) => v.extend(0.0),
            Self::Float(v) => Vec3::splat(v),
            Self::Int(v) => Vec3::splat(v as f32),
        }
    }

    pub fn as_vec4(&self) -> Vec4 {
        match *self {
            Self::Vec4(v) => v,
            Self::Vec3(v) => v.extend(1.0),
            Self::Vec2(v) => Vec4::new(v.x, v.y, 0.0, 1.0),
            Self::Float(v) => Vec4::splat(v),
            Self::Int(v) => Vec4::splat(v as f32),
        }
    }
}

/// Trait for parsing Wallpaper Engine JSON values and `UserPropValue` into strongly-typed Rust values.
pub trait FromWeValue: Sized + Clone {
    fn from_json_value(v: &Value, fallback: Self) -> Self;
    fn from_user_prop(v: &UserPropValue, fallback: Self) -> Self;

    /// Optional override for resolving a `UserBinding` (used by `bool` for condition matching).
    fn resolve_user_binding(binding: &UserBinding, props: &UserProperties, default: &Self) -> Self {
        if let Some(cond) = binding.condition.as_deref()
            && !cond.is_empty()
            && !props.matches_condition(&binding.name, Some(cond))
        {
            return default.clone();
        }
        match props.get(&binding.name) {
            Some(pv) => Self::from_user_prop(pv, default.clone()),
            None => default.clone(),
        }
    }
}

impl FromWeValue for bool {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(b) = v.as_bool() {
            b
        } else if let Some(n) = v.as_i64() {
            n != 0
        } else if let Some(f) = v.as_f64() {
            f != 0.0
        } else if let Some(s) = v.as_str() {
            match s.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" => true,
                "0" | "false" | "no" => false,
                _ => fallback,
            }
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_bool()
    }

    fn resolve_user_binding(binding: &UserBinding, props: &UserProperties, default: &Self) -> Self {
        if let Some(cond) = binding.condition.as_deref()
            && !cond.is_empty()
        {
            return props.matches_condition(&binding.name, Some(cond));
        }
        match props.get(&binding.name) {
            Some(pv) => pv.as_bool(),
            None => *default,
        }
    }
}

impl FromWeValue for f32 {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(f) = v.as_f64() {
            f as f32
        } else if let Some(i) = v.as_i64() {
            i as f32
        } else if let Some(b) = v.as_bool() {
            if b { 1.0 } else { 0.0 }
        } else if let Some(s) = v.as_str() {
            s.trim().parse::<f32>().unwrap_or(fallback)
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_f32()
    }
}

impl FromWeValue for i32 {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(i) = v.as_i64() {
            i as i32
        } else if let Some(f) = v.as_f64() {
            f as i32
        } else if let Some(b) = v.as_bool() {
            if b { 1 } else { 0 }
        } else if let Some(s) = v.as_str() {
            s.trim()
                .parse::<i32>()
                .unwrap_or_else(|_| s.trim().parse::<f32>().map(|f| f as i32).unwrap_or(fallback))
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_i32()
    }
}

impl FromWeValue for Vec2 {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(s) = v.as_str() {
            parse_vec2(s, fallback)
        } else if let Some(f) = v.as_f64() {
            Vec2::splat(f as f32)
        } else if let Some(arr) = v.as_array() {
            let x = arr.first().and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.x);
            let y = arr.get(1).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.y);
            Vec2::new(x, y)
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_vec2()
    }
}

impl FromWeValue for Vec3 {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(s) = v.as_str() {
            parse_vec3(s, fallback)
        } else if let Some(f) = v.as_f64() {
            Vec3::splat(f as f32)
        } else if let Some(arr) = v.as_array() {
            let x = arr.first().and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.x);
            let y = arr.get(1).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.y);
            let z = arr.get(2).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.z);
            Vec3::new(x, y, z)
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_vec3()
    }
}

impl FromWeValue for Vec4 {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(s) = v.as_str() {
            parse_vec4(s, fallback)
        } else if let Some(f) = v.as_f64() {
            Vec4::splat(f as f32)
        } else if let Some(arr) = v.as_array() {
            let x = arr.first().and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.x);
            let y = arr.get(1).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.y);
            let z = arr.get(2).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.z);
            let w = arr.get(3).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(fallback.w);
            Vec4::new(x, y, z, w)
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        match v {
            UserPropValue::String(s) => parse_vec4(s, Vec4::ONE),
            UserPropValue::Color(c) => c.extend(1.0),
            UserPropValue::Float(f) => Vec4::splat(*f),
            UserPropValue::Int(i) => Vec4::splat(*i as f32),
            UserPropValue::Bool(b) => Vec4::splat(if *b { 1.0 } else { 0.0 }),
        }
    }
}

impl FromWeValue for String {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(s) = v.as_str() {
            s.to_string()
        } else if let Some(b) = v.as_bool() {
            if b { "true".into() } else { "false".into() }
        } else if let Some(i) = v.as_i64() {
            i.to_string()
        } else if let Some(f) = v.as_f64() {
            f.to_string()
        } else {
            fallback
        }
    }

    fn from_user_prop(v: &UserPropValue, _fallback: Self) -> Self {
        v.as_string()
    }
}

impl FromWeValue for ShaderValue {
    fn from_json_value(v: &Value, fallback: Self) -> Self {
        if let Some(f) = v.as_f64() {
            return Self::Float(f as f32);
        }
        if let Some(b) = v.as_bool() {
            return Self::Float(if b { 1.0 } else { 0.0 });
        }
        if let Some(s) = v.as_str() {
            let parts: Vec<f32> = s
                .split(|c: char| c.is_ascii_whitespace() || c == ',')
                .filter(|p| !p.is_empty())
                .filter_map(|p| p.parse::<f32>().ok())
                .collect();
            return match parts.len() {
                1 => Self::Float(parts[0]),
                2 => Self::Vec2(Vec2::new(parts[0], parts[1])),
                3 => Self::Vec3(Vec3::new(parts[0], parts[1], parts[2])),
                4.. => Self::Vec4(Vec4::new(parts[0], parts[1], parts[2], parts[3])),
                _ => fallback,
            };
        }
        if let Some(arr) = v.as_array() {
            let parts: Vec<f32> = arr
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            return match parts.len() {
                1 => Self::Float(parts[0]),
                2 => Self::Vec2(Vec2::new(parts[0], parts[1])),
                3 => Self::Vec3(Vec3::new(parts[0], parts[1], parts[2])),
                4.. => Self::Vec4(Vec4::new(parts[0], parts[1], parts[2], parts[3])),
                _ => fallback,
            };
        }
        fallback
    }

    fn from_user_prop(v: &UserPropValue, fallback: Self) -> Self {
        match v {
            UserPropValue::Float(f) => Self::Float(*f),
            UserPropValue::Int(i) => Self::Int(*i as i32),
            UserPropValue::Bool(b) => Self::Float(if *b { 1.0 } else { 0.0 }),
            UserPropValue::Color(c) => Self::Vec3(*c),
            UserPropValue::String(s) => Self::from_json_value(&Value::String(s.clone()), fallback),
        }
    }
}

/// Optional cubic Bezier tangent handle offset relative to a keyframe's `(frame, value)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BezierHandle {
    pub enabled: bool,
    pub x: f32,
    pub y: f32,
}

/// A single keyframe on a Wallpaper Engine property timeline animation channel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimelineKeyframe {
    pub frame: f32,
    pub value: f32,
    pub front: BezierHandle,
    pub back: BezierHandle,
}

/// Property timeline keyframe animation (`"animation": { "c0": [...], "options": { "fps", "length", "mode", "wraploop" } }`).
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineAnim {
    pub fps: f32,
    pub length: f32,
    pub mode: String,
    pub wrap_loop: bool,
    pub relative: bool,
    /// Name scripts find the animation by.
    pub name: String,
    pub start_paused: bool,
    /// Property whose animation drives this one when both are in a group.
    pub parent: Option<String>,
    pub channels: Vec<Vec<TimelineKeyframe>>,
}

#[inline]
fn cubic_bezier(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let inv = 1.0 - u;
    let inv2 = inv * inv;
    let u2 = u * u;
    inv2 * inv * p0 + 3.0 * inv2 * u * p1 + 3.0 * inv * u2 * p2 + u2 * u * p3
}

#[inline]
fn cubic_bezier_deriv(p0: f32, p1: f32, p2: f32, p3: f32, u: f32) -> f32 {
    let inv = 1.0 - u;
    3.0 * inv * inv * (p1 - p0) + 6.0 * inv * u * (p2 - p1) + 3.0 * u * u * (p3 - p2)
}

fn interpolate_timeline_segment(k0: TimelineKeyframe, k1: TimelineKeyframe, frame: f32) -> f32 {
    let span = k1.frame - k0.frame;
    if span <= 1e-6 {
        return k1.value;
    }
    let t_lin = ((frame - k0.frame) / span).clamp(0.0, 1.0);
    if !k0.front.enabled && !k1.back.enabled {
        return k0.value + (k1.value - k0.value) * t_lin;
    }

    let p0x = k0.frame;
    let p0y = k0.value;
    let p3x = k1.frame;
    let p3y = k1.value;
    let p1x = if k0.front.enabled {
        (p0x + k0.front.x).clamp(p0x, p3x)
    } else {
        p0x + span / 3.0
    };
    let p1y = if k0.front.enabled {
        p0y + k0.front.y
    } else {
        p0y + (p3y - p0y) / 3.0
    };
    let p2x = if k1.back.enabled {
        (p3x + k1.back.x).clamp(p0x, p3x)
    } else {
        p3x - span / 3.0
    };
    let p2y = if k1.back.enabled {
        p3y + k1.back.y
    } else {
        p3y - (p3y - p0y) / 3.0
    };

    // Solve `Bx(u) = frame` using safeguarded Newton-Raphson + bisection.
    let mut lo = 0.0f32;
    let mut hi = 1.0f32;
    let mut u = t_lin;
    for _ in 0..8 {
        let bx = cubic_bezier(p0x, p1x, p2x, p3x, u);
        let err = bx - frame;
        if err.abs() <= 1e-5 * span.max(1.0) {
            break;
        }
        if err < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let dbx = cubic_bezier_deriv(p0x, p1x, p2x, p3x, u);
        let next = if dbx.abs() > 1e-6 {
            u - err / dbx
        } else {
            0.5 * (lo + hi)
        };
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    cubic_bezier(p0y, p1y, p2y, p3y, u)
}

impl TimelineAnim {
    /// Sample animation channel `ch` (`0 = c0`, `1 = c1`, `2 = c2`, `3 = c3`) at `time_sec`.
    /// Supports `"loop"`, `"mirror"`, and `"single"` wrapping modes, optional `wraploop`,
    /// and cubic Bezier tangent handles with linear fallback.
    pub fn sample_channel(&self, ch: usize, time_sec: f32) -> Option<f32> {
        let kfs = self.channels.get(ch)?;
        if kfs.is_empty() {
            return None;
        }
        if kfs.len() == 1 {
            return Some(kfs[0].value);
        }

        let fps = if self.fps.is_finite() && self.fps > 0.0 {
            self.fps
        } else {
            30.0
        };
        let last_kf_frame = kfs.last().map(|k| k.frame).unwrap_or(0.0);
        let length = if self.length.is_finite() && self.length > 0.0 {
            self.length
        } else {
            last_kf_frame.max(0.0)
        };

        let raw_frame = if time_sec.is_finite() {
            time_sec.max(0.0) * fps
        } else {
            0.0
        };

        let frame = match self.mode.trim().to_ascii_lowercase().as_str() {
            "single" => {
                if length > 0.0 {
                    raw_frame.min(length)
                } else {
                    raw_frame
                }
            }
            "mirror" => {
                if length > 0.0 {
                    let period = length * 2.0;
                    let m = raw_frame.rem_euclid(period);
                    if m <= length { m } else { period - m }
                } else {
                    0.0
                }
            }
            _ => {
                // "loop" (default)
                if length > 0.0 {
                    raw_frame.rem_euclid(length)
                } else {
                    0.0
                }
            }
        };

        let first = kfs[0];
        let last = kfs[kfs.len() - 1];
        if frame <= first.frame {
            if self.wrap_loop && length > last.frame {
                let mut prev = last;
                prev.frame -= length;
                return Some(interpolate_timeline_segment(prev, first, frame));
            }
            return Some(first.value);
        }
        if frame >= last.frame {
            if self.wrap_loop && length > last.frame {
                let mut next = first;
                next.frame += length;
                return Some(interpolate_timeline_segment(last, next, frame));
            }
            return Some(last.value);
        }

        // Binary search for the first keyframe with `kf.frame > frame`
        let hi = kfs.partition_point(|k| k.frame <= frame);
        let lo = hi.saturating_sub(1);
        let k0 = kfs[lo];
        let k1 = kfs[hi.min(kfs.len() - 1)];
        Some(interpolate_timeline_segment(k0, k1, frame))
    }
}

/// A Wallpaper Engine property value that may be static, bound to a user property, driven by a SceneScript,
/// or animated via a property timeline keyframe animation.
#[derive(Debug, Clone)]
pub struct DynamicVal<T> {
    pub default: T,
    pub user: Option<UserBinding>,
    pub script: Option<ScriptBinding>,
    pub animation: Option<TimelineAnim>,
}

impl<T> DynamicVal<T> {
    pub fn constant(default: T) -> Self {
        Self {
            default,
            user: None,
            script: None,
            animation: None,
        }
    }

    pub fn is_scripted(&self) -> bool {
        self.script.is_some()
    }

    pub fn has_animation(&self) -> bool {
        self.animation.is_some()
    }
}

impl<T: FromWeValue> DynamicVal<T> {
    /// Parse a WE field that may be a primitive, string, or
    /// `{ "value": ..., "user": ..., "script": ..., "scriptproperties": ..., "animation": ... }`.
    pub fn parse_json(val: Option<&Value>, fallback: T) -> Self {
        let Some(v) = val else {
            return Self::constant(fallback);
        };
        if v.is_null() {
            return Self::constant(fallback);
        }
        if let Some(obj) = v.as_object() {
            let has_wrapper = obj.contains_key("value")
                || obj.contains_key("user")
                || obj.contains_key("script")
                || obj.contains_key("animation");
            if has_wrapper {
                let default = obj
                    .get("value")
                    .map(|inner| T::from_json_value(inner, fallback.clone()))
                    .unwrap_or(fallback);

                let user = obj.get("user").and_then(parse_user_binding);

                let script = obj.get("script").and_then(|s| s.as_str()).map(|src| {
                    let properties = obj
                        .get("scriptproperties")
                        .and_then(|p| p.as_object())
                        .cloned()
                        .unwrap_or_default();
                    ScriptBinding {
                        source: src.to_string(),
                        properties,
                    }
                });

                let animation = obj.get("animation").and_then(parse_timeline_anim);

                return Self {
                    default,
                    user,
                    script,
                    animation,
                };
            }
        }
        Self::constant(T::from_json_value(v, fallback))
    }

    /// Resolve the value using the active `UserProperties` (falls back to `self.default`).
    pub fn resolve(&self, props: &UserProperties) -> T {
        if let Some(ref binding) = self.user {
            T::resolve_user_binding(binding, props, &self.default)
        } else {
            self.default.clone()
        }
    }
}

impl DynamicVal<f32> {
    /// Resolve the value at `time_sec`, evaluating any attached `TimelineAnim` if present.
    pub fn resolve_at(&self, props: &UserProperties, time_sec: f32) -> f32 {
        let base = self.resolve(props);
        if let Some(ref anim) = self.animation
            && let Some(v) = anim.sample_channel(0, time_sec)
        {
            return if anim.relative { base + v } else { v };
        }
        base
    }
}

impl DynamicVal<Vec2> {
    /// Resolve the `Vec2` value at `time_sec`, evaluating any attached `TimelineAnim` if present.
    pub fn resolve_at(&self, props: &UserProperties, time_sec: f32) -> Vec2 {
        let base = self.resolve(props);
        let Some(ref anim) = self.animation else {
            return base;
        };
        let x = anim
            .sample_channel(0, time_sec)
            .map(|v| if anim.relative { base.x + v } else { v })
            .unwrap_or(base.x);
        let y = anim
            .sample_channel(1, time_sec)
            .map(|v| if anim.relative { base.y + v } else { v })
            .unwrap_or(base.y);
        Vec2::new(x, y)
    }
}

impl DynamicVal<Vec3> {
    /// Resolve the `Vec3` value at `time_sec`, evaluating any attached `TimelineAnim` if present.
    pub fn resolve_at(&self, props: &UserProperties, time_sec: f32) -> Vec3 {
        let base = self.resolve(props);
        let Some(ref anim) = self.animation else {
            return base;
        };
        let x = anim
            .sample_channel(0, time_sec)
            .map(|v| if anim.relative { base.x + v } else { v })
            .unwrap_or(base.x);
        let y = anim
            .sample_channel(1, time_sec)
            .map(|v| if anim.relative { base.y + v } else { v })
            .unwrap_or(base.y);
        let z = anim
            .sample_channel(2, time_sec)
            .map(|v| if anim.relative { base.z + v } else { v })
            .unwrap_or(base.z);
        Vec3::new(x, y, z)
    }
}

impl DynamicVal<Vec4> {
    /// Resolve the `Vec4` value at `time_sec`, evaluating any attached `TimelineAnim` if present.
    pub fn resolve_at(&self, props: &UserProperties, time_sec: f32) -> Vec4 {
        let base = self.resolve(props);
        let Some(ref anim) = self.animation else {
            return base;
        };
        let x = anim
            .sample_channel(0, time_sec)
            .map(|v| if anim.relative { base.x + v } else { v })
            .unwrap_or(base.x);
        let y = anim
            .sample_channel(1, time_sec)
            .map(|v| if anim.relative { base.y + v } else { v })
            .unwrap_or(base.y);
        let z = anim
            .sample_channel(2, time_sec)
            .map(|v| if anim.relative { base.z + v } else { v })
            .unwrap_or(base.z);
        let w = anim
            .sample_channel(3, time_sec)
            .map(|v| if anim.relative { base.w + v } else { v })
            .unwrap_or(base.w);
        Vec4::new(x, y, z, w)
    }
}

impl DynamicVal<ShaderValue> {
    /// Resolve the `ShaderValue` at `time_sec`, evaluating any attached `TimelineAnim` if present.
    pub fn resolve_at(&self, props: &UserProperties, time_sec: f32) -> ShaderValue {
        let base = self.resolve(props);
        let Some(ref anim) = self.animation else {
            return base;
        };
        let apply = |ch: usize, b: f32| -> f32 {
            anim.sample_channel(ch, time_sec)
                .map(|v| if anim.relative { b + v } else { v })
                .unwrap_or(b)
        };
        let ch_count = anim.channels.len();
        match base {
            ShaderValue::Vec4(v) => {
                ShaderValue::Vec4(Vec4::new(apply(0, v.x), apply(1, v.y), apply(2, v.z), apply(3, v.w)))
            }
            ShaderValue::Vec3(v) => {
                ShaderValue::Vec3(Vec3::new(apply(0, v.x), apply(1, v.y), apply(2, v.z)))
            }
            ShaderValue::Vec2(v) => ShaderValue::Vec2(Vec2::new(apply(0, v.x), apply(1, v.y))),
            ShaderValue::Float(v) => match ch_count {
                2 => ShaderValue::Vec2(Vec2::new(apply(0, v), apply(1, v))),
                3 => ShaderValue::Vec3(Vec3::new(apply(0, v), apply(1, v), apply(2, v))),
                4 => ShaderValue::Vec4(Vec4::new(apply(0, v), apply(1, v), apply(2, v), apply(3, v))),
                _ => ShaderValue::Float(apply(0, v)),
            },
            ShaderValue::Int(i) => ShaderValue::Float(apply(0, i as f32)),
        }
    }
}

fn parse_bezier_handle(v: Option<&Value>) -> BezierHandle {
    let Some(obj) = v.and_then(Value::as_object) else {
        return BezierHandle::default();
    };
    let enabled = obj
        .get("enabled")
        .map(|b| bool::from_json_value(b, false))
        .unwrap_or(false);
    let x = obj
        .get("x")
        .map(|n| f32::from_json_value(n, 0.0))
        .filter(|n| n.is_finite())
        .unwrap_or(0.0);
    let y = obj
        .get("y")
        .map(|n| f32::from_json_value(n, 0.0))
        .filter(|n| n.is_finite())
        .unwrap_or(0.0);
    BezierHandle { enabled, x, y }
}

fn parse_timeline_anim(v: &Value) -> Option<TimelineAnim> {
    let obj = v.as_object()?;
    let opts = obj.get("options").and_then(|o| o.as_object());
    let fps = opts
        .and_then(|o| o.get("fps"))
        .map(|f| f32::from_json_value(f, 30.0))
        .filter(|f| f.is_finite() && *f > 0.0)
        .unwrap_or(30.0);
    let mut length = opts
        .and_then(|o| o.get("length"))
        .map(|l| f32::from_json_value(l, 0.0))
        .filter(|l| l.is_finite() && *l >= 0.0)
        .unwrap_or(0.0);
    let mode = opts
        .and_then(|o| o.get("mode"))
        .and_then(|m| m.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("loop")
        .to_string();
    let wrap_loop = opts
        .and_then(|o| o.get("wraploop"))
        .map(|w| bool::from_json_value(w, false))
        .unwrap_or(false);
    let relative = obj
        .get("relative")
        .map(|r| bool::from_json_value(r, false))
        .unwrap_or(false);

    let channel_keys = ["c0", "c1", "c2", "c3"];
    let mut channels: Vec<Vec<TimelineKeyframe>> = Vec::new();
    let mut last_non_empty = 0usize;
    let mut max_frame = 0.0f32;

    for (idx, key) in channel_keys.iter().enumerate() {
        let mut kfs = Vec::new();
        if let Some(arr) = obj.get(*key).and_then(|c| c.as_array()) {
            kfs.reserve(arr.len());
            for item in arr {
                if let Some(kobj) = item.as_object() {
                    let frame = kobj
                        .get("frame")
                        .map(|f| f32::from_json_value(f, 0.0))
                        .unwrap_or(0.0);
                    let value = kobj
                        .get("value")
                        .map(|val| f32::from_json_value(val, 0.0))
                        .unwrap_or(0.0);
                    if frame.is_finite() && value.is_finite() {
                        max_frame = max_frame.max(frame);
                        let front = parse_bezier_handle(kobj.get("front"));
                        let back = parse_bezier_handle(kobj.get("back"));
                        kfs.push(TimelineKeyframe {
                            frame,
                            value,
                            front,
                            back,
                        });
                    }
                }
            }
            kfs.sort_by(|a, b| a.frame.total_cmp(&b.frame));
        }
        if !kfs.is_empty() {
            last_non_empty = idx + 1;
        }
        channels.push(kfs);
    }

    if last_non_empty == 0 {
        return None;
    }
    channels.truncate(last_non_empty);
    if length <= 0.0 {
        length = max_frame;
    }

    Some(TimelineAnim {
        fps,
        length,
        mode,
        wrap_loop,
        relative,
        name: opts
            .and_then(|o| o.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or_default()
            .to_string(),
        start_paused: opts
            .and_then(|o| o.get("startpaused"))
            .is_some_and(|p| bool::from_json_value(p, false)),
        parent: opts
            .and_then(|o| o.get("parent")?.get("key")?.as_str())
            .map(str::to_string),
        channels,
    })
}

fn parse_user_binding(v: &Value) -> Option<UserBinding> {
    if let Some(name) = v.as_str() {
        if !name.is_empty() {
            return Some(UserBinding {
                name: name.to_string(),
                condition: None,
            });
        }
    } else if let Some(obj) = v.as_object() {
        let name = obj.get("name").and_then(|n| n.as_str())?;
        if !name.is_empty() {
            let condition = obj
                .get("condition")
                .and_then(|c| {
                    c.as_str()
                        .map(|s| s.to_string())
                        .or_else(|| c.as_i64().map(|i| i.to_string()))
                        .or_else(|| c.as_bool().map(|b| b.to_string()))
                });
            return Some(UserBinding {
                name: name.to_string(),
                condition,
            });
        }
    }
    None
}

/// Camera block in `scene.json`.
#[derive(Debug, Clone)]
pub struct SceneCamera {
    pub center: Vec3,
    pub eye: Vec3,
    pub up: Vec3,
}

impl Default for SceneCamera {
    fn default() -> Self {
        Self {
            center: Vec3::ZERO,
            eye: Vec3::new(0.0, 0.0, 1.0),
            up: Vec3::Y,
        }
    }
}

/// Orthogonal projection settings in `scene.json`.
#[derive(Debug, Clone, Copy)]
pub struct OrthogonalProjection {
    pub width: f32,
    pub height: f32,
    pub auto: bool,
}

impl Default for OrthogonalProjection {
    fn default() -> Self {
        Self {
            width: 1920.0,
            height: 1080.0,
            auto: true,
        }
    }
}

/// General scene settings in `scene.json`.
#[derive(Debug, Clone)]
pub struct SceneGeneral {
    pub clear_color: DynamicVal<Vec3>,
    pub ambient_color: DynamicVal<Vec3>,
    pub skylight_color: DynamicVal<Vec3>,
    pub clear_enabled: bool,
    pub bloom: DynamicVal<bool>,
    pub bloom_strength: DynamicVal<f32>,
    pub bloom_threshold: DynamicVal<f32>,
    pub bloom_tint: DynamicVal<Vec3>,
    pub hdr: bool,
    pub camera_parallax: DynamicVal<bool>,
    pub camera_parallax_amount: DynamicVal<f32>,
    pub camera_parallax_delay: DynamicVal<f32>,
    pub camera_parallax_mouse_influence: DynamicVal<f32>,
    pub camera_shake: DynamicVal<bool>,
    pub camera_shake_amplitude: DynamicVal<f32>,
    pub camera_shake_roughness: DynamicVal<f32>,
    pub camera_shake_speed: DynamicVal<f32>,
    pub orthogonal_projection: OrthogonalProjection,
    /// True when `orthogonalprojection` is explicitly `null` or absent in `scene.json` (3D perspective scene).
    pub is_3d_perspective: bool,
    pub fov: f32,
    /// Field of view of perspective particles in a 2D scene.
    pub perspective_override_fov: Option<f32>,
    pub nearz: f32,
    pub farz: f32,
    pub zoom: DynamicVal<f32>,
}

impl Default for SceneGeneral {
    fn default() -> Self {
        Self {
            clear_color: DynamicVal::constant(Vec3::ZERO),
            ambient_color: DynamicVal::constant(Vec3::splat(0.2)),
            skylight_color: DynamicVal::constant(Vec3::splat(0.3)),
            clear_enabled: true,
            bloom: DynamicVal::constant(false),
            bloom_strength: DynamicVal::constant(2.0),
            bloom_threshold: DynamicVal::constant(0.65),
            bloom_tint: DynamicVal::constant(Vec3::ONE),
            hdr: false,
            camera_parallax: DynamicVal::constant(false),
            camera_parallax_amount: DynamicVal::constant(0.5),
            camera_parallax_delay: DynamicVal::constant(0.1),
            camera_parallax_mouse_influence: DynamicVal::constant(1.0),
            camera_shake: DynamicVal::constant(false),
            camera_shake_amplitude: DynamicVal::constant(0.5),
            camera_shake_roughness: DynamicVal::constant(1.0),
            camera_shake_speed: DynamicVal::constant(3.0),
            orthogonal_projection: OrthogonalProjection::default(),
            is_3d_perspective: false,
            fov: 50.0,
            perspective_override_fov: None,
            nearz: 0.01,
            farz: 10000.0,
            zoom: DynamicVal::constant(1.0),
        }
    }
}

/// Per-pass override stored inside an object's `effects[]` entry in `scene.json`.
#[derive(Debug, Clone, Default)]
pub struct ObjectEffectPassOverride {
    pub id: i32,
    pub combos: AHashMap<String, i32>,
    pub constant_shader_values: AHashMap<String, DynamicVal<ShaderValue>>,
    pub textures: Vec<Option<String>>,
    pub user_textures: Vec<Option<Value>>,
}

/// An effect attached to a scene object (image or text).
#[derive(Debug, Clone)]
pub struct ObjectEffect {
    pub id: i32,
    pub name: String,
    pub file: String,
    pub visible: DynamicVal<bool>,
    pub passes: Vec<ObjectEffectPassOverride>,
}

/// Puppet animation layer attached to an image object in `scene.json`.
#[derive(Debug, Clone)]
pub struct AnimationLayer {
    pub id: i32,
    pub animation: i32,
    pub name: String,
    pub rate: DynamicVal<f32>,
    pub blend: DynamicVal<f32>,
    pub additive: bool,
    pub visible: DynamicVal<bool>,
}

/// Image / puppet mesh object in `scene.json`.
#[derive(Debug, Clone)]
pub struct ImageObject {
    pub model_path: String,
    pub alpha: DynamicVal<f32>,
    pub color: DynamicVal<Vec3>,
    pub brightness: DynamicVal<f32>,
    pub color_blend_mode: i32,
    pub alignment: String,
    pub size: Vec2,
    pub copy_background: bool,
    pub clamp_uvs: bool,
    pub perspective: bool,
    pub solid: bool,
    pub shape: Option<String>,
    pub sprite: bool,
    pub camera_relative: bool,
    pub instance_textures: Vec<Option<String>>,
    pub instance_override: Option<Value>,
    pub effects: Vec<ObjectEffect>,
    pub animation_layers: Vec<AnimationLayer>,
}

/// Per-instance particle overrides in `scene.json`.
#[derive(Debug, Clone, Default)]
pub struct ParticleInstanceOverride {
    pub alpha: Option<DynamicVal<f32>>,
    pub color: Option<DynamicVal<Vec3>>,
    pub colorn: Option<DynamicVal<Vec3>>,
    pub count: Option<DynamicVal<f32>>,
    pub lifetime: Option<DynamicVal<f32>>,
    pub rate: Option<DynamicVal<f32>>,
    pub size: Option<DynamicVal<f32>>,
    pub speed: Option<DynamicVal<f32>>,
    pub controlpoints: [Option<DynamicVal<Vec3>>; 8],
    pub controlpoint_angles: [Option<DynamicVal<Vec3>>; 8],
    pub brightness: Option<DynamicVal<f32>>,
    pub override_texture: Option<String>,
    pub raw: Option<Value>,
}

/// Particle system instance in `scene.json`.
#[derive(Debug, Clone)]
pub struct ParticleObject {
    pub particle_path: Option<String>,
    pub inline_particle: Option<Value>,
    pub instance_override: ParticleInstanceOverride,
}

/// Text layer object in `scene.json`.
#[derive(Debug, Clone)]
pub struct TextObject {
    pub text: DynamicVal<String>,
    pub font: String,
    pub pointsize: DynamicVal<f32>,
    pub size: Vec2,
    pub color: DynamicVal<Vec3>,
    pub alpha: DynamicVal<f32>,
    pub brightness: DynamicVal<f32>,
    pub horizontal_align: String,
    pub vertical_align: String,
    pub padding: f32,
    pub padding_xy: Vec2,
    /// Extra advance between characters and lines, in pixels.
    pub spacing: Vec2,
    pub limit_width: bool,
    pub max_width: DynamicVal<f32>,
    pub limit_rows: bool,
    pub max_rows: u32,
    pub limit_use_ellipsis: bool,
    /// Stretch wrapped lines to the full width.
    pub block_align: bool,
    pub color_blend_mode: i32,
    pub background_color: Vec3,
    pub background_brightness: f32,
    pub opaque_background: bool,
    pub effects: Vec<ObjectEffect>,
}

/// Audio/sound object in `scene.json`.
#[derive(Debug, Clone)]
pub struct SoundObject {
    pub sounds: Vec<String>,
    pub playback_mode: String,
    pub volume: DynamicVal<f32>,
    pub min_time: f32,
    pub max_time: f32,
    pub start_silent: bool,
}

/// Specialized payload for a `SceneObject`.
#[derive(Debug, Clone)]
pub enum ObjectKind {
    Image(ImageObject),
    Particle(ParticleObject),
    Text(TextObject),
    Sound(SoundObject),
    Group,
}

/// A single scene graph node in `scene.json`.
#[derive(Debug, Clone)]
pub struct SceneObject {
    pub id: i32,
    pub name: String,
    pub parent: Option<i32>,
    pub attachment: Option<String>,
    pub dependencies: Vec<i32>,
    pub origin: DynamicVal<Vec3>,
    pub scale: DynamicVal<Vec3>,
    pub angles: DynamicVal<Vec3>,
    pub visible: DynamicVal<bool>,
    pub parallax_depth: DynamicVal<Vec2>,
    pub lock_transforms: bool,
    /// Receives cursor events ("Enable click events" in the editor).
    pub solid: bool,
    /// Set on camera objects: view zoom, the view is centered on the object's origin.
    pub camera_zoom: Option<DynamicVal<f32>>,
    pub kind: ObjectKind,
}

/// Dynamic 3D light object parsed from `scene.json`.
#[derive(Debug, Clone)]
pub struct LightObject {
    pub id: i32,
    pub name: String,
    pub light: String,
    pub color: DynamicVal<Vec3>,
    pub intensity: DynamicVal<f32>,
    pub radius: DynamicVal<f32>,
    pub exponent: DynamicVal<f32>,
    pub cast_shadow: bool,
    pub origin: DynamicVal<Vec3>,
    pub angles: DynamicVal<Vec3>,
    pub visible: DynamicVal<bool>,
}

/// Fully parsed `scene.json`.
#[derive(Debug, Clone, Default)]
pub struct SceneData {
    pub camera: SceneCamera,
    pub general: SceneGeneral,
    pub objects: Vec<SceneObject>,
    pub lights: Vec<LightObject>,
}

impl SceneData {
    pub fn parse_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(&sanitize_jsonc(text))
            .context("failed to parse scene.json as JSON")?;
        Self::from_json(&root)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(bytes);
        Self::parse_str(&text)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let camera = parse_camera(root.get("camera"));
        let general = parse_general(root.get("general"));
        let mut objects = Vec::new();
        let mut lights = Vec::new();
        if let Some(arr) = root.get("objects").and_then(|o| o.as_array()) {
            objects.reserve(arr.len());
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if obj.get("light").is_some_and(|v| !v.is_null()) {
                        lights.push(parse_light_object(obj));
                    }
                    objects.push(parse_scene_object(obj));
                }
            }
        }
        Ok(Self {
            camera,
            general,
            objects,
            lights,
        })
    }
}

fn parse_camera(v: Option<&Value>) -> SceneCamera {
    let Some(obj) = v.and_then(|x| x.as_object()) else {
        return SceneCamera::default();
    };
    let d = SceneCamera::default();
    SceneCamera {
        center: obj
            .get("center")
            .map(|c| Vec3::from_json_value(c, d.center))
            .unwrap_or(d.center),
        eye: obj
            .get("eye")
            .map(|c| Vec3::from_json_value(c, d.eye))
            .unwrap_or(d.eye),
        up: obj
            .get("up")
            .map(|c| Vec3::from_json_value(c, d.up))
            .unwrap_or(d.up),
    }
}

fn parse_general(v: Option<&Value>) -> SceneGeneral {
    let mut g = SceneGeneral::default();
    let Some(obj) = v.and_then(|x| x.as_object()) else {
        return g;
    };

    g.clear_color = DynamicVal::parse_json(obj.get("clearcolor"), Vec3::ZERO);
    g.ambient_color = DynamicVal::parse_json(obj.get("ambientcolor"), Vec3::splat(0.2));
    g.skylight_color = DynamicVal::parse_json(obj.get("skylightcolor"), Vec3::splat(0.3));
    g.clear_enabled = obj
        .get("clearenabled")
        .map(|v| bool::from_json_value(v, true))
        .unwrap_or(true);
    g.bloom = DynamicVal::parse_json(obj.get("bloom"), false);
    g.bloom_strength = DynamicVal::parse_json(obj.get("bloomstrength"), 2.0);
    g.bloom_threshold = DynamicVal::parse_json(obj.get("bloomthreshold"), 0.65);
    g.bloom_tint = DynamicVal::parse_json(obj.get("bloomtint"), Vec3::ONE);
    g.hdr = obj
        .get("hdr")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);

    g.camera_parallax = DynamicVal::parse_json(obj.get("cameraparallax"), false);
    g.camera_parallax_amount = DynamicVal::parse_json(obj.get("cameraparallaxamount"), 0.5);
    g.camera_parallax_delay = DynamicVal::parse_json(obj.get("cameraparallaxdelay"), 0.1);
    g.camera_parallax_mouse_influence =
        DynamicVal::parse_json(obj.get("cameraparallaxmouseinfluence"), 1.0);

    g.camera_shake = DynamicVal::parse_json(obj.get("camerashake"), false);
    g.camera_shake_amplitude = DynamicVal::parse_json(obj.get("camerashakeamplitude"), 0.5);
    g.camera_shake_roughness = DynamicVal::parse_json(obj.get("camerashakeroughness"), 1.0);
    g.camera_shake_speed = DynamicVal::parse_json(obj.get("camerashakespeed"), 3.0);

    match obj.get("orthogonalprojection") {
        Some(val) if val.is_object() => {
            let op = val.as_object().unwrap();
            g.orthogonal_projection = OrthogonalProjection {
                width: op
                    .get("width")
                    .map(|v| f32::from_json_value(v, 1920.0))
                    .unwrap_or(1920.0),
                height: op
                    .get("height")
                    .map(|v| f32::from_json_value(v, 1080.0))
                    .unwrap_or(1080.0),
                auto: op
                    .get("auto")
                    .map(|v| bool::from_json_value(v, false))
                    .unwrap_or(false),
            };
            g.is_3d_perspective = false;
        }
        Some(val) if val.is_boolean() => {
            g.orthogonal_projection.auto = val.as_bool().unwrap_or(false);
            g.is_3d_perspective = false;
        }
        _ => {
            g.is_3d_perspective = true;
        }
    }

    g.fov = obj
        .get("fov")
        .map(|v| f32::from_json_value(v, 50.0))
        .unwrap_or(50.0);
    g.perspective_override_fov = obj
        .get("perspectiveoverridefov")
        .filter(|v| !v.is_null())
        .map(|v| f32::from_json_value(v, 95.0));
    g.nearz = obj
        .get("nearz")
        .map(|v| f32::from_json_value(v, 0.01))
        .unwrap_or(0.01);
    g.farz = obj
        .get("farz")
        .map(|v| f32::from_json_value(v, 10000.0))
        .unwrap_or(10000.0);
    g.zoom = DynamicVal::parse_json(obj.get("zoom"), 1.0);

    g
}

pub fn parse_scene_object(obj: &Map<String, Value>) -> SceneObject {
    let id = obj
        .get("id")
        .map(|v| i32::from_json_value(v, 0))
        .unwrap_or(0);
    let name = obj
        .get("name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let parent = obj
        .get("parent")
        .and_then(|v| if v.is_null() { None } else { Some(i32::from_json_value(v, -1)) })
        .filter(|&p| p >= 0);
    let attachment = obj
        .get("attachment")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let dependencies = obj
        .get("dependencies")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_default();

    let origin = DynamicVal::parse_json(obj.get("origin"), Vec3::ZERO);
    let scale = DynamicVal::parse_json(obj.get("scale"), Vec3::ONE);
    let angles = DynamicVal::parse_json(obj.get("angles"), Vec3::ZERO);
    let visible = DynamicVal::parse_json(obj.get("visible"), true);
    let parallax_depth = DynamicVal::parse_json(obj.get("parallaxDepth"), Vec2::ONE);
    let lock_transforms = obj
        .get("locktransforms")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);

    let camera_zoom = obj
        .get("camera")
        .filter(|v| !v.is_null())
        .map(|_| DynamicVal::parse_json(obj.get("zoom"), 1.0));

    let has_text = obj.get("text").is_some_and(|v| !v.is_null());
    let image_model = obj
        .get("image")
        .or_else(|| obj.get("model"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty());
    let is_quad_or_sprite = obj
        .get("shape")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("quad"))
        || obj
            .get("sprite")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false);
    let has_particle = obj.get("particle").is_some_and(|v| !v.is_null());
    let has_sound = obj.get("sound").is_some_and(|v| !v.is_null());

    let kind = if has_text {
        ObjectKind::Text(parse_text_object(obj))
    } else if let Some(model_path) = image_model {
        ObjectKind::Image(parse_image_object(obj, model_path))
    } else if is_quad_or_sprite {
        ObjectKind::Image(parse_image_object(obj, ""))
    } else if has_particle {
        ObjectKind::Particle(parse_particle_object(obj))
    } else if has_sound {
        ObjectKind::Sound(parse_sound_object(obj))
    } else {
        ObjectKind::Group
    };

    SceneObject {
        id,
        name,
        parent,
        attachment,
        dependencies,
        origin,
        scale,
        angles,
        visible,
        parallax_depth,
        lock_transforms,
        solid: obj.get("solid").is_none_or(|v| bool::from_json_value(v, true)),
        camera_zoom,
        kind,
    }
}

fn parse_image_object(obj: &Map<String, Value>, model_path: &str) -> ImageObject {
    let alpha = DynamicVal::parse_json(obj.get("alpha"), 1.0);
    let color = DynamicVal::parse_json(obj.get("color"), Vec3::ONE);
    let brightness = DynamicVal::parse_json(obj.get("brightness"), 1.0);
    let color_blend_mode = obj
        .get("colorBlendMode")
        .map(|v| i32::from_json_value(v, 0))
        .unwrap_or(0);
    let alignment = obj
        .get("alignment")
        .and_then(|v| v.as_str())
        .unwrap_or("center")
        .to_string();
    let size = obj
        .get("size")
        .map(|v| Vec2::from_json_value(v, Vec2::ZERO))
        .unwrap_or(Vec2::ZERO);
    let copy_background = obj
        .get("copybackground")
        .map(|v| bool::from_json_value(v, true))
        .unwrap_or(true);
    let clamp_uvs = obj
        .get("clampuvs")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);
    let perspective = obj
        .get("perspective")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);
    let solid = obj
        .get("solid")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);
    let shape = obj
        .get("shape")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string());
    let sprite = obj
        .get("sprite")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);
    let camera_relative = obj
        .get("camerarelative")
        .map(|v| bool::from_json_value(v, false))
        .unwrap_or(false);

    // image layers keep their per-layer material overrides (textures, usertextures, combos) in `instance`
    let instance_override = obj.get("instance").or_else(|| obj.get("instanceoverride")).cloned();
    let mut instance_textures = Vec::new();
    if let Some(tex_arr) = instance_override
        .as_ref()
        .and_then(|v| v.get("textures"))
        .and_then(|v| v.as_array())
    {
        instance_textures = parse_texture_slots(tex_arr);
    } else if let Some(tex_arr) = obj
        .get("config")
        .and_then(|v| v.get("textures"))
        .and_then(|v| v.as_array())
    {
        instance_textures = parse_texture_slots(tex_arr);
    }

    let effects = parse_object_effects(obj.get("effects"));
    let animation_layers = parse_animation_layers(obj.get("animationlayers"));

    ImageObject {
        model_path: model_path.to_string(),
        alpha,
        color,
        brightness,
        color_blend_mode,
        alignment,
        size,
        copy_background,
        clamp_uvs,
        perspective,
        solid,
        shape,
        sprite,
        camera_relative,
        instance_textures,
        instance_override,
        effects,
        animation_layers,
    }
}

fn parse_particle_object(obj: &Map<String, Value>) -> ParticleObject {
    let (particle_path, inline_particle) = match obj.get("particle") {
        Some(Value::String(s)) => (Some(s.clone()), None),
        Some(v) if v.is_object() => (None, Some(v.clone())),
        _ => (None, None),
    };

    let mut inst = ParticleInstanceOverride::default();
    if let Some(ov) = obj.get("instanceoverride").and_then(|v| v.as_object()) {
        if let Some(v) = ov.get("alpha") {
            inst.alpha = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        if let Some(v) = ov.get("color") {
            inst.color = Some(DynamicVal::parse_json(Some(v), Vec3::ONE));
        }
        if let Some(v) = ov.get("colorn") {
            inst.colorn = Some(DynamicVal::parse_json(Some(v), Vec3::ONE));
        }
        if let Some(v) = ov.get("count") {
            inst.count = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        if let Some(v) = ov.get("lifetime") {
            inst.lifetime = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        if let Some(v) = ov.get("rate") {
            inst.rate = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        if let Some(v) = ov.get("size") {
            inst.size = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        if let Some(v) = ov.get("speed") {
            inst.speed = Some(DynamicVal::parse_json(Some(v), 1.0));
        }
        let point = |name: String| {
            ov.get(&name)
                .filter(|v| !v.is_null())
                .map(|v| DynamicVal::parse_json(Some(v), Vec3::ZERO))
        };
        inst.controlpoints = std::array::from_fn(|i| point(format!("controlpoint{i}")));
        inst.controlpoint_angles = std::array::from_fn(|i| point(format!("controlpointangle{i}")));
        inst.brightness = ov.get("brightness").map(|v| DynamicVal::parse_json(Some(v), 1.0));
        inst.override_texture = ov
            .get("overridetexture")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
        inst.raw = obj.get("instanceoverride").cloned();
    }

    ParticleObject {
        particle_path,
        inline_particle,
        instance_override: inst,
    }
}

fn parse_text_object(obj: &Map<String, Value>) -> TextObject {
    let padding_xy = obj
        .get("padding")
        .map(|v| Vec2::from_json_value(v, Vec2::ZERO))
        .unwrap_or(Vec2::ZERO);
    TextObject {
        text: DynamicVal::parse_json(obj.get("text"), String::new()),
        font: obj
            .get("font")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        pointsize: DynamicVal::parse_json(obj.get("pointsize"), 24.0),
        size: obj
            .get("size")
            .map(|v| Vec2::from_json_value(v, Vec2::ZERO))
            .unwrap_or(Vec2::ZERO),
        color: DynamicVal::parse_json(obj.get("color"), Vec3::ONE),
        alpha: DynamicVal::parse_json(obj.get("alpha"), 1.0),
        brightness: DynamicVal::parse_json(obj.get("brightness"), 1.0),
        horizontal_align: obj
            .get("horizontalalign")
            .and_then(|v| v.as_str())
            .unwrap_or("center")
            .to_string(),
        vertical_align: obj
            .get("verticalalign")
            .and_then(|v| v.as_str())
            .unwrap_or("center")
            .to_string(),
        padding: padding_xy.x,
        padding_xy,
        limit_width: obj
            .get("limitwidth")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
        spacing: obj
            .get("spacing")
            .map(|v| Vec2::from_json_value(v, Vec2::ZERO))
            .unwrap_or(Vec2::ZERO),
        max_width: DynamicVal::parse_json(obj.get("maxwidth"), 0.0),
        limit_rows: obj
            .get("limitrows")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
        max_rows: obj
            .get("maxrows")
            .map(|v| i32::from_json_value(v, 0).max(0) as u32)
            .unwrap_or(0),
        limit_use_ellipsis: obj
            .get("limituseellipsis")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
        block_align: obj.get("blockalign").is_some_and(|v| bool::from_json_value(v, false)),
        color_blend_mode: obj.get("colorBlendMode").map_or(0, |v| i32::from_json_value(v, 0)),
        background_brightness: obj.get("backgroundbrightness").map_or(1.0, |v| f32::from_json_value(v, 1.0)),
        background_color: obj
            .get("backgroundcolor")
            .map(|v| Vec3::from_json_value(v, Vec3::ZERO))
            .unwrap_or(Vec3::ZERO),
        opaque_background: obj
            .get("opaquebackground")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
        effects: parse_object_effects(obj.get("effects")),
    }
}

fn parse_light_object(obj: &Map<String, Value>) -> LightObject {
    LightObject {
        id: obj
            .get("id")
            .map(|v| i32::from_json_value(v, 0))
            .unwrap_or(0),
        name: obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string(),
        light: obj
            .get("light")
            .and_then(|v| v.as_str())
            .unwrap_or("point")
            .to_string(),
        color: DynamicVal::parse_json(obj.get("color"), Vec3::ONE),
        intensity: DynamicVal::parse_json(obj.get("intensity"), 1.0),
        radius: DynamicVal::parse_json(obj.get("radius"), 100.0),
        exponent: DynamicVal::parse_json(obj.get("exponent"), 2.0),
        cast_shadow: obj
            .get("castshadow")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
        origin: DynamicVal::parse_json(obj.get("origin"), Vec3::ZERO),
        angles: DynamicVal::parse_json(obj.get("angles"), Vec3::ZERO),
        visible: DynamicVal::parse_json(obj.get("visible"), true),
    }
}

fn parse_sound_object(obj: &Map<String, Value>) -> SoundObject {
    let sounds = obj
        .get("sound")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    SoundObject {
        sounds,
        playback_mode: obj
            .get("playbackmode")
            .and_then(|v| v.as_str())
            .unwrap_or("loop")
            .to_string(),
        volume: DynamicVal::parse_json(obj.get("volume"), 1.0),
        min_time: obj
            .get("mintime")
            .map(|v| f32::from_json_value(v, 0.0))
            .unwrap_or(0.0),
        max_time: obj
            .get("maxtime")
            .map(|v| f32::from_json_value(v, 0.0))
            .unwrap_or(0.0),
        start_silent: obj
            .get("startsilent")
            .map(|v| bool::from_json_value(v, false))
            .unwrap_or(false),
    }
}

pub(crate) fn parse_texture_slots(arr: &[Value]) -> Vec<Option<String>> {
    arr.iter()
        .map(|v| {
            v.as_str()
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .collect()
}

pub(crate) fn parse_combos(v: Option<&Value>) -> AHashMap<String, i32> {
    let mut out = AHashMap::new();
    if let Some(obj) = v.and_then(|x| x.as_object()) {
        for (k, val) in obj {
            let n = i32::from_json_value(val, 0);
            out.insert(k.clone(), n);
        }
    }
    out
}

pub(crate) fn parse_shader_constants(
    v: Option<&Value>,
) -> AHashMap<String, DynamicVal<ShaderValue>> {
    let mut out = AHashMap::new();
    if let Some(obj) = v.and_then(|x| x.as_object()) {
        for (k, val) in obj {
            let dv = DynamicVal::parse_json(Some(val), ShaderValue::Float(0.0));
            out.insert(k.clone(), dv);
        }
    }
    out
}

fn parse_object_effects(v: Option<&Value>) -> Vec<ObjectEffect> {
    let Some(arr) = v.and_then(|x| x.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let file = obj
            .get("file")
            .and_then(|f| f.as_str())
            .unwrap_or("")
            .to_string();
        let name = obj
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .to_string();
        let id = obj
            .get("id")
            .map(|x| i32::from_json_value(x, 0))
            .unwrap_or(0);
        let visible = DynamicVal::parse_json(obj.get("visible"), true);

        let mut passes = Vec::new();
        if let Some(parr) = obj.get("passes").and_then(|p| p.as_array()) {
            for pitem in parr {
                let Some(pobj) = pitem.as_object() else {
                    continue;
                };
                passes.push(ObjectEffectPassOverride {
                    id: pobj
                        .get("id")
                        .map(|x| i32::from_json_value(x, 0))
                        .unwrap_or(0),
                    combos: parse_combos(pobj.get("combos")),
                    constant_shader_values: parse_shader_constants(
                        pobj.get("constantshadervalues"),
                    ),
                    textures: pobj
                        .get("textures")
                        .and_then(|t| t.as_array())
                        .map(|a| parse_texture_slots(a))
                        .unwrap_or_default(),
                    user_textures: pobj
                        .get("usertextures")
                        .and_then(|t| t.as_array())
                        .map(|a| {
                            a.iter()
                                .map(|x| if x.is_null() { None } else { Some(x.clone()) })
                                .collect()
                        })
                        .unwrap_or_default(),
                });
            }
        }

        out.push(ObjectEffect {
            id,
            name,
            file,
            visible,
            passes,
        });
    }
    out
}

fn parse_animation_layers(v: Option<&Value>) -> Vec<AnimationLayer> {
    let Some(arr) = v.and_then(|x| x.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        out.push(AnimationLayer {
            id: obj
                .get("id")
                .map(|x| i32::from_json_value(x, 0))
                .unwrap_or(0),
            animation: obj
                .get("animation")
                .map(|x| i32::from_json_value(x, -1))
                .unwrap_or(-1),
            name: obj
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string(),
            rate: DynamicVal::parse_json(obj.get("rate"), 1.0),
            blend: DynamicVal::parse_json(obj.get("blend"), 1.0),
            additive: obj
                .get("additive")
                .map(|x| bool::from_json_value(x, false))
                .unwrap_or(false),
            visible: DynamicVal::parse_json(obj.get("visible"), true),
        });
    }
    out
}
