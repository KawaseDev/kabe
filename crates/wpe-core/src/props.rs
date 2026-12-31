use ahash::AHashMap;
use glam::{Vec2, Vec3};
use serde_json::Value;

use crate::{parse_vec2, parse_vec3};

#[derive(Debug, Clone, PartialEq)]
pub enum PropertyType {
    Bool,
    Slider,
    Color,
    Combo,
    Text,
    TextInput,
    File,
    Group,
    Unknown(String),
}

#[derive(Debug, Clone)]
pub struct PropertyDef {
    pub key: String,
    pub kind: PropertyType,
    pub text: String,
    pub default_value: UserPropValue,
    pub min: Option<f32>,
    pub max: Option<f32>,
    pub condition: Option<String>,
}

#[derive(Debug, Clone)]
pub enum UserPropValue {
    Bool(bool),
    Float(f32),
    Int(i64),
    Color(Vec3),
    String(String),
}

impl UserPropValue {
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Float(f) => *f != 0.0,
            Self::Int(i) => *i != 0,
            Self::String(s) => {
                let s = s.trim();
                s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") || s.parse::<f32>().is_ok_and(|f| f != 0.0)
            }
            Self::Color(c) => c.length_squared() > 0.0,
        }
    }

    pub fn as_f32(&self) -> f32 {
        match self {
            Self::Float(f) => *f,
            Self::Int(i) => *i as f32,
            Self::Bool(b) => if *b { 1.0 } else { 0.0 },
            Self::String(s) => s.trim().parse().unwrap_or(0.0),
            Self::Color(c) => c.x,
        }
    }

    pub fn as_i32(&self) -> i32 {
        match self {
            Self::Int(i) => *i as i32,
            Self::Float(f) => *f as i32,
            Self::Bool(b) => if *b { 1 } else { 0 },
            Self::String(s) => s.trim().parse::<i32>().unwrap_or_else(|_| s.trim().parse::<f32>().unwrap_or(0.0) as i32),
            Self::Color(c) => c.x as i32,
        }
    }

    pub fn as_vec2(&self) -> Vec2 {
        match self {
            Self::String(s) => parse_vec2(s, Vec2::ZERO),
            Self::Color(c) => Vec2::new(c.x, c.y),
            Self::Float(f) => Vec2::splat(*f),
            Self::Int(i) => Vec2::splat(*i as f32),
            Self::Bool(b) => Vec2::splat(if *b { 1.0 } else { 0.0 }),
        }
    }

    pub fn as_vec3(&self) -> Vec3 {
        match self {
            Self::Color(c) => *c,
            Self::String(s) => parse_vec3(s, Vec3::ONE),
            Self::Float(f) => Vec3::splat(*f),
            Self::Int(i) => Vec3::splat(*i as f32),
            Self::Bool(b) => Vec3::splat(if *b { 1.0 } else { 0.0 }),
        }
    }

    pub fn as_string(&self) -> String {
        match self {
            Self::String(s) => s.clone(),
            Self::Bool(b) => if *b { "true".into() } else { "false".into() },
            Self::Float(f) => format!("{f}"),
            Self::Int(i) => format!("{i}"),
            Self::Color(c) => format!("{} {} {}", c.x, c.y, c.z),
        }
    }

    pub fn from_json(kind: &PropertyType, v: &Value) -> Self {
        match kind {
            PropertyType::Bool => {
                if let Some(b) = v.as_bool() {
                    Self::Bool(b)
                } else if let Some(n) = v.as_i64() {
                    Self::Bool(n != 0)
                } else if let Some(s) = v.as_str() {
                    Self::Bool(matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true"))
                } else {
                    Self::Bool(false)
                }
            }
            PropertyType::Color => {
                if let Some(s) = v.as_str() {
                    Self::Color(parse_vec3(s, Vec3::ONE))
                } else {
                    Self::Color(Vec3::ONE)
                }
            }
            PropertyType::Slider => {
                if let Some(f) = v.as_f64() {
                    Self::Float(f as f32)
                } else if let Some(s) = v.as_str() {
                    Self::Float(s.trim().parse().unwrap_or(0.0))
                } else {
                    Self::Float(0.0)
                }
            }
            PropertyType::Combo => {
                // scripts compare combo values as stored, so "1" stays a string
                if let Some(i) = v.as_i64() {
                    Self::Int(i)
                } else if let Some(s) = v.as_str() {
                    Self::String(s.to_string())
                } else if let Some(b) = v.as_bool() {
                    Self::Bool(b)
                } else {
                    Self::String(String::new())
                }
            }
            _ => {
                if let Some(s) = v.as_str() {
                    Self::String(s.to_string())
                } else if let Some(b) = v.as_bool() {
                    Self::Bool(b)
                } else if let Some(i) = v.as_i64() {
                    Self::Int(i)
                } else if let Some(f) = v.as_f64() {
                    Self::Float(f as f32)
                } else {
                    Self::String(String::new())
                }
            }
        }
    }

    pub fn from_override_str(kind: Option<&PropertyType>, raw: &str) -> Self {
        match kind {
            Some(PropertyType::Bool) => {
                Self::Bool(matches!(raw.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
            }
            Some(PropertyType::Color) => Self::Color(parse_vec3(raw, Vec3::ONE)),
            Some(PropertyType::Slider) => Self::Float(raw.trim().parse().unwrap_or(0.0)),
            Some(PropertyType::Combo | PropertyType::TextInput | PropertyType::File) => Self::String(raw.to_string()),
            _ => {
                let t = raw.trim();
                if t.eq_ignore_ascii_case("true") {
                    Self::Bool(true)
                } else if t.eq_ignore_ascii_case("false") {
                    Self::Bool(false)
                } else if let Ok(i) = t.parse::<i64>() {
                    Self::Int(i)
                } else if let Ok(f) = t.parse::<f32>() {
                    Self::Float(f)
                } else {
                    Self::String(raw.to_string())
                }
            }
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct UserProperties {
    pub defs: AHashMap<String, PropertyDef>,
    pub values: AHashMap<String, UserPropValue>,
}

impl UserProperties {
    pub fn from_project_json(root: &Value) -> Self {
        let mut out = Self::default();
        if let Some(props) = root
            .get("general")
            .and_then(|g| g.get("properties"))
            .and_then(|p| p.as_object())
        {
            for (key, val) in props {
                let kind_str = val.get("type").and_then(|t| t.as_str()).unwrap_or("");
                let kind = match kind_str {
                    "bool" => PropertyType::Bool,
                    "slider" => PropertyType::Slider,
                    "color" => PropertyType::Color,
                    "combo" => PropertyType::Combo,
                    "text" => PropertyType::Text,
                    "textinput" => PropertyType::TextInput,
                    "file" => PropertyType::File,
                    "group" => PropertyType::Group,
                    other => PropertyType::Unknown(other.to_string()),
                };
                let default_value = val
                    .get("value")
                    .map(|v| UserPropValue::from_json(&kind, v))
                    .unwrap_or_else(|| UserPropValue::String(String::new()));
                // headings in the settings panel, their value never reaches the wallpaper
                if !matches!(kind, PropertyType::Text | PropertyType::Group) {
                    out.values.insert(key.clone(), default_value.clone());
                }
                out.defs.insert(
                    key.clone(),
                    PropertyDef {
                        key: key.clone(),
                        kind,
                        text: val
                            .get("text")
                            .and_then(|t| t.as_str())
                            .unwrap_or(key)
                            .to_string(),
                        default_value,
                        min: val.get("min").and_then(|m| m.as_f64()).map(|m| m as f32),
                        max: val.get("max").and_then(|m| m.as_f64()).map(|m| m as f32),
                        condition: val
                            .get("condition")
                            .and_then(|c| c.as_str())
                            .map(|s| s.to_string()),
                    },
                );
            }
        }
        out
    }

    pub fn apply_preset_json(&mut self, preset: &serde_json::Map<String, Value>) {
        for (k, v) in preset {
            if v.is_null() {
                continue;
            }
            let kind = self
                .defs
                .get(k)
                .map(|d| d.kind.clone())
                .unwrap_or(PropertyType::Unknown(String::new()));
            if matches!(kind, PropertyType::Text | PropertyType::Group) {
                continue;
            }
            let parsed = UserPropValue::from_json(&kind, v);
            self.values.insert(k.clone(), parsed);
        }
    }

    pub fn apply_cli_overrides(&mut self, overrides: &[(String, String)]) {
        for (k, v) in overrides {
            let kind = self.defs.get(k).map(|d| &d.kind);
            if matches!(kind, Some(PropertyType::Text | PropertyType::Group)) {
                continue;
            }
            let parsed = UserPropValue::from_override_str(kind, v);
            self.values.insert(k.clone(), parsed);
        }
    }

    pub fn get(&self, key: &str) -> Option<&UserPropValue> {
        self.values.get(key)
    }

    /// Evaluate a Wallpaper Engine user-property condition (e.g. "1", "true", or matching combo value).
    pub fn matches_condition(&self, key: &str, condition: Option<&str>) -> bool {
        let Some(val) = self.values.get(key) else {
            return false;
        };
        match condition {
            None | Some("") => val.as_bool(),
            Some(cond) => {
                let c = cond.trim();
                if val.as_string().eq_ignore_ascii_case(c) {
                    return true;
                }
                if let Ok(ci) = c.parse::<i32>() {
                    return val.as_i32() == ci;
                }
                if c.eq_ignore_ascii_case("true") {
                    return val.as_bool();
                }
                if c.eq_ignore_ascii_case("false") {
                    return !val.as_bool();
                }
                false
            }
        }
    }
}
