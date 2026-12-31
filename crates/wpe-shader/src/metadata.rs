use ahash::AHashMap;
use once_cell::sync::Lazy;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default value parsed from a Wallpaper Engine uniform metadata comment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum UniformDefault {
    Float(f32),
    Int(i32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    String(String),
}

/// Serde helper for `AHashMap` when `ahash/serde` feature is not enabled.
pub(crate) mod serde_ahash_map {
    use ahash::AHashMap;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use std::hash::Hash;

    pub fn serialize<S, K, V>(map: &AHashMap<K, V>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
        K: Serialize + Eq + Hash,
        V: Serialize,
    {
        use serde::ser::SerializeMap;
        let mut s = serializer.serialize_map(Some(map.len()))?;
        for (k, v) in map {
            s.serialize_entry(k, v)?;
        }
        s.end()
    }

    pub fn deserialize<'de, D, K, V>(deserializer: D) -> Result<AHashMap<K, V>, D::Error>
    where
        D: Deserializer<'de>,
        K: Deserialize<'de> + Eq + Hash,
        V: Deserialize<'de>,
    {
        let std_map = std::collections::HashMap::<K, V>::deserialize(deserializer)?;
        Ok(std_map.into_iter().collect())
    }
}

/// Metadata extracted from a `// [COMBO] {...}` directive comment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComboDef {
    pub name: String,
    pub material: Option<String>,
    pub default: i32,
    #[serde(with = "serde_ahash_map")]
    pub options: AHashMap<String, i32>,
}

/// Metadata extracted from a `uniform <type> <name>; // {...}` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UniformMeta {
    pub uniform_name: String,
    pub material_name: String,
    pub glsl_type: String,
    pub default: Option<UniformDefault>,
    pub combo: Option<String>,
    pub hidden: bool,
}

/// All shader metadata extracted from vertex + fragment sources (and their included headers).
#[derive(Debug, Clone, Default)]
pub struct ShaderMetadata {
    /// Combo name -> default integer value.
    pub combos: AHashMap<String, i32>,
    /// Detailed combo definitions.
    pub combo_defs: Vec<ComboDef>,
    /// Material alias name -> uniform metadata.
    pub uniforms: AHashMap<String, UniformMeta>,
    /// GLSL uniform variable name -> uniform metadata.
    pub uniform_by_var: AHashMap<String, UniformMeta>,
    /// Texture slot (0..=8) -> combo name triggered when texture is bound.
    pub texture_combos: Vec<(usize, String)>,
    /// Texture slot (0..=8) -> default texture asset path (e.g. `"_rt_FullFrameBuffer"`).
    pub texture_defaults: Vec<(usize, String)>,
    /// Combos for the channels of a texture (`"components"`), in channel order. A `.tex` flags
    /// which channels are painted.
    pub texture_components: Vec<(usize, Vec<String>)>,
}

static COMBO_COMMENT_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)^\s*//\s*\[COMBO\]\s*(\{.*\})\s*$").unwrap());

static UNIFORM_DECL_RE: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"^\s*uniform\s+(?:(?:highp|mediump|lowp)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s*;?\s*//\s*(\{.*\})\s*$",
    )
    .unwrap()
});

static TRAILING_COMMA_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r",\s*([}\]])").unwrap());

fn parse_lenient_json(raw: &str) -> Option<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(raw) {
        return Some(v);
    }
    let cleaned = TRAILING_COMMA_RE.replace_all(raw, "$1");
    if let Ok(v) = serde_json::from_str::<Value>(&cleaned) {
        return Some(v);
    }
    // Try trimming any trailing garbage after the matching closing brace.
    if let Some(end) = find_matching_brace(&cleaned) {
        if let Ok(v) = serde_json::from_str::<Value>(&cleaned[..=end]) {
            return Some(v);
        }
    }
    None
}

fn find_matching_brace(s: &str) -> Option<usize> {
    let mut depth = 0i32;
    let mut in_str = false;
    let mut escape = false;
    for (i, ch) in s.char_indices() {
        if in_str {
            if escape {
                escape = false;
            } else if ch == '\\' {
                escape = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

fn json_to_i32(v: &Value) -> Option<i32> {
    match v {
        Value::Number(n) => n
            .as_i64()
            .map(|x| x as i32)
            .or_else(|| n.as_f64().map(|x| x as i32)),
        Value::Bool(b) => Some(if *b { 1 } else { 0 }),
        Value::String(s) => {
            let trimmed = s.trim();
            if let Ok(i) = trimmed.parse::<i32>() {
                Some(i)
            } else if let Ok(f) = trimmed.parse::<f32>() {
                Some(f as i32)
            } else if trimmed.eq_ignore_ascii_case("true") {
                Some(1)
            } else if trimmed.eq_ignore_ascii_case("false") {
                Some(0)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn parse_float_list(s: &str) -> Vec<f32> {
    s.split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<f32>().ok())
        .collect()
}

fn parse_uniform_default(glsl_type: &str, v: &Value) -> Option<UniformDefault> {
    let is_sampler = glsl_type.starts_with("sampler") || glsl_type.starts_with("usampler") || glsl_type.starts_with("isampler");
    if is_sampler {
        return v.as_str().map(|s| UniformDefault::String(s.to_string()));
    }

    match glsl_type {
        "int" | "uint" | "bool" => json_to_i32(v).map(UniformDefault::Int),
        "float" => match v {
            Value::Number(n) => n.as_f64().map(|x| UniformDefault::Float(x as f32)),
            Value::Bool(b) => Some(UniformDefault::Float(if *b { 1.0 } else { 0.0 })),
            Value::String(s) => s.trim().parse::<f32>().ok().map(UniformDefault::Float),
            _ => None,
        },
        "vec2" => {
            let vals = match v {
                Value::String(s) => parse_float_list(s),
                Value::Number(n) => vec![n.as_f64().unwrap_or(0.0) as f32; 2],
                Value::Array(arr) => arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect(),
                _ => Vec::new(),
            };
            if vals.len() >= 2 {
                Some(UniformDefault::Vec2([vals[0], vals[1]]))
            } else if vals.len() == 1 {
                Some(UniformDefault::Vec2([vals[0], vals[0]]))
            } else {
                None
            }
        }
        "vec3" => {
            let vals = match v {
                Value::String(s) => parse_float_list(s),
                Value::Number(n) => vec![n.as_f64().unwrap_or(0.0) as f32; 3],
                Value::Array(arr) => arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect(),
                _ => Vec::new(),
            };
            if vals.len() >= 3 {
                Some(UniformDefault::Vec3([vals[0], vals[1], vals[2]]))
            } else if vals.len() == 1 {
                Some(UniformDefault::Vec3([vals[0], vals[0], vals[0]]))
            } else {
                None
            }
        }
        "vec4" => {
            let vals = match v {
                Value::String(s) => parse_float_list(s),
                Value::Number(n) => vec![n.as_f64().unwrap_or(0.0) as f32; 4],
                Value::Array(arr) => arr.iter().filter_map(|x| x.as_f64().map(|f| f as f32)).collect(),
                _ => Vec::new(),
            };
            if vals.len() >= 4 {
                Some(UniformDefault::Vec4([vals[0], vals[1], vals[2], vals[3]]))
            } else if vals.len() == 3 {
                Some(UniformDefault::Vec4([vals[0], vals[1], vals[2], 1.0]))
            } else if vals.len() == 1 {
                Some(UniformDefault::Vec4([vals[0], vals[0], vals[0], vals[0]]))
            } else {
                None
            }
        }
        _ => match v {
            Value::String(s) => Some(UniformDefault::String(s.clone())),
            Value::Number(n) => n.as_f64().map(|x| UniformDefault::Float(x as f32)),
            _ => None,
        },
    }
}

fn parse_texture_slot(var_name: &str) -> Option<usize> {
    let rest = var_name.strip_prefix("g_Texture")?;
    if rest.len() == 1 {
        let digit = rest.as_bytes()[0];
        if digit.is_ascii_digit() {
            return Some((digit - b'0') as usize);
        }
    }
    None
}

/// Extract Wallpaper Engine combo definitions, uniform aliases/defaults, and texture slot combos
/// from one or more shader sources (typically include-expanded vertex and fragment sources).
pub fn parse_metadata(sources: &[&str]) -> ShaderMetadata {
    let mut meta = ShaderMetadata::default();

    for src in sources {
        for line in src.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }

            if let Some(caps) = COMBO_COMMENT_RE.captures(trimmed) {
                if let Some(json_str) = caps.get(1).map(|m| m.as_str()) {
                    if let Some(val) = parse_lenient_json(json_str) {
                        if let Some(combo_name) = val.get("combo").and_then(|v| v.as_str()) {
                            let combo_name = combo_name.trim().to_string();
                            if combo_name.is_empty() {
                                continue;
                            }
                            let explicit_default = val.get("default").and_then(json_to_i32);
                            let default_val = explicit_default.unwrap_or(0);
                            let material = val
                                .get("material")
                                .and_then(|v| v.as_str())
                                .map(|s| s.to_string());
                            let mut options = AHashMap::new();
                            if let Some(obj) = val.get("options").and_then(|v| v.as_object()) {
                                for (k, ov) in obj {
                                    if let Some(iv) = json_to_i32(ov) {
                                        options.insert(k.clone(), iv);
                                    }
                                }
                            }

                            // Only define combo macros that have an explicit default value.
                            // Combos with no default (e.g. `// [COMBO] {"combo":"SKINNING"}`)
                            // remain undefined so `#ifdef` is false while `#if` evaluates to 0.
                            if let Some(def_v) = explicit_default {
                                meta.combos.entry(combo_name.clone()).or_insert(def_v);
                            }
                            meta.combo_defs.push(ComboDef {
                                name: combo_name,
                                material,
                                default: default_val,
                                options,
                            });
                        }
                    }
                }
                continue;
            }

            if let Some(caps) = UNIFORM_DECL_RE.captures(trimmed) {
                let glsl_type = caps.get(1).map(|m| m.as_str()).unwrap_or("").to_string();
                let uniform_name = caps.get(2).map(|m| m.as_str()).unwrap_or("").to_string();
                let json_str = caps.get(3).map(|m| m.as_str()).unwrap_or("");

                if let Some(val) = parse_lenient_json(json_str) {
                    let material_name = val
                        .get("material")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| uniform_name.clone());
                    let default = val
                        .get("default")
                        .and_then(|v| parse_uniform_default(&glsl_type, v));
                    let combo = val
                        .get("combo")
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                    let hidden = val
                        .get("hidden")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);

                    // Texture/uniform combos (e.g. `"combo":"NORMALMAP"` on `g_Texture1`) are only
                    // defined by WE when the corresponding texture is actually bound, NOT by default.
                    // We record them in `texture_combos` so callers know which combo to enable.

                    // Texture slot combos & defaults (g_Texture0 .. g_Texture8)
                    if let Some(slot) = parse_texture_slot(&uniform_name) {
                        if let Some(list) = val.get("components").and_then(|v| v.as_array()) {
                            let combos = list
                                .iter()
                                .map(|c| c.get("combo").and_then(|v| v.as_str()).unwrap_or("").to_string())
                                .collect();
                            meta.texture_components.push((slot, combos));
                        }
                        if let Some(ref c) = combo {
                            let entry = (slot, c.clone());
                            if !meta.texture_combos.contains(&entry) {
                                meta.texture_combos.push(entry);
                            }
                        }
                        if let Some(UniformDefault::String(ref def_tex)) = default {
                            let entry = (slot, def_tex.clone());
                            if !meta.texture_defaults.contains(&entry) {
                                meta.texture_defaults.push(entry);
                            }
                        }
                    }

                    let um = UniformMeta {
                        uniform_name: uniform_name.clone(),
                        material_name: material_name.clone(),
                        glsl_type,
                        default,
                        combo,
                        hidden,
                    };
                    meta.uniform_by_var.insert(uniform_name, um.clone());
                    meta.uniforms.insert(material_name, um);
                }
            }
        }
    }

    meta
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_metadata_combos_and_uniforms() {
        let src = r#"
// [COMBO] {"material":"ui_editor_properties_lighting","combo":"LIGHTING","default":0}
// [COMBO] {"material":"mode","combo":"MODE","type":"options","default":2,"options":{"A":0,"B":1,"C":2}}
uniform float u_Speed; // {"material":"speed","default":1.5,"range":[0,5]}
uniform vec3 g_Tint; // {"material":"tint","type":"color","default":"1 0.5 0.25"}
uniform sampler2D g_Texture1; // {"label":"Mask","combo":"MASK","default":"util/white"}
//uniform vec3 g_CommentedOut; // {"material":"ignored","default":"0 0 0"}
"#;
        let meta = parse_metadata(&[src]);
        assert_eq!(meta.combos.get("LIGHTING"), Some(&0));
        assert_eq!(meta.combos.get("MODE"), Some(&2));
        assert!(meta.combos.get("MASK").is_none());
        assert_eq!(
            meta.uniforms.get("speed").and_then(|u| u.default.clone()),
            Some(UniformDefault::Float(1.5))
        );
        assert_eq!(
            meta.uniforms.get("speed").map(|u| u.uniform_name.as_str()),
            Some("u_Speed")
        );
        assert_eq!(
            meta.uniforms.get("tint").and_then(|u| u.default.clone()),
            Some(UniformDefault::Vec3([1.0, 0.5, 0.25]))
        );
        assert!(meta.uniforms.get("ignored").is_none());
        assert_eq!(meta.texture_combos, vec![(1, "MASK".to_string())]);
        assert_eq!(meta.texture_defaults, vec![(1, "util/white".to_string())]);
    }
}
