use ahash::AHashMap;
use anyhow::{Context, Result};
use glam::Vec2;
use serde_json::Value;
use wpe_core::{AssetResolver, sanitize_jsonc};

use crate::scene::{
    DynamicVal, FromWeValue, ShaderValue, parse_combos, parse_shader_constants,
    parse_texture_slots,
};

/// Parsed Wallpaper Engine model definition (`models/*.json`).
#[derive(Debug, Clone, Default)]
pub struct ModelData {
    pub material: String,
    pub puppet: Option<String>,
    pub width: Option<f32>,
    pub height: Option<f32>,
    pub autosize: bool,
    pub crop_offset: Vec2,
    pub fullscreen: bool,
    pub solid_layer: bool,
    pub passthrough: bool,
    pub no_padding: bool,
}

impl ModelData {
    pub fn load(resolver: &AssetResolver, path: &str) -> Result<Self> {
        let s = resolver
            .read_string(path)
            .with_context(|| format!("failed to read model {path}"))?;
        Self::parse_str(&s).with_context(|| format!("failed to parse model {path}"))
    }

    pub fn parse_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(&sanitize_jsonc(text))
            .context("failed to parse model JSON")?;
        Self::from_json(&root)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(bytes);
        Self::parse_str(&text)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let obj = root
            .as_object()
            .context("model JSON root is not an object")?;
        Ok(Self {
            material: obj
                .get("material")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            puppet: obj
                .get("puppet")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string()),
            width: obj
                .get("width")
                .and_then(|v| if v.is_null() { None } else { Some(f32::from_json_value(v, 0.0)) }),
            height: obj
                .get("height")
                .and_then(|v| if v.is_null() { None } else { Some(f32::from_json_value(v, 0.0)) }),
            autosize: obj
                .get("autosize")
                .map(|v| bool::from_json_value(v, false))
                .unwrap_or(false),
            crop_offset: obj
                .get("cropoffset")
                .map(|v| Vec2::from_json_value(v, Vec2::ZERO))
                .unwrap_or(Vec2::ZERO),
            fullscreen: obj
                .get("fullscreen")
                .map(|v| bool::from_json_value(v, false))
                .unwrap_or(false),
            solid_layer: obj
                .get("solidlayer")
                .map(|v| bool::from_json_value(v, false))
                .unwrap_or(false),
            passthrough: obj
                .get("passthrough")
                .map(|v| bool::from_json_value(v, false))
                .unwrap_or(false),
            no_padding: obj
                .get("nopadding")
                .map(|v| bool::from_json_value(v, false))
                .unwrap_or(false),
        })
    }
}

/// A single shader pass inside a `.json` material file.
#[derive(Debug, Clone, Default)]
pub struct MaterialPass {
    pub shader: String,
    pub blending: String,
    pub cullmode: String,
    pub depthtest: String,
    pub depthwrite: String,
    pub alphawriting: Option<String>,
    /// Texture asset names indexed by texture unit slot (`None` = empty/unbound slot).
    pub textures: Vec<Option<String>>,
    pub usertextures: Vec<Option<Value>>,
    pub combos: AHashMap<String, i32>,
    pub constantshadervalues: AHashMap<String, DynamicVal<ShaderValue>>,
}

/// Parsed Wallpaper Engine material (`materials/*.json`).
#[derive(Debug, Clone, Default)]
pub struct MaterialData {
    pub passes: Vec<MaterialPass>,
}

impl MaterialData {
    pub fn load(resolver: &AssetResolver, path: &str) -> Result<Self> {
        let s = resolver
            .read_string(path)
            .with_context(|| format!("failed to read material {path}"))?;
        Self::parse_str(&s).with_context(|| format!("failed to parse material {path}"))
    }

    pub fn parse_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(&sanitize_jsonc(text))
            .context("failed to parse material JSON")?;
        Self::from_json(&root)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(bytes);
        Self::parse_str(&text)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let mut passes = Vec::new();
        if let Some(arr) = root.get("passes").and_then(|v| v.as_array()) {
            passes.reserve(arr.len());
            for item in arr {
                let Some(pobj) = item.as_object() else {
                    continue;
                };
                passes.push(MaterialPass {
                    shader: pobj
                        .get("shader")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    blending: pobj
                        .get("blending")
                        .and_then(|v| v.as_str())
                        .unwrap_or("normal")
                        .to_string(),
                    cullmode: pobj
                        .get("cullmode")
                        .and_then(|v| v.as_str())
                        .unwrap_or("nocull")
                        .to_string(),
                    depthtest: pobj
                        .get("depthtest")
                        .and_then(|v| v.as_str())
                        .unwrap_or("disabled")
                        .to_string(),
                    depthwrite: pobj
                        .get("depthwrite")
                        .and_then(|v| v.as_str())
                        .unwrap_or("disabled")
                        .to_string(),
                    alphawriting: pobj
                        .get("alphawriting")
                        .and_then(|v| v.as_str())
                        .map(|s| s.to_string()),
                    textures: pobj
                        .get("textures")
                        .and_then(|v| v.as_array())
                        .map(|a| parse_texture_slots(a))
                        .unwrap_or_default(),
                    usertextures: pobj
                        .get("usertextures")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .map(|x| if x.is_null() { None } else { Some(x.clone()) })
                                .collect()
                        })
                        .unwrap_or_default(),
                    combos: parse_combos(pobj.get("combos")),
                    constantshadervalues: parse_shader_constants(pobj.get("constantshadervalues")),
                });
            }
        }
        Ok(Self { passes })
    }
}

/// Offscreen FBO declaration in `effects/*/effect.json`.
#[derive(Debug, Clone)]
pub struct EffectFbo {
    pub name: String,
    pub scale: f32,
    pub format: String,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub fit: Option<f32>,
    pub unique: bool,
    /// `"uvs": "repeat"`: sampled with wrapping coordinates.
    pub repeat: bool,
    pub conditions: Conditions,
}

impl Default for EffectFbo {
    fn default() -> Self {
        Self {
            name: String::new(),
            scale: 1.0,
            format: "rgba8888".to_string(),
            width: None,
            height: None,
            fit: None,
            unique: false,
            repeat: false,
            conditions: Conditions::default(),
        }
    }
}

/// Texture/FBO binding on an effect pass (`bind: [{ name, index }]`).
#[derive(Debug, Clone)]
pub struct EffectBind {
    pub name: String,
    pub index: usize,
    pub conditions: Conditions,
}

/// `conditions: [{ "COMBO": value }]` on a pass, bind or fbo: it only exists while the combos of
/// the effect have these values.
#[derive(Debug, Clone, Default)]
pub struct Conditions(Vec<(String, i32)>);

impl Conditions {
    fn parse(v: Option<&Value>) -> Self {
        let list = v.and_then(|v| v.as_array()).into_iter().flatten();
        Self(list.flat_map(|c| parse_combos(Some(c))).collect())
    }

    pub fn hold(&self, combos: &AHashMap<String, i32>) -> bool {
        self.0.iter().all(|(k, v)| combos.get(k).copied().unwrap_or(0) == *v)
    }
}

/// A single pass inside `effects/*/effect.json`.
#[derive(Debug, Clone, Default)]
pub struct EffectPass {
    pub material: Option<String>,
    pub bind: Vec<EffectBind>,
    pub command: Option<String>,
    pub source: Option<String>,
    pub target: Option<String>,
    pub conditions: Conditions,
    pub compose: bool,
    pub combos: AHashMap<String, i32>,
    pub constantshadervalues: AHashMap<String, DynamicVal<ShaderValue>>,
    pub textures: Vec<Option<String>>,
    pub usertextures: Vec<Option<Value>>,
}

/// Parsed Wallpaper Engine effect definition (`effects/*/effect.json`).
#[derive(Debug, Clone, Default)]
pub struct EffectData {
    pub name: String,
    pub fbos: Vec<EffectFbo>,
    pub passes: Vec<EffectPass>,
    pub dependencies: Vec<String>,
}

impl EffectData {
    pub fn load(resolver: &AssetResolver, path: &str) -> Result<Self> {
        let s = resolver
            .read_string(path)
            .with_context(|| format!("failed to read effect {path}"))?;
        Self::parse_str(&s).with_context(|| format!("failed to parse effect {path}"))
    }

    pub fn parse_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(&sanitize_jsonc(text))
            .context("failed to parse effect.json")?;
        Self::from_json(&root)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(bytes);
        Self::parse_str(&text)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let obj = root
            .as_object()
            .context("effect.json root is not an object")?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();

        let mut fbos = Vec::new();
        if let Some(arr) = obj.get("fbos").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(fo) = item.as_object() else {
                    continue;
                };
                fbos.push(EffectFbo {
                    name: fo
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string(),
                    scale: fo
                        .get("scale")
                        .map(|v| f32::from_json_value(v, 1.0))
                        .unwrap_or(1.0),
                    format: fo
                        .get("format")
                        .and_then(|v| v.as_str())
                        .unwrap_or("rgba8888")
                        .to_string(),
                    width: fo
                        .get("width")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32),
                    height: fo
                        .get("height")
                        .and_then(|v| v.as_u64())
                        .map(|n| n as u32),
                    fit: fo
                        .get("fit")
                        .and_then(|v| v.as_f64())
                        .map(|n| n as f32),
                    unique: fo
                        .get("unique")
                        .map(|v| bool::from_json_value(v, false))
                        .unwrap_or(false),
                    repeat: fo.get("uvs").and_then(|v| v.as_str()) == Some("repeat"),
                    conditions: Conditions::parse(fo.get("conditions")),
                });
            }
        }

        let mut passes = Vec::new();
        if let Some(arr) = obj.get("passes").and_then(|v| v.as_array()) {
            for item in arr {
                let Some(po) = item.as_object() else {
                    continue;
                };
                let mut bind = Vec::new();
                if let Some(barr) = po.get("bind").and_then(|v| v.as_array()) {
                    for bitem in barr {
                        if let Some(bo) = bitem.as_object() {
                            let bname = bo
                                .get("name")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let bindex = bo
                                .get("index")
                                .map(|v| i32::from_json_value(v, 0).max(0) as usize)
                                .unwrap_or(0);
                            bind.push(EffectBind {
                                name: bname,
                                index: bindex,
                                conditions: Conditions::parse(bo.get("conditions")),
                            });
                        }
                    }
                }
                passes.push(EffectPass {
                    material: po
                        .get("material")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    bind,
                    command: po
                        .get("command")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    source: po
                        .get("source")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    target: po
                        .get("target")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string()),
                    conditions: Conditions::parse(po.get("conditions")),
                    compose: po
                        .get("compose")
                        .map(|v| bool::from_json_value(v, false))
                        .unwrap_or(false),
                    combos: parse_combos(po.get("combos")),
                    constantshadervalues: parse_shader_constants(po.get("constantshadervalues")),
                    textures: po
                        .get("textures")
                        .and_then(|v| v.as_array())
                        .map(|a| parse_texture_slots(a))
                        .unwrap_or_default(),
                    usertextures: po
                        .get("usertextures")
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .map(|x| if x.is_null() { None } else { Some(x.clone()) })
                                .collect()
                        })
                        .unwrap_or_default(),
                });
            }
        }

        let dependencies = obj
            .get("dependencies")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();

        Ok(Self {
            name,
            fbos,
            passes,
            dependencies,
        })
    }
}
