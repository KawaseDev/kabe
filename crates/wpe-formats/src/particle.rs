use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use serde_json::{Map, Value};
use wpe_core::{AssetResolver, strip_bom};

use crate::scene::FromWeValue;

/// Box-shaped random particle emitter (`boxrandom`).
#[derive(Debug, Clone)]
pub struct BoxRandomEmitter {
    pub id: i32,
    pub rate: f32,
    pub instantaneous: u32,
    pub origin: Vec3,
    pub directions: Vec3,
    pub distancemin: Vec3,
    pub distancemax: Vec3,
    pub speedmin: f32,
    pub speedmax: f32,
    pub duration: f32,
    pub controlpoint: i32,
    pub audio_mode: u32,
    pub audio_bounds: Vec2,
}

impl Default for BoxRandomEmitter {
    fn default() -> Self {
        Self {
            id: 0,
            rate: 5.0,
            instantaneous: 0,
            origin: Vec3::ZERO,
            directions: Vec3::ONE,
            distancemin: Vec3::ZERO,
            distancemax: Vec3::splat(256.0),
            speedmin: 0.0,
            speedmax: 0.0,
            duration: 0.0,
            controlpoint: 0,
            audio_mode: 0,
            audio_bounds: Vec2::new(0.0, 1.0),
        }
    }
}

/// Sphere-shaped random particle emitter (`sphererandom`).
#[derive(Debug, Clone)]
pub struct SphereRandomEmitter {
    pub id: i32,
    pub rate: f32,
    pub instantaneous: u32,
    pub origin: Vec3,
    pub directions: Vec3,
    pub distancemin: Vec3,
    pub distancemax: Vec3,
    pub speedmin: f32,
    pub speedmax: f32,
    pub duration: f32,
    pub controlpoint: i32,
    pub sign: Vec3,
    pub flags: u32,
    pub audio_mode: u32,
    pub audio_bounds: Vec2,
}

impl Default for SphereRandomEmitter {
    fn default() -> Self {
        Self {
            id: 0,
            rate: 5.0,
            instantaneous: 0,
            origin: Vec3::ZERO,
            directions: Vec3::ONE,
            distancemin: Vec3::ZERO,
            distancemax: Vec3::splat(256.0),
            speedmin: 0.0,
            speedmax: 0.0,
            duration: 0.0,
            controlpoint: 0,
            sign: Vec3::ZERO,
            flags: 0,
            audio_mode: 0,
            audio_bounds: Vec2::new(0.0, 1.0),
        }
    }
}

/// Particle emitter specification.
#[derive(Debug, Clone)]
pub enum ParticleEmitter {
    BoxRandom(BoxRandomEmitter),
    SphereRandom(SphereRandomEmitter),
    Unknown { name: String, raw: Value },
}

/// Particle initializer specification.
#[derive(Debug, Clone)]
pub enum ParticleInitializer {
    LifetimeRandom {
        min: f32,
        max: f32,
        exponent: f32,
    },
    SizeRandom {
        min: f32,
        max: f32,
        exponent: f32,
    },
    AlphaRandom {
        min: f32,
        max: f32,
        exponent: f32,
    },
    /// Normalized `0.0..=1.0` RGB min/max bounds (auto-scaled from WE's `0..255` representation).
    ColorRandom {
        min: Vec3,
        max: Vec3,
        exponent: f32,
    },
    VelocityRandom {
        min: Vec3,
        max: Vec3,
    },
    RotationRandom {
        min: Vec3,
        max: Vec3,
    },
    AngularVelocityRandom {
        min: Vec3,
        max: Vec3,
    },
    TurbulentVelocityRandom {
        speedmin: f32,
        speedmax: f32,
        scale: f32,
        timescale: f32,
        offset: f32,
        phasemax: f32,
        forward: Vec3,
        up: Vec3,
    },
    MapSequenceAroundControlPoint {
        count: u32,
        controlpoint: i32,
        speedmin: Vec3,
        speedmax: Vec3,
    },
    MapSequenceBetweenControlPoints {
        count: u32,
        start_cp: i32,
        end_cp: i32,
    },
    Unknown {
        name: String,
        raw: Value,
    },
}

/// Particle per-frame simulation operator.
#[derive(Debug, Clone)]
pub enum ParticleOperator {
    Movement {
        drag: f32,
        gravity: Vec3,
    },
    AngularMovement {
        drag: f32,
        force: Vec3,
    },
    AlphaFade {
        fadeintime: f32,
        fadeouttime: f32,
    },
    AlphaChange {
        starttime: f32,
        endtime: f32,
        startvalue: f32,
        endvalue: f32,
    },
    SizeChange {
        starttime: f32,
        endtime: f32,
        startvalue: f32,
        endvalue: f32,
    },
    ColorChange {
        starttime: f32,
        endtime: f32,
        startvalue: Vec3,
        endvalue: Vec3,
    },
    OscillateAlpha {
        frequencymin: f32,
        frequencymax: f32,
        scalemin: f32,
        scalemax: f32,
        phasemin: f32,
        phasemax: f32,
    },
    OscillateSize {
        frequencymin: f32,
        frequencymax: f32,
        scalemin: f32,
        scalemax: f32,
        phasemin: f32,
        phasemax: f32,
    },
    OscillatePosition {
        frequencymin: f32,
        frequencymax: f32,
        scalemin: f32,
        scalemax: f32,
        phasemin: f32,
        phasemax: f32,
        mask: Vec3,
    },
    Turbulence {
        scale: f32,
        timescale: f32,
        speedmin: f32,
        speedmax: f32,
        phasemin: f32,
        phasemax: f32,
        mask: Vec3,
    },
    Vortex {
        axis: Vec3,
        offset: Vec3,
        controlpoint: i32,
        distancemin: f32,
        distancemax: f32,
        speedmin: f32,
        speedmax: f32,
        ring_radius: f32,
        ring_width: f32,
        ring_pull_force: f32,
        flags: u32,
    },
    ControlPointAttract {
        controlpoint: i32,
        origin: Vec3,
        scale: f32,
        threshold: f32,
    },
    CollisionBounds {
        bounce: f32,
        behavior: String,
    },
    CollisionPlane {
        bounce: f32,
        distance: f32,
        plane: Vec3,
        behavior: String,
    },
    Unknown {
        name: String,
        raw: Value,
    },
}

/// Particle renderer specification.
#[derive(Debug, Clone)]
pub enum ParticleRenderer {
    Sprite {
        orientation: String,
        flags: u32,
    },
    SpriteTrail {
        length: f32,
        minlength: f32,
        maxlength: f32,
    },
    Rope {
        subdivision: u32,
    },
    RopeTrail {
        length: f32,
        subdivision: u32,
    },
    Unknown {
        name: String,
        raw: Value,
    },
}

/// Particle control point definition.
#[derive(Debug, Clone)]
pub struct ParticleControlPoint {
    pub id: i32,
    pub flags: u32,
    pub offset: Vec3,
    pub lock_offset: bool,
}

impl Default for ParticleControlPoint {
    fn default() -> Self {
        Self {
            id: 0,
            flags: 0,
            offset: Vec3::ZERO,
            lock_offset: false,
        }
    }
}

/// Child particle system reference.
#[derive(Debug, Clone)]
pub struct ParticleChild {
    pub name: String,
    pub kind: String,
    pub maxcount: u32,
    pub controlpoint_start_index: i32,
    pub probability: f32,
    pub origin: Vec3,
    pub scale: Vec3,
    pub angles: Vec3,
}

/// Fully parsed Wallpaper Engine particle system definition (`particles/*.json`).
#[derive(Debug, Clone)]
pub struct ParticleDef {
    pub material: String,
    pub animationmode: String,
    pub sequencemultiplier: f32,
    pub maxcount: u32,
    pub starttime: f32,
    pub flags: u32,
    pub emitters: Vec<ParticleEmitter>,
    pub initializers: Vec<ParticleInitializer>,
    pub operators: Vec<ParticleOperator>,
    pub renderers: Vec<ParticleRenderer>,
    pub controlpoints: Vec<ParticleControlPoint>,
    pub children: Vec<ParticleChild>,
}

impl Default for ParticleDef {
    fn default() -> Self {
        Self {
            material: String::new(),
            animationmode: "sequence".to_string(),
            sequencemultiplier: 1.0,
            maxcount: 100,
            starttime: 0.0,
            flags: 0,
            emitters: Vec::new(),
            initializers: Vec::new(),
            operators: Vec::new(),
            renderers: Vec::new(),
            controlpoints: Vec::new(),
            children: Vec::new(),
        }
    }
}

impl ParticleDef {
    pub fn load(resolver: &AssetResolver, path: &str) -> Result<Self> {
        let s = resolver
            .read_string(path)
            .with_context(|| format!("failed to read particle {path}"))?;
        Self::parse_str(&s).with_context(|| format!("failed to parse particle {path}"))
    }

    pub fn parse_str(text: &str) -> Result<Self> {
        let root: Value = serde_json::from_str(strip_bom(text))
            .context("failed to parse particle JSON")?;
        Self::from_json(&root)
    }

    pub fn parse_bytes(bytes: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(bytes);
        Self::parse_str(&text)
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let obj = root
            .as_object()
            .context("particle JSON root is not an object")?;

        let material = obj
            .get("material")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let animationmode = obj
            .get("animationmode")
            .and_then(|v| v.as_str())
            .unwrap_or("sequence")
            .to_string();
        let sequencemultiplier = get_f32(obj, "sequencemultiplier", 1.0);
        let maxcount = get_i32(obj, "maxcount", 100).max(0) as u32;
        let starttime = get_f32(obj, "starttime", 0.0);
        let flags = get_u32(obj, "flags", 0);

        let emitters = obj
            .get("emitter")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_emitter).collect())
            .unwrap_or_default();

        let initializers = obj
            .get("initializer")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_initializer).collect())
            .unwrap_or_default();

        let operators = obj
            .get("operator")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_operator).collect())
            .unwrap_or_default();

        let mut renderers: Vec<ParticleRenderer> = obj
            .get("renderer")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_renderer).collect())
            .unwrap_or_default();
        if renderers.is_empty() {
            renderers.push(ParticleRenderer::Sprite {
                orientation: "screen".to_string(),
                flags: 0,
            });
        }

        let controlpoints = obj
            .get("controlpoint")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_controlpoint).collect())
            .unwrap_or_default();

        let children = obj
            .get("children")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().filter_map(parse_child).collect())
            .unwrap_or_default();

        Ok(Self {
            material,
            animationmode,
            sequencemultiplier,
            maxcount,
            starttime,
            flags,
            emitters,
            initializers,
            operators,
            renderers,
            controlpoints,
            children,
        })
    }
}

fn get_f32(obj: &Map<String, Value>, key: &str, default: f32) -> f32 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| f32::from_json_value(v, default))
        .unwrap_or(default)
}

fn get_i32(obj: &Map<String, Value>, key: &str, default: i32) -> i32 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| i32::from_json_value(v, default))
        .unwrap_or(default)
}

fn get_u32(obj: &Map<String, Value>, key: &str, default: u32) -> u32 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| i32::from_json_value(v, default as i32).max(0) as u32)
        .unwrap_or(default)
}

fn get_vec2(obj: &Map<String, Value>, key: &str, default: Vec2) -> Vec2 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| Vec2::from_json_value(v, default))
        .unwrap_or(default)
}

fn get_vec3(obj: &Map<String, Value>, key: &str, default: Vec3) -> Vec3 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| Vec3::from_json_value(v, default))
        .unwrap_or(default)
}

fn get_str(obj: &Map<String, Value>, key: &str, default: &str) -> String {
    obj.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn parse_emitter(v: &Value) -> Option<ParticleEmitter> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "");
    match name.to_ascii_lowercase().as_str() {
        "boxrandom" => Some(ParticleEmitter::BoxRandom(BoxRandomEmitter {
            id: get_i32(obj, "id", 0),
            rate: get_f32(obj, "rate", 5.0),
            instantaneous: get_u32(obj, "instantaneous", 0),
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            directions: get_vec3(obj, "directions", Vec3::ONE),
            distancemin: get_vec3(obj, "distancemin", Vec3::ZERO),
            distancemax: get_vec3(obj, "distancemax", Vec3::splat(256.0)),
            speedmin: get_f32(obj, "speedmin", 0.0),
            speedmax: get_f32(obj, "speedmax", 0.0),
            duration: get_f32(obj, "duration", 0.0),
            controlpoint: get_i32(obj, "controlpoint", 0),
            audio_mode: get_u32(obj, "audioprocessingmode", 0),
            audio_bounds: get_vec2(obj, "audioprocessingbounds", Vec2::new(0.0, 1.0)),
        })),
        "sphererandom" => Some(ParticleEmitter::SphereRandom(SphereRandomEmitter {
            id: get_i32(obj, "id", 0),
            rate: get_f32(obj, "rate", 5.0),
            instantaneous: get_u32(obj, "instantaneous", 0),
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            directions: get_vec3(obj, "directions", Vec3::ONE),
            distancemin: get_vec3(obj, "distancemin", Vec3::ZERO),
            distancemax: get_vec3(obj, "distancemax", Vec3::splat(256.0)),
            speedmin: get_f32(obj, "speedmin", 0.0),
            speedmax: get_f32(obj, "speedmax", 0.0),
            duration: get_f32(obj, "duration", 0.0),
            controlpoint: get_i32(obj, "controlpoint", 0),
            sign: get_vec3(obj, "sign", Vec3::ZERO),
            flags: get_u32(obj, "flags", 0),
            audio_mode: get_u32(obj, "audioprocessingmode", 0),
            audio_bounds: get_vec2(obj, "audioprocessingbounds", Vec2::new(0.0, 1.0)),
        })),
        _ => Some(ParticleEmitter::Unknown {
            name,
            raw: v.clone(),
        }),
    }
}

fn parse_initializer(v: &Value) -> Option<ParticleInitializer> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "");
    match name.to_ascii_lowercase().as_str() {
        "lifetimerandom" => Some(ParticleInitializer::LifetimeRandom {
            min: get_f32(obj, "min", 1.0),
            max: get_f32(obj, "max", 1.0),
            exponent: get_f32(obj, "exponent", 1.0),
        }),
        "sizerandom" => Some(ParticleInitializer::SizeRandom {
            min: get_f32(obj, "min", 10.0),
            max: get_f32(obj, "max", 20.0),
            exponent: get_f32(obj, "exponent", 1.0),
        }),
        "alpharandom" => Some(ParticleInitializer::AlphaRandom {
            min: get_f32(obj, "min", 1.0),
            max: get_f32(obj, "max", 1.0),
            exponent: get_f32(obj, "exponent", 1.0),
        }),
        "colorrandom" => {
            let mut min = get_vec3(obj, "min", Vec3::splat(255.0));
            let mut max = get_vec3(obj, "max", Vec3::splat(255.0));
            if min.max_element() > 1.0 || max.max_element() > 1.0 {
                min /= 255.0;
                max /= 255.0;
            }
            Some(ParticleInitializer::ColorRandom {
                min,
                max,
                exponent: get_f32(obj, "exponent", 1.0),
            })
        }
        "velocityrandom" => Some(ParticleInitializer::VelocityRandom {
            min: get_vec3(obj, "min", Vec3::ZERO),
            max: get_vec3(obj, "max", Vec3::ZERO),
        }),
        "rotationrandom" => Some(ParticleInitializer::RotationRandom {
            min: get_vec3(obj, "min", Vec3::ZERO),
            max: get_vec3(obj, "max", Vec3::ZERO),
        }),
        "angularvelocityrandom" => Some(ParticleInitializer::AngularVelocityRandom {
            min: get_vec3(obj, "min", Vec3::ZERO),
            max: get_vec3(obj, "max", Vec3::ZERO),
        }),
        "turbulentvelocityrandom" => Some(ParticleInitializer::TurbulentVelocityRandom {
            speedmin: get_f32(obj, "speedmin", 100.0),
            speedmax: get_f32(obj, "speedmax", 250.0),
            scale: get_f32(obj, "scale", 1.0),
            timescale: get_f32(obj, "timescale", 1.0),
            offset: get_f32(obj, "offset", 0.0),
            phasemax: get_f32(obj, "phasemax", 0.0),
            forward: get_vec3(obj, "forward", Vec3::new(0.0, 1.0, 0.0)),
            up: get_vec3(obj, "up", Vec3::new(0.0, 0.0, 1.0)),
        }),
        "mapsequencearoundcontrolpoint" => Some(ParticleInitializer::MapSequenceAroundControlPoint {
            count: get_u32(obj, "count", 10),
            controlpoint: get_i32(obj, "controlpoint", 0),
            speedmin: get_vec3(obj, "speedmin", Vec3::ZERO),
            speedmax: get_vec3(obj, "speedmax", Vec3::ZERO),
        }),
        "mapsequencebetweencontrolpoints" => {
            Some(ParticleInitializer::MapSequenceBetweenControlPoints {
                count: get_u32(obj, "count", 10),
                start_cp: get_i32(obj, "controlpointstartindex", 0),
                end_cp: get_i32(obj, "controlpointendindex", 1),
            })
        }
        _ => Some(ParticleInitializer::Unknown {
            name,
            raw: v.clone(),
        }),
    }
}

fn parse_operator(v: &Value) -> Option<ParticleOperator> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "");
    match name.to_ascii_lowercase().as_str() {
        "movement" => Some(ParticleOperator::Movement {
            drag: get_f32(obj, "drag", 0.0),
            gravity: get_vec3(obj, "gravity", Vec3::ZERO),
        }),
        "angularmovement" => Some(ParticleOperator::AngularMovement {
            drag: get_f32(obj, "drag", 0.0),
            force: get_vec3(obj, "force", Vec3::ZERO),
        }),
        "alphafade" => Some(ParticleOperator::AlphaFade {
            fadeintime: get_f32(obj, "fadeintime", 0.5),
            fadeouttime: get_f32(obj, "fadeouttime", 0.5),
        }),
        "alphachange" => Some(ParticleOperator::AlphaChange {
            starttime: get_f32(obj, "starttime", 0.0),
            endtime: get_f32(obj, "endtime", 1.0),
            startvalue: get_f32(obj, "startvalue", 1.0),
            endvalue: get_f32(obj, "endvalue", 0.0),
        }),
        "sizechange" => Some(ParticleOperator::SizeChange {
            starttime: get_f32(obj, "starttime", 0.0),
            endtime: get_f32(obj, "endtime", 1.0),
            startvalue: get_f32(obj, "startvalue", 1.0),
            endvalue: get_f32(obj, "endvalue", 0.0),
        }),
        "colorchange" => Some(ParticleOperator::ColorChange {
            starttime: get_f32(obj, "starttime", 0.0),
            endtime: get_f32(obj, "endtime", 1.0),
            startvalue: get_vec3(obj, "startvalue", Vec3::ONE),
            endvalue: get_vec3(obj, "endvalue", Vec3::ONE),
        }),
        "oscillatealpha" => Some(ParticleOperator::OscillateAlpha {
            frequencymin: get_f32(obj, "frequencymin", 1.0),
            frequencymax: get_f32(obj, "frequencymax", get_f32(obj, "frequencymin", 1.0)),
            scalemin: get_f32(obj, "scalemin", 0.0),
            scalemax: get_f32(obj, "scalemax", 1.0),
            phasemin: get_f32(obj, "phasemin", 0.0),
            phasemax: get_f32(obj, "phasemax", std::f32::consts::TAU),
        }),
        "oscillatesize" => Some(ParticleOperator::OscillateSize {
            frequencymin: get_f32(obj, "frequencymin", 1.0),
            frequencymax: get_f32(obj, "frequencymax", get_f32(obj, "frequencymin", 1.0)),
            scalemin: get_f32(obj, "scalemin", 0.5),
            scalemax: get_f32(obj, "scalemax", 1.5),
            phasemin: get_f32(obj, "phasemin", 0.0),
            phasemax: get_f32(obj, "phasemax", std::f32::consts::TAU),
        }),
        "oscillateposition" => Some(ParticleOperator::OscillatePosition {
            frequencymin: get_f32(obj, "frequencymin", 1.0),
            frequencymax: get_f32(obj, "frequencymax", get_f32(obj, "frequencymin", 1.0)),
            scalemin: get_f32(obj, "scalemin", 0.0),
            scalemax: get_f32(obj, "scalemax", 10.0),
            phasemin: get_f32(obj, "phasemin", 0.0),
            phasemax: get_f32(obj, "phasemax", std::f32::consts::TAU),
            mask: get_vec3(obj, "mask", Vec3::new(1.0, 1.0, 0.0)),
        }),
        "turbulence" => Some(ParticleOperator::Turbulence {
            scale: get_f32(obj, "scale", 0.01),
            timescale: get_f32(obj, "timescale", 1.0),
            speedmin: get_f32(obj, "speedmin", 100.0),
            speedmax: get_f32(obj, "speedmax", 250.0),
            phasemin: get_f32(obj, "phasemin", 0.0),
            phasemax: get_f32(obj, "phasemax", 0.0),
            mask: get_vec3(obj, "mask", Vec3::new(1.0, 1.0, 0.0)),
        }),
        "vortex" => Some(ParticleOperator::Vortex {
            axis: get_vec3(obj, "axis", Vec3::Z),
            offset: get_vec3(obj, "offset", Vec3::ZERO),
            controlpoint: get_i32(obj, "controlpoint", 0),
            distancemin: get_f32(obj, "distanceinner", get_f32(obj, "distancemin", 0.0)),
            distancemax: get_f32(obj, "distanceouter", get_f32(obj, "distancemax", 500.0)),
            speedmin: get_f32(obj, "speedinner", get_f32(obj, "speedmin", 100.0)),
            speedmax: get_f32(obj, "speedouter", get_f32(obj, "speedmax", 100.0)),
            ring_radius: get_f32(obj, "ringradius", 0.0),
            ring_width: get_f32(obj, "ringwidth", 0.0),
            ring_pull_force: get_f32(obj, "ringpullforce", 0.0),
            flags: get_u32(obj, "flags", 0),
        }),
        "controlpointattract" => Some(ParticleOperator::ControlPointAttract {
            controlpoint: get_i32(obj, "controlpoint", 0),
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            scale: get_f32(obj, "scale", 100.0),
            threshold: get_f32(obj, "threshold", 500.0),
        }),
        "collisionbounds" => Some(ParticleOperator::CollisionBounds {
            bounce: get_f32(obj, "bouncefactor", 1.0),
            behavior: get_str(obj, "behavior", "bounce"),
        }),
        "collisionplane" => Some(ParticleOperator::CollisionPlane {
            bounce: get_f32(obj, "bouncefactor", 1.0),
            distance: get_f32(obj, "distance", 0.0),
            plane: get_vec3(obj, "plane", Vec3::Y),
            behavior: get_str(obj, "behavior", "bounce"),
        }),
        _ => Some(ParticleOperator::Unknown {
            name,
            raw: v.clone(),
        }),
    }
}

fn parse_renderer(v: &Value) -> Option<ParticleRenderer> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "sprite");
    match name.to_ascii_lowercase().as_str() {
        "sprite" => Some(ParticleRenderer::Sprite {
            orientation: get_str(obj, "orientation", "screen"),
            flags: get_u32(obj, "flags", 0),
        }),
        "spritetrail" => Some(ParticleRenderer::SpriteTrail {
            length: get_f32(obj, "length", 0.05),
            minlength: get_f32(obj, "minlength", 0.0),
            maxlength: get_f32(obj, "maxlength", 1000.0),
        }),
        "rope" => Some(ParticleRenderer::Rope {
            subdivision: get_u32(obj, "subdivision", 4),
        }),
        "ropetrail" => Some(ParticleRenderer::RopeTrail {
            length: get_f32(obj, "length", 1.0),
            subdivision: get_u32(obj, "subdivision", 4),
        }),
        _ => Some(ParticleRenderer::Unknown {
            name,
            raw: v.clone(),
        }),
    }
}

fn parse_controlpoint(v: &Value) -> Option<ParticleControlPoint> {
    let obj = v.as_object()?;
    Some(ParticleControlPoint {
        id: get_i32(obj, "id", 0),
        flags: get_u32(obj, "flags", 0),
        offset: get_vec3(obj, "offset", Vec3::ZERO),
        lock_offset: obj
            .get("lockoffset")
            .map(|x| bool::from_json_value(x, false))
            .unwrap_or(false),
    })
}

fn parse_child(v: &Value) -> Option<ParticleChild> {
    let obj = v.as_object()?;
    Some(ParticleChild {
        name: get_str(obj, "name", ""),
        kind: get_str(obj, "type", "static"),
        maxcount: get_u32(obj, "maxcount", 20),
        controlpoint_start_index: get_i32(obj, "controlpointstartindex", 0),
        probability: get_f32(obj, "probability", 1.0),
        origin: get_vec3(obj, "origin", Vec3::ZERO),
        scale: get_vec3(obj, "scale", Vec3::ONE),
        angles: get_vec3(obj, "angles", Vec3::ZERO),
    })
}
