use anyhow::{Context, Result};
use glam::{Vec2, Vec3};
use serde_json::{Map, Value};
use tracing::warn;
use wpe_core::{AssetResolver, strip_bom};

use crate::scene::FromWeValue;

/// Audio response shared by emitters, turbulence and vortex.
#[derive(Debug, Clone, Copy)]
pub struct AudioResponse {
    /// 1 = left, 2 = right, 3 = both channels.
    pub mode: u32,
    pub bounds: Vec2,
    pub exponent: f32,
    /// Inclusive band range in the 16 band spectrum.
    pub bands: (usize, usize),
}

/// Fade in/out of an operator as fractions of the particle lifetime.
#[derive(Debug, Clone, Copy)]
pub struct OperatorBlend {
    pub in_start: f32,
    pub in_end: f32,
    pub out_start: f32,
    pub out_end: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct PeriodicEmission {
    pub duration: (f32, f32),
    pub delay: (f32, f32),
    pub max_per_period: u32,
}

/// `boxrandom` or `sphererandom` emitter.
#[derive(Debug, Clone)]
pub struct ParticleEmitter {
    pub is_box: bool,
    pub rate: f32,
    pub instantaneous: u32,
    pub origin: Vec3,
    pub directions: Vec3,
    pub distancemin: Vec3,
    pub distancemax: Vec3,
    pub speedmin: f32,
    pub speedmax: f32,
    pub duration: f32,
    pub delay: f32,
    pub controlpoint: usize,
    pub sign: Vec3,
    pub one_per_frame: bool,
    pub periodic: Option<PeriodicEmission>,
    pub audio: Option<AudioResponse>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapInput {
    LifetimeFraction,
    MaxLifetime,
    Size,
    Opacity,
    Speed,
    Rotation,
    AngularSpeed,
    DistanceToControlPoint,
    PositionBetweenControlPoints,
    SystemTime,
    Color,
    Position,
    Velocity,
    ControlPoint,
    DeltaToControlPoint,
    DirectionToControlPoint,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapOutput {
    Size,
    Opacity,
    Speed,
    Rotation,
    AngularSpeed,
    Color,
    Position,
    Velocity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapOperation {
    Assign,
    Multiply,
    Add,
    Subtract,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemapTransform {
    None,
    Sine,
    Square,
    Saw,
    Triangle,
    Simplex,
    Fbm,
}

#[derive(Debug, Clone)]
pub struct RemapValue {
    pub input: RemapInput,
    pub output: RemapOutput,
    pub operation: RemapOperation,
    pub transform: RemapTransform,
    pub transform_scale: f32,
    pub octaves: u32,
    pub clamp_input: bool,
    pub clamp_output: bool,
    pub controlpoints: (usize, usize),
    pub input_min: Vec3,
    pub input_max: Vec3,
    pub output_min: Vec3,
    pub output_max: Vec3,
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
    /// RGB bounds scaled from `0..255` to `0..1`.
    ColorRandom {
        min: Vec3,
        max: Vec3,
        exponent: f32,
    },
    HsvColorRandom {
        hue: (f32, f32),
        steps: u32,
        saturation: (f32, f32),
        value: (f32, f32),
    },
    ColorList(Vec<Vec3>),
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
        phasemin: f32,
        phasemax: f32,
        forward: Vec3,
        up: Vec3,
        audio: Option<AudioResponse>,
    },
    PositionOffsetRandom {
        distance: f32,
        directions: Vec3,
        scale: f32,
        timescale: f32,
        octaves: u32,
    },
    MapSequenceAroundControlPoint {
        count: f32,
        controlpoint: usize,
        axis: Vec3,
        bounds: Vec2,
        mirror: bool,
        speedmin: Vec3,
        speedmax: Vec3,
    },
    MapSequenceBetweenControlPoints {
        count: f32,
        start_cp: usize,
        end_cp: usize,
        bounds: Vec2,
        mirror: bool,
        /// 1 = positions, 2 = velocities, 4 = sizes shrink at the ends, 8 = arc.
        flags: u32,
        arc_amount: f32,
        arc_direction: Vec3,
        size_reduction: f32,
    },
    InheritControlPointVelocity {
        controlpoint: usize,
        min: f32,
        max: f32,
    },
    InheritFromEvent(InheritValue),
    Remap(RemapValue),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InheritValue {
    SetColor,
    MultiplyColor,
    SetOpacity,
    MultiplyOpacity,
    SetColorOpacity,
    MultiplyColorOpacity,
    SetVelocity,
    AddVelocity,
    SetSize,
    MultiplySize,
    SetRotation,
    AddRotation,
    SetAngularVelocity,
    AddAngularVelocity,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionBehavior {
    Bounce,
    Slide,
    Stop,
    Delete,
}

#[derive(Debug, Clone)]
pub struct ParticleOperator {
    pub kind: OperatorKind,
    pub blend: Option<OperatorBlend>,
}

/// Value change between two points of the particle lifetime.
#[derive(Debug, Clone, Copy)]
pub struct Change<T> {
    pub starttime: f32,
    pub endtime: f32,
    pub startvalue: T,
    pub endvalue: T,
}

#[derive(Debug, Clone, Copy)]
pub struct Oscillation {
    /// Angular frequency, 6.28 is one cycle per second.
    pub frequency: (f32, f32),
    pub scale: (f32, f32),
    pub phase: (f32, f32),
}

/// Particle per-frame simulation operator.
#[derive(Debug, Clone)]
pub enum OperatorKind {
    Movement {
        drag: f32,
        gravity: Vec3,
        worldspace: bool,
        gravity_speed_limit: f32,
    },
    AngularMovement {
        drag: f32,
        force: Vec3,
    },
    AlphaFade {
        fadeintime: f32,
        fadeouttime: f32,
    },
    AlphaChange(Change<f32>),
    SizeChange(Change<f32>),
    ColorChange(Change<Vec3>),
    OscillateAlpha(Oscillation),
    OscillateSize(Oscillation),
    OscillatePosition(Oscillation, Vec3),
    Turbulence {
        scale: f32,
        timescale: f32,
        speed: (f32, f32),
        phase: (f32, f32),
        mask: Vec3,
        audio: Option<AudioResponse>,
    },
    Vortex {
        axis: Vec3,
        offset: Vec3,
        controlpoint: usize,
        distance_inner: f32,
        distance_outer: f32,
        speed_inner: f32,
        speed_outer: f32,
        ring_radius: f32,
        ring_width: f32,
        ring_pull_distance: f32,
        ring_pull_force: f32,
        /// 1 = infinite axis, 2 = maintain distance to center, 4 = ring shape.
        flags: u32,
        audio: Option<AudioResponse>,
    },
    ControlPointAttract {
        controlpoint: usize,
        origin: Vec3,
        scale: f32,
        threshold: f32,
    },
    MaintainDistanceToControlPoint {
        controlpoint: usize,
        distance: f32,
        variable_strength: f32,
    },
    MaintainDistanceBetweenControlPoints {
        start_cp: usize,
        end_cp: usize,
    },
    ReduceMovementNearControlPoint {
        controlpoint: usize,
        distance_inner: f32,
        distance_outer: f32,
        reduction_inner: f32,
        reduction_outer: f32,
    },
    Boids {
        neighbor_threshold: f32,
        separation_threshold: f32,
        separation: f32,
        cohesion: f32,
        alignment: f32,
        max_speed: f32,
    },
    CapVelocity {
        max_speed: f32,
    },
    Remap(RemapValue),
    InheritFromEvent(InheritValue),
    CollisionPlane {
        plane: Vec3,
        distance: f32,
        behavior: CollisionBehavior,
        bounce: f32,
    },
    CollisionSphere {
        origin: Vec3,
        radius: f32,
        controlpoint: Option<usize>,
        behavior: CollisionBehavior,
        bounce: f32,
    },
    CollisionQuad {
        origin: Vec3,
        plane: Vec3,
        size: Vec2,
        behavior: CollisionBehavior,
        bounce: f32,
    },
    CollisionBounds {
        behavior: CollisionBehavior,
        bounce: f32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpriteOrientation {
    Screen,
    Upright,
    Fixed,
}

/// Particle renderer specification.
#[derive(Debug, Clone)]
pub enum ParticleRenderer {
    Sprite {
        orientation: SpriteOrientation,
        axis: Vec3,
    },
    SpriteTrail {
        length: f32,
        minlength: f32,
        maxlength: f32,
    },
    Rope {
        subdivision: u32,
        uv_scale: f32,
        uv_scrolling: bool,
    },
    RopeTrail {
        length: f32,
        segments: u32,
        subdivision: u32,
        uv_scale: f32,
        uv_scrolling: bool,
        fade_alpha: bool,
        fade_size: bool,
    },
}

/// Particle control point definition.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleControlPoint {
    pub id: usize,
    pub offset: Vec3,
    pub angles: Vec3,
    pub lock_to_pointer: bool,
    /// The offset is in scene coordinates instead of relative to the system.
    pub worldspace: bool,
    /// Copies this control point of the parent system.
    pub parent: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildKind {
    Static,
    EventFollow,
    EventSpawn,
    EventDeath,
}

/// Child particle system reference.
#[derive(Debug, Clone)]
pub struct ParticleChild {
    pub name: String,
    pub kind: ChildKind,
    pub maxcount: usize,
    /// First control point that follows the parent particles.
    pub controlpoint_start_index: Option<usize>,
    pub probability: f32,
    pub origin: Vec3,
    pub scale: Vec3,
    pub angles: Vec3,
}

/// Fully parsed Wallpaper Engine particle system definition (`particles/*.json`).
#[derive(Debug, Clone)]
pub struct ParticleDef {
    pub material: String,
    pub random_frame: bool,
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
            random_frame: false,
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
        let random_frame = get_str(obj, "animationmode", "").eq_ignore_ascii_case("randomframe");
        let sequencemultiplier = get_f32(obj, "sequencemultiplier", 1.0);
        let maxcount = get_u32(obj, "maxcount", 100);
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
        // Old files leave the default sprite renderer out, an empty list draws nothing
        if !obj.contains_key("renderer") {
            renderers.push(ParticleRenderer::Sprite {
                orientation: SpriteOrientation::Screen,
                axis: Vec3::Z,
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
            random_frame,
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
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn get_u32(obj: &Map<String, Value>, key: &str, default: u32) -> u32 {
    get_f32(obj, key, default as f32).max(0.0) as u32
}

fn get_cp(obj: &Map<String, Value>, key: &str, default: u32) -> usize {
    get_u32(obj, key, default).min(7) as usize
}

fn get_bool(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).is_some_and(|v| bool::from_json_value(v, false))
}

fn get_vec2(obj: &Map<String, Value>, key: &str, default: Vec2) -> Vec2 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| Vec2::from_json_value(v, default))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

fn get_vec3(obj: &Map<String, Value>, key: &str, default: Vec3) -> Vec3 {
    obj.get(key)
        .filter(|v| !v.is_null())
        .map(|v| Vec3::from_json_value(v, default))
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

/// Rotations written as a plain number are around the z axis.
fn get_angles(obj: &Map<String, Value>, key: &str, default: Vec3) -> Vec3 {
    match obj.get(key).and_then(|v| v.as_f64()) {
        Some(z) => Vec3::new(0.0, 0.0, z as f32),
        None => get_vec3(obj, key, default),
    }
}

fn get_range(obj: &Map<String, Value>, min: &str, max: &str, default: (f32, f32)) -> (f32, f32) {
    (get_f32(obj, min, default.0), get_f32(obj, max, default.1))
}

fn get_str(obj: &Map<String, Value>, key: &str, default: &str) -> String {
    obj.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or(default)
        .to_string()
}

fn parse_audio(obj: &Map<String, Value>) -> Option<AudioResponse> {
    let mode = get_u32(obj, "audioprocessingmode", 0);
    (mode != 0).then(|| {
        let start = get_u32(obj, "audioprocessingfrequencystart", 0).min(15) as usize;
        let end = get_u32(obj, "audioprocessingfrequencyend", 15).min(15) as usize;
        AudioResponse {
            mode,
            bounds: get_vec2(obj, "audioprocessingbounds", Vec2::new(0.0, 1.0)),
            exponent: get_f32(obj, "audioprocessingexponent", 1.0),
            bands: (start.min(end), start.max(end)),
        }
    })
}

fn parse_emitter(v: &Value) -> Option<ParticleEmitter> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "").to_ascii_lowercase();
    let is_box = match name.as_str() {
        "boxrandom" => true,
        "sphererandom" => false,
        _ => {
            warn!(emitter = %name, "unsupported particle emitter");
            return None;
        }
    };
    let flags = get_u32(obj, "flags", 0);
    Some(ParticleEmitter {
        is_box,
        rate: get_f32(obj, "rate", 5.0).max(0.0),
        instantaneous: get_u32(obj, "instantaneous", 0),
        origin: get_vec3(obj, "origin", Vec3::ZERO),
        directions: get_vec3(obj, "directions", Vec3::new(1.0, 1.0, 0.0)),
        distancemin: get_vec3(obj, "distancemin", Vec3::ZERO),
        distancemax: get_vec3(obj, "distancemax", Vec3::splat(256.0)),
        speedmin: get_f32(obj, "speedmin", 0.0),
        speedmax: get_f32(obj, "speedmax", 0.0),
        duration: get_f32(obj, "duration", 0.0),
        delay: get_f32(obj, "delay", 0.0),
        controlpoint: get_cp(obj, "controlpoint", 0),
        sign: get_vec3(obj, "sign", Vec3::ZERO),
        one_per_frame: flags & 2 != 0,
        periodic: (flags & 4 != 0).then(|| PeriodicEmission {
            duration: get_range(obj, "minperiodicduration", "maxperiodicduration", (1.0, 1.0)),
            delay: get_range(obj, "minperiodicdelay", "maxperiodicdelay", (1.0, 1.0)),
            max_per_period: get_u32(obj, "maxtoemitperperiod", 0),
        }),
        audio: parse_audio(obj),
    })
}

fn parse_inherit(obj: &Map<String, Value>) -> InheritValue {
    match get_str(obj, "input", "").to_ascii_lowercase().as_str() {
        "multiplycolor" => InheritValue::MultiplyColor,
        "setopacity" => InheritValue::SetOpacity,
        "multiplyopacity" => InheritValue::MultiplyOpacity,
        "setcoloropacity" => InheritValue::SetColorOpacity,
        "multiplycoloropacity" => InheritValue::MultiplyColorOpacity,
        "setvelocity" => InheritValue::SetVelocity,
        "addvelocity" => InheritValue::AddVelocity,
        "setsize" => InheritValue::SetSize,
        "multiplysize" => InheritValue::MultiplySize,
        "setrotation" => InheritValue::SetRotation,
        "addrotation" => InheritValue::AddRotation,
        "setangularvelocity" => InheritValue::SetAngularVelocity,
        "addangularvelocity" => InheritValue::AddAngularVelocity,
        _ => InheritValue::SetColor,
    }
}

fn parse_remap(obj: &Map<String, Value>) -> Option<RemapValue> {
    let input = match get_str(obj, "input", "lifetimefraction").to_ascii_lowercase().as_str() {
        "lifetimefraction" => RemapInput::LifetimeFraction,
        "maxlifetime" => RemapInput::MaxLifetime,
        "size" => RemapInput::Size,
        "opacity" => RemapInput::Opacity,
        "speed" => RemapInput::Speed,
        "rotation" => RemapInput::Rotation,
        "angularspeed" => RemapInput::AngularSpeed,
        "distancetocontrolpoint" => RemapInput::DistanceToControlPoint,
        "positionbetweentwocontrolpoints" => RemapInput::PositionBetweenControlPoints,
        "runtime" | "particlesystemtime" | "layertime" => RemapInput::SystemTime,
        "color" => RemapInput::Color,
        "position" => RemapInput::Position,
        "velocity" => RemapInput::Velocity,
        "controlpoint" => RemapInput::ControlPoint,
        "deltatocontrolpoint" => RemapInput::DeltaToControlPoint,
        "directiontocontrolpoint" => RemapInput::DirectionToControlPoint,
        other => {
            warn!(input = %other, "unsupported particle remap input");
            return None;
        }
    };
    let output = match get_str(obj, "output", "size").to_ascii_lowercase().as_str() {
        "size" => RemapOutput::Size,
        "opacity" => RemapOutput::Opacity,
        "speed" => RemapOutput::Speed,
        "rotation" => RemapOutput::Rotation,
        "angularspeed" => RemapOutput::AngularSpeed,
        "color" => RemapOutput::Color,
        "position" => RemapOutput::Position,
        "velocity" => RemapOutput::Velocity,
        other => {
            warn!(output = %other, "unsupported particle remap output");
            return None;
        }
    };
    let flags = get_u32(obj, "flags", 1);
    Some(RemapValue {
        input,
        output,
        operation: match get_str(obj, "operation", "multiply").to_ascii_lowercase().as_str() {
            "remap" => RemapOperation::Assign,
            "add" => RemapOperation::Add,
            "subtract" => RemapOperation::Subtract,
            _ => RemapOperation::Multiply,
        },
        transform: match get_str(obj, "transformfunction", "").to_ascii_lowercase().as_str() {
            "sine" => RemapTransform::Sine,
            "square" => RemapTransform::Square,
            "saw" => RemapTransform::Saw,
            "triangle" => RemapTransform::Triangle,
            "simplexnoise" => RemapTransform::Simplex,
            "fbmnoise" => RemapTransform::Fbm,
            _ => RemapTransform::None,
        },
        transform_scale: get_f32(obj, "transforminputscale", 1.0),
        octaves: get_u32(obj, "transformoctaves", 3).clamp(1, 8),
        clamp_input: flags & 1 != 0,
        clamp_output: flags & 2 != 0,
        controlpoints: (get_cp(obj, "inputcontrolpoint0", 0), get_cp(obj, "inputcontrolpoint1", 1)),
        input_min: get_vec3(obj, "inputrangemin", Vec3::ZERO),
        input_max: get_vec3(obj, "inputrangemax", Vec3::ONE),
        output_min: get_vec3(obj, "outputrangemin", Vec3::ZERO),
        output_max: get_vec3(obj, "outputrangemax", Vec3::ONE),
    })
}

fn parse_initializer(v: &Value) -> Option<ParticleInitializer> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "").to_ascii_lowercase();
    let mirror = get_str(obj, "limitbehavior", "repeat").eq_ignore_ascii_case("mirror");
    let bounds = get_vec2(obj, "bounds", Vec2::new(0.0, 1.0));
    Some(match name.as_str() {
        "lifetimerandom" => ParticleInitializer::LifetimeRandom {
            min: get_f32(obj, "min", 0.0),
            max: get_f32(obj, "max", 1.0),
            exponent: get_f32(obj, "exponent", 1.0),
        },
        "sizerandom" => ParticleInitializer::SizeRandom {
            min: get_f32(obj, "min", 0.0),
            max: get_f32(obj, "max", 20.0),
            exponent: get_f32(obj, "exponent", 1.0),
        },
        "alpharandom" => ParticleInitializer::AlphaRandom {
            min: get_f32(obj, "min", 0.05),
            max: get_f32(obj, "max", 1.0),
            exponent: get_f32(obj, "exponent", 1.0),
        },
        "colorrandom" => ParticleInitializer::ColorRandom {
            min: get_vec3(obj, "min", Vec3::ZERO) / 255.0,
            max: get_vec3(obj, "max", Vec3::splat(255.0)) / 255.0,
            exponent: get_f32(obj, "exponent", 1.0),
        },
        "hsvcolorrandom" => ParticleInitializer::HsvColorRandom {
            hue: get_range(obj, "huemin", "huemax", (0.0, 1.0)),
            steps: get_u32(obj, "huesteps", 0),
            saturation: get_range(obj, "saturationmin", "saturationmax", (0.5, 1.0)),
            value: get_range(obj, "valuemin", "valuemax", (0.5, 1.0)),
        },
        "colorlist" => ParticleInitializer::ColorList(
            obj.get("colors")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|c| Vec3::from_json_value(c, Vec3::ONE)).collect())
                .unwrap_or_default(),
        ),
        "velocityrandom" => ParticleInitializer::VelocityRandom {
            min: get_vec3(obj, "min", Vec3::ZERO),
            max: get_vec3(obj, "max", Vec3::ZERO),
        },
        "rotationrandom" => ParticleInitializer::RotationRandom {
            min: get_angles(obj, "min", Vec3::ZERO),
            max: get_angles(obj, "max", Vec3::new(0.0, 0.0, std::f32::consts::TAU)),
        },
        "angularvelocityrandom" => ParticleInitializer::AngularVelocityRandom {
            min: get_angles(obj, "min", Vec3::new(0.0, 0.0, -5.0)),
            max: get_angles(obj, "max", Vec3::new(0.0, 0.0, 5.0)),
        },
        "turbulentvelocityrandom" => ParticleInitializer::TurbulentVelocityRandom {
            speedmin: get_f32(obj, "speedmin", 100.0),
            speedmax: get_f32(obj, "speedmax", 250.0),
            scale: get_f32(obj, "scale", 1.0),
            timescale: get_f32(obj, "timescale", 1.0),
            offset: get_f32(obj, "offset", 0.0),
            phasemin: get_f32(obj, "phasemin", 0.0),
            phasemax: get_f32(obj, "phasemax", 0.0),
            forward: get_vec3(obj, "forward", Vec3::Y).normalize_or(Vec3::Y),
            up: get_vec3(obj, "up", Vec3::Z).normalize_or(Vec3::Z),
            audio: parse_audio(obj),
        },
        "positionoffsetrandom" => ParticleInitializer::PositionOffsetRandom {
            distance: get_f32(obj, "distance", 100.0),
            directions: get_vec3(obj, "directions", Vec3::new(1.0, 1.0, 0.0)),
            scale: get_f32(obj, "scale", 1.0),
            timescale: get_f32(obj, "timescale", 1.0),
            octaves: get_u32(obj, "octaves", 3).clamp(1, 8),
        },
        // A count of zero has no positions to map to
        "mapsequencearoundcontrolpoint" if get_f32(obj, "count", 32.0) <= 0.0 => return None,
        "mapsequencearoundcontrolpoint" => ParticleInitializer::MapSequenceAroundControlPoint {
            count: get_f32(obj, "count", 32.0).max(1.0),
            controlpoint: get_cp(obj, "controlpoint", 0),
            axis: get_vec3(obj, "axis", Vec3::Z).normalize_or(Vec3::Z),
            bounds,
            mirror,
            speedmin: get_vec3(obj, "speedmin", Vec3::ZERO),
            speedmax: get_vec3(obj, "speedmax", Vec3::ZERO),
        },
        "mapsequencebetweencontrolpoints" => ParticleInitializer::MapSequenceBetweenControlPoints {
            count: get_f32(obj, "count", 32.0).max(2.0),
            start_cp: get_cp(obj, "controlpointstart", 0),
            end_cp: get_cp(obj, "controlpointend", 1),
            bounds,
            mirror,
            flags: get_u32(obj, "flags", 0),
            arc_amount: get_f32(obj, "arcamount", 0.2),
            arc_direction: get_vec3(obj, "arcdirection", Vec3::Y),
            size_reduction: get_f32(obj, "sizereductionamount", 1.0),
        },
        "inheritcontrolpointvelocity" => ParticleInitializer::InheritControlPointVelocity {
            controlpoint: get_cp(obj, "controlpoint", 0),
            min: get_f32(obj, "min", 1.0),
            max: get_f32(obj, "max", 1.0),
        },
        "inheritinitialvaluefromevent" => ParticleInitializer::InheritFromEvent(parse_inherit(obj)),
        "remapinitialvalue" => ParticleInitializer::Remap(parse_remap(obj)?),
        _ => {
            warn!(initializer = %name, "unsupported particle initializer");
            return None;
        }
    })
}

fn parse_oscillation(obj: &Map<String, Value>, frequency: (f32, f32), scale: (f32, f32)) -> Oscillation {
    Oscillation {
        frequency: get_range(obj, "frequencymin", "frequencymax", frequency),
        scale: get_range(obj, "scalemin", "scalemax", scale),
        phase: get_range(obj, "phasemin", "phasemax", (0.0, std::f32::consts::TAU)),
    }
}

fn parse_operator(v: &Value) -> Option<ParticleOperator> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "").to_ascii_lowercase();
    let starttime = get_f32(obj, "starttime", 0.0);
    let endtime = get_f32(obj, "endtime", 1.0);
    let change = || Change {
        starttime,
        endtime,
        startvalue: get_f32(obj, "startvalue", 1.0),
        endvalue: get_f32(obj, "endvalue", 0.0),
    };
    let bounce = get_f32(obj, "bouncefactor", 0.5);
    let behavior = match get_str(obj, "collisionbehavior", "bounce").to_ascii_lowercase().as_str() {
        "slide" => CollisionBehavior::Slide,
        "stop" => CollisionBehavior::Stop,
        "delete" => CollisionBehavior::Delete,
        _ => CollisionBehavior::Bounce,
    };
    let kind = match name.as_str() {
        "movement" => OperatorKind::Movement {
            drag: get_f32(obj, "drag", 0.0),
            gravity: get_vec3(obj, "gravity", Vec3::ZERO),
            worldspace: get_u32(obj, "flags", 0) & 1 != 0,
            gravity_speed_limit: get_f32(obj, "gravityspeedlimit", 0.0),
        },
        "angularmovement" => OperatorKind::AngularMovement {
            drag: get_f32(obj, "drag", 0.0),
            force: get_angles(obj, "force", Vec3::ZERO),
        },
        "alphafade" => OperatorKind::AlphaFade {
            fadeintime: get_f32(obj, "fadeintime", 0.5),
            fadeouttime: get_f32(obj, "fadeouttime", 0.5),
        },
        "alphachange" => OperatorKind::AlphaChange(change()),
        "sizechange" => OperatorKind::SizeChange(change()),
        "colorchange" => OperatorKind::ColorChange(Change {
            starttime,
            endtime,
            startvalue: get_vec3(obj, "startvalue", Vec3::ONE),
            endvalue: get_vec3(obj, "endvalue", Vec3::ZERO),
        }),
        "oscillatealpha" => {
            OperatorKind::OscillateAlpha(parse_oscillation(obj, (1.0, 10.0), (0.0, 1.0)))
        }
        "oscillatesize" => {
            OperatorKind::OscillateSize(parse_oscillation(obj, (1.0, 10.0), (0.8, 1.2)))
        }
        "oscillateposition" => OperatorKind::OscillatePosition(
            parse_oscillation(obj, (1.0, 5.0), (0.0, 10.0)),
            get_vec3(obj, "mask", Vec3::new(1.0, 1.0, 0.0)),
        ),
        "turbulence" => OperatorKind::Turbulence {
            scale: get_f32(obj, "scale", 0.005),
            timescale: get_f32(obj, "timescale", 20.0),
            speed: get_range(obj, "speedmin", "speedmax", (500.0, 1000.0)),
            phase: get_range(obj, "phasemin", "phasemax", (0.0, 0.0)),
            mask: get_vec3(obj, "mask", Vec3::new(1.0, 1.0, 0.0)),
            audio: parse_audio(obj),
        },
        "vortex" | "vortex_v2" => OperatorKind::Vortex {
            axis: get_vec3(obj, "axis", Vec3::Z).normalize_or(Vec3::Z),
            offset: get_vec3(obj, "offset", Vec3::ZERO),
            controlpoint: get_cp(obj, "controlpoint", 0),
            distance_inner: get_f32(obj, "distanceinner", 500.0),
            distance_outer: get_f32(obj, "distanceouter", 650.0),
            speed_inner: get_f32(obj, "speedinner", 2500.0),
            speed_outer: get_f32(obj, "speedouter", 0.0),
            ring_radius: get_f32(obj, "ringradius", 300.0),
            ring_width: get_f32(obj, "ringwidth", 50.0),
            ring_pull_distance: get_f32(obj, "ringpulldistance", 50.0),
            ring_pull_force: get_f32(obj, "ringpullforce", 10.0),
            flags: get_u32(obj, "flags", 0),
            audio: parse_audio(obj),
        },
        "controlpointattract" => OperatorKind::ControlPointAttract {
            controlpoint: get_cp(obj, "controlpoint", 0),
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            scale: get_f32(obj, "scale", 512.0),
            threshold: get_f32(obj, "threshold", 512.0),
        },
        "maintaindistancetocontrolpoint" => OperatorKind::MaintainDistanceToControlPoint {
            controlpoint: get_cp(obj, "controlpoint", 0),
            distance: get_f32(obj, "distance", 200.0),
            variable_strength: get_f32(obj, "variablestrength", 0.0),
        },
        "maintaindistancebetweencontrolpoints" => OperatorKind::MaintainDistanceBetweenControlPoints {
            start_cp: get_cp(obj, "controlpointstart", 0),
            end_cp: get_cp(obj, "controlpointend", 1),
        },
        "reducemovementnearcontrolpoint" => OperatorKind::ReduceMovementNearControlPoint {
            controlpoint: get_cp(obj, "controlpoint", 0),
            distance_inner: get_f32(obj, "distanceinner", 0.0),
            distance_outer: get_f32(obj, "distanceouter", 256.0),
            reduction_inner: get_f32(obj, "reductioninner", 100.0),
            reduction_outer: get_f32(obj, "reductionouter", 0.0),
        },
        "boids" => OperatorKind::Boids {
            neighbor_threshold: get_f32(obj, "neighborthreshold", 100.0),
            separation_threshold: get_f32(obj, "separationthreshold", 25.0),
            separation: get_f32(obj, "separationfactor", 5.0),
            cohesion: get_f32(obj, "cohesionfactor", 5.0),
            alignment: get_f32(obj, "alignmentfactor", 5.0),
            max_speed: get_f32(obj, "maxspeed", 500.0),
        },
        "capvelocity" => OperatorKind::CapVelocity {
            max_speed: get_f32(obj, "maxspeed", 100.0).max(0.0),
        },
        "remapvalue" => OperatorKind::Remap(parse_remap(obj)?),
        "inheritvaluefromevent" => OperatorKind::InheritFromEvent(parse_inherit(obj)),
        "collisionplane" => OperatorKind::CollisionPlane {
            plane: get_vec3(obj, "plane", Vec3::Y).normalize_or(Vec3::Y),
            distance: get_f32(obj, "distance", 0.0),
            behavior,
            bounce,
        },
        "collisionsphere" => OperatorKind::CollisionSphere {
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            radius: get_f32(obj, "radius", 50.0),
            controlpoint: obj.get("controlpoint").map(|_| get_cp(obj, "controlpoint", 0)),
            behavior,
            bounce,
        },
        "collisionquad" => OperatorKind::CollisionQuad {
            origin: get_vec3(obj, "origin", Vec3::ZERO),
            plane: get_vec3(obj, "plane", Vec3::Y).normalize_or(Vec3::Y),
            size: get_vec2(obj, "size", Vec2::splat(100.0)),
            behavior,
            bounce,
        },
        "collisionbounds" => OperatorKind::CollisionBounds { behavior, bounce },
        _ => {
            warn!(operator = %name, "unsupported particle operator");
            return None;
        }
    };
    let has_blend = ["blendinstart", "blendinend", "blendoutstart", "blendoutend"]
        .iter()
        .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()));
    Some(ParticleOperator {
        kind,
        blend: has_blend.then(|| OperatorBlend {
            in_start: get_f32(obj, "blendinstart", 0.0),
            in_end: get_f32(obj, "blendinend", 0.0),
            out_start: get_f32(obj, "blendoutstart", 1.0),
            out_end: get_f32(obj, "blendoutend", 1.0),
        }),
    })
}

fn parse_renderer(v: &Value) -> Option<ParticleRenderer> {
    let obj = v.as_object()?;
    let name = get_str(obj, "name", "sprite").to_ascii_lowercase();
    let uv_scale = get_f32(obj, "uvscale", 1.0).max(0.001);
    let uv_scrolling = get_bool(obj, "uvscrolling");
    Some(match name.as_str() {
        "spritetrail" => ParticleRenderer::SpriteTrail {
            length: get_f32(obj, "length", 0.05),
            minlength: get_f32(obj, "minlength", 0.0),
            maxlength: get_f32(obj, "maxlength", 10.0),
        },
        "rope" => ParticleRenderer::Rope {
            subdivision: get_u32(obj, "subdivision", 3),
            uv_scale,
            uv_scrolling,
        },
        "ropetrail" => ParticleRenderer::RopeTrail {
            length: get_f32(obj, "length", 1.0),
            segments: get_u32(obj, "segments", 8),
            subdivision: get_u32(obj, "subdivision", 3),
            uv_scale,
            uv_scrolling,
            fade_alpha: uv_scrolling && get_bool(obj, "fadealpha"),
            fade_size: uv_scrolling && get_bool(obj, "fadesize"),
        },
        _ => ParticleRenderer::Sprite {
            orientation: match get_str(obj, "orientation", "screen").to_ascii_lowercase().as_str() {
                "upright" => SpriteOrientation::Upright,
                "fixed" => SpriteOrientation::Fixed,
                _ => SpriteOrientation::Screen,
            },
            axis: get_vec3(obj, "axis", Vec3::Z).normalize_or(Vec3::Z),
        },
    })
}

fn parse_controlpoint(v: &Value) -> Option<ParticleControlPoint> {
    let obj = v.as_object()?;
    let id = get_u32(obj, "id", 0) as usize;
    let flags = get_u32(obj, "flags", 0);
    let parent = obj.get("parentcontrolpoint").is_some_and(|v| !v.is_null()).then(|| get_cp(obj, "parentcontrolpoint", 0));
    (id < 8).then(|| ParticleControlPoint {
        id,
        offset: get_vec3(obj, "offset", Vec3::ZERO),
        angles: get_vec3(obj, "angles", Vec3::ZERO),
        lock_to_pointer: flags & 1 != 0 || get_bool(obj, "locktopointer"),
        worldspace: flags & 2 != 0,
        parent: parent.filter(|p| *p != 0 || flags & 4 != 0),
    })
}

fn parse_child(v: &Value) -> Option<ParticleChild> {
    let obj = v.as_object()?;
    let kind = match get_str(obj, "type", "static").to_ascii_lowercase().as_str() {
        "eventfollow" => ChildKind::EventFollow,
        "eventspawn" => ChildKind::EventSpawn,
        "eventdeath" => ChildKind::EventDeath,
        _ => ChildKind::Static,
    };
    Some(ParticleChild {
        name: get_str(obj, "name", ""),
        kind,
        maxcount: get_u32(obj, "maxcount", 10) as usize,
        controlpoint_start_index: (get_u32(obj, "flags", 0) & 1 != 0)
            .then(|| get_cp(obj, "controlpointstartindex", 0)),
        probability: get_f32(obj, "probability", 1.0),
        origin: get_vec3(obj, "origin", Vec3::ZERO),
        scale: get_vec3(obj, "scale", Vec3::ONE),
        angles: get_vec3(obj, "angles", Vec3::ZERO),
    })
}
