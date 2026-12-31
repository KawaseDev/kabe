use std::sync::Arc;

use glam::{Affine3A, EulerRot, Mat3A, Quat, Vec2, Vec3, Vec3A};
use wpe_core::UserProperties;
use wpe_formats::{
    AudioResponse, ChildKind, OperatorKind, ParticleChild, ParticleDef, ParticleInstanceOverride,
    ParticleRenderer,
};

use crate::trail::Trails;

/// Longest single simulation step, everything above is split or dropped.
const MAX_STEP_DT: f32 = 0.1;
const MAX_PREWARM_STEPS: usize = 240;

const FLAG_WORLDSPACE: u32 = 1;
const FLAG_NO_FRAME_BLEND: u32 = 2;
const FLAG_PERSPECTIVE: u32 = 4;
const FLAG_KEEP_COLOR: u32 = 8;
const FLAG_KEEP_COUNT: u32 = 16;
const FLAG_KEEP_LIFETIME: u32 = 32;
const FLAG_KEEP_SIZE: u32 = 64;
const FLAG_KEEP_SPEED: u32 = 128;

/// Multipliers from the layer's particle instance settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceOverride {
    pub alpha: f32,
    pub size: f32,
    pub lifetime: f32,
    pub rate: f32,
    pub speed: f32,
    pub count: f32,
    pub color: Vec3,
    /// Drawn color multiplier, not limited to 1.
    pub brightness: f32,
    pub controlpoints: [Option<Vec3>; 8],
    pub controlpoint_angles: [Option<Vec3>; 8],
}

impl Default for InstanceOverride {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            size: 1.0,
            lifetime: 1.0,
            rate: 1.0,
            speed: 1.0,
            count: 1.0,
            color: Vec3::ONE,
            brightness: 1.0,
            controlpoints: [None; 8],
            controlpoint_angles: [None; 8],
        }
    }
}

impl InstanceOverride {
    pub fn resolve(ov: &ParticleInstanceOverride, props: &UserProperties) -> Self {
        let num = |v: &Option<wpe_formats::DynamicVal<f32>>| {
            let v = v.as_ref().map_or(1.0, |v| v.resolve(props));
            if v.is_finite() { v.max(0.0) } else { 1.0 }
        };
        let color = ov.color.as_ref().map_or(Vec3::ONE, |v| v.resolve(props) / 255.0);
        let colorn = ov.colorn.as_ref().map_or(Vec3::ONE, |v| v.resolve(props));
        let points = |src: &[Option<wpe_formats::DynamicVal<Vec3>>; 8]| {
            std::array::from_fn(|i| src[i].as_ref().map(|v| v.resolve(props)))
        };
        Self {
            alpha: num(&ov.alpha),
            size: num(&ov.size),
            lifetime: num(&ov.lifetime),
            rate: num(&ov.rate),
            speed: num(&ov.speed),
            count: num(&ov.count),
            color: color * colorn,
            brightness: num(&ov.brightness),
            controlpoints: points(&ov.controlpoints),
            controlpoint_angles: points(&ov.controlpoint_angles),
        }
    }

    fn for_def(mut self, def: &ParticleDef) -> Self {
        if def.flags & FLAG_KEEP_COLOR != 0 {
            self.color = Vec3::ONE;
        }
        if def.flags & FLAG_KEEP_COUNT != 0 {
            self.count = 1.0;
        }
        if def.flags & FLAG_KEEP_LIFETIME != 0 {
            self.lifetime = 1.0;
        }
        if def.flags & FLAG_KEEP_SIZE != 0 {
            self.size = 1.0;
        }
        if def.flags & FLAG_KEEP_SPEED != 0 {
            self.speed = 1.0;
        }
        self
    }
}

/// Parsed particle system with its children. `slot` numbers every system of the tree in draw order.
#[derive(Debug)]
pub struct ParticleTemplate {
    pub def: ParticleDef,
    pub slot: usize,
    pub children: Vec<(ParticleChild, Arc<ParticleTemplate>)>,
}

impl ParticleTemplate {
    pub fn is_perspective(&self) -> bool {
        self.def.flags & FLAG_PERSPECTIVE != 0
    }

    /// The instances are in scene space instead of layer space.
    pub fn is_worldspace(&self) -> bool {
        self.def.flags & FLAG_WORLDSPACE != 0
    }

    pub fn blends_frames(&self) -> bool {
        !self.def.random_frame && self.def.flags & FLAG_NO_FRAME_BLEND == 0
    }

    pub fn uses_audio(&self) -> bool {
        self.def.emitters.iter().any(|e| e.audio.is_some())
            || self.def.operators.iter().any(|o| {
                matches!(
                    o.kind,
                    OperatorKind::Turbulence { audio: Some(_), .. }
                        | OperatorKind::Vortex { audio: Some(_), .. }
                )
            })
    }
}

/// Per frame input that is the same for every system of a layer.
#[derive(Clone, Copy)]
pub struct UpdateContext<'a> {
    pub dt: f32,
    /// Cursor in scene coordinates.
    pub pointer: Vec2,
    /// Size of the 2D scene for `collisionbounds`.
    pub scene_size: Vec2,
    pub audio_left: &'a [f32; 16],
    pub audio_right: &'a [f32; 16],
}

impl UpdateContext<'_> {
    pub(crate) fn audio_response(&self, audio: &Option<AudioResponse>) -> f32 {
        let Some(a) = audio else { return 1.0 };
        let (lo, hi) = a.bands;
        let mean = |bands: &[f32; 16]| bands[lo..=hi].iter().sum::<f32>() / (hi - lo + 1) as f32;
        let level = match a.mode {
            1 => mean(self.audio_left),
            2 => mean(self.audio_right),
            _ => 0.5 * (mean(self.audio_left) + mean(self.audio_right)),
        };
        let span = a.bounds.y - a.bounds.x;
        if span.abs() < 1e-6 {
            return (level >= a.bounds.y) as u32 as f32;
        }
        ((level - a.bounds.x) / span).clamp(0.0, 1.0).powf(a.exponent.max(0.01))
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Particle {
    pub pos: Vec3,
    pub size: f32,
    pub vel: Vec3,
    pub alpha: f32,
    pub color: Vec3,
    pub age: f32,
    pub rot: Vec3,
    pub lifetime: f32,
    pub ang_vel: Vec3,
    pub init_size: f32,
    pub init_color: Vec3,
    pub init_alpha: f32,
    /// Velocity multiplier of this step from a `speed` remap.
    pub speed_mul: f32,
    pub frame: f32,
    pub seed: u32,
    pub id: u32,
    pub trail: u32,
}

impl Particle {
    #[inline]
    pub fn life(&self) -> f32 {
        self.age / self.lifetime
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct EmitterState {
    pub accumulator: f32,
    pub elapsed: f32,
    pub burst_done: bool,
    pub paused: bool,
    pub period_left: f32,
    pub period_count: u32,
}

/// One running copy of a child system.
#[derive(Debug)]
struct ChildCopy {
    parent: u32,
    origin: Vec3,
    /// Parent particle this copy belongs to, for the inherit operators.
    source: Particle,
    system: ParticleSystem,
}

#[derive(Debug, Default)]
struct ChildSlot {
    copies: Vec<ChildCopy>,
    /// Finished systems kept for reuse so events do not allocate.
    free: Vec<ParticleSystem>,
}

#[derive(Debug)]
pub struct ParticleSystem {
    pub(crate) template: Arc<ParticleTemplate>,
    pub(crate) ov: InstanceOverride,
    /// Override without the opt outs of this system, handed to children.
    layer_ov: InstanceOverride,
    density: f32,
    budget: usize,
    pub(crate) particles: Vec<Particle>,
    pub(crate) trails: Option<Trails>,
    pub(crate) emitters: Vec<EmitterState>,
    pub(crate) emitting: bool,
    pub(crate) time: f32,
    pub(crate) next_id: u32,
    pub(crate) rng: fastrand::Rng,
    /// System space to scene space.
    pub(crate) frame: Affine3A,
    pub(crate) inv_frame: Affine3A,
    /// Control points in system space.
    pub(crate) cps: [Vec3; 8],
    /// Their velocity in system space.
    pub(crate) cp_vel: [Vec3; 8],
    pub(crate) cp_rot: [Quat; 8],
    cp_world: [Vec3; 8],
    started: bool,
    children: Vec<ChildSlot>,
    deaths: Vec<Particle>,
    pub(crate) source: Option<Particle>,
}

impl ParticleSystem {
    pub fn new(
        template: Arc<ParticleTemplate>,
        ov: InstanceOverride,
        density: f32,
        budget: usize,
        seed: u64,
    ) -> Self {
        let def = &template.def;
        let trails = def.renderers.iter().find_map(|r| match r {
            ParticleRenderer::RopeTrail { length, segments, .. } => {
                Some(Trails::new(*length, *segments as usize))
            }
            _ => None,
        });
        let mut rng = fastrand::Rng::with_seed(seed);
        let children = template
            .children
            .iter()
            .map(|(spec, child)| {
                let mut slot = ChildSlot::default();
                if spec.kind == ChildKind::Static {
                    slot.copies.push(ChildCopy {
                        parent: 0,
                        origin: Vec3::ZERO,
                        source: EMPTY_PARTICLE,
                        system: Self::new(child.clone(), ov, density, budget, rng.u64(..)),
                    });
                }
                slot
            })
            .collect();
        Self {
            ov: ov.for_def(def),
            layer_ov: ov,
            density,
            budget,
            particles: Vec::new(),
            trails,
            emitters: vec![EmitterState::default(); def.emitters.len()],
            emitting: true,
            time: 0.0,
            next_id: 0,
            rng,
            frame: Affine3A::IDENTITY,
            inv_frame: Affine3A::IDENTITY,
            cps: [Vec3::ZERO; 8],
            cp_vel: [Vec3::ZERO; 8],
            cp_rot: [Quat::IDENTITY; 8],
            cp_world: [Vec3::ZERO; 8],
            started: false,
            children,
            deaths: Vec::new(),
            source: None,
            template,
        }
    }

    /// Replaces the instance settings, also for running children.
    pub fn set_override(&mut self, ov: InstanceOverride) {
        self.ov = ov.for_def(&self.template.def);
        self.layer_ov = ov;
        for slot in &mut self.children {
            for copy in &mut slot.copies {
                copy.system.set_override(ov);
            }
            slot.free.clear();
        }
    }

    fn restart(&mut self) {
        self.particles.clear();
        if let Some(t) = &mut self.trails {
            t.clear();
        }
        self.emitters.fill(EmitterState::default());
        self.emitting = true;
        self.time = 0.0;
        self.started = false;
        for ((spec, _), slot) in self.template.children.iter().zip(&mut self.children) {
            if spec.kind == ChildKind::Static {
                slot.copies[0].system.restart();
            } else {
                slot.free.extend(slot.copies.drain(..).map(|c| c.system));
            }
        }
    }

    /// Live particles including all children.
    pub fn active_count(&self) -> usize {
        self.particles.len()
            + self
                .children
                .iter()
                .flat_map(|s| &s.copies)
                .map(|c| c.system.active_count())
                .sum::<usize>()
    }

    pub(crate) fn capacity(&self) -> usize {
        let cap = self.template.def.maxcount as f32 * self.ov.count * self.density;
        (cap.round() as usize).min(self.budget)
    }

    pub(crate) fn rate_scale(&self) -> f32 {
        self.ov.rate * self.ov.count * self.density
    }

    /// Advances the layer's system. `frame` is the world matrix of the layer.
    pub fn update(&mut self, ctx: &UpdateContext, frame: Affine3A) {
        let steps = (ctx.dt / MAX_STEP_DT).ceil().clamp(1.0, 10.0);
        let ctx = UpdateContext { dt: (ctx.dt / steps).min(MAX_STEP_DT), ..*ctx };
        if ctx.dt <= 0.0 || !ctx.dt.is_finite() || !frame.is_finite() {
            return;
        }
        for _ in 0..steps as usize {
            self.advance(&ctx, frame, None);
        }
    }

    fn advance(&mut self, ctx: &UpdateContext, frame: Affine3A, parent: Option<&ParentLink>) {
        self.move_frame(frame);
        if !self.started {
            self.started = true;
            self.update_control_points(ctx, parent, false);
            let start = self.template.def.starttime;
            if start > 0.0 && parent.is_none_or(|p| p.is_static) {
                let steps = ((start * 30.0).ceil() as usize).clamp(1, MAX_PREWARM_STEPS);
                let dt = (start / steps as f32).min(MAX_STEP_DT);
                for _ in 0..steps {
                    self.step(&UpdateContext { dt, ..*ctx }, parent);
                }
            }
        }
        self.step(ctx, parent);
    }

    /// Particles of these systems live in scene space and ignore the system once they are spawned.
    /// Only the spawn point and the velocity initializers are scaled with the system, size, emitter
    /// speed and gravity are in scene units.
    pub(crate) fn is_worldspace(&self) -> bool {
        self.template.def.flags & FLAG_WORLDSPACE != 0
    }

    fn move_frame(&mut self, frame: Affine3A) {
        if frame != self.frame {
            if frame.matrix3.determinant().abs() > 1e-12 {
                self.inv_frame = frame.inverse();
            }
            self.frame = frame;
        }
    }

    fn update_control_points(&mut self, ctx: &UpdateContext, parent: Option<&ParentLink>, moving: bool) {
        self.cps = [Vec3::ZERO; 8];
        let mut angles = [Vec3::ZERO; 8];
        for cp in &self.template.def.controlpoints {
            angles[cp.id] = cp.angles;
        }
        if parent.is_none() {
            for i in 0..8 {
                self.cps[i] = self.ov.controlpoints[i].unwrap_or(Vec3::ZERO);
                angles[i] = self.ov.controlpoint_angles[i].unwrap_or(angles[i]);
            }
        }
        self.cp_rot = angles.map(|a| Quat::from_euler(EulerRot::ZYX, a.z, a.y, a.x));
        for cp in &self.template.def.controlpoints {
            let set = self.ov.controlpoints[cp.id].filter(|_| parent.is_none());
            let offset = set.unwrap_or(cp.offset);
            self.cps[cp.id] = if cp.lock_to_pointer {
                self.inv_frame.transform_point3(ctx.pointer.extend(0.0)) + offset
            } else if let (Some(index), Some(p)) = (cp.parent, parent) {
                self.inv_frame.transform_point3(p.cps_world[index])
            } else if cp.worldspace {
                self.inv_frame.transform_point3(offset)
            } else {
                offset
            };
        }
        if let Some(p) = parent
            && let Some(start) = p.controlpoint_start
        {
            for (cp, particle) in self.cps[start..].iter_mut().zip(p.particles) {
                *cp = self.inv_frame.transform_point3(p.to_world.transform_point3(particle.pos));
            }
        }
        for i in 0..8 {
            let world = self.frame.transform_point3(self.cps[i]);
            let velocity = if moving { (world - self.cp_world[i]) / ctx.dt } else { Vec3::ZERO };
            self.cp_vel[i] = self.inv_frame.transform_vector3(velocity);
            self.cp_world[i] = world;
        }
    }

    /// Rotation of the system without its scale.
    pub(crate) fn axes(&self) -> Mat3A {
        let m = &self.frame.matrix3;
        Mat3A::from_cols(
            m.x_axis.normalize_or_zero(),
            m.y_axis.normalize_or_zero(),
            m.z_axis.normalize_or_zero(),
        )
    }

    /// Control points in the space the particles are simulated in.
    pub(crate) fn sim_control_points(&self) -> &[Vec3; 8] {
        if self.is_worldspace() { &self.cp_world } else { &self.cps }
    }

    fn step(&mut self, ctx: &UpdateContext, parent: Option<&ParentLink>) {
        self.time += ctx.dt;
        self.update_control_points(ctx, parent, true);
        self.remove_dead(ctx.dt);
        let first_new = self.next_id;
        if self.emitting {
            self.emit(ctx);
        }
        if !self.particles.is_empty() {
            self.run_operators(ctx);
        }
        if let Some(t) = &mut self.trails {
            t.update(&self.particles, ctx.dt);
        }
        if !self.children.is_empty() {
            self.update_children(ctx, first_new);
        }
    }

    /// Keeps spawn order, ropes and translucent sprites depend on it.
    fn remove_dead(&mut self, dt: f32) {
        self.deaths.clear();
        let mut dead = false;
        for p in &mut self.particles {
            p.age += dt;
            dead |= p.age >= p.lifetime;
        }
        if !dead {
            return;
        }
        let keep_deaths = self.template.children.iter().any(|(c, _)| c.kind == ChildKind::EventDeath);
        let (deaths, trails) = (&mut self.deaths, &mut self.trails);
        self.particles.retain(|p| {
            if p.age < p.lifetime {
                return true;
            }
            if keep_deaths {
                deaths.push(*p);
            }
            if let Some(t) = trails {
                t.release(p.trail);
            }
            false
        });
    }

    fn update_children(&mut self, ctx: &UpdateContext, first_new: u32) {
        let mut slots = std::mem::take(&mut self.children);
        let template = self.template.clone();
        let to_world = if self.is_worldspace() { Affine3A::IDENTITY } else { self.frame };
        for ((spec, child), slot) in template.children.iter().zip(&mut slots) {
            let born: &[Particle] = match spec.kind {
                ChildKind::Static => &[],
                ChildKind::EventDeath => &self.deaths,
                _ => &self.particles[self.particles.partition_point(|p| p.id < first_new)..],
            };
            for p in born {
                if slot.copies.len() >= spec.maxcount.max(1) {
                    break;
                }
                if spec.probability < 1.0 && self.rng.f32() >= spec.probability {
                    continue;
                }
                let seed = self.rng.u64(..);
                let mut system = slot.free.pop().unwrap_or_else(|| {
                    Self::new(child.clone(), self.layer_ov, self.density, self.budget, seed)
                });
                system.restart();
                slot.copies.push(ChildCopy { parent: p.id, origin: p.pos, source: *p, system });
            }

            let local = child_transform(spec);
            for copy in &mut slot.copies {
                if spec.kind == ChildKind::EventFollow {
                    match self.particles.binary_search_by_key(&copy.parent, |p| p.id) {
                        Ok(i) => {
                            copy.source = self.particles[i];
                            copy.origin = copy.source.pos;
                        }
                        Err(_) => copy.system.emitting = false,
                    }
                }
                if spec.kind != ChildKind::Static {
                    copy.system.source = Some(copy.source);
                }
                let link = ParentLink {
                    to_world,
                    cps_world: &self.cp_world,
                    particles: &self.particles,
                    controlpoint_start: spec.controlpoint_start_index,
                    is_static: spec.kind == ChildKind::Static,
                };
                let mut frame = self.frame * local;
                if spec.kind != ChildKind::Static {
                    let at = self.frame.transform_point3a(Vec3A::ZERO);
                    frame.translation += to_world.transform_point3a(Vec3A::from(copy.origin)) - at;
                }
                copy.system.advance(ctx, frame, Some(&link));
            }
            if spec.kind != ChildKind::Static {
                let mut i = 0;
                while i < slot.copies.len() {
                    if slot.copies[i].system.is_finished() {
                        slot.free.push(slot.copies.remove(i).system);
                    } else {
                        i += 1;
                    }
                }
            }
        }
        self.children = slots;
    }

    fn is_finished(&self) -> bool {
        self.particles.is_empty()
            && (!self.emitting || self.emitters_done())
            && self.children.iter().flat_map(|s| &s.copies).all(|c| c.system.is_finished())
    }

    /// Calls `f` for every running system of draw slot `slot`.
    pub(crate) fn visit(&self, slot: usize, f: &mut impl FnMut(&Self)) {
        if self.template.slot == slot {
            f(self);
            return;
        }
        for ((_, child), s) in self.template.children.iter().zip(&self.children) {
            if child.contains(slot) {
                for copy in &s.copies {
                    copy.system.visit(slot, f);
                }
            }
        }
    }
}

impl ParticleTemplate {
    fn contains(&self, slot: usize) -> bool {
        self.slot == slot || self.children.iter().any(|(_, c)| c.contains(slot))
    }
}

/// What a child sees of its parent while it is updated.
struct ParentLink<'a> {
    /// Simulation space of the parent particles to scene space.
    to_world: Affine3A,
    cps_world: &'a [Vec3; 8],
    particles: &'a [Particle],
    controlpoint_start: Option<usize>,
    is_static: bool,
}

const EMPTY_PARTICLE: Particle = Particle {
    pos: Vec3::ZERO,
    size: 0.0,
    vel: Vec3::ZERO,
    alpha: 1.0,
    color: Vec3::ONE,
    age: 0.0,
    rot: Vec3::ZERO,
    lifetime: 1.0,
    ang_vel: Vec3::ZERO,
    init_size: 0.0,
    init_color: Vec3::ONE,
    init_alpha: 1.0,
    speed_mul: 1.0,
    frame: 0.0,
    seed: 0,
    id: 0,
    trail: 0,
};

fn child_transform(spec: &ParticleChild) -> Affine3A {
    let a = spec.angles;
    let rot = Mat3A::from_quat(Quat::from_euler(EulerRot::ZYX, a.z, a.y, a.x));
    Affine3A {
        matrix3: rot * Mat3A::from_diagonal(spec.scale),
        translation: Vec3A::from(spec.origin),
    }
}
