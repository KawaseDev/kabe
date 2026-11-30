use std::f32::consts::TAU;

use glam::{Vec2, Vec3};
use wpe_core::UserProperties;
use wpe_formats::{
    BoxRandomEmitter, ParticleDef, ParticleEmitter, ParticleInitializer, ParticleInstanceOverride,
    ParticleOperator, ParticleRenderer, SphereRandomEmitter,
};

use crate::noise::curl_noise3d;

/// Fixed timestep used for pre-warming (`starttime`) particle systems.
pub const PREWARM_DT: f32 = 1.0 / 30.0;
/// Maximum number of pre-warm steps on creation so startup remains instant while
/// simulating full `starttime` values (e.g. 15s–20s snow presets).
pub const MAX_PREWARM_STEPS: usize = 240;
/// Maximum delta time accepted by a single `update()` step to prevent physics blowups.
pub const MAX_STEP_DT: f32 = 0.1;
/// Particle system flag bit: perspective Z-foreshortening (`flags & 4`, e.g. `snowperspective`).
pub const PARTICLE_FLAG_PERSPECTIVE: u32 = 1 << 2;
/// Control point flag bit: lock control point position to mouse/pointer.
pub const CP_FLAG_LOCK_TO_POINTER: u32 = 1 << 0;
/// Control point flag bit: interpret control point in world space.
pub const CP_FLAG_WORLD_SPACE: u32 = 1 << 1;

/// Vortex flag: treat distance as perpendicular distance to infinite axis.
pub const VORTEX_FLAG_INFINITE_AXIS: u32 = 1 << 0;
/// Vortex flag: maintain orbital distance to center/axis.
pub const VORTEX_FLAG_MAINTAIN_DISTANCE: u32 = 1 << 1;
/// Vortex flag: pull particles toward a ring of radius `ring_radius`.
pub const VORTEX_FLAG_RING_SHAPE: u32 = 1 << 2;

/// Resolved numeric multipliers and color overrides from `ParticleInstanceOverride`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedInstanceOverride {
    pub alpha: f32,
    pub size: f32,
    pub lifetime: f32,
    pub rate: f32,
    pub speed: f32,
    pub count: f32,
    /// Optional base RGB color override (normalized `0..=1`).
    pub color: Option<Vec3>,
    /// Optional RGB tint multiplier (normalized `0..=1`).
    pub colorn: Option<Vec3>,
}

impl Default for ResolvedInstanceOverride {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            size: 1.0,
            lifetime: 1.0,
            rate: 1.0,
            speed: 1.0,
            count: 1.0,
            color: None,
            colorn: None,
        }
    }
}

impl ResolvedInstanceOverride {
    /// Resolve dynamic `ParticleInstanceOverride` fields against active `UserProperties`.
    pub fn from_override(ov: &ParticleInstanceOverride, props: &UserProperties) -> Self {
        let alpha = ov
            .alpha
            .as_ref()
            .map(|v| sanitize_non_neg(v.resolve(props), 1.0))
            .unwrap_or(1.0);
        let size = ov
            .size
            .as_ref()
            .map(|v| sanitize_non_neg(v.resolve(props), 1.0))
            .unwrap_or(1.0);
        let lifetime = ov
            .lifetime
            .as_ref()
            .map(|v| sanitize_non_neg(v.resolve(props), 1.0).max(0.001))
            .unwrap_or(1.0);
        let rate = ov
            .rate
            .as_ref()
            .map(|v| sanitize_non_neg(v.resolve(props), 1.0))
            .unwrap_or(1.0);
        let speed = ov
            .speed
            .as_ref()
            .map(|v| sanitize_finite(v.resolve(props), 1.0))
            .unwrap_or(1.0);
        let count = ov
            .count
            .as_ref()
            .map(|v| sanitize_non_neg(v.resolve(props), 1.0))
            .unwrap_or(1.0);
        let color = ov
            .color
            .as_ref()
            .map(|v| normalize_color_rgb(sanitize_vec3(v.resolve(props), Vec3::ONE)));
        let colorn = ov
            .colorn
            .as_ref()
            .map(|v| normalize_color_rgb(sanitize_vec3(v.resolve(props), Vec3::ONE)));

        Self {
            alpha,
            size,
            lifetime,
            rate,
            speed,
            count,
            color,
            colorn,
        }
    }
}

/// Per-emitter runtime timing and emission accumulator state.
#[derive(Debug, Clone)]
pub struct EmitterState {
    pub accumulator: f32,
    pub elapsed: f32,
    pub delay: f32,
    pub duration: f32,
    pub periodic_delay: f32,
    pub periodic_duration: f32,
    pub instantaneous_emitted: bool,
}

impl EmitterState {
    fn from_emitter(emitter: &ParticleEmitter) -> Self {
        let (duration, delay, periodic_delay, periodic_duration) = match emitter {
            ParticleEmitter::BoxRandom(b) => (sanitize_non_neg(b.duration, 0.0), 0.0, 0.0, 0.0),
            ParticleEmitter::SphereRandom(s) => (sanitize_non_neg(s.duration, 0.0), 0.0, 0.0, 0.0),
            ParticleEmitter::Unknown { raw, .. } => {
                let dur = raw
                    .get("duration")
                    .and_then(|v| v.as_f64())
                    .map(|f| sanitize_non_neg(f as f32, 0.0))
                    .unwrap_or(0.0);
                let del = raw
                    .get("delay")
                    .and_then(|v| v.as_f64())
                    .map(|f| sanitize_non_neg(f as f32, 0.0))
                    .unwrap_or(0.0);
                let pdel = raw
                    .get("periodicdelay")
                    .and_then(|v| v.as_f64())
                    .map(|f| sanitize_non_neg(f as f32, 0.0))
                    .unwrap_or(0.0);
                let pdur = raw
                    .get("periodicduration")
                    .and_then(|v| v.as_f64())
                    .map(|f| sanitize_non_neg(f as f32, 0.0))
                    .unwrap_or(0.0);
                (dur, del, pdel, pdur)
            }
        };

        Self {
            accumulator: 0.0,
            elapsed: 0.0,
            delay,
            duration,
            periodic_delay,
            periodic_duration,
            instantaneous_emitted: false,
        }
    }

    /// Returns whether the emitter is currently active according to delay/duration/periodic settings.
    #[inline]
    fn is_active(&self) -> bool {
        if self.delay > 0.0 && self.elapsed < self.delay {
            return false;
        }
        let active_t = self.elapsed - self.delay;
        if self.periodic_duration > 0.0 && self.periodic_delay > 0.0 {
            let cycle = self.periodic_duration + self.periodic_delay;
            (active_t % cycle) < self.periodic_duration
        } else if self.duration > 0.0 && active_t > self.duration {
            false
        } else {
            true
        }
    }
}

/// Compact flat ring-buffer trail storage allocated ONLY for trail renderers (`RopeTrail`).
/// Zero memory and zero CPU cost for standard `Sprite`, `SpriteTrail`, and `Rope` systems.
#[derive(Debug, Clone)]
pub(crate) struct TrailHistory {
    pub(crate) max_segments: usize,
    pub(crate) sample_interval: f32,
    /// Flat array of `cap * max_segments` world/local positions.
    points: Vec<Vec3>,
    /// Index of the newest sample written for particle `i` (`0..max_segments`).
    head: Vec<u16>,
    /// Number of valid samples stored for particle `i` (`0..=max_segments`).
    len: Vec<u16>,
    /// Time accumulated since last sample push for particle `i`.
    accum: Vec<f32>,
}

impl TrailHistory {
    fn new(cap: usize, max_segments: usize, sample_interval: f32) -> Self {
        let max_segments = max_segments.clamp(2, 64);
        let sample_interval = sample_interval.clamp(1.0 / 120.0, 0.25);
        Self {
            max_segments,
            sample_interval,
            points: vec![Vec3::ZERO; cap * max_segments],
            head: vec![0; cap],
            len: vec![0; cap],
            accum: vec![0.0; cap],
        }
    }

    #[inline]
    fn reset_particle(&mut self, idx: usize, pos: Vec3) {
        let base = idx * self.max_segments;
        self.points[base] = pos;
        self.head[idx] = 0;
        self.len[idx] = 1;
        self.accum[idx] = 0.0;
    }

    #[inline]
    fn push_sample(&mut self, idx: usize, pos: Vec3) {
        let next_head = ((self.head[idx] as usize) + 1) % self.max_segments;
        let base = idx * self.max_segments;
        self.points[base + next_head] = pos;
        self.head[idx] = next_head as u16;
        if (self.len[idx] as usize) < self.max_segments {
            self.len[idx] += 1;
        }
    }

    #[inline]
    fn swap_remove(&mut self, idx: usize, last: usize) {
        if idx == last {
            self.len[idx] = 0;
            return;
        }
        let segs = self.max_segments;
        let dst = idx * segs;
        let src = last * segs;
        self.points.copy_within(src..src + segs, dst);
        self.head[idx] = self.head[last];
        self.len[idx] = self.len[last];
        self.accum[idx] = self.accum[last];
        self.len[last] = 0;
    }

    fn update_all(&mut self, positions: &[Vec3], dt: f32) {
        for (i, &p) in positions.iter().enumerate() {
            self.accum[i] += dt;
            if self.accum[i] >= self.sample_interval {
                self.accum[i] %= self.sample_interval;
                self.push_sample(i, p);
            }
        }
    }

    #[inline]
    pub(crate) fn sample_count(&self, idx: usize) -> usize {
        self.len[idx] as usize
    }

    /// Returns the `k`-th sample from **newest** (`k = 0`) to **oldest** (`k = len - 1`).
    #[inline]
    pub(crate) fn sample_from_head(&self, idx: usize, k: usize) -> Vec3 {
        let head = self.head[idx] as usize;
        let slot = (head + self.max_segments - (k % self.max_segments)) % self.max_segments;
        self.points[idx * self.max_segments + slot]
    }
}

/// Optional styling overrides for `Rope` and `RopeTrail` ribbon renderers.
#[derive(Debug, Clone, Copy)]
pub struct RopeStyle {
    pub uv_scale: f32,
    pub fade_alpha: bool,
    pub fade_size: bool,
}

impl Default for RopeStyle {
    fn default() -> Self {
        Self {
            uv_scale: 1.0,
            fade_alpha: true,
            fade_size: true,
        }
    }
}

/// Cache-friendly Structure-of-Arrays (SoA) Wallpaper Engine particle simulator.
#[derive(Debug, Clone)]
pub struct ParticleSystem {
    pub def: ParticleDef,
    pub overrides: ResolvedInstanceOverride,
    pub max_budget: usize,
    pub rope_style: RopeStyle,

    // Pre-allocated capacity & active particle count
    cap: usize,
    count: usize,
    time: f32,
    sequence_index: u64,
    rng: fastrand::Rng,

    // Control points (0..8)
    control_points: [Vec3; 8],
    cp_offsets: [Vec3; 8],
    cp_lock_pointer: [bool; 8],

    // Optional collision bounds for `CollisionBounds` operator
    collision_bounds: Option<(Vec3, Vec3)>,

    // Per-emitter runtime states
    pub emitter_states: Vec<EmitterState>,

    // Structure-of-Arrays particle pool (always pre-allocated to `cap`)
    pub pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub accel: Vec<Vec3>,
    pub rot: Vec<Vec3>,
    pub ang_vel: Vec<Vec3>,
    pub color: Vec<Vec3>,
    pub init_color: Vec<Vec3>,
    pub alpha: Vec<f32>,
    pub init_alpha: Vec<f32>,
    pub size: Vec<f32>,
    pub init_size: Vec<f32>,
    pub age: Vec<f32>,
    pub lifetime: Vec<f32>,
    pub frame: Vec<f32>,
    pub seed: Vec<u32>,
    pub(crate) spawn_order: Vec<u64>,

    // Allocated ONLY when renderer requires trail history (`RopeTrail`).
    pub(crate) trails: Option<TrailHistory>,
}

impl ParticleSystem {
    /// Create a new `ParticleSystem` from a `ParticleDef`, resolved overrides, and a per-emitter
    /// particle budget (`PerfConfig::max_particles_per_emitter`).
    ///
    /// Automatically pre-warms the system if `def.starttime > 0.0` (in fixed 1/30s steps, capped
    /// at 120 steps so startup remains instant).
    pub fn new(
        def: ParticleDef,
        overrides: ResolvedInstanceOverride,
        max_budget: usize,
    ) -> Self {
        Self::with_seed(def, overrides, max_budget, 0x9E37_79B9_7F4A_7C15)
    }

    /// Convenience constructor using default `ResolvedInstanceOverride`.
    pub fn from_def(def: ParticleDef, max_budget: usize) -> Self {
        Self::new(def, ResolvedInstanceOverride::default(), max_budget)
    }

    /// Create a new `ParticleSystem` with an explicit deterministic PRNG seed.
    pub fn with_seed(
        def: ParticleDef,
        overrides: ResolvedInstanceOverride,
        max_budget: usize,
        rng_seed: u64,
    ) -> Self {
        let count_mult = sanitize_non_neg(overrides.count, 1.0);
        let raw_cap = ((def.maxcount as f32) * count_mult).round().max(0.0);
        let cap = if raw_cap.is_finite() {
            (raw_cap as usize).min(max_budget)
        } else {
            max_budget
        };

        let mut cp_offsets = [Vec3::ZERO; 8];
        let mut cp_lock_pointer = [false; 8];
        let mut control_points = [Vec3::ZERO; 8];
        for cp in &def.controlpoints {
            if cp.id >= 0 && (cp.id as usize) < 8 {
                let idx = cp.id as usize;
                let off = sanitize_vec3(cp.offset, Vec3::ZERO);
                cp_offsets[idx] = off;
                control_points[idx] = off;
                cp_lock_pointer[idx] = (cp.flags & CP_FLAG_LOCK_TO_POINTER) != 0;
            }
        }

        let emitter_states = def
            .emitters
            .iter()
            .map(EmitterState::from_emitter)
            .collect();

        // Allocate trail ring buffer ONLY for `RopeTrail` renderers (zero cost for normal Sprites!).
        let trails = if cap > 0 {
            def.renderers.iter().find_map(|r| match *r {
                ParticleRenderer::RopeTrail {
                    length,
                    subdivision,
                } => {
                    let len = sanitize_non_neg(length, 1.0).max(0.05);
                    let sub = subdivision.clamp(1, 8) as usize;
                    let max_segments = ((len * 16.0).ceil() as usize)
                        .max(sub * 4)
                        .clamp(8, 48);
                    let interval = (len / (max_segments as f32)).clamp(1.0 / 120.0, 0.1);
                    Some(TrailHistory::new(cap, max_segments, interval))
                }
                _ => None,
            })
        } else {
            None
        };

        let mut sys = Self {
            def,
            overrides,
            max_budget,
            rope_style: RopeStyle::default(),
            cap,
            count: 0,
            time: 0.0,
            sequence_index: 0,
            rng: fastrand::Rng::with_seed(rng_seed),
            control_points,
            cp_offsets,
            cp_lock_pointer,
            collision_bounds: None,
            emitter_states,
            pos: Vec::with_capacity(cap),
            vel: Vec::with_capacity(cap),
            accel: Vec::with_capacity(cap),
            rot: Vec::with_capacity(cap),
            ang_vel: Vec::with_capacity(cap),
            color: Vec::with_capacity(cap),
            init_color: Vec::with_capacity(cap),
            alpha: Vec::with_capacity(cap),
            init_alpha: Vec::with_capacity(cap),
            size: Vec::with_capacity(cap),
            init_size: Vec::with_capacity(cap),
            age: Vec::with_capacity(cap),
            lifetime: Vec::with_capacity(cap),
            frame: Vec::with_capacity(cap),
            seed: Vec::with_capacity(cap),
            spawn_order: Vec::with_capacity(cap),
            trails,
        };

        sys.prewarm();
        sys
    }

    /// Pre-warm the particle system for `def.starttime` seconds using up to `MAX_PREWARM_STEPS`
    /// steps, stretching `step_dt = starttime / steps` (clamped to `MAX_STEP_DT`) so long
    /// `starttime` values (like 15s/20s snow presets) simulate their full duration on load.
    fn prewarm(&mut self) {
        let start = sanitize_non_neg(self.def.starttime, 0.0);
        if start <= 0.0 || self.cap == 0 {
            return;
        }
        let steps = ((start / PREWARM_DT).ceil() as usize).clamp(1, MAX_PREWARM_STEPS);
        let step_dt = (start / (steps as f32)).min(MAX_STEP_DT);
        for _ in 0..steps {
            self.update(step_dt, Vec2::ZERO, 0.0);
        }
    }

    /// Number of currently live particles (`<= capacity()`).
    #[inline]
    pub fn active_count(&self) -> usize {
        self.count
    }

    /// Pre-allocated particle capacity after `overrides.count` and `max_budget` capping.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Total elapsed simulation time in seconds.
    #[inline]
    pub fn elapsed_time(&self) -> f32 {
        self.time
    }

    /// Returns whether this system has allocated per-particle trail history (`RopeTrail`).
    #[inline]
    pub fn has_trail_history(&self) -> bool {
        self.trails.is_some()
    }

    /// Read current control points `[Vec3; 8]`.
    #[inline]
    pub fn control_points(&self) -> &[Vec3; 8] {
        &self.control_points
    }

    /// Manually override a control point offset (e.g., from SceneScript or parent attachment).
    #[inline]
    pub fn set_control_point(&mut self, index: usize, pos: Vec3) {
        if index < 8 && pos.is_finite() {
            self.cp_offsets[index] = pos;
            self.control_points[index] = pos;
        }
    }

    /// Configure optional axis-aligned bounds used by the `CollisionBounds` operator.
    #[inline]
    pub fn set_collision_bounds(&mut self, min: Vec3, max: Vec3) {
        if min.is_finite() && max.is_finite() {
            self.collision_bounds = Some((min.min(max), min.max(max)));
        }
    }

    /// Reset all active particles and emitter timers, then re-run pre-warm.
    pub fn reset(&mut self) {
        self.count = 0;
        self.time = 0.0;
        self.sequence_index = 0;
        self.pos.clear();
        self.vel.clear();
        self.accel.clear();
        self.rot.clear();
        self.ang_vel.clear();
        self.color.clear();
        self.init_color.clear();
        self.alpha.clear();
        self.init_alpha.clear();
        self.size.clear();
        self.init_size.clear();
        self.age.clear();
        self.lifetime.clear();
        self.frame.clear();
        self.seed.clear();
        self.spawn_order.clear();
        for (state, emitter) in self.emitter_states.iter_mut().zip(self.def.emitters.iter()) {
            *state = EmitterState::from_emitter(emitter);
        }
        self.prewarm();
    }

    /// Advance the particle simulation by `dt` seconds.
    ///
    /// - `pointer_local`: mouse position in the particle system's local space (used by control
    ///   points with `CP_FLAG_LOCK_TO_POINTER` set).
    /// - `audio_level`: normalized audio amplitude in `0.0..=1.0` for audio-reactive emitters.
    pub fn update(&mut self, dt: f32, pointer_local: Vec2, audio_level: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let dt = dt.min(MAX_STEP_DT);
        let pointer = if pointer_local.is_finite() {
            pointer_local
        } else {
            Vec2::ZERO
        };
        let audio = sanitize_non_neg(audio_level, 0.0);

        self.time += dt;

        // 1. Update control points (pointer-locked control points track `pointer_local`).
        for i in 0..8 {
            if self.cp_lock_pointer[i] {
                self.control_points[i] =
                    Vec3::new(pointer.x, pointer.y, 0.0) + self.cp_offsets[i];
            } else {
                self.control_points[i] = self.cp_offsets[i];
            }
        }

        // 2. Age existing particles & O(1) swap-remove expired ones.
        let mut i = 0;
        while i < self.count {
            self.age[i] += dt;
            if self.age[i] >= self.lifetime[i] {
                self.swap_remove_particle(i);
            } else {
                i += 1;
            }
        }

        // 3. Emit new particles from each emitter up to `self.cap`.
        self.step_emitters(dt, audio);

        if self.count == 0 {
            return;
        }

        // 4. Reset per-frame modulated attributes from initial values before running operators.
        let n = self.count;
        self.accel[..n].fill(Vec3::ZERO);
        self.alpha[..n].copy_from_slice(&self.init_alpha[..n]);
        self.size[..n].copy_from_slice(&self.init_size[..n]);
        self.color[..n].copy_from_slice(&self.init_color[..n]);

        // 5. Execute all operators in tight SoA loops.
        self.step_operators(dt);

        // 6. Update spritesheet animation frames.
        self.update_frames();

        // 7. Update trail history ring buffer (only if `RopeTrail` renderer is present).
        if let Some(ref mut trails) = self.trails {
            trails.update_all(&self.pos[..self.count], dt);
        }
    }

    #[inline]
    fn control_point_pos(&self, cp_id: i32) -> Vec3 {
        if cp_id >= 0 && (cp_id as usize) < 8 {
            self.control_points[cp_id as usize]
        } else {
            Vec3::ZERO
        }
    }

    #[inline]
    fn swap_remove_particle(&mut self, idx: usize) {
        let last = self.count - 1;
        self.pos.swap_remove(idx);
        self.vel.swap_remove(idx);
        self.accel.swap_remove(idx);
        self.rot.swap_remove(idx);
        self.ang_vel.swap_remove(idx);
        self.color.swap_remove(idx);
        self.init_color.swap_remove(idx);
        self.alpha.swap_remove(idx);
        self.init_alpha.swap_remove(idx);
        self.size.swap_remove(idx);
        self.init_size.swap_remove(idx);
        self.age.swap_remove(idx);
        self.lifetime.swap_remove(idx);
        self.frame.swap_remove(idx);
        self.seed.swap_remove(idx);
        self.spawn_order.swap_remove(idx);
        if let Some(ref mut trails) = self.trails {
            trails.swap_remove(idx, last);
        }
        self.count -= 1;
    }

    fn step_emitters(&mut self, dt: f32, audio_level: f32) {
        if self.cap == 0 {
            return;
        }
        let num_emitters = self.def.emitters.len();
        let rate_mult = sanitize_non_neg(self.overrides.rate, 1.0);

        for ei in 0..num_emitters {
            self.emitter_states[ei].elapsed += dt;
            if !self.emitter_states[ei].is_active() {
                continue;
            }

            let (rate, instantaneous, audio_mode, audio_bounds) = match &self.def.emitters[ei] {
                ParticleEmitter::BoxRandom(b) => {
                    (b.rate, b.instantaneous, b.audio_mode, b.audio_bounds)
                }
                ParticleEmitter::SphereRandom(s) => {
                    (s.rate, s.instantaneous, s.audio_mode, s.audio_bounds)
                }
                ParticleEmitter::Unknown { .. } => continue,
            };

            let mut to_spawn = 0usize;

            // One-shot instantaneous burst
            if !self.emitter_states[ei].instantaneous_emitted && instantaneous > 0 {
                self.emitter_states[ei].instantaneous_emitted = true;
                let burst = ((instantaneous as f32) * rate_mult).round().max(0.0);
                if burst.is_finite() {
                    to_spawn = to_spawn.saturating_add(burst as usize);
                }
            }

            // Continuous rate with optional audio modulation
            let audio_factor = eval_audio_factor(audio_mode, audio_bounds, audio_level);
            let eff_rate = sanitize_non_neg(rate, 0.0) * rate_mult * audio_factor;
            if eff_rate > 0.0 {
                self.emitter_states[ei].accumulator += eff_rate * dt;
                let whole = self.emitter_states[ei].accumulator.floor();
                if whole >= 1.0 && whole.is_finite() {
                    self.emitter_states[ei].accumulator -= whole;
                    to_spawn = to_spawn.saturating_add(whole as usize);
                }
            }

            let avail = self.cap.saturating_sub(self.count);
            if to_spawn > avail {
                to_spawn = avail;
                // Prevent unbounded accumulator buildup while capped.
                self.emitter_states[ei].accumulator =
                    self.emitter_states[ei].accumulator.min(1.0);
            }

            for _ in 0..to_spawn {
                self.spawn_particle(ei);
            }
        }
    }

    fn spawn_particle(&mut self, emitter_idx: usize) {
        if self.count >= self.cap {
            return;
        }

        // 1. Sample initial position & emitter velocity
        let (mut pos, mut vel) = match &self.def.emitters[emitter_idx] {
            ParticleEmitter::BoxRandom(b) => {
                sample_box_emitter(&mut self.rng, &self.control_points, b)
            }
            ParticleEmitter::SphereRandom(s) => {
                sample_sphere_emitter(&mut self.rng, &self.control_points, s)
            }
            ParticleEmitter::Unknown { .. } => (Vec3::ZERO, Vec3::ZERO),
        };

        let mut lifetime = 1.0f32;
        let mut size = 20.0f32;
        let mut alpha = 1.0f32;
        let mut color = Vec3::ONE;
        let mut rot = Vec3::ZERO;
        let mut ang_vel = Vec3::ZERO;

        // 2. Apply initializers
        let num_inits = self.def.initializers.len();
        for ii in 0..num_inits {
            match &self.def.initializers[ii] {
                ParticleInitializer::LifetimeRandom { min, max, exponent } => {
                    let t = pow_exponent(self.rng.f32(), *exponent);
                    lifetime = lerp(sanitize_non_neg(*min, 1.0), sanitize_non_neg(*max, 1.0), t)
                        .max(0.001);
                }
                ParticleInitializer::SizeRandom { min, max, exponent } => {
                    let t = pow_exponent(self.rng.f32(), *exponent);
                    size = lerp(
                        sanitize_non_neg(*min, 10.0),
                        sanitize_non_neg(*max, 20.0),
                        t,
                    );
                }
                ParticleInitializer::AlphaRandom { min, max, exponent } => {
                    let t = pow_exponent(self.rng.f32(), *exponent);
                    alpha = lerp(sanitize_finite(*min, 1.0), sanitize_finite(*max, 1.0), t)
                        .clamp(0.0, 1.0);
                }
                ParticleInitializer::ColorRandom { min, max, exponent } => {
                    let t = pow_exponent(self.rng.f32(), *exponent);
                    let cmin = normalize_color_rgb(sanitize_vec3(*min, Vec3::ONE));
                    let cmax = normalize_color_rgb(sanitize_vec3(*max, Vec3::ONE));
                    color = cmin.lerp(cmax, t);
                }
                ParticleInitializer::VelocityRandom { min, max } => {
                    let vmin = sanitize_vec3(*min, Vec3::ZERO);
                    let vmax = sanitize_vec3(*max, Vec3::ZERO);
                    vel += Vec3::new(
                        lerp(vmin.x, vmax.x, self.rng.f32()),
                        lerp(vmin.y, vmax.y, self.rng.f32()),
                        lerp(vmin.z, vmax.z, self.rng.f32()),
                    );
                }
                ParticleInitializer::RotationRandom { min, max } => {
                    let rmin = sanitize_vec3(*min, Vec3::ZERO);
                    let rmax = sanitize_vec3(*max, Vec3::ZERO);
                    rot = Vec3::new(
                        lerp(rmin.x, rmax.x, self.rng.f32()),
                        lerp(rmin.y, rmax.y, self.rng.f32()),
                        lerp(rmin.z, rmax.z, self.rng.f32()),
                    );
                }
                ParticleInitializer::AngularVelocityRandom { min, max } => {
                    let amin = sanitize_vec3(*min, Vec3::ZERO);
                    let amax = sanitize_vec3(*max, Vec3::ZERO);
                    ang_vel = Vec3::new(
                        lerp(amin.x, amax.x, self.rng.f32()),
                        lerp(amin.y, amax.y, self.rng.f32()),
                        lerp(amin.z, amax.z, self.rng.f32()),
                    );
                }
                ParticleInitializer::TurbulentVelocityRandom {
                    speedmin,
                    speedmax,
                    scale,
                    timescale,
                    offset,
                    phasemax,
                    forward,
                    up,
                } => {
                    let smin = sanitize_finite(*speedmin, 100.0);
                    let smax = sanitize_finite(*speedmax, 250.0);
                    let sc = sanitize_finite(*scale, 1.0);
                    let ts = sanitize_finite(*timescale, 1.0);
                    let off = sanitize_finite(*offset, 0.0);
                    let pmax = sanitize_finite(*phasemax, 0.0);
                    let phase = self.rng.f32() * pmax;

                    let sample = pos * (sc * 0.01) + Vec3::splat(self.time * ts + off + phase);
                    let curl = curl_noise3d(sample);
                    let fwd = sanitize_vec3(*forward, Vec3::Y).normalize_or_zero();
                    let up_v = sanitize_vec3(*up, Vec3::Z).normalize_or_zero();

                    let dir = if fwd.length_squared() > 1e-6 {
                        let mut right = fwd.cross(up_v);
                        if right.length_squared() < 1e-6 {
                            let fallback = if fwd.z.abs() < 0.9 { Vec3::Z } else { Vec3::X };
                            right = fwd.cross(fallback);
                        }
                        let right = right.normalize_or_zero();
                        let ortho_up = right.cross(fwd).normalize_or_zero();
                        let blended =
                            fwd * (0.5 + 0.5 * curl.z) + right * curl.x + ortho_up * curl.y;
                        let len = blended.length();
                        if len > 1e-5 { blended / len } else { fwd }
                    } else {
                        let len = curl.length();
                        if len > 1e-5 { curl / len } else { Vec3::Y }
                    };

                    let spd = lerp(smin, smax, self.rng.f32());
                    vel += dir * spd;
                }
                ParticleInitializer::MapSequenceAroundControlPoint {
                    count,
                    controlpoint,
                    speedmin,
                    speedmax,
                } => {
                    let seq_count = (*count).max(1) as u64;
                    let step = (self.sequence_index % seq_count) as f32;
                    let angle = (step / seq_count as f32) * TAU;
                    let cp = self.control_point_pos(*controlpoint);
                    let smin = sanitize_vec3(*speedmin, Vec3::ZERO);
                    let smax = sanitize_vec3(*speedmax, Vec3::ZERO);
                    let rx = lerp(smin.x, smax.x, self.rng.f32());
                    let ry = lerp(smin.y, smax.y, self.rng.f32());
                    let rz = lerp(smin.z, smax.z, self.rng.f32());
                    pos = cp + Vec3::new(angle.cos() * rx, angle.sin() * ry, rz);
                }
                ParticleInitializer::MapSequenceBetweenControlPoints {
                    count,
                    start_cp,
                    end_cp,
                } => {
                    let seq_count = (*count).max(1) as u64;
                    let denom = seq_count.saturating_sub(1).max(1) as f32;
                    let step = (self.sequence_index % seq_count) as f32;
                    let t = step / denom;
                    let p0 = self.control_point_pos(*start_cp);
                    let p1 = self.control_point_pos(*end_cp);
                    pos = p0.lerp(p1, t);
                }
                ParticleInitializer::Unknown { .. } => {}
            }
        }

        // 3. Apply resolved instance overrides (note: `overrides.speed` scales operator dt once in `step_operators`)
        lifetime = (lifetime * self.overrides.lifetime).max(0.001);
        size = (size * self.overrides.size).max(0.0);
        alpha = (alpha * self.overrides.alpha).clamp(0.0, 1.0);
        if let Some(c) = self.overrides.color {
            color = c;
        }
        if let Some(cn) = self.overrides.colorn {
            color *= cn;
        }

        // Final finiteness guard (untrusted JSON can never inject NaN/Inf into the pool)
        pos = sanitize_vec3(pos, Vec3::ZERO);
        vel = sanitize_vec3(vel, Vec3::ZERO);
        rot = sanitize_vec3(rot, Vec3::ZERO);
        ang_vel = sanitize_vec3(ang_vel, Vec3::ZERO);
        color = sanitize_vec3(color, Vec3::ONE).max(Vec3::ZERO);

        let initial_frame = if self.def.animationmode.eq_ignore_ascii_case("randomframe") {
            self.rng.f32()
        } else {
            0.0
        };
        let pseed = self.rng.u32(..);
        let idx = self.count;

        self.pos.push(pos);
        self.vel.push(vel);
        self.accel.push(Vec3::ZERO);
        self.rot.push(rot);
        self.ang_vel.push(ang_vel);
        self.color.push(color);
        self.init_color.push(color);
        self.alpha.push(alpha);
        self.init_alpha.push(alpha);
        self.size.push(size);
        self.init_size.push(size);
        self.age.push(0.0);
        self.lifetime.push(lifetime);
        self.frame.push(initial_frame);
        self.seed.push(pseed);
        self.spawn_order.push(self.sequence_index);

        if let Some(ref mut trails) = self.trails {
            trails.reset_particle(idx, pos);
        }

        self.count += 1;
        self.sequence_index = self.sequence_index.wrapping_add(1);
    }

    fn step_operators(&mut self, dt: f32) {
        let n = self.count;
        let speed_mul = sanitize_finite(self.overrides.speed, 1.0);
        let dt_s = dt * speed_mul;
        let num_ops = self.def.operators.len();

        for oi in 0..num_ops {
            let op_salt = (oi as u32).wrapping_mul(0x9E37_79B9).wrapping_add(1);
            match &self.def.operators[oi] {
                ParticleOperator::Movement { drag, gravity } => {
                    let g = sanitize_vec3(*gravity, Vec3::ZERO);
                    let drag_c = sanitize_non_neg(*drag, 0.0);
                    let damp = (-drag_c * dt_s.abs()).exp();
                    let g_dt = g * dt_s;
                    let pos = &mut self.pos[..n];
                    let vel = &mut self.vel[..n];
                    for i in 0..n {
                        let v = (vel[i] + g_dt) * damp;
                        vel[i] = v;
                        pos[i] += v * dt_s;
                    }
                }
                ParticleOperator::AngularMovement { drag, force } => {
                    let f = sanitize_vec3(*force, Vec3::ZERO);
                    let drag_c = sanitize_non_neg(*drag, 0.0);
                    let damp = (-drag_c * dt_s.abs()).exp();
                    let f_dt = f * dt_s;
                    let rot = &mut self.rot[..n];
                    let ang_vel = &mut self.ang_vel[..n];
                    for i in 0..n {
                        let av = (ang_vel[i] + f_dt) * damp;
                        ang_vel[i] = av;
                        rot[i] += av * dt_s;
                    }
                }
                ParticleOperator::AlphaFade {
                    fadeintime,
                    fadeouttime,
                } => {
                    let fi = sanitize_finite(*fadeintime, 0.5).clamp(0.0, 1.0);
                    let fo = sanitize_finite(*fadeouttime, 0.5).clamp(0.0, 1.0);
                    let inv_fi = if fi > 1e-6 { 1.0 / fi } else { 0.0 };
                    let inv_fo = if fo < 1.0 - 1e-6 {
                        1.0 / (1.0 - fo)
                    } else {
                        0.0
                    };
                    let age = &self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    let alpha = &mut self.alpha[..n];
                    for i in 0..n {
                        let life_t = (age[i] / lifetime[i]).clamp(0.0, 1.0);
                        let mut fade = 1.0f32;
                        if fi > 1e-6 && life_t < fi {
                            fade *= life_t * inv_fi;
                        }
                        if fo < 1.0 - 1e-6 && life_t > fo {
                            fade *= (1.0 - life_t) * inv_fo;
                        }
                        alpha[i] *= fade.clamp(0.0, 1.0);
                    }
                }
                ParticleOperator::AlphaChange {
                    starttime,
                    endtime,
                    startvalue,
                    endvalue,
                } => {
                    let st = sanitize_finite(*starttime, 0.0);
                    let et = sanitize_finite(*endtime, 1.0);
                    let sv = sanitize_finite(*startvalue, 1.0);
                    let ev = sanitize_finite(*endvalue, 0.0);
                    let age = &self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    let alpha = &mut self.alpha[..n];
                    for i in 0..n {
                        let life_t = (age[i] / lifetime[i]).clamp(0.0, 1.0);
                        let u = remap_range(life_t, st, et);
                        alpha[i] = (alpha[i] * lerp(sv, ev, u)).clamp(0.0, 1.0);
                    }
                }
                ParticleOperator::SizeChange {
                    starttime,
                    endtime,
                    startvalue,
                    endvalue,
                } => {
                    let st = sanitize_finite(*starttime, 0.0);
                    let et = sanitize_finite(*endtime, 1.0);
                    let sv = sanitize_non_neg(*startvalue, 1.0);
                    let ev = sanitize_non_neg(*endvalue, 0.0);
                    let age = &self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    let size = &mut self.size[..n];
                    for i in 0..n {
                        let life_t = (age[i] / lifetime[i]).clamp(0.0, 1.0);
                        let u = remap_range(life_t, st, et);
                        size[i] *= lerp(sv, ev, u).max(0.0);
                    }
                }
                ParticleOperator::ColorChange {
                    starttime,
                    endtime,
                    startvalue,
                    endvalue,
                } => {
                    let st = sanitize_finite(*starttime, 0.0);
                    let et = sanitize_finite(*endtime, 1.0);
                    let sv = normalize_color_rgb(sanitize_vec3(*startvalue, Vec3::ONE));
                    let ev = normalize_color_rgb(sanitize_vec3(*endvalue, Vec3::ONE));
                    let age = &self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    let color = &mut self.color[..n];
                    for i in 0..n {
                        let life_t = (age[i] / lifetime[i]).clamp(0.0, 1.0);
                        let u = remap_range(life_t, st, et);
                        color[i] *= sv.lerp(ev, u);
                    }
                }
                ParticleOperator::OscillateAlpha {
                    frequencymin,
                    frequencymax,
                    scalemin,
                    scalemax,
                    phasemin,
                    phasemax,
                } => {
                    let fmin = sanitize_finite(*frequencymin, 1.0);
                    let fmax = sanitize_finite(*frequencymax, fmin);
                    let smin = sanitize_finite(*scalemin, 0.0);
                    let smax = sanitize_finite(*scalemax, 1.0);
                    let pmin = sanitize_finite(*phasemin, 0.0);
                    let pmax = sanitize_finite(*phasemax, TAU);
                    let age = &self.age[..n];
                    let seed = &self.seed[..n];
                    let alpha = &mut self.alpha[..n];
                    for i in 0..n {
                        let (rf, rp) = hash_seed_2(seed[i], op_salt);
                        let freq = lerp(fmin, fmax, rf);
                        let phase = lerp(pmin, pmax, rp);
                        let wave = 0.5 + 0.5 * (age[i] * freq * TAU + phase).sin();
                        alpha[i] = (alpha[i] * lerp(smin, smax, wave)).clamp(0.0, 1.0);
                    }
                }
                ParticleOperator::OscillateSize {
                    frequencymin,
                    frequencymax,
                    scalemin,
                    scalemax,
                    phasemin,
                    phasemax,
                } => {
                    let fmin = sanitize_finite(*frequencymin, 1.0);
                    let fmax = sanitize_finite(*frequencymax, fmin);
                    let smin = sanitize_non_neg(*scalemin, 0.5);
                    let smax = sanitize_non_neg(*scalemax, 1.5);
                    let pmin = sanitize_finite(*phasemin, 0.0);
                    let pmax = sanitize_finite(*phasemax, TAU);
                    let age = &self.age[..n];
                    let seed = &self.seed[..n];
                    let size = &mut self.size[..n];
                    for i in 0..n {
                        let (rf, rp) = hash_seed_2(seed[i], op_salt);
                        let freq = lerp(fmin, fmax, rf);
                        let phase = lerp(pmin, pmax, rp);
                        let wave = 0.5 + 0.5 * (age[i] * freq * TAU + phase).sin();
                        size[i] *= lerp(smin, smax, wave).max(0.0);
                    }
                }
                ParticleOperator::OscillatePosition {
                    frequencymin,
                    frequencymax,
                    scalemin,
                    scalemax,
                    phasemin,
                    phasemax,
                    mask,
                } => {
                    let fmin = sanitize_finite(*frequencymin, 1.0);
                    let fmax = sanitize_finite(*frequencymax, fmin);
                    let smin = sanitize_finite(*scalemin, 0.0);
                    let smax = sanitize_finite(*scalemax, 10.0);
                    let pmin = sanitize_finite(*phasemin, 0.0);
                    let pmax = sanitize_finite(*phasemax, TAU);
                    let m = sanitize_vec3(*mask, Vec3::new(1.0, 1.0, 0.0));
                    let age = &self.age[..n];
                    let seed = &self.seed[..n];
                    let pos = &mut self.pos[..n];
                    // Axis phase offsets (0, 2pi/3, 4pi/3) produce organic 2D/3D sway without drift.
                    const PHASE_Y: f32 = 2.094_395_2;
                    const PHASE_Z: f32 = 4.188_790_3;
                    for i in 0..n {
                        let (rf, rp, rs) = hash_seed_3(seed[i], op_salt);
                        let freq = lerp(fmin, fmax, rf);
                        let phase = lerp(pmin, pmax, rp);
                        let amp = lerp(smin, smax, rs);
                        let omega = freq * TAU;
                        let t1 = age[i];
                        let t0 = (t1 - dt).max(0.0);
                        let a1 = t1 * omega + phase;
                        let a0 = t0 * omega + phase;
                        let dx = if m.x != 0.0 {
                            (a1.sin() - a0.sin()) * amp * m.x
                        } else {
                            0.0
                        };
                        let dy = if m.y != 0.0 {
                            ((a1 + PHASE_Y).sin() - (a0 + PHASE_Y).sin()) * amp * m.y
                        } else {
                            0.0
                        };
                        let dz = if m.z != 0.0 {
                            ((a1 + PHASE_Z).sin() - (a0 + PHASE_Z).sin()) * amp * m.z
                        } else {
                            0.0
                        };
                        pos[i] += Vec3::new(dx, dy, dz);
                    }
                }
                ParticleOperator::ControlPointAttract {
                    controlpoint,
                    origin,
                    scale,
                    threshold,
                } => {
                    let target =
                        self.control_point_pos(*controlpoint) + sanitize_vec3(*origin, Vec3::ZERO);
                    let sc = sanitize_finite(*scale, 100.0);
                    let thresh = sanitize_non_neg(*threshold, 500.0);
                    let thresh_sq = thresh * thresh;
                    let pos = &self.pos[..n];
                    let vel = &mut self.vel[..n];
                    let accel = &mut self.accel[..n];
                    for i in 0..n {
                        let diff = target - pos[i];
                        let dist_sq = diff.length_squared();
                        if dist_sq > 1e-6 && (thresh <= 0.0 || dist_sq < thresh_sq) {
                            let inv_dist = dist_sq.sqrt().recip();
                            let force = diff * (inv_dist * sc);
                            accel[i] += force;
                            vel[i] += force * dt_s;
                        }
                    }
                }
                ParticleOperator::Turbulence {
                    scale,
                    timescale,
                    speedmin,
                    speedmax,
                    phasemin,
                    phasemax,
                    mask,
                } => {
                    let sc = sanitize_finite(*scale, 0.01);
                    let ts = sanitize_finite(*timescale, 1.0);
                    let smin = sanitize_finite(*speedmin, 100.0);
                    let smax = sanitize_finite(*speedmax, 250.0);
                    let pmin = sanitize_finite(*phasemin, 0.0);
                    let pmax = sanitize_finite(*phasemax, 0.0);
                    let m = sanitize_vec3(*mask, Vec3::new(1.0, 1.0, 0.0));
                    let time_off = self.time * ts;
                    let pos = &self.pos[..n];
                    let seed = &self.seed[..n];
                    let vel = &mut self.vel[..n];
                    let accel = &mut self.accel[..n];
                    for i in 0..n {
                        let (rs, rp) = hash_seed_2(seed[i], op_salt);
                        let speed = lerp(smin, smax, rs);
                        let phase = lerp(pmin, pmax, rp);
                        let sample = pos[i] * sc + Vec3::splat(time_off + phase);
                        let curl = curl_noise3d(sample);
                        let force = (curl * m) * speed;
                        accel[i] += force;
                        vel[i] += force * dt_s;
                    }
                }
                ParticleOperator::Vortex {
                    axis,
                    offset,
                    controlpoint,
                    distancemin,
                    distancemax,
                    speedmin,
                    speedmax,
                    ring_radius,
                    ring_width,
                    ring_pull_force,
                    flags,
                } => {
                    let center =
                        self.control_point_pos(*controlpoint) + sanitize_vec3(*offset, Vec3::ZERO);
                    let raw_ax = sanitize_vec3(*axis, Vec3::Z);
                    let ax = if raw_ax.length_squared() > 1e-6 {
                        raw_ax.normalize()
                    } else {
                        Vec3::Z
                    };
                    let dmin = sanitize_non_neg(*distancemin, 0.0);
                    let dmax = sanitize_non_neg(*distancemax, 500.0);
                    let smin = sanitize_finite(*speedmin, 100.0);
                    let smax = sanitize_finite(*speedmax, 100.0);
                    let r_rad = sanitize_non_neg(*ring_radius, 0.0);
                    let r_wid = sanitize_non_neg(*ring_width, 0.0);
                    let r_pull = sanitize_finite(*ring_pull_force, 0.0);
                    let infinite_axis = (*flags & VORTEX_FLAG_INFINITE_AXIS) != 0;
                    let maintain_dist = (*flags & VORTEX_FLAG_MAINTAIN_DISTANCE) != 0;
                    let ring_shape = (*flags & VORTEX_FLAG_RING_SHAPE) != 0;

                    let pos = &self.pos[..n];
                    let vel = &mut self.vel[..n];
                    let accel = &mut self.accel[..n];

                    for i in 0..n {
                        let rel = pos[i] - center;
                        let radial = if infinite_axis {
                            rel - ax * rel.dot(ax)
                        } else {
                            rel
                        };
                        let dist = radial.length();
                        if dist <= 1e-4 {
                            continue;
                        }
                        let r_hat = radial / dist;
                        let in_range = dmax <= 0.0 || dist <= dmax;
                        if in_range {
                            let t = remap_range(dist, dmin, dmax);
                            let spd = lerp(smin, smax, t);
                            let tangent = ax.cross(r_hat).normalize_or_zero();
                            let force = tangent * spd;
                            accel[i] += force;
                            vel[i] += force * dt_s;

                            if maintain_dist {
                                // Dampen radial drift so particles maintain orbital distance.
                                let v_rad = vel[i].dot(r_hat);
                                vel[i] -= r_hat * (v_rad * (dt_s.abs() * 8.0).min(1.0));
                            }
                        }
                        if ring_shape && r_rad > 0.0 {
                            let r_diff = dist - r_rad;
                            if r_wid <= 0.0 || r_diff.abs() > r_wid * 0.5 {
                                let pull = -r_hat * r_diff.signum() * r_pull;
                                accel[i] += pull;
                                vel[i] += pull * dt_s;
                            }
                        }
                    }
                }
                ParticleOperator::CollisionPlane {
                    bounce,
                    distance,
                    plane,
                    behavior,
                } => {
                    let normal = sanitize_vec3(*plane, Vec3::Y).normalize_or_zero();
                    if normal.length_squared() < 1e-6 {
                        continue;
                    }
                    let dist_plane = sanitize_finite(*distance, 0.0);
                    let b_factor = sanitize_non_neg(*bounce, 1.0);
                    let is_delete = behavior.eq_ignore_ascii_case("delete")
                        || behavior.eq_ignore_ascii_case("destroy");
                    let is_stop = behavior.eq_ignore_ascii_case("stop");

                    let pos = &mut self.pos[..n];
                    let vel = &mut self.vel[..n];
                    let age = &mut self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    for i in 0..n {
                        let d = pos[i].dot(normal) - dist_plane;
                        if d < 0.0 {
                            if is_delete {
                                age[i] = lifetime[i];
                            } else if is_stop {
                                pos[i] -= normal * d;
                                vel[i] = Vec3::ZERO;
                            } else {
                                pos[i] -= normal * d;
                                let vn = vel[i].dot(normal);
                                if vn < 0.0 {
                                    vel[i] -= normal * ((1.0 + b_factor) * vn);
                                }
                            }
                        }
                    }
                }
                ParticleOperator::CollisionBounds { bounce, behavior } => {
                    let Some((bmin, bmax)) = self.collision_bounds else {
                        continue;
                    };
                    let b_factor = sanitize_non_neg(*bounce, 1.0);
                    let is_delete = behavior.eq_ignore_ascii_case("delete")
                        || behavior.eq_ignore_ascii_case("destroy");
                    let is_stop = behavior.eq_ignore_ascii_case("stop");

                    let pos = &mut self.pos[..n];
                    let vel = &mut self.vel[..n];
                    let age = &mut self.age[..n];
                    let lifetime = &self.lifetime[..n];
                    for i in 0..n {
                        let mut hit = false;
                        if pos[i].x < bmin.x {
                            pos[i].x = bmin.x;
                            vel[i].x = vel[i].x.abs() * b_factor;
                            hit = true;
                        } else if pos[i].x > bmax.x {
                            pos[i].x = bmax.x;
                            vel[i].x = -vel[i].x.abs() * b_factor;
                            hit = true;
                        }
                        if pos[i].y < bmin.y {
                            pos[i].y = bmin.y;
                            vel[i].y = vel[i].y.abs() * b_factor;
                            hit = true;
                        } else if pos[i].y > bmax.y {
                            pos[i].y = bmax.y;
                            vel[i].y = -vel[i].y.abs() * b_factor;
                            hit = true;
                        }
                        if hit {
                            if is_delete {
                                age[i] = lifetime[i];
                            } else if is_stop {
                                vel[i] = Vec3::ZERO;
                            }
                        }
                    }
                }
                ParticleOperator::Unknown { .. } => {}
            }
        }
    }

    fn update_frames(&mut self) {
        if self.def.animationmode.eq_ignore_ascii_case("randomframe") {
            // Static random frame chosen at spawn time.
            return;
        }
        let n = self.count;
        let seq_mul = sanitize_non_neg(self.def.sequencemultiplier, 1.0);
        let once = self.def.animationmode.eq_ignore_ascii_case("once");
        let age = &self.age[..n];
        let lifetime = &self.lifetime[..n];
        let frame = &mut self.frame[..n];
        if once {
            for i in 0..n {
                frame[i] = ((age[i] / lifetime[i]) * seq_mul).clamp(0.0, 0.999_999);
            }
        } else {
            for i in 0..n {
                frame[i] = ((age[i] / lifetime[i]) * seq_mul).rem_euclid(1.0);
            }
        }
    }
}

#[inline(always)]
fn control_point_from(cps: &[Vec3; 8], cp_id: i32) -> Vec3 {
    if cp_id >= 0 && (cp_id as usize) < 8 {
        cps[cp_id as usize]
    } else {
        Vec3::ZERO
    }
}

fn sample_box_emitter(
    rng: &mut fastrand::Rng,
    cps: &[Vec3; 8],
    b: &BoxRandomEmitter,
) -> (Vec3, Vec3) {
    let cp = control_point_from(cps, b.controlpoint);
    let origin = sanitize_vec3(b.origin, Vec3::ZERO);
    let dirs = sanitize_vec3(b.directions, Vec3::ONE);
    let dmin = sanitize_vec3(b.distancemin, Vec3::ZERO);
    let dmax = sanitize_vec3(b.distancemax, Vec3::splat(256.0));

    let mut offset = Vec3::new(
        sample_signed_range(rng, dmin.x, dmax.x) * dirs.x,
        sample_signed_range(rng, dmin.y, dmax.y) * dirs.y,
        sample_signed_range(rng, dmin.z, dmax.z) * dirs.z,
    );
    if !offset.is_finite() {
        offset = Vec3::ZERO;
    }
    let pos = cp + origin + offset;

    let smin = sanitize_finite(b.speedmin, 0.0);
    let smax = sanitize_finite(b.speedmax, 0.0);
    let vel = if smin != 0.0 || smax != 0.0 {
        let dir = if offset.length_squared() > 1e-6 {
            offset.normalize()
        } else {
            sample_unit_dir(rng, dirs, Vec3::ZERO)
        };
        dir * lerp(smin, smax, rng.f32())
    } else {
        Vec3::ZERO
    };

    (pos, vel)
}

fn sample_sphere_emitter(
    rng: &mut fastrand::Rng,
    cps: &[Vec3; 8],
    s: &SphereRandomEmitter,
) -> (Vec3, Vec3) {
    let cp = control_point_from(cps, s.controlpoint);
    let origin = sanitize_vec3(s.origin, Vec3::ZERO);
    let dirs = sanitize_vec3(s.directions, Vec3::ONE);
    let sign = sanitize_vec3(s.sign, Vec3::ZERO);
    let dmin = sanitize_vec3(s.distancemin, Vec3::ZERO);
    let dmax = sanitize_vec3(s.distancemax, Vec3::splat(256.0));

    let unit = sample_unit_dir(rng, dirs, sign);
    let is_2d = dirs.z.abs() < 1e-6;
    let u = rng.f32();
    let radial_t = if dmin.length_squared() < 1e-6 {
        if is_2d { u.sqrt() } else { u.cbrt() }
    } else {
        u
    };
    let radius = dmin.lerp(dmax, radial_t);
    let scaled_dir = unit * dirs;
    let offset = scaled_dir * radius;
    let pos = cp + origin + offset;

    let smin = sanitize_finite(s.speedmin, 0.0);
    let smax = sanitize_finite(s.speedmax, 0.0);
    let vel = if smin != 0.0 || smax != 0.0 {
        let vdir = scaled_dir.normalize_or_zero();
        vdir * lerp(smin, smax, rng.f32())
    } else {
        Vec3::ZERO
    };

    (pos, vel)
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
fn remap_range(x: f32, start: f32, end: f32) -> f32 {
    let span = end - start;
    if span.abs() < 1e-6 {
        if x >= end { 1.0 } else { 0.0 }
    } else {
        ((x - start) / span).clamp(0.0, 1.0)
    }
}

#[inline(always)]
fn pow_exponent(u: f32, exponent: f32) -> f32 {
    if !exponent.is_finite() || (exponent - 1.0).abs() < 1e-5 || exponent <= 0.0 {
        u
    } else {
        u.clamp(0.0, 1.0).powf(exponent)
    }
}

#[inline(always)]
fn eval_audio_factor(mode: u32, bounds: Vec2, audio_level: f32) -> f32 {
    if mode == 0 {
        return 1.0;
    }
    let lo = sanitize_finite(bounds.x, 0.0);
    let hi = sanitize_finite(bounds.y, 1.0);
    remap_range(audio_level, lo, hi)
}

#[inline(always)]
fn sample_signed_range(rng: &mut fastrand::Rng, min_v: f32, max_v: f32) -> f32 {
    let lo = min_v.abs();
    let hi = max_v.abs().max(lo);
    let mag = lerp(lo, hi, rng.f32());
    if rng.bool() { mag } else { -mag }
}

#[inline]
fn sample_unit_dir(rng: &mut fastrand::Rng, directions: Vec3, sign: Vec3) -> Vec3 {
    let mut dir = if directions.z.abs() < 1e-6 {
        let theta = rng.f32() * TAU;
        Vec3::new(theta.cos(), theta.sin(), 0.0)
    } else {
        let z = rng.f32() * 2.0 - 1.0;
        let theta = rng.f32() * TAU;
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * theta.cos(), r * theta.sin(), z)
    };

    if sign.x > 0.5 {
        dir.x = dir.x.abs();
    } else if sign.x < -0.5 {
        dir.x = -dir.x.abs();
    }
    if sign.y > 0.5 {
        dir.y = dir.y.abs();
    } else if sign.y < -0.5 {
        dir.y = -dir.y.abs();
    }
    if sign.z > 0.5 {
        dir.z = dir.z.abs();
    } else if sign.z < -0.5 {
        dir.z = -dir.z.abs();
    }

    dir
}

#[inline(always)]
fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

/// Deterministic fast pair of floats in `[0.0, 1.0)` from a particle seed + operator salt.
#[inline(always)]
fn hash_seed_2(seed: u32, salt: u32) -> (f32, f32) {
    const INV_24: f32 = 1.0 / 16_777_216.0;
    let h1 = mix_u32(seed ^ salt);
    let h2 = mix_u32(h1.wrapping_add(0x9E37_79B9));
    (((h1 >> 8) as f32) * INV_24, ((h2 >> 8) as f32) * INV_24)
}

/// Deterministic fast triple of floats in `[0.0, 1.0)` from a particle seed + operator salt.
#[inline(always)]
fn hash_seed_3(seed: u32, salt: u32) -> (f32, f32, f32) {
    const INV_24: f32 = 1.0 / 16_777_216.0;
    let h1 = mix_u32(seed ^ salt);
    let h2 = mix_u32(h1.wrapping_add(0x9E37_79B9));
    let h3 = mix_u32(h2.wrapping_add(0x9E37_79B9));
    (
        ((h1 >> 8) as f32) * INV_24,
        ((h2 >> 8) as f32) * INV_24,
        ((h3 >> 8) as f32) * INV_24,
    )
}

#[inline(always)]
fn sanitize_finite(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

#[inline(always)]
fn sanitize_non_neg(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v.max(0.0) } else { fallback }
}

#[inline(always)]
fn sanitize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    if v.is_finite() {
        v
    } else {
        Vec3::new(
            sanitize_finite(v.x, fallback.x),
            sanitize_finite(v.y, fallback.y),
            sanitize_finite(v.z, fallback.z),
        )
    }
}

#[inline(always)]
fn normalize_color_rgb(c: Vec3) -> Vec3 {
    if c.max_element() > 1.0 {
        (c / 255.0).clamp(Vec3::ZERO, Vec3::ONE)
    } else {
        c.max(Vec3::ZERO)
    }
}
