use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec3};
use wpe_formats::{ParticleEmitter, ParticleInitializer};

use crate::noise::{fbm3d, simplex3d};
use crate::operators::{eval_remap, inherit, store_remap};
use crate::system::{Particle, ParticleSystem, UpdateContext};

#[inline]
pub(crate) fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn random_exp(rng: &mut fastrand::Rng, exponent: f32) -> f32 {
    let u = rng.f32();
    if exponent == 1.0 || exponent <= 0.0 { u } else { u.powf(exponent) }
}

fn random_vec3(rng: &mut fastrand::Rng, min: Vec3, max: Vec3) -> Vec3 {
    min + (max - min) * Vec3::new(rng.f32(), rng.f32(), rng.f32())
}

/// Position in a sequence of `0..1`, either starting over or going back and forth.
fn sequence(f: f32, mirror: bool) -> f32 {
    if mirror { 1.0 - ((f * 0.5).fract() * 2.0 - 1.0).abs() } else { f.fract() }
}

fn hsv(h: f32, s: f32, v: f32) -> Vec3 {
    let k = |n: f32| {
        let k = (n + h * 6.0) % 6.0;
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Vec3::new(k(5.0), k(3.0), k(1.0))
}

impl ParticleSystem {
    pub(crate) fn emit(&mut self, ctx: &UpdateContext) {
        let template = self.template.clone();
        let cap = self.capacity();
        for (i, emitter) in template.def.emitters.iter().enumerate() {
            let rate = emitter.rate * self.rate_scale() * ctx.audio_response(&emitter.audio);
            let rng = &mut self.rng;
            let state = &mut self.emitters[i];
            state.elapsed += ctx.dt;
            let active = state.elapsed - emitter.delay;
            if active < 0.0 || (emitter.duration > 0.0 && active > emitter.duration) {
                continue;
            }

            let mut count = 0usize;
            if !state.burst_done {
                state.burst_done = true;
                count += emitter.instantaneous as usize;
            }
            if let Some(p) = &emitter.periodic {
                state.period_left -= ctx.dt;
                if state.period_left <= 0.0 {
                    state.paused = !state.paused && state.elapsed > ctx.dt;
                    let (min, max) = if state.paused { p.delay } else { p.duration };
                    state.period_left = lerp(min, max, rng.f32()).max(ctx.dt);
                    state.period_count = 0;
                }
            }
            if !state.paused {
                state.accumulator += rate * ctx.dt;
                let mut whole = state.accumulator.floor();
                state.accumulator -= whole;
                if emitter.one_per_frame {
                    whole = whole.min(1.0);
                }
                let mut whole = whole as usize;
                if let Some(p) = &emitter.periodic
                    && p.max_per_period > 0
                {
                    whole = whole.min((p.max_per_period - state.period_count) as usize);
                    state.period_count += whole as u32;
                }
                count += whole;
            }

            for _ in 0..count.min(cap.saturating_sub(self.particles.len())) {
                let p = self.spawn(emitter, ctx);
                self.particles.push(p);
            }
        }
    }

    /// True when no emitter can ever create another particle.
    pub(crate) fn emitters_done(&self) -> bool {
        self.template.def.emitters.iter().zip(&self.emitters).all(|(e, s)| {
            let expired = e.duration > 0.0 && s.elapsed > e.delay + e.duration;
            expired || (e.rate <= 0.0 && s.burst_done)
        })
    }

    fn spawn(&mut self, emitter: &ParticleEmitter, ctx: &UpdateContext) -> Particle {
        let seed = self.rng.u32(..);
        // The speed setting keeps the shape of ballistic paths: velocities grow with its root,
        // accelerations linearly.
        let speed = self.ov.speed.sqrt();
        let (offset, dir) = if emitter.is_box {
            sample_box(&mut self.rng, emitter)
        } else {
            sample_sphere(&mut self.rng, emitter)
        };
        let turn = self.cp_rot[emitter.controlpoint];
        let (offset, mut dir) = (turn * offset, turn * dir);
        if self.is_worldspace() {
            dir = self.inv_frame.transform_vector3(self.axes() * dir);
        }
        let mut p = Particle {
            pos: self.cps[emitter.controlpoint] + emitter.origin + offset,
            vel: dir * lerp(emitter.speedmin, emitter.speedmax, self.rng.f32()) * speed,
            size: 20.0,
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
            frame: self.rng.f32(),
            seed,
            id: self.next_id,
            trail: 0,
        };
        let template = self.template.clone();
        for init in &template.def.initializers {
            self.initialize(init, &mut p, speed, ctx);
        }

        if self.is_worldspace() {
            p.pos = self.frame.transform_point3(p.pos);
            p.vel = self.frame.transform_vector3(p.vel);
        }
        p.lifetime = (p.lifetime * self.ov.lifetime).max(0.001);
        p.init_size = p.size * self.ov.size;
        p.init_alpha = p.alpha * self.ov.alpha;
        p.init_color = p.color * self.ov.color;
        p.size = p.init_size;
        p.alpha = p.init_alpha;
        p.color = p.init_color;
        self.next_id = self.next_id.wrapping_add(1);
        if let Some(t) = &mut self.trails {
            p.trail = t.alloc(p.pos);
        }
        p
    }

    fn initialize(&mut self, init: &ParticleInitializer, p: &mut Particle, speed: f32, ctx: &UpdateContext) {
        let rng = &mut self.rng;
        match init {
            ParticleInitializer::LifetimeRandom { min, max, exponent } => {
                p.lifetime = lerp(*min, *max, random_exp(rng, *exponent));
            }
            ParticleInitializer::SizeRandom { min, max, exponent } => {
                p.size = lerp(*min, *max, random_exp(rng, *exponent));
            }
            ParticleInitializer::AlphaRandom { min, max, exponent } => {
                p.alpha = lerp(*min, *max, random_exp(rng, *exponent));
            }
            ParticleInitializer::ColorRandom { min, max, exponent } => {
                p.color = min.lerp(*max, random_exp(rng, *exponent));
            }
            ParticleInitializer::HsvColorRandom { hue, steps, saturation, value } => {
                let mut t = rng.f32();
                if *steps > 0 {
                    t = (t * *steps as f32).floor() / *steps as f32;
                }
                let s = lerp(saturation.0, saturation.1, rng.f32());
                let v = lerp(value.0, value.1, rng.f32());
                p.color = hsv(lerp(hue.0, hue.1, t), s, v);
            }
            ParticleInitializer::ColorList(colors) => {
                if !colors.is_empty() {
                    p.color = colors[rng.usize(..colors.len())];
                }
            }
            ParticleInitializer::VelocityRandom { min, max } => {
                p.vel += random_vec3(rng, *min, *max) * speed;
            }
            ParticleInitializer::RotationRandom { min, max } => {
                p.rot = random_vec3(rng, *min, *max);
            }
            ParticleInitializer::AngularVelocityRandom { min, max } => {
                p.ang_vel = random_vec3(rng, *min, *max);
            }
            ParticleInitializer::TurbulentVelocityRandom {
                speedmin,
                speedmax,
                scale,
                timescale,
                offset,
                phasemin,
                phasemax,
                forward,
                up,
                audio,
            } => {
                let phase = lerp(*phasemin, *phasemax, rng.f32()) * ctx.audio_response(audio);
                // Scale 1 covers all directions around the normal, offset turns the whole fan.
                let noise = simplex3d(Vec3::new(self.time * timescale + phase, 17.3, 4.1));
                let dir = Quat::from_axis_angle(*up, offset + noise * PI * scale) * *forward;
                p.vel += dir * lerp(*speedmin, *speedmax, rng.f32()) * speed;
            }
            ParticleInitializer::PositionOffsetRandom {
                distance,
                directions,
                scale,
                timescale,
                octaves,
            } => {
                let at = p.pos * (scale * 0.01) + Vec3::splat(self.time * timescale);
                p.pos += fbm3d(at, *octaves) * *directions * *distance;
            }
            ParticleInitializer::MapSequenceAroundControlPoint {
                count,
                controlpoint,
                axis,
                bounds,
                mirror,
                speedmin,
                speedmax,
            } => {
                let cp = self.cps[*controlpoint];
                let t = sequence(p.id as f32 / count, *mirror);
                let (sin, cos) = (TAU * lerp(bounds.x, bounds.y, t)).sin_cos();
                let turn = self.cp_rot[*controlpoint] * Quat::from_rotation_arc(Vec3::Z, *axis);
                let out = turn * Vec3::new(sin, cos, 0.0);
                let along = turn * Vec3::new(cos, -sin, 0.0);
                p.pos = cp + out * (p.pos - cp).length();
                let v = random_vec3(rng, *speedmin, *speedmax) * speed;
                p.vel += along * v.x + out * v.y + turn * Vec3::Z * v.z;
            }
            ParticleInitializer::MapSequenceBetweenControlPoints {
                count,
                start_cp,
                end_cp,
                bounds,
                mirror,
                flags,
                arc_amount,
                arc_direction,
                size_reduction,
            } => {
                let (a, b) = (self.cps[*start_cp], self.cps[*end_cp]);
                let steps = if *mirror { count - 1.0 } else { *count };
                let t = sequence(p.id as f32 / steps, *mirror) * steps / (count - 1.0);
                let t = lerp(bounds.x, bounds.y, t.min(1.0));
                let ends = (t * PI).sin();
                let mut offset = p.pos - self.cps[0];
                if flags & 1 != 0 {
                    offset *= ends;
                }
                if flags & 2 != 0 {
                    p.vel *= ends;
                }
                if flags & 4 != 0 {
                    p.size *= lerp(1.0, ends, *size_reduction);
                }
                p.pos = a.lerp(b, t) + offset;
                if flags & 8 != 0 {
                    let line = b - a;
                    let side = *arc_direction - line * (arc_direction.dot(line) / line.length_squared().max(1e-6));
                    p.pos += side.normalize_or_zero() * (line.length() * arc_amount * ends);
                }
            }
            ParticleInitializer::InheritControlPointVelocity { controlpoint, min, max } => {
                p.vel += self.cp_vel[*controlpoint] * lerp(*min, *max, rng.f32());
            }
            ParticleInitializer::InheritFromEvent(value) => {
                if let Some(source) = &self.source {
                    inherit(*value, source, p);
                }
            }
            ParticleInitializer::Remap(r) => {
                let v = eval_remap(r, p, &self.cps, self.time);
                store_remap(r, v, p);
            }
        }
    }
}

/// Offset from the emitter origin and the direction away from it.
fn sample_box(rng: &mut fastrand::Rng, e: &ParticleEmitter) -> (Vec3, Vec3) {
    let v = random_vec3(rng, e.distancemin, e.distancemax);
    let mut side = || if rng.bool() { 1.0 } else { -1.0 };
    let offset = v * Vec3::new(side(), side(), side()) * e.directions;
    (offset, offset.normalize_or_zero())
}

/// Evenly distributed in the circle or, with a depth direction, the sphere.
fn sample_sphere(rng: &mut fastrand::Rng, e: &ParticleEmitter) -> (Vec3, Vec3) {
    let angle = rng.f32() * TAU;
    let flat = e.directions.z == 0.0;
    let (min, max) = (e.distancemin.x, e.distancemax.x);
    let u = rng.f32();
    let (mut dir, radius) = if flat {
        let r = lerp(min * min, max * max, u).max(0.0).sqrt();
        (Vec3::new(angle.cos(), angle.sin(), 0.0), r)
    } else {
        let z = rng.f32() * 2.0 - 1.0;
        let xy = (1.0 - z * z).sqrt();
        let r = lerp(min * min * min, max * max * max, u).cbrt();
        (Vec3::new(xy * angle.cos(), xy * angle.sin(), z), r)
    };
    for i in 0..3 {
        if e.sign[i] != 0.0 {
            dir[i] = dir[i].abs() * e.sign[i].signum();
        }
    }
    let offset = dir * e.directions * radius;
    (offset, (dir * e.directions).normalize_or_zero())
}

