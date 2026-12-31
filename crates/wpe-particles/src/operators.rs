use std::f32::consts::{FRAC_PI_2, TAU};

use glam::{Affine3A, Vec3};
use wpe_formats::{
    CollisionBehavior, InheritValue, OperatorBlend, OperatorKind, Oscillation, RemapInput,
    RemapOperation, RemapOutput, RemapTransform, RemapValue,
};

use crate::draw::scale_of;
use crate::emit::lerp;
use crate::noise::{curl_noise3d, fbm3d, simplex3d};
use crate::system::{Particle, ParticleSystem, UpdateContext};

/// Drag, attraction and vortex act at this fraction of their setting, gravity does not. Measured
/// in the element previews WE ships (drag 0.5 decays with 0.31/s, a force of 2000 accelerates with
/// 1232/s²).
const FORCE_SCALE: f32 = 0.616;
/// Turbulence strength relative to our curl noise, from the same previews.
const TURBULENCE_SCALE: f32 = 0.4;

const BLOCK: usize = 256;

/// Two random numbers in `0..1` that stay the same for a particle and operator.
#[inline]
fn random2(seed: u32, salt: u32) -> (f32, f32) {
    let mut x = seed ^ salt.wrapping_mul(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x7FEB_352D);
    x = (x ^ (x >> 15)).wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    let y = x.wrapping_mul(0x2C1B_3C6D) ^ (x >> 13);
    ((x >> 8) as f32 / 16_777_216.0, (y >> 8) as f32 / 16_777_216.0)
}

/// Sine with an error below 0.0011, several times faster than the exact one. Oscillating systems
/// need a few of these for tens of thousands of particles every frame.
#[inline]
pub(crate) fn fast_sin(x: f32) -> f32 {
    let t = x * (1.0 / TAU);
    let t = t - (t + 0.5_f32.copysign(t)) as i32 as f32;
    let y = t * (8.0 - 16.0 * t.abs());
    y * (0.775 + 0.225 * y.abs())
}

#[inline]
fn ramp(x: f32, start: f32, end: f32) -> f32 {
    if end - start < 1e-6 { (x >= end) as u32 as f32 } else { ((x - start) / (end - start)).clamp(0.0, 1.0) }
}

#[inline]
fn weight(blend: &Option<OperatorBlend>, p: &Particle) -> f32 {
    match blend {
        None => 1.0,
        Some(b) => {
            let t = p.life();
            ramp(t, b.in_start, b.in_end) * (1.0 - ramp(t, b.out_start, b.out_end) * (b.out_start < 1.0) as u32 as f32)
        }
    }
}

/// Value between scale min and max. One random number picks frequency and reach, so slow
/// oscillations are also small ones.
#[inline]
fn oscillate(o: &Oscillation, p: &Particle, salt: u32) -> f32 {
    let (r, phase) = random2(p.seed, salt);
    let angle = p.age * lerp(o.frequency.0, o.frequency.1, r) + lerp(o.phase.0, o.phase.1, phase);
    let top = lerp(o.scale.0, o.scale.1, r);
    lerp(o.scale.0, top, 0.5 + 0.5 * fast_sin(angle))
}

impl ParticleSystem {
    pub(crate) fn run_operators(&mut self, ctx: &UpdateContext) {
        let mut particles = std::mem::take(&mut self.particles);
        let operators = &self.template.def.operators;
        // Block by block, so the operators of big systems work on cached particles. Boids look at
        // all others and need them in one piece.
        let boids = operators.iter().any(|o| matches!(o.kind, OperatorKind::Boids { .. }));
        let block = if boids { particles.len().max(1) } else { BLOCK };
        for particles in particles.chunks_mut(block) {
            for p in particles.iter_mut() {
                p.size = p.init_size;
                p.alpha = p.init_alpha;
                p.color = p.init_color;
                p.speed_mul = 1.0;
            }
            for (i, op) in operators.iter().enumerate() {
                self.run_operator(&op.kind, &op.blend, i as u32 + 1, ctx, particles);
            }
        }
        self.particles = particles;
    }

    fn run_operator(
        &self,
        kind: &OperatorKind,
        blend: &Option<OperatorBlend>,
        salt: u32,
        ctx: &UpdateContext,
        particles: &mut [Particle],
    ) {
        let dt = ctx.dt;
        let time = self.time;
        let speed = self.ov.speed;
        let force_dt = dt * FORCE_SCALE * speed;
        let cps = *self.sim_control_points();
        let axes = self.axes();
        // Distances follow the scale of the system even where the particles do not
        let unit = if self.is_worldspace() { scale_of(&self.frame) } else { 1.0 };
        match kind {
            OperatorKind::Movement { drag, gravity, worldspace, gravity_speed_limit } => {
                let mut g = *gravity * speed;
                if *worldspace && self.template.def.flags & 1 == 0 {
                    g = axes.transpose() * g;
                }
                let keep = (1.0 - drag * FORCE_SCALE * dt).max(0.0);
                for p in particles {
                    let v = p.vel + g * dt;
                    if *gravity_speed_limit <= 0.0
                        || v.length_squared() < gravity_speed_limit * gravity_speed_limit
                        || v.length_squared() < p.vel.length_squared()
                    {
                        p.vel = v;
                    }
                    p.vel *= keep;
                    p.pos += p.vel * (dt * p.speed_mul);
                }
            }
            OperatorKind::AngularMovement { drag, force } => {
                let keep = (1.0 - drag * FORCE_SCALE * dt).max(0.0);
                for p in particles {
                    p.ang_vel = (p.ang_vel + *force * dt) * keep;
                    p.rot += p.ang_vel * dt;
                }
            }
            OperatorKind::AlphaFade { fadeintime, fadeouttime } => {
                for p in particles {
                    let t = p.life();
                    if t < *fadeintime {
                        p.alpha *= t / fadeintime;
                    }
                    if t > *fadeouttime {
                        p.alpha *= (1.0 - t) / (1.0 - fadeouttime);
                    }
                }
            }
            OperatorKind::AlphaChange(c) => {
                for p in particles {
                    let v = lerp(c.startvalue, c.endvalue, ramp(p.life(), c.starttime, c.endtime));
                    p.alpha *= lerp(1.0, v, weight(blend, p));
                }
            }
            OperatorKind::SizeChange(c) => {
                for p in particles {
                    let v = lerp(c.startvalue, c.endvalue, ramp(p.life(), c.starttime, c.endtime));
                    p.size *= lerp(1.0, v, weight(blend, p));
                }
            }
            OperatorKind::ColorChange(c) => {
                for p in particles {
                    let v = c.startvalue.lerp(c.endvalue, ramp(p.life(), c.starttime, c.endtime));
                    p.color *= Vec3::ONE.lerp(v, weight(blend, p));
                }
            }
            OperatorKind::OscillateAlpha(o) => {
                for p in particles {
                    p.alpha *= lerp(1.0, oscillate(o, p, salt), weight(blend, p));
                }
            }
            OperatorKind::OscillateSize(o) => {
                for p in particles {
                    p.size *= lerp(1.0, oscillate(o, p, salt), weight(blend, p));
                }
            }
            OperatorKind::OscillatePosition(o, mask) => {
                for p in particles {
                    let (r, phase_x) = random2(p.seed, salt);
                    let (phase_y, phase_z) = random2(p.seed, salt ^ 0x5bd1);
                    let w = lerp(o.frequency.0, o.frequency.1, r);
                    let reach = lerp(o.scale.0, o.scale.1, r) * weight(blend, p);
                    // sin(b) - sin(a) as a product, so the axes share one of the two factors
                    let from = (p.age - dt).max(0.0) * w;
                    let half = (p.age * w - from) * 0.5;
                    let reach = reach * 2.0 * fast_sin(half);
                    for (axis, phase) in [phase_x, phase_y, phase_z].into_iter().enumerate() {
                        if mask[axis] != 0.0 {
                            let phase = lerp(o.phase.0, o.phase.1, phase);
                            p.pos[axis] += fast_sin(from + half + phase + FRAC_PI_2) * reach * mask[axis];
                        }
                    }
                }
            }
            OperatorKind::Turbulence { scale, timescale, speed: range, phase, mask, audio } => {
                let strength = dt * speed * TURBULENCE_SCALE * ctx.audio_response(audio);
                if strength == 0.0 {
                    return;
                }
                for p in particles {
                    let (r, r_phase) = random2(p.seed, salt);
                    let shift = time * timescale + lerp(phase.0, phase.1, r_phase);
                    let force = curl_noise3d((p.pos + Vec3::splat(shift)) * *scale) * *mask;
                    p.vel += force * (lerp(range.0, range.1, r) * strength * weight(blend, p));
                }
            }
            OperatorKind::Vortex {
                axis,
                offset,
                controlpoint,
                distance_inner,
                distance_outer,
                speed_inner,
                speed_outer,
                ring_radius,
                ring_width,
                ring_pull_distance,
                ring_pull_force,
                flags,
                audio,
            } => {
                let center = cps[*controlpoint] + *offset * unit;
                let [distance_inner, distance_outer, ring_radius, ring_width, ring_pull_distance] =
                    [distance_inner, distance_outer, ring_radius, ring_width, ring_pull_distance].map(|d| d * unit);
                let mut axis = self.cp_rot[*controlpoint] * *axis;
                if self.template.is_worldspace() {
                    axis = axes * axis;
                }
                let response = ctx.audio_response(audio);
                for p in particles {
                    let mut rel = p.pos - center;
                    if flags & 1 != 0 {
                        rel -= axis * rel.dot(axis);
                    }
                    let dist = rel.length();
                    if dist < 1e-3 {
                        continue;
                    }
                    let out = rel / dist;
                    let w = weight(blend, p);
                    let spin = if flags & 4 != 0 {
                        let off = (dist - ring_radius).abs() - ring_width * 0.5;
                        let near = 1.0 - ramp(off, 0.0, ring_pull_distance);
                        if off > 0.0 {
                            let pull = (ring_radius - dist).signum() * near * ring_pull_force * off;
                            p.vel += out * (pull * force_dt * w);
                        }
                        near * speed_inner
                    } else {
                        lerp(*speed_inner, *speed_outer, ramp(dist, distance_inner, distance_outer))
                    };
                    p.vel += rel.cross(axis).normalize_or_zero() * (spin * force_dt * response * w);
                    if flags & 2 != 0 {
                        let mut next = rel + p.vel * dt;
                        if flags & 1 != 0 {
                            next -= axis * next.dot(axis);
                        }
                        p.vel += (next.normalize_or(out) * dist - next) / dt;
                    }
                }
            }
            OperatorKind::ControlPointAttract { controlpoint, origin, scale, threshold } => {
                let center = cps[*controlpoint] + *origin * unit;
                let threshold = threshold * unit;
                for p in particles {
                    let to = center - p.pos;
                    let dist = to.length();
                    if dist < threshold && dist > 1e-3 {
                        // Never more than the way that is left, or particles shoot past the center
                        let pull = (scale * (1.0 - dist / threshold) * force_dt).min(dist);
                        p.vel += to * (pull * weight(blend, p) / dist);
                    }
                }
            }
            OperatorKind::MaintainDistanceToControlPoint { controlpoint, distance, variable_strength } => {
                let center = cps[*controlpoint];
                let pull = if *variable_strength > 0.0 { 1.0 - (-3.2 * variable_strength * dt).exp() } else { 1.0 };
                for p in particles {
                    let rel = p.pos - center;
                    let dist = rel.length();
                    if dist > 1e-3 {
                        p.pos = center + rel * (lerp(dist, distance * unit, pull * weight(blend, p)) / dist);
                    }
                }
            }
            OperatorKind::MaintainDistanceBetweenControlPoints { start_cp, end_cp } => {
                let (a, line) = (cps[*start_cp], cps[*end_cp] - cps[*start_cp]);
                let moved = (self.cp_vel[*end_cp] - self.cp_vel[*start_cp]) * dt;
                let old_line = line
                    - if self.template.is_worldspace() { self.frame.transform_vector3(moved) } else { moved };
                let (len, old_len) = (line.length(), old_line.length().max(1e-3));
                let dir = line.normalize_or_zero();
                for p in particles {
                    let along = (p.pos - a).dot(dir);
                    p.pos += dir * ((along / old_len).clamp(0.0, 1.0) * len - along);
                }
            }
            OperatorKind::ReduceMovementNearControlPoint {
                controlpoint,
                distance_inner,
                distance_outer,
                reduction_inner,
                reduction_outer,
            } => {
                let center = cps[*controlpoint];
                for p in particles {
                    let t = ramp((p.pos - center).length(), distance_inner * unit, distance_outer * unit);
                    let reduction = lerp(*reduction_inner, *reduction_outer, t) * weight(blend, p);
                    p.vel *= (1.0 - reduction * dt).max(0.0);
                }
            }
            OperatorKind::Boids {
                neighbor_threshold,
                separation_threshold,
                separation,
                cohesion,
                alignment,
                max_speed,
            } => {
                for i in 0..particles.len() {
                    let me = particles[i];
                    let (mut center, mut heading, mut away, mut near) = (Vec3::ZERO, Vec3::ZERO, Vec3::ZERO, 0.0);
                    for (j, o) in particles.iter().enumerate() {
                        let d = o.pos - me.pos;
                        let dist = d.length();
                        if i != j && dist < *neighbor_threshold {
                            center += d;
                            heading += o.vel;
                            near += 1.0;
                            if dist < *separation_threshold {
                                away -= d;
                            }
                        }
                    }
                    if near > 0.0 {
                        let push = center / near * *cohesion
                            + (heading / near - me.vel) * *alignment
                            + away * *separation;
                        particles[i].vel = (me.vel + push * force_dt).clamp_length_max(*max_speed);
                    }
                }
            }
            OperatorKind::CapVelocity { max_speed } => {
                for p in particles {
                    let capped = p.vel.clamp_length_max(*max_speed);
                    p.vel = p.vel.lerp(capped, weight(blend, p));
                }
            }
            OperatorKind::Remap(r) => {
                for p in particles {
                    let v = eval_remap(r, p, &cps, time);
                    let w = weight(blend, p);
                    if w < 1.0 {
                        let mut full = *p;
                        store_remap(r, v, &mut full);
                        p.size = lerp(p.size, full.size, w);
                        p.alpha = lerp(p.alpha, full.alpha, w);
                        p.color = p.color.lerp(full.color, w);
                        p.vel = p.vel.lerp(full.vel, w);
                        p.speed_mul = lerp(p.speed_mul, full.speed_mul, w);
                        p.rot = p.rot.lerp(full.rot, w);
                    } else {
                        store_remap(r, v, p);
                    }
                }
            }
            OperatorKind::InheritFromEvent(value) => {
                if let Some(source) = &self.source {
                    for p in particles {
                        inherit(*value, source, p);
                    }
                }
            }
            OperatorKind::CollisionPlane { plane, distance, behavior, bounce } => {
                for p in particles {
                    let depth = p.pos.dot(*plane) - distance;
                    if depth < 0.0 {
                        collide(p, *plane, -depth, *behavior, *bounce);
                    }
                }
            }
            OperatorKind::CollisionSphere { origin, radius, controlpoint, behavior, bounce } => {
                let center = controlpoint.map_or(Vec3::ZERO, |cp| cps[cp]) + *origin;
                for p in particles {
                    let rel = p.pos - center;
                    let dist = rel.length();
                    if dist < *radius {
                        collide(p, rel.normalize_or(Vec3::Y), radius - dist, *behavior, *bounce);
                    }
                }
            }
            OperatorKind::CollisionQuad { origin, plane, size, behavior, bounce } => {
                let side = Vec3::new(plane.y, -plane.x, 0.0).normalize_or(Vec3::X);
                for p in particles {
                    let rel = p.pos - *origin;
                    let depth = rel.dot(*plane);
                    let travelled = (p.vel.dot(*plane) * dt).min(0.0).abs() + 1.0;
                    if depth < 0.0 && -depth <= travelled && rel.dot(side).abs() <= size.x * 0.5 {
                        collide(p, *plane, -depth, *behavior, *bounce);
                    }
                }
            }
            OperatorKind::CollisionBounds { behavior, bounce } => {
                let to_sim = if self.template.is_worldspace() { Affine3A::IDENTITY } else { self.inv_frame };
                let a = to_sim.transform_point3(Vec3::ZERO);
                let b = to_sim.transform_point3(ctx.scene_size.extend(0.0));
                let (min, max) = (a.min(b), a.max(b));
                for p in particles {
                    for (axis, normal) in [(0, Vec3::X), (1, Vec3::Y)] {
                        if p.pos[axis] < min[axis] {
                            collide(p, normal, min[axis] - p.pos[axis], *behavior, *bounce);
                        } else if p.pos[axis] > max[axis] {
                            collide(p, -normal, p.pos[axis] - max[axis], *behavior, *bounce);
                        }
                    }
                }
            }
        }
    }
}

fn collide(p: &mut Particle, normal: Vec3, depth: f32, behavior: CollisionBehavior, bounce: f32) {
    p.pos += normal * depth;
    let into = p.vel.dot(normal).min(0.0);
    match behavior {
        CollisionBehavior::Bounce => p.vel -= normal * (into * (1.0 + bounce)),
        CollisionBehavior::Slide => p.vel -= normal * into,
        CollisionBehavior::Stop => p.vel = Vec3::ZERO,
        CollisionBehavior::Delete => p.age = p.lifetime,
    }
}

pub(crate) fn inherit(value: InheritValue, source: &Particle, p: &mut Particle) {
    match value {
        InheritValue::SetColor => p.color = source.color,
        InheritValue::MultiplyColor => p.color *= source.color,
        InheritValue::SetOpacity => p.alpha = source.alpha,
        InheritValue::MultiplyOpacity => p.alpha *= source.alpha,
        InheritValue::SetColorOpacity => (p.color, p.alpha) = (source.color, source.alpha),
        InheritValue::MultiplyColorOpacity => {
            p.color *= source.color;
            p.alpha *= source.alpha;
        }
        InheritValue::SetVelocity => p.vel = source.vel,
        InheritValue::AddVelocity => p.vel += source.vel,
        InheritValue::SetSize => p.size = source.size,
        InheritValue::MultiplySize => p.size *= source.size,
        InheritValue::SetRotation => p.rot = source.rot,
        InheritValue::AddRotation => p.rot += source.rot,
        InheritValue::SetAngularVelocity => p.ang_vel = source.ang_vel,
        InheritValue::AddAngularVelocity => p.ang_vel += source.ang_vel,
    }
}

pub(crate) fn eval_remap(r: &RemapValue, p: &Particle, cps: &[Vec3; 8], time: f32) -> Vec3 {
    let (cp0, cp1) = (cps[r.controlpoints.0], cps[r.controlpoints.1]);
    let input = match r.input {
        RemapInput::LifetimeFraction => Vec3::splat(p.life()),
        RemapInput::MaxLifetime => Vec3::splat(p.lifetime),
        RemapInput::Size => Vec3::splat(p.size),
        RemapInput::Opacity => Vec3::splat(p.alpha),
        RemapInput::Speed => Vec3::splat(p.vel.length()),
        RemapInput::Rotation => p.rot,
        RemapInput::AngularSpeed => p.ang_vel,
        RemapInput::DistanceToControlPoint => Vec3::splat((p.pos - cp0).length()),
        RemapInput::PositionBetweenControlPoints => {
            let line = cp1 - cp0;
            Vec3::splat((p.pos - cp0).dot(line) / line.length_squared().max(1e-6))
        }
        RemapInput::SystemTime => Vec3::splat(time),
        RemapInput::Color => p.color,
        RemapInput::Position => p.pos,
        RemapInput::Velocity => p.vel,
        RemapInput::ControlPoint => cp0,
        RemapInput::DeltaToControlPoint => cp0 - p.pos,
        RemapInput::DirectionToControlPoint => (cp0 - p.pos).normalize_or_zero(),
    };
    let span = r.input_max - r.input_min;
    let mut t = input - r.input_min;
    for i in 0..3 {
        t[i] = if span[i].abs() > 1e-6 { t[i] / span[i] } else { (t[i] >= 0.0) as u32 as f32 };
    }
    if r.clamp_input {
        t = t.clamp(Vec3::ZERO, Vec3::ONE);
    }
    if r.transform != RemapTransform::None {
        t *= r.transform_scale;
        // Every particle and axis reads its own part of the noise
        let (a, b) = random2(p.seed, 0x51);
        let lane = Vec3::new(a, b, a + b) * 500.0;
        t = match r.transform {
            RemapTransform::None => t,
            RemapTransform::Sine => (t * TAU).map(f32::sin) * 0.5 + 0.5,
            RemapTransform::Square => (t * TAU).map(|v| (v.sin() >= 0.0) as u32 as f32),
            RemapTransform::Saw => t - t.floor(),
            RemapTransform::Triangle => Vec3::ONE - ((t - t.floor()) * 2.0 - 1.0).abs(),
            RemapTransform::Simplex => Vec3::new(
                simplex3d(Vec3::new(t.x, lane.x, 0.5)),
                simplex3d(Vec3::new(t.y, lane.y, 50.5)),
                simplex3d(Vec3::new(t.z, lane.z, 90.5)),
            ) * 0.5 + 0.5,
            RemapTransform::Fbm => fbm3d(Vec3::new(t.x, lane.x, lane.y), r.octaves) * 0.5 + 0.5,
        };
    }
    let mut out = r.output_min + (r.output_max - r.output_min) * t;
    if r.clamp_output {
        out = out.clamp(r.output_min.min(r.output_max).max(Vec3::ZERO), r.output_min.max(r.output_max).min(Vec3::ONE));
    }
    out
}

pub(crate) fn store_remap(r: &RemapValue, v: Vec3, p: &mut Particle) {
    let apply = |old: f32, v: f32| match r.operation {
        RemapOperation::Assign => v,
        RemapOperation::Multiply => old * v,
        RemapOperation::Add => old + v,
        RemapOperation::Subtract => old - v,
    };
    let apply3 = |old: Vec3| Vec3::new(apply(old.x, v.x), apply(old.y, v.y), apply(old.z, v.z));
    match r.output {
        RemapOutput::Size => p.size = apply(p.size, v.x).max(0.0),
        RemapOutput::Opacity => p.alpha = apply(p.alpha, v.x),
        RemapOutput::Speed => match r.operation {
            // Must not pile up in the velocity every step
            RemapOperation::Multiply => p.speed_mul *= v.x,
            _ => {
                let speed = p.vel.length();
                p.vel = p.vel.normalize_or_zero() * apply(speed, v.x);
            }
        },
        RemapOutput::Rotation => p.rot = apply3(p.rot),
        RemapOutput::AngularSpeed => p.ang_vel = apply3(p.ang_vel),
        RemapOutput::Color => p.color = apply3(p.color),
        RemapOutput::Position => p.pos = apply3(p.pos),
        RemapOutput::Velocity => p.vel = apply3(p.vel),
    }
}
