use bytemuck::{Pod, Zeroable};
use glam::{Affine3A, Vec3};
use wpe_formats::ParticleRenderer;

use crate::emit::lerp;
use crate::system::{Particle, ParticleSystem};

/// One quad on the GPU.
///
/// Sprites: `a` = position and size, `b` = rotation and frame position.
/// Sprite trails: `a` = position and size, `b` = velocity and frame position.
/// Ropes: `a` = point and texture v, `b` = half width vector and 1 when the rope goes on to the
/// next entry. The quad spans from this entry to the next one.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ParticleInstance {
    pub a: [f32; 4],
    pub b: [f32; 4],
    pub color: [u16; 4],
}

/// Reused buffers for rope points.
#[derive(Debug, Default)]
pub struct RopeScratch {
    points: Vec<Vec3>,
    nodes: Vec<RopeNode>,
}

#[derive(Debug, Clone, Copy)]
struct RopeNode {
    pos: Vec3,
    size: f32,
    color: Vec3,
    alpha: f32,
    v: f32,
}

#[inline]
fn pack_color(c: Vec3, a: f32) -> [u16; 4] {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 65535.0) as u16;
    [q(c.x), q(c.y), q(c.z), q(a)]
}

impl ParticleSystem {
    /// Appends everything draw slot `slot` shows with its renderer `renderer`, in layer space or for
    /// worldspace systems in scene space.
    pub fn collect(
        &self,
        slot: usize,
        renderer: usize,
        scratch: &mut RopeScratch,
        out: &mut Vec<ParticleInstance>,
    ) {
        self.visit(slot, &mut |sys| {
            let to_layer = if sys.is_worldspace() || std::ptr::eq(sys, self) {
                &Affine3A::IDENTITY
            } else {
                &(self.inv_frame * sys.frame)
            };
            match sys.template.def.renderers[renderer] {
                ParticleRenderer::Sprite { .. } => sys.collect_sprites(to_layer, false, out),
                ParticleRenderer::SpriteTrail { .. } => sys.collect_sprites(to_layer, true, out),
                ParticleRenderer::Rope { subdivision, uv_scale, uv_scrolling } => {
                    scratch.nodes.clear();
                    let last = sys.particles.len().saturating_sub(1).max(1) as f32;
                    let cap = sys.capacity().max(1) as f32;
                    scratch.nodes.extend(sys.particles.iter().enumerate().map(|(i, p)| RopeNode {
                        pos: to_layer.transform_point3(p.pos),
                        size: p.size,
                        color: p.color,
                        alpha: p.alpha,
                        v: if uv_scrolling { p.id as f32 / cap } else { 1.0 - i as f32 / last } / uv_scale,
                    }));
                    push_rope(&scratch.nodes, subdivision, scale_of(to_layer), out);
                }
                ParticleRenderer::RopeTrail {
                    subdivision,
                    uv_scale,
                    uv_scrolling,
                    fade_alpha,
                    fade_size,
                    ..
                } => {
                    let Some(trails) = &sys.trails else { return };
                    for p in sys.particles.iter().filter(|p| p.alpha > 0.0 && p.size > 0.0) {
                        trails.collect(p, &mut scratch.points);
                        let last = (scratch.points.len() - 1).max(1) as f32;
                        scratch.nodes.clear();
                        scratch.nodes.extend(scratch.points.iter().enumerate().map(|(i, pos)| {
                            let t = i as f32 / last;
                            let fade = (t * std::f32::consts::PI).sin();
                            RopeNode {
                                pos: to_layer.transform_point3(*pos),
                                size: if fade_size { p.size * fade } else { p.size },
                                color: p.color,
                                alpha: if fade_alpha { p.alpha * fade } else { p.alpha },
                                v: (t + if uv_scrolling { sys.time } else { 0.0 }) / uv_scale,
                            }
                        }));
                        push_rope(&scratch.nodes, subdivision, scale_of(to_layer), out);
                    }
                }
            }
        });
    }

    fn collect_sprites(&self, to_layer: &Affine3A, trail: bool, out: &mut Vec<ParticleInstance>) {
        let def = &self.template.def;
        let scale = scale_of(to_layer) * 0.5;
        // Rotations count clockwise, matrix angles the other way
        let turn = -f32::atan2(to_layer.matrix3.x_axis.y, to_layer.matrix3.x_axis.x);
        let frame = |p: &Particle| {
            if def.random_frame { p.frame } else { (p.life() * def.sequencemultiplier).fract() }
        };
        out.extend(self.particles.iter().filter(|p| p.alpha > 0.0 && p.size > 0.0).map(|p| {
            let b = if trail {
                to_layer.transform_vector3(p.vel)
            } else {
                p.rot + Vec3::new(0.0, 0.0, turn)
            };
            ParticleInstance {
                a: to_layer.transform_point3(p.pos).extend(p.size * scale).to_array(),
                b: b.extend(frame(p)).to_array(),
                color: pack_color(p.color, p.alpha),
            }
        }));
    }
}

pub(crate) fn scale_of(m: &Affine3A) -> f32 {
    0.5 * (m.matrix3.x_axis.length() + m.matrix3.y_axis.length())
}

/// Half width vector of a ribbon running along `along`, facing the viewer.
fn across(along: Vec3) -> Vec3 {
    Vec3::new(along.y, -along.x, 0.0).normalize_or_zero()
}

/// Same curve as `genericropeparticle.geom`: a bezier whose handles reach 0.15 of the neighbour
/// distance.
fn push_rope(nodes: &[RopeNode], subdivision: u32, scale: f32, out: &mut Vec<ParticleInstance>) {
    let n = nodes.len();
    if n < 2 {
        return;
    }
    let steps = subdivision.min(16) + 1;
    let tangent = |i: usize| nodes[(i + 1).min(n - 1)].pos - nodes[i.saturating_sub(1)].pos;
    let mut push = |pos: Vec3, side: Vec3, node: RopeNode, more: bool| {
        out.push(ParticleInstance {
            a: pos.extend(node.v).to_array(),
            b: (side * node.size * 0.5 * scale).extend(more as u32 as f32).to_array(),
            color: pack_color(node.color, node.alpha),
        });
    };
    for i in 0..n - 1 {
        let (p, q) = (nodes[i], nodes[i + 1]);
        let (tp, tq) = (tangent(i), tangent(i + 1));
        let (sp, sq) = (across(tp), across(tq));
        let (h0, h1) = (p.pos + tp * 0.15, q.pos - tq * 0.15);
        for s in 0..steps {
            let t = s as f32 / steps as f32;
            let u = 1.0 - t;
            let pos = p.pos * (u * u * u) + h0 * (3.0 * t * u * u) + h1 * (3.0 * t * t * u) + q.pos * (t * t * t);
            let node = RopeNode {
                pos,
                size: lerp(p.size, q.size, t),
                color: p.color.lerp(q.color, t),
                alpha: lerp(p.alpha, q.alpha, t),
                v: lerp(p.v, q.v, t),
            };
            push(pos, sp.lerp(sq, t), node, true);
        }
    }
    let end = nodes[n - 1];
    push(end.pos, across(tangent(n - 1)), end, false);
}
