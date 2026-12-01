use std::f32::consts::SQRT_2;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use wpe_formats::ParticleRenderer;

use crate::sim::{PARTICLE_FLAG_PERSPECTIVE, ParticleSystem};

/// Focal distance used for perspective Z-foreshortening (`flags & PARTICLE_FLAG_PERSPECTIVE`).
const PERSPECTIVE_FOCAL: f32 = 500.0;

#[inline(always)]
fn project_particle_pos_and_scale(p: Vec3, is_perspective: bool) -> (Vec3, f32) {
    if is_perspective {
        let z_clamped = p.z.max(-PERSPECTIVE_FOCAL * 0.85);
        let persp = (PERSPECTIVE_FOCAL / (PERSPECTIVE_FOCAL + z_clamped)).clamp(0.05, 4.0);
        (Vec3::new(p.x * persp, p.y * persp, 0.0), persp)
    } else {
        (p, 1.0)
    }
}

/// Interleaved GPU vertex for Wallpaper Engine particle shaders.
///
/// Layout matches standard WE particle vertex attributes:
/// - `pos` -> `a_Position` (`vec3`)
/// - `uv` -> `a_TexCoordVec4` (`xy` = quad UV, `z` = rotation/frame blend, `w` = size or frame index)
/// - `color` -> `a_Color` (`rgba`)
/// - `rot_or_extra` -> `a_TexCoordVec4C1` (velocity / trail metadata)
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct ParticleVertex {
    pub pos: [f32; 3],
    pub uv: [f32; 4],
    pub color: [f32; 4],
    pub rot_or_extra: [f32; 4],
}

/// Build GPU vertex and index buffers for a `ParticleSystem` without frustum culling.
/// Reuses `out_verts` and `out_indices` (`clear()` only) for zero per-frame heap allocations.
pub fn build_geometry(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    build_geometry_culled(sys, sprite_frames, None, out_verts, out_indices);
}

/// Build GPU vertex and index buffers for a `ParticleSystem` with optional 2D frustum culling
/// (`bounds = Some((min_xy, max_xy))` in the particle system's local space).
///
/// Reuses `out_verts` and `out_indices` (`clear()` only) for zero per-frame heap allocations.
pub fn build_geometry_culled(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    build_geometry_with_scale(sys, sprite_frames, bounds, Vec2::ONE, out_verts, out_indices);
}

/// Build GPU vertex and index buffers with optional 2D frustum culling AND per-axis quad scale
/// compensation (`quad_scale_comp`) so non-uniform layer scales spread emitter positions without
/// stretching particle quads into ovals.
pub fn build_geometry_with_scale(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    quad_scale_comp: Vec2,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    out_verts.clear();
    out_indices.clear();

    if sys.active_count() == 0 {
        return;
    }

    let qcomp = if quad_scale_comp.is_finite()
        && quad_scale_comp.x > 1e-4
        && quad_scale_comp.y > 1e-4
    {
        quad_scale_comp
    } else {
        Vec2::ONE
    };

    let renderer = sys.def.renderers.first();
    match renderer {
        Some(ParticleRenderer::Sprite { .. }) | Some(ParticleRenderer::Unknown { .. }) | None => {
            build_sprites(sys, sprite_frames, bounds, qcomp, out_verts, out_indices);
        }
        Some(ParticleRenderer::SpriteTrail {
            length,
            minlength,
            maxlength,
        }) => {
            build_sprite_trails(
                sys,
                sprite_frames,
                bounds,
                qcomp,
                *length,
                *minlength,
                *maxlength,
                out_verts,
                out_indices,
            );
        }
        Some(ParticleRenderer::Rope { subdivision }) => {
            build_rope(
                sys,
                sprite_frames,
                bounds,
                *subdivision,
                out_verts,
                out_indices,
            );
        }
        Some(ParticleRenderer::RopeTrail {
            length,
            subdivision,
        }) => {
            build_rope_trails(
                sys,
                sprite_frames,
                bounds,
                *length,
                *subdivision,
                out_verts,
                out_indices,
            );
        }
    }
}

impl ParticleSystem {
    /// Build GPU vertex and index buffers for all active particles (zero per-frame heap allocs).
    pub fn build_geometry(
        &self,
        sprite_frames: Option<&[(f32, f32, f32, f32)]>,
        out_verts: &mut Vec<ParticleVertex>,
        out_indices: &mut Vec<u32>,
    ) {
        build_geometry(self, sprite_frames, out_verts, out_indices);
    }

    /// Build GPU vertex and index buffers with optional 2D frustum culling (`bounds = (min, max)`).
    pub fn build_geometry_culled(
        &self,
        sprite_frames: Option<&[(f32, f32, f32, f32)]>,
        bounds: Option<(Vec2, Vec2)>,
        out_verts: &mut Vec<ParticleVertex>,
        out_indices: &mut Vec<u32>,
    ) {
        build_geometry_culled(self, sprite_frames, bounds, out_verts, out_indices);
    }

    /// Build GPU vertex and index buffers with optional culling and non-uniform scale compensation.
    pub fn build_geometry_with_scale(
        &self,
        sprite_frames: Option<&[(f32, f32, f32, f32)]>,
        bounds: Option<(Vec2, Vec2)>,
        quad_scale_comp: Vec2,
        out_verts: &mut Vec<ParticleVertex>,
        out_indices: &mut Vec<u32>,
    ) {
        build_geometry_with_scale(self, sprite_frames, bounds, quad_scale_comp, out_verts, out_indices);
    }
}

/// Resolve `(u0, v0, u1, v1, blend_or_rot, frame_or_size)` for particle `i`.
#[inline(always)]
fn resolve_sprite_uv(
    frame_norm: f32,
    rot_z: f32,
    size: f32,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
) -> (f32, f32, f32, f32, f32, f32) {
    if let Some(frames) = sprite_frames
        && !frames.is_empty()
    {
        let n = frames.len();
        let f_pos = frame_norm.clamp(0.0, 0.999_999) * (n as f32);
        let idx = (f_pos as usize).min(n - 1);
        let blend = f_pos.fract();
        let (u0, v0, u1, v1) = frames[idx];
        (u0, v0, u1, v1, blend, idx as f32)
    } else {
        (0.0, 0.0, 1.0, 1.0, rot_z, size)
    }
}

#[inline(always)]
fn aabb_outside_2d(min_x: f32, min_y: f32, max_x: f32, max_y: f32, bounds: (Vec2, Vec2)) -> bool {
    let (bmin, bmax) = bounds;
    max_x < bmin.x || min_x > bmax.x || max_y < bmin.y || min_y > bmax.y
}

#[inline(always)]
fn push_quad_indices(out_indices: &mut Vec<u32>, base: u32) {
    out_indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Billboarded rotated quads for standard `Sprite` particles.
fn build_sprites(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    quad_scale_comp: Vec2,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = sys.active_count();
    out_verts.reserve(n * 4);
    out_indices.reserve(n * 6);

    let is_perspective = (sys.def.flags & PARTICLE_FLAG_PERSPECTIVE) != 0;
    let pos = &sys.pos[..n];
    let rot = &sys.rot[..n];
    let color = &sys.color[..n];
    let alpha = &sys.alpha[..n];
    let size = &sys.size[..n];
    let frame = &sys.frame[..n];

    for i in 0..n {
        let a = alpha[i];
        let sz = size[i];
        if a <= 1e-4 || sz <= 1e-4 {
            continue;
        }
        let (p, persp) = project_particle_pos_and_scale(pos[i], is_perspective);
        let eff_sz = sz * persp;
        let half = eff_sz * 0.5;
        let comp_x = quad_scale_comp.x;
        let comp_y = quad_scale_comp.y;

        if let Some(b) = bounds {
            let rad_x = half * SQRT_2 * comp_x;
            let rad_y = half * SQRT_2 * comp_y;
            if aabb_outside_2d(p.x - rad_x, p.y - rad_y, p.x + rad_x, p.y + rad_y, b) {
                continue;
            }
        }

        let r = rot[i];
        let angle = r.z;
        let (rx, ry, ux, uy) = if r.x.abs() > 1e-4 || r.y.abs() > 1e-4 {
            let q = glam::Quat::from_euler(glam::EulerRot::ZYX, r.z, r.y, r.x);
            let right3 = q * Vec3::X;
            let up3 = q * Vec3::Y;
            (
                right3.x * half * comp_x,
                right3.y * half * comp_y,
                up3.x * half * comp_x,
                up3.y * half * comp_y,
            )
        } else {
            let (sin_a, cos_a) = angle.sin_cos();
            (
                cos_a * half * comp_x,
                sin_a * half * comp_y,
                -sin_a * half * comp_x,
                cos_a * half * comp_y,
            )
        };

        let (u0, v0, u1, v1, uv_z, uv_w) =
            resolve_sprite_uv(frame[i], angle, eff_sz, sprite_frames);
        let c = color[i];
        let col = [c.x, c.y, c.z, a];
        let r_dir = Vec2::new(rx, ry).try_normalize().unwrap_or(Vec2::X);
        let u_dir = Vec2::new(ux, uy).try_normalize().unwrap_or(Vec2::Y);
        let extra = [r_dir.x, r_dir.y, u_dir.x, u_dir.y];

        let base = out_verts.len() as u32;
        out_verts.push(ParticleVertex {
            pos: [p.x - rx - ux, p.y - ry - uy, p.z],
            uv: [u0, v1, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [p.x + rx - ux, p.y + ry - uy, p.z],
            uv: [u1, v1, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [p.x + rx + ux, p.y + ry + uy, p.z],
            uv: [u1, v0, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [p.x - rx + ux, p.y - ry + uy, p.z],
            uv: [u0, v0, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        push_quad_indices(out_indices, base);
    }
}

/// Velocity-stretched quads for `SpriteTrail` particles.
#[allow(clippy::too_many_arguments)]
fn build_sprite_trails(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    quad_scale_comp: Vec2,
    length_scale: f32,
    min_length: f32,
    max_length: f32,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = sys.active_count();
    out_verts.reserve(n * 4);
    out_indices.reserve(n * 6);

    let is_perspective = (sys.def.flags & PARTICLE_FLAG_PERSPECTIVE) != 0;
    let len_scale = if length_scale.is_finite() {
        length_scale.max(0.0)
    } else {
        0.05
    };
    let min_l = if min_length.is_finite() {
        min_length.max(0.0)
    } else {
        0.0
    };
    let max_l = if max_length.is_finite() && max_length > 0.0 {
        max_length.max(min_l)
    } else {
        f32::MAX
    };

    let pos = &sys.pos[..n];
    let vel = &sys.vel[..n];
    let rot = &sys.rot[..n];
    let color = &sys.color[..n];
    let alpha = &sys.alpha[..n];
    let size = &sys.size[..n];
    let frame = &sys.frame[..n];

    for i in 0..n {
        let a = alpha[i];
        let sz = size[i];
        if a <= 1e-4 || sz <= 1e-4 {
            continue;
        }
        let (p, persp) = project_particle_pos_and_scale(pos[i], is_perspective);
        let eff_sz = sz * persp;
        let v = vel[i];
        let half_w = eff_sz * 0.5;

        let speed_2d = v.truncate().length();
        let (dx, dy) = if speed_2d > 1e-4 {
            (v.x / speed_2d, v.y / speed_2d)
        } else {
            let (s, c) = rot[i].z.sin_cos();
            (c, s)
        };

        // Trail length scaled by particle speed, clamped to [max(min_l, eff_sz), max(max_l, eff_sz)].
        let raw_len = (speed_2d * len_scale * persp).max(eff_sz);
        let lo = (min_l * persp).max(eff_sz);
        let hi = (max_l * persp).max(lo);
        let trail_len = raw_len.clamp(lo, hi);

        let head_x = p.x + dx * half_w * quad_scale_comp.x;
        let head_y = p.y + dy * half_w * quad_scale_comp.y;
        let tail_x = head_x - dx * trail_len;
        let tail_y = head_y - dy * trail_len;

        let px = -dy * half_w * quad_scale_comp.x;
        let py = dx * half_w * quad_scale_comp.y;

        if let Some(b) = bounds {
            let rx = px.abs();
            let ry = py.abs();
            let min_x = head_x.min(tail_x) - rx;
            let max_x = head_x.max(tail_x) + rx;
            let min_y = head_y.min(tail_y) - ry;
            let max_y = head_y.max(tail_y) + ry;
            if aabb_outside_2d(min_x, min_y, max_x, max_y, b) {
                continue;
            }
        }

        let (u0, v0, u1, v1, uv_z, uv_w) =
            resolve_sprite_uv(frame[i], rot[i].z, eff_sz, sprite_frames);
        let c = color[i];
        let col = [c.x, c.y, c.z, a];
        let r_dir = Vec2::new(px, py).try_normalize().unwrap_or(Vec2::X);
        let u_dir = Vec2::new(dx, dy).try_normalize().unwrap_or(Vec2::Y);
        let extra = [r_dir.x, r_dir.y, u_dir.x, u_dir.y];

        let base = out_verts.len() as u32;
        out_verts.push(ParticleVertex {
            pos: [tail_x - px, tail_y - py, p.z],
            uv: [u0, v1, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [tail_x + px, tail_y + py, p.z],
            uv: [u1, v1, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [head_x + px, head_y + py, p.z],
            uv: [u1, v0, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        out_verts.push(ParticleVertex {
            pos: [head_x - px, head_y - py, p.z],
            uv: [u0, v0, uv_z, uv_w],
            color: col,
            rot_or_extra: extra,
        });
        push_quad_indices(out_indices, base);
    }
}

/// Connected ribbon strip joining active particles in birth order (`Rope`).
fn build_rope(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    subdivision: u32,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = sys.active_count();
    if n < 2 {
        return;
    }

    // Sort active particles chronologically by spawn_order without heap allocation for <= 256 nodes.
    let mut stack_order = [0usize; 256];
    let mut heap_order = Vec::new();
    let order: &mut [usize] = if n <= 256 {
        for (k, slot) in stack_order.iter_mut().take(n).enumerate() {
            *slot = k;
        }
        &mut stack_order[..n]
    } else {
        heap_order.extend(0..n);
        &mut heap_order[..]
    };
    order.sort_unstable_by_key(|&idx| sys.spawn_order[idx]);

    // Coarse frustum cull over the entire rope AABB.
    if let Some(b) = bounds {
        let mut min_x = f32::MAX;
        let mut min_y = f32::MAX;
        let mut max_x = f32::MIN;
        let mut max_y = f32::MIN;
        for &idx in order.iter() {
            let p = sys.pos[idx];
            let r = sys.size[idx] * 0.5;
            min_x = min_x.min(p.x - r);
            min_y = min_y.min(p.y - r);
            max_x = max_x.max(p.x + r);
            max_y = max_y.max(p.y + r);
        }
        if aabb_outside_2d(min_x, min_y, max_x, max_y, b) {
            return;
        }
    }

    let subdiv = subdivision.clamp(1, 16) as usize;
    let total_samples = (n - 1) * subdiv + 1;
    out_verts.reserve(total_samples * 2);
    out_indices.reserve((total_samples - 1) * 6);

    let (u0, v0, u1, v1, _, _) = resolve_sprite_uv(0.0, 0.0, 1.0, sprite_frames);
    let uv_scale = sys.rope_style.uv_scale.max(0.001);
    let base_vert = out_verts.len() as u32;
    let inv_total = 1.0 / ((total_samples - 1).max(1) as f32);

    let mut sample_idx = 0usize;
    for seg in 0..(n - 1) {
        let i0 = order[seg.saturating_sub(1)];
        let i1 = order[seg];
        let i2 = order[seg + 1];
        let i3 = order[(seg + 2).min(n - 1)];

        let p0 = sys.pos[i0];
        let p1 = sys.pos[i1];
        let p2 = sys.pos[i2];
        let p3 = sys.pos[i3];

        let steps = if seg == n - 2 { subdiv + 1 } else { subdiv };
        for s in 0..steps {
            let local_t = (s as f32) / (subdiv as f32);
            let global_t = (sample_idx as f32) * inv_total;

            let (pt, tangent) = if subdiv > 1 {
                (
                    catmull_rom(p0, p1, p2, p3, local_t),
                    catmull_rom_tangent(p0, p1, p2, p3, local_t),
                )
            } else {
                (p1.lerp(p2, local_t), p2 - p1)
            };

            let sz = lerp(sys.size[i1], sys.size[i2], local_t).max(0.0);
            let al = lerp(sys.alpha[i1], sys.alpha[i2], local_t).clamp(0.0, 1.0);
            let col3 = sys.color[i1].lerp(sys.color[i2], local_t);

            let perp_dir = tangent_perp_2d(tangent);
            let perp = perp_dir * (sz * 0.5);
            let up_dir = tangent.truncate().try_normalize().unwrap_or(Vec2::Y);
            let v_coord = v0 + (v1 - v0) * (global_t * uv_scale);
            let col = [col3.x, col3.y, col3.z, al];
            let extra = [perp_dir.x, perp_dir.y, up_dir.x, up_dir.y];

            out_verts.push(ParticleVertex {
                pos: [pt.x - perp.x, pt.y - perp.y, pt.z],
                uv: [u0, v_coord, global_t, sz],
                color: col,
                rot_or_extra: extra,
            });
            out_verts.push(ParticleVertex {
                pos: [pt.x + perp.x, pt.y + perp.y, pt.z],
                uv: [u1, v_coord, global_t, sz],
                color: col,
                rot_or_extra: extra,
            });

            sample_idx += 1;
        }
    }

    let emitted_samples = sample_idx;
    for k in 0..emitted_samples.saturating_sub(1) {
        let a = base_vert + (k as u32) * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        out_indices.extend_from_slice(&[a, b, d, a, d, c]);
    }
}

/// Per-particle historical ribbon trails (`RopeTrail`).
fn build_rope_trails(
    sys: &ParticleSystem,
    sprite_frames: Option<&[(f32, f32, f32, f32)]>,
    bounds: Option<(Vec2, Vec2)>,
    length_hint: f32,
    subdivision: u32,
    out_verts: &mut Vec<ParticleVertex>,
    out_indices: &mut Vec<u32>,
) {
    let n = sys.active_count();
    let Some(ref trails) = sys.trails else {
        // Fallback if trail history was not allocated.
        build_sprite_trails(
            sys,
            sprite_frames,
            bounds,
            Vec2::ONE,
            length_hint,
            0.0,
            1000.0,
            out_verts,
            out_indices,
        );
        return;
    };

    let subdiv = subdivision.clamp(1, 8) as usize;
    let uv_scale = sys.rope_style.uv_scale.max(0.001);
    let fade_alpha = sys.rope_style.fade_alpha;
    let fade_size = sys.rope_style.fade_size;

    // Stack buffer for up to 64 historical points + current live head = 65 control points.
    let mut ctrl = [Vec3::ZERO; 65];

    for i in 0..n {
        let base_alpha = sys.alpha[i];
        let base_size = sys.size[i];
        if base_alpha <= 1e-4 || base_size <= 1e-4 {
            continue;
        }

        let hist_len = trails.sample_count(i).min(64);
        let head_pos = sys.pos[i];

        // Collect control points ordered from head (index 0, newest) to tail (oldest).
        let mut pts = 0usize;
        ctrl[0] = head_pos;
        pts += 1;
        for k in 0..hist_len {
            let p = trails.sample_from_head(i, k);
            // Skip duplicate coincident sample right at the head.
            if k == 0 && (p - head_pos).length_squared() < 1e-6 {
                continue;
            }
            ctrl[pts] = p;
            pts += 1;
            if pts >= ctrl.len() {
                break;
            }
        }

        // If particle just spawned and only has 1 point, synthesize a tiny tail along -vel.
        if pts < 2 {
            let v = sys.vel[i];
            if v.length_squared() > 1e-4 {
                ctrl[1] = head_pos - v.normalize() * (base_size * 0.5);
                pts = 2;
            } else {
                continue;
            }
        }

        // Per-trail frustum cull.
        if let Some(b) = bounds {
            let r = base_size * 0.5;
            let mut min_x = f32::MAX;
            let mut min_y = f32::MAX;
            let mut max_x = f32::MIN;
            let mut max_y = f32::MIN;
            for &p in &ctrl[..pts] {
                min_x = min_x.min(p.x - r);
                min_y = min_y.min(p.y - r);
                max_x = max_x.max(p.x + r);
                max_y = max_y.max(p.y + r);
            }
            if aabb_outside_2d(min_x, min_y, max_x, max_y, b) {
                continue;
            }
        }

        let total_samples = (pts - 1) * subdiv + 1;
        let inv_total = 1.0 / ((total_samples - 1).max(1) as f32);
        let (u0, v0, u1, v1, _, _) =
            resolve_sprite_uv(sys.frame[i], sys.rot[i].z, base_size, sprite_frames);
        let col3 = sys.color[i];
        let base_vert = out_verts.len() as u32;

        let mut sample_idx = 0usize;
        for seg in 0..(pts - 1) {
            let p0 = ctrl[seg.saturating_sub(1)];
            let p1 = ctrl[seg];
            let p2 = ctrl[seg + 1];
            let p3 = ctrl[(seg + 2).min(pts - 1)];

            let steps = if seg == pts - 2 { subdiv + 1 } else { subdiv };
            for s in 0..steps {
                let local_t = (s as f32) / (subdiv as f32);
                let global_t = (sample_idx as f32) * inv_total; // 0.0 = head, 1.0 = tail

                let (pt, tangent) = if subdiv > 1 {
                    (
                        catmull_rom(p0, p1, p2, p3, local_t),
                        catmull_rom_tangent(p0, p1, p2, p3, local_t),
                    )
                } else {
                    (p1.lerp(p2, local_t), p2 - p1)
                };

                let fade = 1.0 - global_t;
                let sz = if fade_size {
                    base_size * fade
                } else {
                    base_size
                };
                let al = if fade_alpha {
                    base_alpha * fade
                } else {
                    base_alpha
                };

                let perp_dir = tangent_perp_2d(tangent);
                let perp = perp_dir * (sz * 0.5);
                let up_dir = tangent.truncate().try_normalize().unwrap_or(Vec2::Y);
                let v_coord = v0 + (v1 - v0) * (global_t * uv_scale);
                let col = [col3.x, col3.y, col3.z, al];
                let extra = [perp_dir.x, perp_dir.y, up_dir.x, up_dir.y];

                out_verts.push(ParticleVertex {
                    pos: [pt.x - perp.x, pt.y - perp.y, pt.z],
                    uv: [u0, v_coord, global_t, sz],
                    color: col,
                    rot_or_extra: extra,
                });
                out_verts.push(ParticleVertex {
                    pos: [pt.x + perp.x, pt.y + perp.y, pt.z],
                    uv: [u1, v_coord, global_t, sz],
                    color: col,
                    rot_or_extra: extra,
                });

                sample_idx += 1;
            }
        }

        for k in 0..sample_idx.saturating_sub(1) {
            let a = base_vert + (k as u32) * 2;
            let b = a + 1;
            let c = a + 2;
            let d = a + 3;
            out_indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
fn tangent_perp_2d(tangent: Vec3) -> Vec3 {
    let len2 = tangent.x * tangent.x + tangent.y * tangent.y;
    if len2 > 1e-8 {
        let inv = len2.sqrt().recip();
        Vec3::new(-tangent.y * inv, tangent.x * inv, 0.0)
    } else {
        Vec3::X
    }
}

#[inline]
fn catmull_rom(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3)
}

#[inline]
fn catmull_rom_tangent(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let t2 = t * t;
    0.5 * ((-p0 + p2)
        + 2.0 * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t
        + 3.0 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t2)
}
