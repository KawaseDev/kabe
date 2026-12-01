pub mod geometry;
pub mod noise;
pub mod sim;

pub use geometry::{
    ParticleVertex, build_geometry, build_geometry_culled, build_geometry_with_scale,
};
pub use noise::{curl_noise3d, simplex3d, simplex3d_grad};
pub use sim::{
    CP_FLAG_LOCK_TO_POINTER, CP_FLAG_WORLD_SPACE, EmitterState, MAX_PREWARM_STEPS, MAX_STEP_DT,
    PARTICLE_FLAG_PERSPECTIVE, PREWARM_DT, ParticleSystem, ResolvedInstanceOverride, RopeStyle,
    VORTEX_FLAG_INFINITE_AXIS, VORTEX_FLAG_MAINTAIN_DISTANCE, VORTEX_FLAG_RING_SHAPE,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Vec2, Vec3};
    use std::path::{Path, PathBuf};
    use std::time::Instant;
    use wpe_core::{PerfConfig, PkgArchive, default_workshop_dir};
    use wpe_formats::{
        BoxRandomEmitter, ParticleControlPoint, ParticleDef, ParticleEmitter, ParticleInitializer,
        ParticleOperator, ParticleRenderer, SphereRandomEmitter,
    };

    fn collect_workshop_particles(workshop_dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut out = Vec::new();
        let Ok(entries) = std::fs::read_dir(workshop_dir) else {
            return out;
        };
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();

        for dir in dirs {
            let wid = dir
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("?")
                .to_string();
            let mut stack = vec![dir.clone()];
            while let Some(cur) = stack.pop() {
                let Ok(rd) = std::fs::read_dir(&cur) else {
                    continue;
                };
                for ent in rd.flatten() {
                    let p = ent.path();
                    if p.is_dir() {
                        stack.push(p);
                        continue;
                    }
                    let ext = p
                        .extension()
                        .and_then(|e| e.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if ext == "pkg" {
                        if let Ok(pkg) = PkgArchive::open(&p) {
                            let mut names: Vec<String> =
                                pkg.list_files().map(|s| s.to_string()).collect();
                            names.sort();
                            for name in names {
                                let nl = name.to_ascii_lowercase();
                                if nl.starts_with("particles/")
                                    && nl.ends_with(".json")
                                    && let Some(bytes) = pkg.get(&name)
                                {
                                    out.push((format!("{wid}/{name}"), bytes.to_vec()));
                                }
                            }
                        }
                    } else {
                        let rel = p
                            .strip_prefix(&dir)
                            .unwrap_or(&p)
                            .to_string_lossy()
                            .replace('\\', "/");
                        let nl = rel.to_ascii_lowercase();
                        if nl.starts_with("particles/")
                            && nl.ends_with(".json")
                            && let Ok(bytes) = std::fs::read(&p)
                        {
                            out.push((format!("{wid}/{rel}"), bytes));
                        }
                    }
                }
            }
        }
        out
    }

    fn assert_system_finite(sys: &ParticleSystem, label: &str) {
        let n = sys.active_count();
        assert!(n <= sys.capacity(), "{label}: active_count {n} > cap {}", sys.capacity());
        assert_eq!(sys.pos.len(), n);
        assert_eq!(sys.vel.len(), n);
        assert_eq!(sys.color.len(), n);
        assert_eq!(sys.alpha.len(), n);
        assert_eq!(sys.size.len(), n);
        for i in 0..n {
            assert!(sys.pos[i].is_finite(), "{label}: non-finite pos[{i}]={:?}", sys.pos[i]);
            assert!(sys.vel[i].is_finite(), "{label}: non-finite vel[{i}]={:?}", sys.vel[i]);
            assert!(sys.accel[i].is_finite(), "{label}: non-finite accel[{i}]");
            assert!(sys.rot[i].is_finite(), "{label}: non-finite rot[{i}]");
            assert!(sys.ang_vel[i].is_finite(), "{label}: non-finite ang_vel[{i}]");
            assert!(sys.color[i].is_finite(), "{label}: non-finite color[{i}]");
            assert!(sys.alpha[i].is_finite(), "{label}: non-finite alpha[{i}]");
            assert!(sys.size[i].is_finite(), "{label}: non-finite size[{i}]");
            assert!(sys.age[i].is_finite(), "{label}: non-finite age[{i}]");
            assert!(
                sys.lifetime[i].is_finite() && sys.lifetime[i] > 0.0,
                "{label}: invalid lifetime[{i}]={}",
                sys.lifetime[i]
            );
            assert!(sys.frame[i].is_finite(), "{label}: non-finite frame[{i}]");
        }
    }

    fn assert_geometry_valid(verts: &[ParticleVertex], indices: &[u32], label: &str) {
        assert_eq!(indices.len() % 3, 0, "{label}: indices len not multiple of 3");
        let vlen = verts.len() as u32;
        for (vi, v) in verts.iter().enumerate() {
            assert!(
                v.pos.iter().all(|f| f.is_finite()),
                "{label}: non-finite vertex pos[{vi}]={:?}",
                v.pos
            );
            assert!(
                v.uv.iter().all(|f| f.is_finite()),
                "{label}: non-finite vertex uv[{vi}]={:?}",
                v.uv
            );
            assert!(
                v.color.iter().all(|f| f.is_finite()),
                "{label}: non-finite vertex color[{vi}]={:?}",
                v.color
            );
            assert!(
                v.rot_or_extra.iter().all(|f| f.is_finite()),
                "{label}: non-finite vertex extra[{vi}]={:?}",
                v.rot_or_extra
            );
        }
        for &idx in indices {
            assert!(idx < vlen, "{label}: index {idx} >= verts.len() {vlen}");
        }
    }

    #[test]
    fn test_all_121_workshop_particles_simulate_and_build_geometry() {
        let workshop = default_workshop_dir();
        if !workshop.is_dir() {
            return;
        }
        let files = collect_workshop_particles(&workshop);
        if files.is_empty() {
            return;
        }

        let budget = PerfConfig::default().max_particles_per_emitter;
        let mut systems: Vec<(String, ParticleSystem)> = Vec::with_capacity(files.len());
        let create_start = Instant::now();
        for (name, bytes) in &files {
            let def = ParticleDef::parse_bytes(bytes)
                .unwrap_or_else(|e| panic!("failed to parse {name}: {e:#}"));
            let sys = ParticleSystem::from_def(def, budget);
            assert_system_finite(&sys, name);
            systems.push((name.clone(), sys));
        }
        let create_elapsed = create_start.elapsed();

        let mut verts = Vec::with_capacity(4096 * 4);
        let mut indices = Vec::with_capacity(4096 * 6);
        let mut total_active_end = 0usize;
        let mut total_verts_built = 0usize;
        let mut total_indices_built = 0usize;
        let mut trail_systems = 0usize;

        let sim_start = Instant::now();
        for (name, sys) in &mut systems {
            if sys.has_trail_history() {
                trail_systems += 1;
            }
            for frame_idx in 0..10 {
                let pointer = Vec2::new((frame_idx as f32) * 15.0, (frame_idx as f32) * -8.0);
                sys.update(1.0 / 60.0, pointer, 0.65);
                assert_system_finite(sys, name);
                sys.build_geometry(None, &mut verts, &mut indices);
                assert_geometry_valid(&verts, &indices, name);
                total_verts_built += verts.len();
                total_indices_built += indices.len();
            }
            total_active_end += sys.active_count();
        }
        let sim_elapsed = sim_start.elapsed();

        assert!(total_active_end > 0, "expected active particles across workshop systems");
        assert!(total_verts_built > 0, "expected generated vertices across workshop systems");
        let expected_trail_systems = systems
            .iter()
            .filter(|(_, s)| {
                s.def
                    .renderers
                    .iter()
                    .any(|r| matches!(r, ParticleRenderer::RopeTrail { .. }))
            })
            .count();
        assert_eq!(
            trail_systems, expected_trail_systems,
            "only RopeTrail systems should allocate trail history"
        );

        eprintln!(
            "PARTICLES OK: {}/{} systems | create+prewarm={:.2}ms | 10-frame sim+geom={:.2}ms ({:.3}ms/frame across all 121 systems) | active_end={} | verts_total={} | indices_total={} | trail_alloc_systems={}",
            systems.len(),
            files.len(),
            create_elapsed.as_secs_f64() * 1000.0,
            sim_elapsed.as_secs_f64() * 1000.0,
            sim_elapsed.as_secs_f64() * 100.0,
            total_active_end,
            total_verts_built,
            total_indices_built,
            trail_systems
        );
    }

    #[test]
    fn test_budget_cap_and_prewarm_cap() {
        let def = ParticleDef {
            maxcount: 50_000,
            starttime: 9999.0, // Huge starttime must still be capped at MAX_PREWARM_STEPS
            emitters: vec![ParticleEmitter::BoxRandom(BoxRandomEmitter {
                rate: 5000.0,
                instantaneous: 20_000,
                ..Default::default()
            })],
            initializers: vec![
                ParticleInitializer::LifetimeRandom {
                    min: 10.0,
                    max: 20.0,
                    exponent: 1.0,
                },
                ParticleInitializer::SizeRandom {
                    min: 5.0,
                    max: 15.0,
                    exponent: 1.0,
                },
            ],
            ..Default::default()
        };

        let sys = ParticleSystem::from_def(def, 512);
        assert_eq!(sys.capacity(), 512);
        assert_eq!(sys.active_count(), 512);
        assert!(!sys.has_trail_history());
        assert!(sys.elapsed_time() <= (MAX_PREWARM_STEPS as f32) * MAX_STEP_DT + 0.01);
        assert_system_finite(&sys, "budget_cap");
    }

    #[test]
    fn test_full_starttime_prewarm_and_perspective_and_scale_comp() {
        let def = ParticleDef {
            maxcount: 360,
            starttime: 15.0,
            flags: PARTICLE_FLAG_PERSPECTIVE,
            emitters: vec![ParticleEmitter::SphereRandom(SphereRandomEmitter {
                origin: Vec3::new(0.0, 550.0, 0.0),
                directions: Vec3::new(1.0, 0.03, 1.0),
                sign: Vec3::new(0.0, 0.0, 1.0),
                distancemin: Vec3::splat(10.0),
                distancemax: Vec3::splat(1000.0),
                rate: 25.0,
                ..Default::default()
            })],
            initializers: vec![
                ParticleInitializer::LifetimeRandom {
                    min: 8.0,
                    max: 20.0,
                    exponent: 1.0,
                },
                ParticleInitializer::SizeRandom {
                    min: 20.0,
                    max: 20.0,
                    exponent: 1.0,
                },
                ParticleInitializer::VelocityRandom {
                    min: Vec3::new(-10.0, -50.0, 0.0),
                    max: Vec3::new(-37.0, -90.0, 0.0),
                },
            ],
            operators: vec![ParticleOperator::Movement {
                drag: 0.0,
                gravity: Vec3::ZERO,
            }],
            ..Default::default()
        };
        let ov = ResolvedInstanceOverride {
            speed: 0.55,
            ..Default::default()
        };
        let sys = ParticleSystem::new(def, ov, 360);
        // Full 15.0s starttime MUST be pre-warmed (previously truncated at 4.0s!)
        assert!(
            (sys.elapsed_time() - 15.0).abs() < 0.05,
            "expected full 15.0s prewarm, got {}",
            sys.elapsed_time()
        );
        // Particles should have spread well below the spawn strip (y=550 down toward y=0)
        let min_y = sys.pos[..sys.active_count()]
            .iter()
            .map(|p| p.y)
            .fold(f32::MAX, f32::min);
        assert!(
            min_y < 150.0,
            "expected snowflakes to fall well below spawn strip during 15s prewarm, min_y={min_y}"
        );

        // Perspective foreshortening must shrink particles with large +Z, and scale comp must adjust quad width.
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        sys.build_geometry_with_scale(None, None, Vec2::new(0.5, 1.0), &mut verts, &mut indices);
        assert!(!verts.is_empty());
        // First quad width should be half of height (due to comp=(0.5, 1.0)) and shrunk by persp (< 20.0).
        let q0 = &verts[0..4];
        let w = (q0[1].pos[0] - q0[0].pos[0]).abs();
        let h = (q0[3].pos[1] - q0[0].pos[1]).abs();
        assert!((w * 2.0 - h).abs() < 1e-3, "expected w*2 == h, got w={w} h={h}");
        assert!(h < 20.0, "expected perspective-foreshortened height < 20.0, got {h}");
    }

    #[test]
    fn test_frustum_culling_and_spritesheet_uvs() {
        let def = ParticleDef {
            maxcount: 10,
            animationmode: "sequence".into(),
            sequencemultiplier: 1.0,
            emitters: vec![ParticleEmitter::BoxRandom(BoxRandomEmitter {
                instantaneous: 4,
                rate: 0.0,
                origin: Vec3::new(1000.0, 1000.0, 0.0),
                distancemax: Vec3::ZERO,
                ..Default::default()
            })],
            initializers: vec![
                ParticleInitializer::LifetimeRandom {
                    min: 2.0,
                    max: 2.0,
                    exponent: 1.0,
                },
                ParticleInitializer::SizeRandom {
                    min: 20.0,
                    max: 20.0,
                    exponent: 1.0,
                },
            ],
            ..Default::default()
        };

        let mut sys = ParticleSystem::from_def(def, 100);
        // First update spawns the instantaneous burst (age = 0.0); 5 subsequent 0.1s steps bring age to 0.5s.
        sys.update(0.01, Vec2::ZERO, 0.0);
        for _ in 0..5 {
            sys.update(0.1, Vec2::ZERO, 0.0);
        }
        assert_eq!(sys.active_count(), 4);

        let frames = [(0.0, 0.0, 0.5, 0.5), (0.5, 0.0, 1.0, 0.5), (0.0, 0.5, 0.5, 1.0), (0.5, 0.5, 1.0, 1.0)];
        let mut verts = Vec::new();
        let mut indices = Vec::new();

        // Unculled: all 4 quads emitted
        sys.build_geometry(Some(&frames), &mut verts, &mut indices);
        assert_eq!(verts.len(), 16);
        assert_eq!(indices.len(), 24);
        // At age=0.5 / life=2.0 -> frame=0.25 -> index 1 -> u in [0.5, 1.0], v in [0.0, 0.5]
        assert!((verts[0].uv[0] - 0.5).abs() < 1e-5);
        assert!((verts[0].uv[1] - 0.5).abs() < 1e-5);

        // Culled outside bounds: 0 quads emitted
        sys.build_geometry_culled(
            Some(&frames),
            Some((Vec2::new(-500.0, -500.0), Vec2::new(500.0, 500.0))),
            &mut verts,
            &mut indices,
        );
        assert_eq!(verts.len(), 0);
        assert_eq!(indices.len(), 0);

        // Culled inside bounds: all 4 quads emitted
        sys.build_geometry_culled(
            Some(&frames),
            Some((Vec2::new(900.0, 900.0), Vec2::new(1100.0, 1100.0))),
            &mut verts,
            &mut indices,
        );
        assert_eq!(verts.len(), 16);
        assert_eq!(indices.len(), 24);
    }

    #[test]
    fn test_all_renderers_and_operators() {
        // Test Vortex (flags 1|2|4), Turbulence, ControlPointAttract, Oscillators, CollisionPlane,
        // MapSequenceAroundControlPoint, and RopeTrail geometry.
        let def = ParticleDef {
            maxcount: 16,
            controlpoints: vec![ParticleControlPoint {
                id: 0,
                flags: CP_FLAG_LOCK_TO_POINTER,
                offset: Vec3::ZERO,
                lock_offset: false,
            }],
            emitters: vec![ParticleEmitter::SphereRandom(SphereRandomEmitter {
                instantaneous: 8,
                rate: 10.0,
                distancemin: Vec3::splat(20.0),
                distancemax: Vec3::splat(100.0),
                speedmin: 10.0,
                speedmax: 50.0,
                sign: Vec3::new(1.0, 0.0, 0.0),
                ..Default::default()
            })],
            initializers: vec![
                ParticleInitializer::LifetimeRandom {
                    min: 3.0,
                    max: 4.0,
                    exponent: 1.0,
                },
                ParticleInitializer::SizeRandom {
                    min: 10.0,
                    max: 20.0,
                    exponent: 1.0,
                },
                ParticleInitializer::AlphaRandom {
                    min: 0.8,
                    max: 1.0,
                    exponent: 1.0,
                },
                ParticleInitializer::ColorRandom {
                    min: Vec3::new(0.2, 0.4, 0.8),
                    max: Vec3::new(0.9, 0.9, 1.0),
                    exponent: 1.0,
                },
                ParticleInitializer::TurbulentVelocityRandom {
                    speedmin: 20.0,
                    speedmax: 40.0,
                    scale: 1.0,
                    timescale: 1.0,
                    offset: 0.0,
                    phasemax: 1.0,
                    forward: Vec3::Y,
                    up: Vec3::Z,
                },
                ParticleInitializer::AngularVelocityRandom {
                    min: Vec3::new(0.0, 0.0, -1.0),
                    max: Vec3::new(0.0, 0.0, 1.0),
                },
            ],
            operators: vec![
                ParticleOperator::Turbulence {
                    scale: 0.01,
                    timescale: 1.0,
                    speedmin: 50.0,
                    speedmax: 100.0,
                    phasemin: 0.0,
                    phasemax: 1.0,
                    mask: Vec3::new(1.0, 1.0, 0.0),
                },
                ParticleOperator::Vortex {
                    axis: Vec3::Z,
                    offset: Vec3::ZERO,
                    controlpoint: 0,
                    distancemin: 0.0,
                    distancemax: 500.0,
                    speedmin: 50.0,
                    speedmax: 150.0,
                    ring_radius: 80.0,
                    ring_width: 10.0,
                    ring_pull_force: 40.0,
                    flags: VORTEX_FLAG_INFINITE_AXIS
                        | VORTEX_FLAG_MAINTAIN_DISTANCE
                        | VORTEX_FLAG_RING_SHAPE,
                },
                ParticleOperator::ControlPointAttract {
                    controlpoint: 0,
                    origin: Vec3::ZERO,
                    scale: 25.0,
                    threshold: 300.0,
                },
                ParticleOperator::Movement {
                    drag: 0.5,
                    gravity: Vec3::new(0.0, -20.0, 0.0),
                },
                ParticleOperator::AngularMovement {
                    drag: 0.2,
                    force: Vec3::new(0.0, 0.0, 0.5),
                },
                ParticleOperator::OscillatePosition {
                    frequencymin: 1.0,
                    frequencymax: 2.0,
                    scalemin: 2.0,
                    scalemax: 5.0,
                    phasemin: 0.0,
                    phasemax: 6.28,
                    mask: Vec3::new(1.0, 1.0, 0.0),
                },
                ParticleOperator::OscillateAlpha {
                    frequencymin: 1.0,
                    frequencymax: 2.0,
                    scalemin: 0.5,
                    scalemax: 1.0,
                    phasemin: 0.0,
                    phasemax: 6.28,
                },
                ParticleOperator::OscillateSize {
                    frequencymin: 1.0,
                    frequencymax: 2.0,
                    scalemin: 0.8,
                    scalemax: 1.2,
                    phasemin: 0.0,
                    phasemax: 6.28,
                },
                ParticleOperator::AlphaFade {
                    fadeintime: 0.1,
                    fadeouttime: 0.8,
                },
                ParticleOperator::SizeChange {
                    starttime: 0.0,
                    endtime: 1.0,
                    startvalue: 1.0,
                    endvalue: 0.5,
                },
                ParticleOperator::ColorChange {
                    starttime: 0.0,
                    endtime: 1.0,
                    startvalue: Vec3::ONE,
                    endvalue: Vec3::new(1.0, 0.5, 0.2),
                },
                ParticleOperator::CollisionPlane {
                    bounce: 0.8,
                    distance: -200.0,
                    plane: Vec3::Y,
                    behavior: "bounce".into(),
                },
            ],
            renderers: vec![ParticleRenderer::RopeTrail {
                length: 1.0,
                subdivision: 2,
            }],
            ..Default::default()
        };

        let mut sys = ParticleSystem::from_def(def, 256);
        assert!(sys.has_trail_history());
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        for i in 0..20 {
            sys.update(1.0 / 30.0, Vec2::new(i as f32 * 5.0, 10.0), 0.5);
            assert_system_finite(&sys, "ropetrail_all_ops");
        }
        sys.build_geometry(None, &mut verts, &mut indices);
        assert_geometry_valid(&verts, &indices, "ropetrail_all_ops");
        assert!(!verts.is_empty());
        assert!(!indices.is_empty());

        // Verify NaN inputs are safely rejected/sanitized.
        sys.update(f32::NAN, Vec2::splat(f32::INFINITY), f32::NAN);
        assert_system_finite(&sys, "nan_guard");
    }

    #[test]
    fn test_rope_and_spritetrail_renderers() {
        let mut rope_def = ParticleDef {
            maxcount: 10,
            emitters: vec![ParticleEmitter::BoxRandom(BoxRandomEmitter {
                instantaneous: 6,
                rate: 0.0,
                distancemax: Vec3::new(100.0, 100.0, 0.0),
                ..Default::default()
            })],
            initializers: vec![
                ParticleInitializer::LifetimeRandom {
                    min: 5.0,
                    max: 5.0,
                    exponent: 1.0,
                },
                ParticleInitializer::SizeRandom {
                    min: 12.0,
                    max: 12.0,
                    exponent: 1.0,
                },
                ParticleInitializer::VelocityRandom {
                    min: Vec3::new(50.0, -50.0, 0.0),
                    max: Vec3::new(100.0, 50.0, 0.0),
                },
            ],
            operators: vec![ParticleOperator::Movement {
                drag: 0.0,
                gravity: Vec3::ZERO,
            }],
            renderers: vec![ParticleRenderer::Rope { subdivision: 3 }],
            ..Default::default()
        };

        let mut rope_sys = ParticleSystem::from_def(rope_def.clone(), 128);
        assert!(!rope_sys.has_trail_history());
        rope_sys.update(1.0 / 30.0, Vec2::ZERO, 0.0);
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        rope_sys.build_geometry(None, &mut verts, &mut indices);
        assert_geometry_valid(&verts, &indices, "rope");
        // 6 nodes with subdivision 3 => (6-1)*3 + 1 = 16 samples => 32 verts, 15 quads => 90 indices
        assert_eq!(verts.len(), 32);
        assert_eq!(indices.len(), 90);

        rope_def.renderers = vec![ParticleRenderer::SpriteTrail {
            length: 0.1,
            minlength: 5.0,
            maxlength: 80.0,
        }];
        let mut st_sys = ParticleSystem::from_def(rope_def, 128);
        assert!(!st_sys.has_trail_history());
        st_sys.update(1.0 / 30.0, Vec2::ZERO, 0.0);
        st_sys.build_geometry(None, &mut verts, &mut indices);
        assert_geometry_valid(&verts, &indices, "spritetrail");
        assert_eq!(verts.len(), 24);
        assert_eq!(indices.len(), 36);
    }
}
