use std::sync::Arc;

use glam::{Affine3A, Vec2, Vec3};
use wpe_formats::ParticleDef;

use crate::{InstanceOverride, ParticleSystem, ParticleTemplate, RopeScratch, UpdateContext};

const SILENCE: [f32; 16] = [0.0; 16];

fn template(def: &str, slot: usize, children: &[&str]) -> Arc<ParticleTemplate> {
    let def = ParticleDef::parse_str(def).unwrap();
    let children = def
        .children
        .clone()
        .into_iter()
        .zip(children)
        .enumerate()
        .map(|(i, (spec, child))| (spec, template(child, slot + i + 1, &[])))
        .collect();
    Arc::new(ParticleTemplate { def, slot, children })
}

fn system(def: &str, children: &[&str], ov: InstanceOverride) -> ParticleSystem {
    ParticleSystem::new(template(def, 0, children), ov, 1.0, 10_000, 7)
}

fn run(sys: &mut ParticleSystem, seconds: f32, frame: Affine3A) {
    let ctx = UpdateContext {
        dt: 0.05,
        pointer: Vec2::ZERO,
        scene_size: Vec2::new(1920.0, 1080.0),
        audio_left: &SILENCE,
        audio_right: &SILENCE,
    };
    for _ in 0..(seconds / 0.05).round() as usize {
        sys.update(&ctx, frame);
    }
}

const STILL: &str = r#"{"maxcount":500,"emitter":[{"name":"sphererandom","rate":100,"distancemin":300,"distancemax":500}],
    "initializer":[{"name":"lifetimerandom","min":100,"max":100},{"name":"sizerandom","min":40,"max":40}],
    "operator":[{"name":"movement"}]}"#;

#[test]
fn sphere_emitter_fills_the_ring_evenly() {
    let mut sys = system(STILL, &[], InstanceOverride::default());
    run(&mut sys, 5.0, Affine3A::IDENTITY);
    let radii: Vec<f32> = sys.particles.iter().map(|p| p.pos.length()).collect();
    assert_eq!(radii.len(), 500);
    assert!(radii.iter().all(|r| (299.9..=500.1).contains(r)));
    assert!(sys.particles.iter().all(|p| p.pos.z == 0.0));
    // half of the area lies outside of this radius
    let half = ((300.0f32.powi(2) + 500.0f32.powi(2)) * 0.5).sqrt();
    let outside = radii.iter().filter(|r| **r > half).count();
    assert!((200..300).contains(&outside), "{outside}");
}

#[test]
fn count_scales_rate_and_limit() {
    let ov = InstanceOverride { count: 2.0, ..Default::default() };
    let mut sys = system(STILL, &[], ov);
    run(&mut sys, 1.0, Affine3A::IDENTITY);
    assert!((195..=200).contains(&sys.active_count()));
    run(&mut sys, 10.0, Affine3A::IDENTITY);
    assert_eq!(sys.active_count(), 1000);
}

#[test]
fn sprites_are_half_as_wide_as_their_size() {
    let mut sys = system(STILL, &[], InstanceOverride::default());
    run(&mut sys, 0.5, Affine3A::IDENTITY);
    let mut out = Vec::new();
    sys.collect(0, 0, &mut RopeScratch::default(), &mut out);
    assert_eq!(out.len(), sys.active_count());
    assert!(out.iter().all(|i| i.a[3] == 20.0));
}

#[test]
fn attraction_matches_the_reference_recording() {
    let def = r#"{"emitter":[{"name":"sphererandom","rate":0,"instantaneous":1,"distancemin":400,"distancemax":400}],
        "initializer":[{"name":"lifetimerandom","min":9,"max":9}],
        "operator":[{"name":"movement"},{"name":"controlpointattract","scale":2000,"threshold":1000}]}"#;
    let mut sys = system(def, &[], InstanceOverride::default());
    run(&mut sys, 0.05, Affine3A::IDENTITY);
    let before = sys.particles[0].vel.length();
    run(&mut sys, 0.05, Affine3A::IDENTITY);
    let accel = (sys.particles[0].vel.length() - before) / 0.05;
    assert!((accel - 0.616 * 2000.0 * 0.6).abs() < 10.0, "{accel}");
}

#[test]
fn worldspace_particles_stay_when_the_layer_moves() {
    let def = STILL.replacen('{', r#"{"flags":1,"#, 1);
    let mut sys = system(&def, &[], InstanceOverride::default());
    run(&mut sys, 0.5, Affine3A::IDENTITY);
    let before = sys.particles[0].pos;
    run(&mut sys, 0.05, Affine3A::from_translation(Vec3::new(700.0, 0.0, 0.0)));
    assert_eq!(sys.particles[0].pos, before);
    assert!(sys.particles.last().unwrap().pos.x > 150.0);
}

#[test]
fn death_event_starts_a_child_where_the_parent_died() {
    let parent = r#"{"emitter":[{"name":"sphererandom","rate":0,"instantaneous":1,"distancemin":100,"distancemax":100}],
        "initializer":[{"name":"lifetimerandom","min":0.5,"max":0.5}],
        "children":[{"name":"hit","type":"eventdeath"}]}"#;
    let child = r#"{"emitter":[{"name":"sphererandom","rate":0,"instantaneous":8,"distancemax":0}],
        "initializer":[{"name":"lifetimerandom","min":1,"max":1}]}"#;
    let mut sys = system(parent, &[child], InstanceOverride::default());
    run(&mut sys, 0.4, Affine3A::IDENTITY);
    assert_eq!(sys.active_count(), 1);
    run(&mut sys, 0.3, Affine3A::IDENTITY);
    assert_eq!(sys.active_count(), 8);
    let mut out = Vec::new();
    sys.collect(1, 0, &mut RopeScratch::default(), &mut out);
    assert_eq!(out.len(), 8);
    let at = Vec3::new(out[0].a[0], out[0].a[1], out[0].a[2]);
    assert!((at.length() - 100.0).abs() < 0.1);
    run(&mut sys, 2.0, Affine3A::IDENTITY);
    assert_eq!(sys.active_count(), 0);
}

#[test]
fn rope_connects_particles_in_spawn_order() {
    let def = r#"{"emitter":[{"name":"sphererandom","rate":20,"distancemax":100}],
        "initializer":[{"name":"lifetimerandom","min":0.3,"max":2}],
        "renderer":[{"name":"rope","subdivision":3}]}"#;
    let mut sys = system(def, &[], InstanceOverride::default());
    run(&mut sys, 3.0, Affine3A::IDENTITY);
    assert!(sys.particles.windows(2).all(|w| w[0].id < w[1].id));
    let mut out = Vec::new();
    sys.collect(0, 0, &mut RopeScratch::default(), &mut out);
    assert_eq!(out.len(), (sys.active_count() - 1) * 4 + 1);
    assert_eq!(out.last().unwrap().b[3], 0.0);
}

/// Every operator, initializer and renderer WE ships an example for keeps finite values.
#[test]
fn shipped_examples_stay_finite() {
    let dir = wpe_core::default_assets_dir().join("scenes/particleelementpreviews");
    let Ok(entries) = std::fs::read_dir(&dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path().join("particles/new_particle_system.json");
        let Ok(text) = std::fs::read_to_string(&path) else { continue };
        let mut def = ParticleDef::parse_str(&text).unwrap();
        def.children.clear();
        let renderers = def.renderers.len();
        let template = Arc::new(ParticleTemplate { def, slot: 0, children: Vec::new() });
        let mut sys = ParticleSystem::new(template, InstanceOverride::default(), 1.0, 10_000, 3);
        run(&mut sys, 3.0, Affine3A::from_scale(Vec3::new(0.3, 0.3, 1.0)));
        let mut out = Vec::new();
        for r in 0..renderers {
            sys.collect(0, r, &mut RopeScratch::default(), &mut out);
        }
        assert!(
            out.iter().all(|i| i.a.iter().chain(&i.b).all(|v| v.is_finite())),
            "{}",
            path.display()
        );
    }
}

#[test]
fn fast_sine_is_close() {
    for i in -4000..4000 {
        let x = i as f32 * 0.01;
        assert!((crate::operators::fast_sin(x) - x.sin()).abs() < 0.0012, "{x}");
    }
}
