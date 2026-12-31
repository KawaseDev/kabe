use std::path::Path;

use glam::{Mat4, Vec2, Vec3};
use serde_json::Value as JsonValue;
use wpe_core::{
    AssetResolver, UserProperties, default_assets_dir, default_workshop_dir, parse_vec2,
    parse_vec3, strip_bom,
};
use wpe_script::{
    ScriptAnimLayerState, ScriptEffectState, ScriptEngine, ScriptLayerKind, ScriptLayerState, ScriptSceneState,
    ScriptTarget, ScriptTexAnimState, ScriptValue,
};

/// Build a `ScriptSceneState` and extract all scripts from a Wallpaper Engine `scene.json`
/// and `project.json`.
/// One frame with every audio band at `level`.
fn frame_at(engine: &mut ScriptEngine, dt: f32, runtime: f32, cursor: Vec2, level: f32) {
    engine.begin_frame(dt, runtime, cursor);
    engine.run_scripts([
        (&[level; 16], &[level; 16]),
        (&[level; 32], &[level; 32]),
        (&[level; 64], &[level; 64]),
    ]);
}

fn frame(engine: &mut ScriptEngine, dt: f32, runtime: f32, cursor: Vec2) {
    frame_at(engine, dt, runtime, cursor, 0.0);
}

fn load_workshop_scene(
    workshop_id: &str,
) -> Option<(
    ScriptSceneState,
    Vec<(
        ScriptTarget,
        String,
        serde_json::Map<String, JsonValue>,
        ScriptValue,
    )>,
)> {
    let wdir = default_workshop_dir().join(workshop_id);
    if !wdir.is_dir() {
        return None;
    }

    let resolver = AssetResolver::new(wdir.clone(), None, default_assets_dir()).ok()?;
    let scene_bytes = resolver.read_bytes("scene.json").ok()?;
    let scene_str = std::str::from_utf8(&scene_bytes).ok()?;
    let scene_json: JsonValue = serde_json::from_str(strip_bom(scene_str)).ok()?;

    let mut state = ScriptSceneState::default();

    // Load project.json user properties if present.
    let proj_path = wdir.join("project.json");
    if let Ok(proj_str) = std::fs::read_to_string(&proj_path) {
        if let Ok(proj_json) = serde_json::from_str::<JsonValue>(strip_bom(&proj_str)) {
            let user_props = UserProperties::from_project_json(&proj_json);
            state.set_user_properties(&user_props);
        }
    }

    // Canvas / ortho size.
    if let Some(ortho) = scene_json.get("general").and_then(|g| g.get("orthogonalprojection")) {
        let w = ortho.get("width").and_then(|v| v.as_f64()).unwrap_or(1920.0) as f32;
        let h = ortho.get("height").and_then(|v| v.as_f64()).unwrap_or(1080.0) as f32;
        state.canvas_size = Vec2::new(w, h);
    }

    let objects = scene_json
        .get("objects")
        .and_then(|o| o.as_array())
        .cloned()
        .unwrap_or_default();

    // First pass: map object ID -> layer index for parent resolution.
    let mut id_to_idx = ahash::AHashMap::new();
    for (idx, obj) in objects.iter().enumerate() {
        if let Some(id) = obj.get("id").and_then(|v| v.as_i64()) {
            id_to_idx.insert(id, idx);
        }
    }

    let mut extracted = Vec::new();

    for (idx, obj) in objects.iter().enumerate() {
        let mut layer = ScriptLayerState::default();
        layer.id = obj.get("id").and_then(|v| v.as_i64()).unwrap_or(idx as i64);
        layer.name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        layer.sort_order = idx as i32;

        if let Some(parent_id) = obj.get("parent").and_then(|v| v.as_i64()) {
            layer.parent_index = id_to_idx.get(&parent_id).copied();
        }

        layer.kind = if obj.get("text").is_some_and(|t| !t.is_null()) {
            ScriptLayerKind::Text
        } else if obj.get("particle").is_some_and(|t| !t.is_null()) {
            ScriptLayerKind::Particle
        } else {
            ScriptLayerKind::Image
        };
        // the scene file does not say which textures are videos
        layer.video = Some(Default::default());
        layer.visible = extract_bool_prop(obj.get("visible"), true);
        layer.alpha = extract_f32_prop(obj.get("alpha"), 1.0);
        layer.origin = extract_vec3_prop(obj.get("origin"), Vec3::ZERO);
        layer.scale = extract_vec3_prop(obj.get("scale"), Vec3::ONE);
        layer.angles = extract_vec3_prop(obj.get("angles"), Vec3::ZERO);
        layer.size = extract_vec2_prop(obj.get("size"), Vec2::ZERO);
        layer.color = extract_vec3_prop(obj.get("color"), Vec3::ONE);
        layer.parallax_depth = extract_vec2_prop(obj.get("parallaxDepth"), Vec2::ONE);
        layer.text = extract_string_prop(obj.get("text"), "");
        layer.horizontal_align = obj
            .get("horizontalalign")
            .and_then(|v| v.as_str())
            .unwrap_or("center")
            .to_string();
        layer.vertical_align = obj
            .get("verticalalign")
            .and_then(|v| v.as_str())
            .unwrap_or("center")
            .to_string();
        layer.transform_matrix = Mat4::from_translation(layer.origin);

        // Layer-level scripted properties.
        collect_script(
            obj.get("visible"),
            ScriptTarget::LayerVisible(idx),
            ScriptValue::Bool(layer.visible),
            &mut extracted,
        );
        collect_script(
            obj.get("origin"),
            ScriptTarget::LayerOrigin(idx),
            ScriptValue::Vec3(layer.origin),
            &mut extracted,
        );
        collect_script(
            obj.get("scale"),
            ScriptTarget::LayerScale(idx),
            ScriptValue::Vec3(layer.scale),
            &mut extracted,
        );
        collect_script(
            obj.get("angles"),
            ScriptTarget::LayerAngles(idx),
            ScriptValue::Vec3(layer.angles),
            &mut extracted,
        );
        collect_script(
            obj.get("alpha"),
            ScriptTarget::LayerAlpha(idx),
            ScriptValue::Float(layer.alpha),
            &mut extracted,
        );
        collect_script(
            obj.get("color"),
            ScriptTarget::LayerColor(idx),
            ScriptValue::Vec3(layer.color),
            &mut extracted,
        );
        collect_script(
            obj.get("text"),
            ScriptTarget::LayerText(idx),
            ScriptValue::String(layer.text.clone()),
            &mut extracted,
        );
        collect_script(
            obj.get("parallaxDepth"),
            ScriptTarget::LayerParallaxDepth(idx),
            ScriptValue::Vec2(layer.parallax_depth),
            &mut extracted,
        );

        // Effects & shader uniforms.
        if let Some(effects) = obj.get("effects").and_then(|e| e.as_array()) {
            for (eff_idx, eff) in effects.iter().enumerate() {
                let mut eff_state = ScriptEffectState {
                    name: eff
                        .get("name")
                        .and_then(|n| n.as_str())
                        .unwrap_or("")
                        .to_string(),
                    visible: extract_bool_prop(eff.get("visible"), true),
                    pass_count: 1,
                    uniforms: Default::default(),
                };
                collect_script(
                    eff.get("visible"),
                    ScriptTarget::EffectVisible {
                        layer_idx: idx,
                        effect_idx: eff_idx,
                    },
                    ScriptValue::Bool(eff_state.visible),
                    &mut extracted,
                );
                if let Some(passes) = eff.get("passes").and_then(|p| p.as_array()) {
                    for (pass_idx, pass) in passes.iter().enumerate() {
                        if let Some(csv) = pass
                            .get("constantshadervalues")
                            .and_then(|c| c.as_object())
                        {
                            for (u_name, u_val) in csv {
                                let init_val = extract_any_prop(u_val);
                                eff_state.uniforms.insert(u_name.clone(), init_val.clone());
                                collect_script(
                                    Some(u_val),
                                    ScriptTarget::ShaderUniform {
                                        layer_idx: idx,
                                        effect_idx: eff_idx,
                                        pass_idx,
                                        uniform: u_name.clone(),
                                    },
                                    init_val,
                                    &mut extracted,
                                );
                            }
                        }
                    }
                }
                layer.effects.push(eff_state);
            }
        }

        // Puppet animation layers.
        if let Some(anims) = obj.get("animationlayers").and_then(|a| a.as_array()) {
            for (anim_idx, anim) in anims.iter().enumerate() {
                let mut a_state = ScriptAnimLayerState::default();
                a_state.id = anim.get("id").and_then(|v| v.as_i64()).unwrap_or(anim_idx as i64);
                a_state.name = anim
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                a_state.animation_id = anim
                    .get("animation")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                a_state.visible = extract_bool_prop(anim.get("visible"), true);
                a_state.rate = extract_f32_prop(anim.get("rate"), 1.0);
                a_state.blend = extract_f32_prop(anim.get("blend"), 1.0);
                a_state.frame_count = 60.0;
                a_state.fps = 30.0;
                a_state.playing = true;

                collect_script(
                    anim.get("visible"),
                    ScriptTarget::AnimLayerVisible {
                        layer_idx: idx,
                        anim_idx,
                    },
                    ScriptValue::Bool(a_state.visible),
                    &mut extracted,
                );
                collect_script(
                    anim.get("rate"),
                    ScriptTarget::AnimLayerRate {
                        layer_idx: idx,
                        anim_idx,
                    },
                    ScriptValue::Float(a_state.rate),
                    &mut extracted,
                );
                collect_script(
                    anim.get("blend"),
                    ScriptTarget::AnimLayerBlend {
                        layer_idx: idx,
                        anim_idx,
                    },
                    ScriptValue::Float(a_state.blend),
                    &mut extracted,
                );
                layer.anim_layers.push(a_state);
            }
        }

        // Particle instance overrides.
        if let Some(inst) = obj.get("instanceoverride").and_then(|i| i.as_object()) {
            for (prop_name, prop_val) in inst {
                let init_val = extract_any_prop(prop_val);
                layer
                    .particle_overrides
                    .insert(prop_name.clone(), init_val.clone());
                collect_script(
                    Some(prop_val),
                    ScriptTarget::ParticleOverride {
                        layer_idx: idx,
                        property: prop_name.clone(),
                    },
                    init_val,
                    &mut extracted,
                );
            }
        }

        state.layers.push(layer);
    }

    Some((state, extracted))
}

fn collect_script(
    field: Option<&JsonValue>,
    target: ScriptTarget,
    initial: ScriptValue,
    out: &mut Vec<(
        ScriptTarget,
        String,
        serde_json::Map<String, JsonValue>,
        ScriptValue,
    )>,
) {
    let Some(obj) = field.and_then(|v| v.as_object()) else {
        return;
    };
    let Some(script) = obj.get("script").and_then(|s| s.as_str()) else {
        return;
    };
    if script.trim().is_empty() {
        return;
    }
    let props = obj
        .get("scriptproperties")
        .and_then(|p| p.as_object())
        .cloned()
        .unwrap_or_default();
    out.push((target, script.to_string(), props, initial));
}

fn unwrap_value(v: Option<&JsonValue>) -> Option<&JsonValue> {
    let val = v?;
    if let Some(obj) = val.as_object() {
        obj.get("value")
    } else {
        Some(val)
    }
}

fn extract_bool_prop(v: Option<&JsonValue>, default: bool) -> bool {
    match unwrap_value(v) {
        Some(JsonValue::Bool(b)) => *b,
        Some(JsonValue::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(JsonValue::String(s)) => matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true"),
        _ => default,
    }
}

fn extract_f32_prop(v: Option<&JsonValue>, default: f32) -> f32 {
    match unwrap_value(v) {
        Some(JsonValue::Number(n)) => n.as_f64().unwrap_or(default as f64) as f32,
        Some(JsonValue::String(s)) => s.trim().parse().unwrap_or(default),
        Some(JsonValue::Bool(b)) => if *b { 1.0 } else { 0.0 },
        _ => default,
    }
}

fn extract_vec2_prop(v: Option<&JsonValue>, default: Vec2) -> Vec2 {
    match unwrap_value(v) {
        Some(JsonValue::String(s)) => parse_vec2(s, default),
        Some(JsonValue::Number(n)) => Vec2::splat(n.as_f64().unwrap_or(0.0) as f32),
        _ => default,
    }
}

fn extract_vec3_prop(v: Option<&JsonValue>, default: Vec3) -> Vec3 {
    match unwrap_value(v) {
        Some(JsonValue::String(s)) => parse_vec3(s, default),
        Some(JsonValue::Number(n)) => Vec3::splat(n.as_f64().unwrap_or(0.0) as f32),
        _ => default,
    }
}

fn extract_string_prop(v: Option<&JsonValue>, default: &str) -> String {
    match unwrap_value(v) {
        Some(JsonValue::String(s)) => s.clone(),
        Some(JsonValue::Number(n)) => n.to_string(),
        Some(JsonValue::Bool(b)) => b.to_string(),
        _ => default.to_string(),
    }
}

fn extract_any_prop(v: &JsonValue) -> ScriptValue {
    match unwrap_value(Some(v)) {
        Some(inner) => ScriptValue::from_json(inner),
        None => ScriptValue::Null,
    }
}

#[test]
fn core_runtime_features_and_error_isolation() {
    let mut state = ScriptSceneState::default();
    let mut layer = ScriptLayerState::default();
    layer.name = "Hero".to_string();
    layer.kind = ScriptLayerKind::Image;
    layer.origin = Vec3::new(10.0, 20.0, 0.0);
    layer.bone_names = vec!["root".into(), "head".into()];
    layer.bone_world_matrices = vec![
        Mat4::from_translation(Vec3::new(10.0, 20.0, 0.0)),
        Mat4::from_translation(Vec3::new(150.0, 300.0, 5.0)),
    ];
    layer.anim_layers.push(ScriptAnimLayerState {
        name: "idle".into(),
        frame: 0.0,
        frame_count: 10.0,
        fps: 60.0,
        playing: true,
        loop_mode: "single".into(),
        ..Default::default()
    });
    layer.tex_anim = Some(ScriptTexAnimState {
        frame_count: 8.0,
        fps: 30.0,
        ..Default::default()
    });
    state.layers.push(layer);
    state
        .user_properties
        .insert("speed".into(), ScriptValue::Float(2.5));

    let mut engine = ScriptEngine::new(Path::new("/nonexistent/assets"), state)
        .expect("engine with built-in fallback should initialize");

    // Script 0: throws in update — must be error-isolated and only logged once.
    engine.register_script(
        ScriptTarget::LayerAlpha(0),
        r#"
        export function update(v) {
            throw new Error("boom");
        }
        "#,
        &serde_json::Map::new(),
        ScriptValue::Float(1.0),
    );

    // Script 1: uses WEMath, bone transform, timer, localStorage Vec3 round-trip, audio buffers, anim ended callback.
    engine.register_script(
        ScriptTarget::LayerOrigin(0),
        r#"
        'use strict';
        import * as WEMath from 'WEMath';
        export var scriptProperties = createScriptProperties()
            .addSlider({ name: 'mult', label: 'Mult', value: 1.0 })
            .addColor({ name: 'tint', label: 'Tint', value: new Vec3(1, 1, 1) })
            .finish();
        const audio = engine.registerAudioBuffers(64);
        let timerFired = false;
        let animEnded = false;
        export function init(value) {
            shared.boneIdx = thisLayer.getBoneIndex('head');
            const headPos = thisLayer.getBoneTransform(shared.boneIdx).translation();
            localStorage.set('savedHead', headPos);
            const roundTripped = localStorage.get('savedHead');
            shared.headX = roundTripped.x;
            shared.headY = roundTripped.y;
            const cancel = engine.setTimeout(() => { timerFired = true; }, 30);
            void cancel;
            const anim = thisLayer.getAnimationLayer('idle');
            anim.addEndedCallback(() => { animEnded = true; });
            return value;
        }
        export function update(value) {
            shared.timerFired = timerFired;
            shared.animEnded = animEnded;
            shared.audioSum = audio.average.reduce((a, b) => a + b, 0);
            const dx = WEMath.mix(0, 10, 0.5) * scriptProperties.mult;
            return new Vec3(value.x + dx, value.y, value.z);
        }
        "#,
        &serde_json::json!({
            "mult": { "user": "speed", "value": 1.0 },
            "tint": "0.2 0.4 0.6"
        })
        .as_object()
        .unwrap()
        .clone(),
        ScriptValue::Vec3(Vec3::new(10.0, 20.0, 0.0)),
    );

    assert!(engine.has_dynamic_scripts());
    assert!(engine.is_layer_scripted(0));
    assert!(!engine.is_layer_scripted(99));

    engine.init_all();
    assert_eq!(engine.eval_to_string("shared.boneIdx").unwrap(), "1");
    assert_eq!(engine.eval_to_string("shared.headX").unwrap(), "150");
    assert_eq!(engine.eval_to_string("shared.headY").unwrap(), "300");

    for i in 0..12 {
        frame_at(&mut engine, 0.02, i as f32 * 0.02, Vec2::ZERO, 0.5);
    }

    // Throwing script error counted only ONCE across 12 frames!
    assert_eq!(engine.stats().update_errors, 1);
    assert_eq!(engine.eval_to_string("shared.timerFired").unwrap(), "true");
    assert_eq!(engine.eval_to_string("shared.animEnded").unwrap(), "true");
    let audio_sum: f64 = engine
        .eval_to_string("shared.audioSum")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        (audio_sum - 32.0).abs() < 0.01,
        "64-band resampled 0.5 audio should sum to 32.0, got {audio_sum}"
    );
    // Origin moved 12 frames * (5.0 * 2.5) = +150.0 -> 160.0
    assert!((engine.state().layers[0].origin.x - 160.0).abs() < 0.01);
}

#[test]
fn workshop_arona_3509578940() {
    let Some((state, scripts)) = load_workshop_scene("3509578940") else {
        eprintln!("skipping Arona test: workshop item 3509578940 not installed");
        return;
    };
    assert!(
        scripts.len() >= 100,
        "expected ~106 scripts in Arona, found {}",
        scripts.len()
    );

    let mut engine = ScriptEngine::new(&default_assets_dir(), state).expect("engine init");
    for (target, src, props, init_val) in scripts {
        engine.register_script(target, &src, &props, init_val);
    }

    engine.init_all();
    engine.apply_all_user_properties();

    for i in 0..5 {
        frame(&mut engine, 1.0 / 60.0,
            i as f32 / 60.0,
            Vec2::new(960.0, 540.0));
    }

    let stats = engine.stats();
    eprintln!("Arona 3509578940 stats: {stats:?}");
    assert_eq!(stats.compile_errors, 0, "Arona should have 0 compile errors");
    assert_eq!(stats.init_errors, 0, "Arona should have 0 init errors");
    assert_eq!(
        engine
            .eval_to_string("typeof shared.offsetedStartAni")
            .unwrap(),
        "function",
        "NSL shared.offsetedStartAni must be initialized"
    );
    assert_eq!(
        engine.eval_to_string("typeof shared.aniScheduler").unwrap(),
        "object",
        "NSL shared.aniScheduler must be initialized"
    );
}

#[test]
fn workshop_pixels_3122339805() {
    let Some((state, scripts)) = load_workshop_scene("3122339805") else {
        eprintln!("skipping Pixels test: workshop item 3122339805 not installed");
        return;
    };
    assert!(
        scripts.len() >= 40,
        "expected ~49 scripts in Pixels, found {}",
        scripts.len()
    );

    let mut engine = ScriptEngine::new(&default_assets_dir(), state).expect("engine init");
    for (target, src, props, init_val) in scripts {
        engine.register_script(target, &src, &props, init_val);
    }

    engine.init_all();
    engine.apply_all_user_properties();

    for i in 0..5 {
        frame(&mut engine, 1.0 / 60.0,
            i as f32 / 60.0,
            Vec2::new(960.0, 540.0));
    }

    let stats = engine.stats();
    eprintln!("Pixels 3122339805 stats: {stats:?}");
    assert_eq!(stats.compile_errors, 0, "Pixels should have 0 compile errors");
    assert_eq!(stats.init_errors, 0, "Pixels should have 0 init errors");
    assert_eq!(stats.update_errors, 0, "Pixels should have 0 update errors");

    // Verify clock/date text layers actually received live text updates.
    let updated_text_layers: Vec<String> = engine
        .state()
        .layers
        .iter()
        .filter(|l| l.dirty.contains(wpe_script::LayerDirtyFlags::TEXT) && !l.text.is_empty())
        .map(|l| format!("{}={:?}", l.name, l.text))
        .collect();
    eprintln!("Pixels updated text layers: {updated_text_layers:?}");
    assert!(
        !updated_text_layers.is_empty(),
        "Pixels clock/date scripts should update at least one text layer"
    );
}

#[test]
fn workshop_elaina_3470764447() {
    let Some((state, scripts)) = load_workshop_scene("3470764447") else {
        eprintln!("skipping Elaina test: workshop item 3470764447 not installed");
        return;
    };
    assert!(
        scripts.len() >= 40,
        "expected ~51 scripts in Elaina, found {}",
        scripts.len()
    );

    let mut engine = ScriptEngine::new(&default_assets_dir(), state).expect("engine init");
    for (target, src, props, init_val) in scripts {
        engine.register_script(target, &src, &props, init_val);
    }

    engine.init_all();
    engine.apply_all_user_properties();

    for i in 0..5 {
        frame(&mut engine, 1.0 / 60.0,
            i as f32 / 60.0,
            Vec2::new(960.0, 540.0));
    }

    let stats = engine.stats();
    eprintln!("Elaina 3470764447 stats: {stats:?}");
    assert_eq!(stats.compile_errors, 0, "Elaina should have 0 compile errors");
    assert_eq!(stats.init_errors, 0, "Elaina should have 0 init errors");
    assert_eq!(stats.update_errors, 0, "Elaina should have 0 update errors");
}

#[test]
fn workshop_all_scripted_scenes_smoke() {
    let workshop_dir = default_workshop_dir();
    if !workshop_dir.is_dir() {
        eprintln!("skipping all-scenes test: workshop dir not found");
        return;
    }

    let mut ids: Vec<String> = std::fs::read_dir(&workshop_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    ids.sort();

    let mut total_scenes = 0usize;
    let mut total_scripts = 0usize;
    let mut total_compile_err = 0usize;
    let mut total_init_err = 0usize;
    let mut total_update_err = 0usize;
    let mut total_apply_err = 0usize;


    for wid in ids {
        let Some((state, scripts)) = load_workshop_scene(&wid) else {
            continue;
        };
        if scripts.is_empty() {
            continue;
        }
        total_scenes += 1;
        total_scripts += scripts.len();

        let mut engine = ScriptEngine::new(&default_assets_dir(), state).expect("engine init");
        for (target, src, props, init_val) in scripts {
            engine.register_script(target, &src, &props, init_val);
        }
        engine.init_all();
        engine.apply_all_user_properties();
        for i in 0..5 {
            frame(&mut engine, 1.0 / 60.0,
                i as f32 / 60.0,
                Vec2::new(960.0, 540.0));
        }

        let s = engine.stats();
        total_compile_err += s.compile_errors;
        total_init_err += s.init_errors;
        total_update_err += s.update_errors;
        total_apply_err += s.apply_props_errors;

        if s.compile_errors + s.init_errors + s.update_errors + s.apply_props_errors > 0 {
            eprintln!("Scene {wid}: {s:?}");
        }
    }

    eprintln!(
        "ALL WORKSHOP SUMMARY: {total_scenes} scripted scenes, {total_scripts} scripts | \
         compile_err={total_compile_err}, init_err={total_init_err}, \
         update_err={total_update_err}, apply_err={total_apply_err}"
    );
    assert_eq!(total_compile_err, 0, "all workshop scripts must compile with 0 errors");
}
