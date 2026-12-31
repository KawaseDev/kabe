pub mod material;
pub mod mdl;
pub mod particle;
pub mod scene;
pub mod tex;

pub use material::{EffectBind, EffectData, EffectFbo, EffectPass, MaterialData, MaterialPass, ModelData};
pub use mdl::{
    Bone, BoneTrs, ClipMode, MdlFile, MdlSubmesh, PuppetAttachment, PuppetClip, PuppetClipMask,
    PuppetPart, PuppetVertex,
    VFLAG_BLEND_INDICES, VFLAG_BLEND_WEIGHTS, VFLAG_NORMAL, VFLAG_POS, VFLAG_POS_VEC4,
    VFLAG_TANGENT, VFLAG_TEXCOORD_VEC4, VFLAG_UV,
};
pub use particle::{
    AudioResponse, Change, ChildKind, CollisionBehavior, InheritValue, OperatorBlend, OperatorKind,
    Oscillation, ParticleChild, ParticleControlPoint, ParticleDef, ParticleEmitter,
    ParticleInitializer, ParticleOperator, ParticleRenderer, PeriodicEmission, RemapInput,
    RemapOperation, RemapOutput, RemapTransform, RemapValue, SpriteOrientation,
};
pub use scene::{
    AnimationLayer, BezierHandle, DynamicVal, FromWeValue, ImageObject, LightObject, ObjectEffect,
    ObjectEffectPassOverride, ObjectKind, OrthogonalProjection, ParticleInstanceOverride,
    ParticleObject, SceneCamera, SceneData, SceneGeneral, SceneObject, ScriptBinding, ShaderValue,
    SoundObject, TextObject, TimelineAnim, TimelineKeyframe, UserBinding, parse_scene_object,
};
pub use tex::{SpriteFrame, TexFile, TexFlags, TexFormat, TexLayout, TexMipmap, TexPayload};

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::{Path, PathBuf};
    use wpe_core::{PkgArchive, UserPropValue, UserProperties, default_workshop_dir};

    fn collect_workshop_files(
        workshop_dir: &Path,
        predicate: impl Fn(&str) -> bool,
    ) -> Vec<(String, Vec<u8>)> {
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
                                if predicate(&name)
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
                        if predicate(&rel)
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

    #[test]
    fn test_dynamic_val_resolution() {
        let mut props = UserProperties::default();
        props
            .values
            .insert("show_fx".into(), UserPropValue::Bool(false));
        props.values.insert("mode".into(), UserPropValue::Int(2));
        props
            .values
            .insert("tint".into(), UserPropValue::Color(glam::Vec3::new(0.2, 0.4, 0.8)));

        let v_bool = DynamicVal::<bool>::parse_json(
            Some(&serde_json::json!({"user": "show_fx", "value": true})),
            true,
        );
        assert!(!v_bool.resolve(&props));

        let v_cond_true = DynamicVal::<bool>::parse_json(
            Some(&serde_json::json!({"user": {"name": "mode", "condition": "2"}, "value": false})),
            false,
        );
        assert!(v_cond_true.resolve(&props));

        let v_cond_false = DynamicVal::<bool>::parse_json(
            Some(&serde_json::json!({"user": {"name": "mode", "condition": "1"}, "value": true})),
            true,
        );
        assert!(!v_cond_false.resolve(&props));

        let v_color = DynamicVal::<glam::Vec3>::parse_json(
            Some(&serde_json::json!({"user": "tint", "value": "1 1 1"})),
            glam::Vec3::ONE,
        );
        assert_eq!(v_color.resolve(&props), glam::Vec3::new(0.2, 0.4, 0.8));

        let v_script = DynamicVal::<String>::parse_json(
            Some(&serde_json::json!({
                "value": "00:00",
                "script": "export function update() { return '12:34'; }",
                "scriptproperties": {"use24h": true}
            })),
            String::new(),
        );
        assert!(v_script.is_scripted());
        assert_eq!(v_script.resolve(&props), "00:00");
        assert_eq!(
            v_script.script.as_ref().unwrap().properties.get("use24h"),
            Some(&serde_json::json!(true))
        );
    }

    #[test]
    fn test_timeline_animation_sampling() {
        let props = UserProperties::default();

        // "single" mode (clamped at length, e.g., Nemvira Doll 5s intro fade)
        let v_single = DynamicVal::<f32>::parse_json(
            Some(&serde_json::json!({
                "value": 1.0,
                "animation": {
                    "c0": [
                        {"frame": 150, "value": 0.0},
                        {"frame": 0, "value": 1.0},
                        {"frame": 90, "value": 1.0}
                    ],
                    "options": {"fps": 30, "length": 150, "mode": "single"}
                }
            })),
            1.0,
        );
        assert!(v_single.has_animation());
        assert!((v_single.resolve_at(&props, 0.0) - 1.0).abs() < 1e-4);
        assert!((v_single.resolve_at(&props, 3.0) - 1.0).abs() < 1e-4);
        assert!((v_single.resolve_at(&props, 4.0) - 0.5).abs() < 1e-4);
        assert!((v_single.resolve_at(&props, 5.0) - 0.0).abs() < 1e-4);
        assert!((v_single.resolve_at(&props, 12.0) - 0.0).abs() < 1e-4);

        // "loop" mode
        let v_loop = DynamicVal::<f32>::parse_json(
            Some(&serde_json::json!({
                "animation": {
                    "c0": [{"frame": 0, "value": 0.0}, {"frame": 30, "value": 10.0}],
                    "options": {"fps": 30, "length": 30, "mode": "loop"}
                }
            })),
            0.0,
        );
        assert!((v_loop.resolve_at(&props, 0.5) - 5.0).abs() < 1e-4);
        assert!((v_loop.resolve_at(&props, 1.5) - 5.0).abs() < 1e-4);

        // "mirror" mode
        let v_mirror = DynamicVal::<f32>::parse_json(
            Some(&serde_json::json!({
                "animation": {
                    "c0": [{"frame": 0, "value": 0.0}, {"frame": 30, "value": 10.0}],
                    "options": {"fps": 30, "length": 30, "mode": "mirror"}
                }
            })),
            0.0,
        );
        assert!((v_mirror.resolve_at(&props, 0.5) - 5.0).abs() < 1e-4);
        assert!((v_mirror.resolve_at(&props, 1.0) - 10.0).abs() < 1e-4);
        assert!((v_mirror.resolve_at(&props, 1.25) - 7.5).abs() < 1e-4);
        assert!((v_mirror.resolve_at(&props, 2.0) - 0.0).abs() < 1e-4);

        // Multi-channel Vec2 + Vec3 + relative offset + ShaderValue
        let v_vec3_rel = DynamicVal::<glam::Vec3>::parse_json(
            Some(&serde_json::json!({
                "value": "100 200 0",
                "animation": {
                    "relative": true,
                    "c0": [{"frame": 0, "value": 10}, {"frame": 60, "value": 30}],
                    "c1": [{"frame": 0, "value": -20}, {"frame": 60, "value": 20}],
                    "c2": [{"frame": 0, "value": 0}, {"frame": 60, "value": 0}],
                    "options": {"fps": 60, "length": 60, "mode": "single"}
                }
            })),
            glam::Vec3::ZERO,
        );
        let p_mid = v_vec3_rel.resolve_at(&props, 0.5);
        assert!((p_mid - glam::Vec3::new(120.0, 200.0, 0.0)).length() < 1e-3);

        let v_sv = DynamicVal::<ShaderValue>::parse_json(
            Some(&serde_json::json!({
                "value": "1 1",
                "animation": {
                    "c0": [{"frame": 0, "value": 1.0}, {"frame": 30, "value": 0.0}],
                    "c1": [{"frame": 0, "value": 2.0}, {"frame": 30, "value": 0.0}],
                    "options": {"fps": 30, "length": 30, "mode": "single"}
                }
            })),
            ShaderValue::Float(0.0),
        );
        assert_eq!(
            v_sv.resolve_at(&props, 0.5),
            ShaderValue::Vec2(glam::Vec2::new(0.5, 1.0))
        );

        // Cubic Bezier tangent handles + wraploop
        let v_bezier = DynamicVal::<f32>::parse_json(
            Some(&serde_json::json!({
                "value": 0.0,
                "animation": {
                    "c0": [
                        { "frame": 0, "value": 0.0, "front": { "enabled": true, "x": 10.0, "y": 8.0 } },
                        { "frame": 30, "value": 10.0, "back": { "enabled": true, "x": -10.0, "y": 0.0 } }
                    ],
                    "options": { "fps": 30, "length": 60, "mode": "loop", "wraploop": true }
                }
            })),
            0.0,
        );
        let anim = v_bezier.animation.as_ref().unwrap();
        assert!(anim.wrap_loop);
        let b_mid = v_bezier.resolve_at(&props, 0.5);
        assert!(b_mid > 5.0 && b_mid < 10.0, "expected ease-out Bezier > 5.0, got {b_mid}");
        let b_wrap = v_bezier.resolve_at(&props, 1.5); // frame 45 wraps 30 -> 60 back to 0
        assert!((b_wrap - 5.0).abs() < 1e-3, "expected wraploop midpoint 5.0, got {b_wrap}");
    }

    #[test]
    fn test_scene_extended_fields() {
        let scene_json = r#"{
            // JSONC comment
            "general": {
                "orthogonalprojection": null,
            },
            "objects": [
                {
                    "id": 1,
                    "name": "QuadLayer",
                    "shape": "quad",
                    "sprite": true,
                    "camerarelative": true,
                },
                {
                    "id": 2,
                    "name": "SunLight",
                    "light": "point",
                    "color": "1 0.8 0.5",
                    "intensity": 2.5,
                    "radius": 250,
                    "castshadow": true,
                    "origin": "10 20 30",
                    "angles": "0 1 0",
                },
                {
                    "id": 3,
                    "name": "TitleText",
                    "text": "Hello",
                    "limitrows": true,
                    "maxrows": 2,
                    "limituseellipsis": true,
                },
            ],
        }"#;
        let scene = SceneData::parse_str(scene_json).expect("JSONC scene must parse");
        assert!(scene.general.is_3d_perspective);
        assert_eq!(scene.lights.len(), 1);
        assert!(scene.lights[0].cast_shadow);
        assert_eq!(scene.lights[0].light, "point");
        match &scene.objects[0].kind {
            ObjectKind::Image(img) => {
                assert_eq!(img.shape.as_deref(), Some("quad"));
                assert!(img.sprite);
                assert!(img.camera_relative);
            }
            other => panic!("expected Image for quad/sprite, got {other:?}"),
        }
        match &scene.objects[2].kind {
            ObjectKind::Text(txt) => {
                assert!(txt.limit_rows);
                assert_eq!(txt.max_rows, 2);
                assert!(txt.limit_use_ellipsis);
            }
            other => panic!("expected Text, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_all_workshop_mdl_files() {
        let workshop = default_workshop_dir();
        if !workshop.is_dir() {
            return;
        }
        let mdls = collect_workshop_files(&workshop, |name| {
            name.to_ascii_lowercase().ends_with(".mdl")
        });
        if mdls.is_empty() {
            return;
        }

        let mut total_verts = 0usize;
        let mut total_indices = 0usize;
        let mut total_bones = 0usize;
        let mut total_clips = 0usize;
        let mut total_attachments = 0usize;
        let mut failures = Vec::new();

        for (name, bytes) in &mdls {
            match MdlFile::parse(bytes) {
                Ok(mdl) => {
                    assert!(!mdl.vertices.is_empty(), "{name}: 0 vertices");
                    assert!(!mdl.indices.is_empty(), "{name}: 0 indices");
                    assert_eq!(mdl.indices.len() % 3, 0, "{name}: indices not multiple of 3");
                    let vcount = mdl.vertices.len() as u16;
                    for &idx in &mdl.indices {
                        assert!(idx < vcount, "{name}: index {idx} >= vertex count {vcount}");
                    }
                    // Verify 1-zayac extra constraints track count
                    if name.contains("1-zayac") {
                        assert_eq!(mdl.bones.len(), 13);
                        assert_eq!(mdl.num_extra_constraints, 2);
                        assert_eq!(mdl.clips.len(), 1);
                        assert_eq!(mdl.clips[0].tracks.len(), 15);
                    }
                    // Verify skinning evaluation works cleanly and produces finite matrices
                    if !mdl.bones.is_empty() {
                        let layers: Vec<(i32, f32, f32, f32)> = mdl
                            .clips
                            .iter()
                            .take(2)
                            .map(|c| (c.id as i32, 1.0, 1.0, 0.0))
                            .collect();
                        let mats = mdl.evaluate_skin_matrices(&layers, 0.5);
                        assert_eq!(mats.len(), mdl.bones.len());
                        for m in &mats {
                            assert!(m.is_finite(), "{name}: non-finite skin matrix");
                        }
                    }
                    total_verts += mdl.vertices.len();
                    total_indices += mdl.indices.len();
                    total_bones += mdl.bones.len();
                    total_clips += mdl.clips.len();
                    total_attachments += mdl.attachments.len();
                }
                Err(e) => failures.push(format!("{name}: {e:#}")),
            }
        }

        assert!(
            failures.is_empty(),
            "MDL parse failures ({}/{}):\n{}",
            failures.len(),
            mdls.len(),
            failures.join("\n")
        );
        eprintln!(
            "MDL OK: {}/{} files | verts={total_verts} indices={total_indices} bones={total_bones} clips={total_clips} attachments={total_attachments}",
            mdls.len(),
            mdls.len()
        );
    }

    #[test]
    fn test_parse_all_workshop_tex_files() {
        let workshop = default_workshop_dir();
        if !workshop.is_dir() {
            return;
        }
        let texs = collect_workshop_files(&workshop, |name| {
            name.to_ascii_lowercase().ends_with(".tex")
        });
        if texs.is_empty() {
            return;
        }

        let mut video_count = 0usize;
        let mut rgba_count = 0usize;
        let mut raw_count = 0usize;
        let mut gif_count = 0usize;
        let mut failures = Vec::new();

        for (name, bytes) in &texs {
            match TexFile::parse(bytes) {
                Ok(tex) => {
                    match &tex.payload {
                        TexPayload::VideoMp4(mp4) => {
                            assert!(!mp4.is_empty(), "{name}: empty video mp4");
                            video_count += 1;
                        }
                        TexPayload::Rgba8 { width, height, data } => {
                            assert_eq!(
                                data.len(),
                                (*width as usize) * (*height as usize) * 4,
                                "{name}: invalid RGBA8 byte size"
                            );
                            rgba_count += 1;
                        }
                        TexPayload::Raw { mipmaps, .. } => {
                            assert!(!mipmaps.is_empty(), "{name}: 0 raw mipmaps");
                            assert!(!mipmaps[0].data.is_empty(), "{name}: empty mip0");
                            raw_count += 1;
                        }
                    }
                    if tex.is_gif() {
                        gif_count += 1;
                    }
                }
                Err(e) => failures.push(format!("{name}: {e:#}")),
            }
        }

        assert!(
            failures.is_empty(),
            "TEX parse failures ({}/{}):\n{}",
            failures.len(),
            texs.len(),
            failures.join("\n")
        );
        eprintln!(
            "TEX OK: {}/{} files | video={video_count} rgba8={rgba_count} raw={raw_count} gif={gif_count}",
            texs.len(),
            texs.len()
        );
    }

    #[test]
    fn test_parse_all_workshop_scene_material_effect_particle_jsons() {
        let workshop = default_workshop_dir();
        if !workshop.is_dir() {
            return;
        }

        let scenes = collect_workshop_files(&workshop, |name| {
            let nl = name.to_ascii_lowercase();
            nl == "scene.json" || nl.ends_with("/scene.json")
        });
        assert!(
            scenes.len() >= 46,
            "expected >=46 workshop scene.json files, found {}",
            scenes.len()
        );

        let mut scene_failures = Vec::new();
        let mut total_objects = 0usize;
        for (name, bytes) in &scenes {
            match SceneData::parse_bytes(bytes) {
                Ok(scene) => {
                    total_objects += scene.objects.len();
                }
                Err(e) => scene_failures.push(format!("{name}: {e:#}")),
            }
        }
        assert!(
            scene_failures.is_empty(),
            "scene.json failures:\n{}",
            scene_failures.join("\n")
        );

        let particles = collect_workshop_files(&workshop, |name| {
            let nl = name.to_ascii_lowercase();
            nl.starts_with("particles/") && nl.ends_with(".json")
        });
        let mut prt_failures = Vec::new();
        for (name, bytes) in &particles {
            if let Err(e) = ParticleDef::parse_bytes(bytes) {
                prt_failures.push(format!("{name}: {e:#}"));
            }
        }
        assert!(
            prt_failures.is_empty(),
            "particle JSON failures:\n{}",
            prt_failures.join("\n")
        );

        let materials = collect_workshop_files(&workshop, |name| {
            let nl = name.to_ascii_lowercase();
            nl.starts_with("materials/") && nl.ends_with(".json")
        });
        let mut mat_failures = Vec::new();
        for (name, bytes) in &materials {
            if let Err(e) = MaterialData::parse_bytes(bytes) {
                mat_failures.push(format!("{name}: {e:#}"));
            }
        }
        assert!(
            mat_failures.is_empty(),
            "material JSON failures:\n{}",
            mat_failures.join("\n")
        );

        let effects = collect_workshop_files(&workshop, |name| {
            let nl = name.to_ascii_lowercase();
            nl.starts_with("effects/") && nl.ends_with("effect.json")
        });
        let mut eff_failures = Vec::new();
        for (name, bytes) in &effects {
            if let Err(e) = EffectData::parse_bytes(bytes) {
                eff_failures.push(format!("{name}: {e:#}"));
            }
        }
        assert!(
            eff_failures.is_empty(),
            "effect JSON failures:\n{}",
            eff_failures.join("\n")
        );

        eprintln!(
            "JSON OK: scenes={} (objects={total_objects}) | particles={} | materials={} | effects={}",
            scenes.len(),
            particles.len(),
            materials.len(),
            effects.len()
        );
    }
}
