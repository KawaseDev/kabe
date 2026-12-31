//! Glue between SceneScript state and the renderer: initial values, property timelines, layers made by scripts,
//! cursor hit tests and everything else a script can change on a running scene.

use wpe_core::AssetResolver;
use wpe_formats::{FromWeValue, TimelineAnim, parse_scene_object};
use wpe_script::{
    LayerDirtyFlags, ScriptAttachment, ScriptClip, ScriptLayerKind, ScriptTimeline, TimelineKey, TimelineMode,
};

use super::*;
use crate::text::{HAlign, TextStyle, VAlign};

/// What loading another layer needs after the scene itself is loaded.
pub(super) struct LayerLoader {
    pub project: ProjectInfo,
    pub resolver: AssetResolver,
    pub effect_index: EffectAssetIndex,
    pub disk_cache: ShaderDiskCache,
    pub fallback_quad: Rc<GlProgram>,
}

fn clip_mode_name(mode: wpe_formats::ClipMode) -> &'static str {
    match mode {
        wpe_formats::ClipMode::Loop => "loop",
        wpe_formats::ClipMode::Mirror => "mirror",
        wpe_formats::ClipMode::Single => "single",
    }
}

/// Fill in what scripts can read of a layer besides its transform.
pub(super) fn init_layer_state(
    sl: &mut ScriptLayerState,
    obj: &SceneObject,
    payload: &LayerPayload,
    props: &UserProperties,
) {
    sl.kind = match &obj.kind {
        ObjectKind::Image(_) => ScriptLayerKind::Image,
        ObjectKind::Text(_) => ScriptLayerKind::Text,
        ObjectKind::Particle(_) => ScriptLayerKind::Particle,
        ObjectKind::Sound(_) => ScriptLayerKind::Sound,
        ObjectKind::Group => ScriptLayerKind::Group,
    };
    let mut set = |name: &str, value: ScriptValue| {
        sl.props.insert(name.to_string(), value);
    };
    set("solid", ScriptValue::Bool(obj.solid));
    match &obj.kind {
        ObjectKind::Image(i) => {
            set("brightness", ScriptValue::Float(i.brightness.resolve(props)));
            set("alignment", ScriptValue::String(i.alignment.clone()));
            set("copybackground", ScriptValue::Bool(i.copy_background));
            set("perspective", ScriptValue::Bool(i.perspective));
        }
        ObjectKind::Text(t) => {
            set("brightness", ScriptValue::Float(t.brightness.resolve(props)));
            set("font", ScriptValue::String(t.font.clone()));
            set("pointsize", ScriptValue::Float(t.pointsize.resolve(props)));
            set("padding", ScriptValue::Vec2(t.padding_xy));
            set("spacing", ScriptValue::Vec2(t.spacing));
            set("limitwidth", ScriptValue::Bool(t.limit_width));
            set("maxwidth", ScriptValue::Float(t.max_width.resolve(props)));
            set("limitrows", ScriptValue::Bool(t.limit_rows));
            set("maxrows", ScriptValue::Int(i64::from(t.max_rows)));
            set("limituseellipsis", ScriptValue::Bool(t.limit_use_ellipsis));
            set("blockalign", ScriptValue::Bool(t.block_align));
            set("opaquebackground", ScriptValue::Bool(t.opaque_background));
            set("backgroundcolor", ScriptValue::Vec3(t.background_color));
            set("backgroundbrightness", ScriptValue::Float(t.background_brightness));
        }
        ObjectKind::Sound(s) => {
            let plays = obj.visible.resolve(props) && !s.start_silent;
            set("playback", ScriptValue::String(if plays { "play" } else { "stop" }.into()));
            set("volume", ScriptValue::Float(s.volume.resolve(props)));
            set("playbackmode", ScriptValue::String(s.playback_mode.clone()));
            set("mintime", ScriptValue::Float(s.min_time));
            set("maxtime", ScriptValue::Float(s.max_time));
        }
        ObjectKind::Particle(p) => {
            set("playback", ScriptValue::String("play".into()));
            let ov = &p.instance_override;
            for (name, value) in [
                ("alpha", &ov.alpha),
                ("size", &ov.size),
                ("speed", &ov.speed),
                ("rate", &ov.rate),
                ("lifetime", &ov.lifetime),
                ("count", &ov.count),
            ] {
                if let Some(v) = value {
                    sl.particle_overrides.insert(name.into(), ScriptValue::Float(v.resolve(props)));
                }
            }
            if let Some(c) = &ov.colorn {
                sl.particle_overrides.insert("colorn".into(), ScriptValue::Vec3(c.resolve(props)));
            }
        }
        ObjectKind::Group => {}
    }

    if let LayerPayload::Image(ImageLayerRuntime { puppet: Some(puppet), .. }) = payload {
        sl.bone_parents = puppet.mdl.bones.iter().map(|b| b.parent).collect();
        sl.clips = puppet
            .mdl
            .clips
            .iter()
            .map(|c| ScriptClip {
                id: i64::from(c.id),
                name: c.name.clone(),
                frame_count: c.length.max(1) as f32,
                fps: c.fps.max(1.0),
                loop_mode: clip_mode_name(c.mode).to_string(),
            })
            .collect();
        sl.attachments = puppet
            .mdl
            .attachments
            .iter()
            .map(|a| ScriptAttachment { name: a.name.clone(), bone: usize::from(a.bone_index), local: a.local_mat })
            .collect();
    }
    sl.timelines = collect_timelines(obj);
}

/// One [`ScriptTimeline`] per animated property, with group children pointing at their owner.
fn collect_timelines(obj: &SceneObject) -> Vec<ScriptTimeline> {
    struct Found {
        timelines: Vec<ScriptTimeline>,
        parents: Vec<Option<String>>,
    }
    impl Found {
        fn add(&mut self, effect: Option<(usize, usize)>, property: &str, anim: Option<&TimelineAnim>) {
            let Some(a) = anim else {
                return;
            };
            let key = TimelineKey {
                effect: effect.map(|e| e.0),
                pass: effect.map_or(0, |e| e.1),
                property: property.to_string(),
            };
            let mut t =
                ScriptTimeline::new(key, a.name.clone(), a.fps, a.length, TimelineMode::parse(&a.mode), a.start_paused);
            t.owner = self.timelines.len();
            self.timelines.push(t);
            self.parents.push(a.parent.clone());
        }
        fn effects(&mut self, effects: &[ObjectEffect]) {
            for (ei, e) in effects.iter().enumerate() {
                for (pi, p) in e.passes.iter().enumerate() {
                    for (name, v) in &p.constant_shader_values {
                        self.add(Some((ei, pi)), name, v.animation.as_ref());
                    }
                }
            }
        }
    }

    let mut f = Found { timelines: Vec::new(), parents: Vec::new() };
    f.add(None, "origin", obj.origin.animation.as_ref());
    f.add(None, "scale", obj.scale.animation.as_ref());
    f.add(None, "angles", obj.angles.animation.as_ref());
    f.add(None, "parallaxDepth", obj.parallax_depth.animation.as_ref());
    match &obj.kind {
        ObjectKind::Image(i) => {
            f.add(None, "alpha", i.alpha.animation.as_ref());
            f.add(None, "color", i.color.animation.as_ref());
            f.add(None, "brightness", i.brightness.animation.as_ref());
            f.effects(&i.effects);
        }
        ObjectKind::Text(t) => {
            f.add(None, "alpha", t.alpha.animation.as_ref());
            f.add(None, "color", t.color.animation.as_ref());
            f.add(None, "brightness", t.brightness.animation.as_ref());
            f.add(None, "pointsize", t.pointsize.animation.as_ref());
            f.add(None, "maxwidth", t.max_width.animation.as_ref());
            f.effects(&t.effects);
        }
        ObjectKind::Sound(s) => f.add(None, "volume", s.volume.animation.as_ref()),
        ObjectKind::Particle(p) => {
            let ov = &p.instance_override;
            for (name, value) in particle_floats(ov) {
                f.add(None, name, value.and_then(|v| v.animation.as_ref()));
            }
            f.add(None, "colorn", ov.colorn.as_ref().and_then(|v| v.animation.as_ref()));
        }
        ObjectKind::Group => {}
    }

    let Found { mut timelines, parents } = f;
    for (i, parent) in parents.iter().enumerate() {
        let Some(name) = parent else {
            continue;
        };
        let same_effect = timelines[i].key.effect;
        let owner = timelines
            .iter()
            .position(|t| t.key.effect == same_effect && &t.key.property == name)
            .or_else(|| timelines.iter().position(|t| &t.key.property == name));
        if let Some(owner) = owner {
            timelines[i].owner = owner;
        }
    }
    timelines
}

fn particle_floats(ov: &wpe_formats::ParticleInstanceOverride) -> [(&'static str, Option<&DynamicVal<f32>>); 6] {
    [
        ("alpha", ov.alpha.as_ref()),
        ("count", ov.count.as_ref()),
        ("lifetime", ov.lifetime.as_ref()),
        ("rate", ov.rate.as_ref()),
        ("size", ov.size.as_ref()),
        ("speed", ov.speed.as_ref()),
    ]
}

pub(super) fn shader_value_to_script_value(v: &ShaderValue) -> ScriptValue {
    match *v {
        ShaderValue::Float(f) => ScriptValue::Float(f),
        ShaderValue::Int(i) => ScriptValue::Int(i64::from(i)),
        ShaderValue::Vec2(v) => ScriptValue::Vec2(v),
        ShaderValue::Vec3(v) => ScriptValue::Vec3(v),
        ShaderValue::Vec4(v) => ScriptValue::Vec4(v),
    }
}

/// Write the value a property has at `seconds` on its timeline into the script state.
fn sample_timeline(sl: &mut ScriptLayerState, obj: &SceneObject, key: &TimelineKey, props: &UserProperties, seconds: f32) {
    if let Some(effect) = key.effect {
        let effects = match &obj.kind {
            ObjectKind::Image(i) => &i.effects,
            ObjectKind::Text(t) => &t.effects,
            _ => return,
        };
        let value = effects
            .get(effect)
            .and_then(|e| e.passes.get(key.pass))
            .and_then(|p| p.constant_shader_values.get(&key.property));
        if let (Some(v), Some(e)) = (value, sl.effects.get_mut(effect)) {
            let v = shader_value_to_script_value(&v.resolve_at(props, seconds));
            e.uniforms.insert(key.property.clone(), v);
            sl.dirty.insert(LayerDirtyFlags::EFFECTS);
        }
        return;
    }
    match key.property.as_str() {
        "origin" => sl.origin = obj.origin.resolve_at(props, seconds),
        "scale" => sl.scale = obj.scale.resolve_at(props, seconds),
        "angles" => sl.angles = obj.angles.resolve_at(props, seconds),
        "parallaxDepth" => sl.parallax_depth = obj.parallax_depth.resolve_at(props, seconds),
        name => match &obj.kind {
            ObjectKind::Image(i) => match name {
                "alpha" => {
                    sl.alpha = i.alpha.resolve_at(props, seconds);
                    sl.dirty.insert(LayerDirtyFlags::ALPHA);
                }
                "color" => {
                    sl.color = i.color.resolve_at(props, seconds);
                    sl.dirty.insert(LayerDirtyFlags::COLOR);
                }
                "brightness" => sl.set_prop(name, ScriptValue::Float(i.brightness.resolve_at(props, seconds))),
                _ => {}
            },
            ObjectKind::Text(t) => match name {
                "alpha" => {
                    sl.alpha = t.alpha.resolve_at(props, seconds);
                    sl.dirty.insert(LayerDirtyFlags::ALPHA);
                }
                "color" => {
                    sl.color = t.color.resolve_at(props, seconds);
                    sl.dirty.insert(LayerDirtyFlags::COLOR);
                }
                "brightness" => sl.set_prop(name, ScriptValue::Float(t.brightness.resolve_at(props, seconds))),
                "pointsize" => sl.set_prop(name, ScriptValue::Float(t.pointsize.resolve_at(props, seconds))),
                "maxwidth" => sl.set_prop(name, ScriptValue::Float(t.max_width.resolve_at(props, seconds))),
                _ => {}
            },
            ObjectKind::Sound(s) => sl.set_prop(name, ScriptValue::Float(s.volume.resolve_at(props, seconds))),
            ObjectKind::Particle(p) => {
                let ov = &p.instance_override;
                let value = if name == "colorn" {
                    ov.colorn.as_ref().map(|v| ScriptValue::Vec3(v.resolve_at(props, seconds)))
                } else {
                    let found = particle_floats(ov).into_iter().find(|(n, _)| *n == name);
                    found.and_then(|(_, v)| v).map(|v| ScriptValue::Float(v.resolve_at(props, seconds)))
                };
                if let Some(v) = value {
                    sl.particle_overrides.insert(name.to_string(), v);
                }
            }
            ObjectKind::Group => {}
        },
    }
}

fn prop_f32(sl: &ScriptLayerState, name: &str) -> f32 {
    sl.props.get(name).map_or(0.0, ScriptValue::as_f32)
}

fn prop_bool(sl: &ScriptLayerState, name: &str) -> bool {
    sl.props.get(name).is_some_and(ScriptValue::as_bool)
}

/// First rasterization of a text layer, so scripts see its size in `init`.
pub(super) fn init_text(gl: &glow::Context, t: &mut TextLayerRuntime, sl: &mut ScriptLayerState) {
    t.style = text_style(sl, !t.effects.is_empty());
    t.renderer.update(gl, &sl.text, &t.style, sl.scale.truncate());
    sl.size = t.renderer.size;
}

fn text_style(sl: &ScriptLayerState, has_effects: bool) -> TextStyle {
    let vec2 = |name: &str| sl.props.get(name).map_or(Vec2::ZERO, ScriptValue::as_vec2);
    let background = prop_bool(sl, "opaquebackground").then(|| {
        let color = sl.props.get("backgroundcolor").map_or(Vec3::ZERO, ScriptValue::as_vec3);
        color * prop_f32(sl, "backgroundbrightness")
    });
    TextStyle {
        pointsize: prop_f32(sl, "pointsize").clamp(1.0, 512.0),
        halign: HAlign::parse(&sl.horizontal_align),
        valign: VAlign::parse(&sl.vertical_align),
        // the border only exists to give effects and the background room
        padding: if has_effects || background.is_some() { vec2("padding").max(Vec2::ZERO) } else { Vec2::ZERO },
        spacing: vec2("spacing"),
        max_width: prop_bool(sl, "limitwidth").then(|| prop_f32(sl, "maxwidth")).filter(|w| *w > 0.0),
        max_rows: if prop_bool(sl, "limitrows") { prop_f32(sl, "maxrows").max(0.0) as u32 } else { 0 },
        ellipsis: prop_bool(sl, "limituseellipsis"),
        justify: prop_bool(sl, "blockalign"),
        background,
    }
}

/// Center of a text quad relative to the layer origin. Padding grows the box around the text without moving it.
pub(super) fn text_quad_offset(sl_halign: &str, sl_valign: &str, inner: Vec2) -> Vec3 {
    let x = match HAlign::parse(sl_halign) {
        HAlign::Left => inner.x * 0.5,
        HAlign::Center => 0.0,
        HAlign::Right => -inner.x * 0.5,
    };
    let y = match VAlign::parse(sl_valign) {
        VAlign::Top => -inner.y * 0.5,
        VAlign::Center => 0.0,
        VAlign::Bottom => inner.y * 0.5,
    };
    Vec3::new(x, y, 0.0)
}

/// Scripted properties that have no target of their own.
pub(super) fn register_property_scripts(
    engine: &mut ScriptEngine,
    idx: usize,
    obj: &SceneObject,
    props: &UserProperties,
    check_source: &mut impl FnMut(&str),
) {
    let mut add = |property: &str, value: &DynamicVal<f32>| {
        if let Some(sb) = &value.script {
            check_source(&sb.source);
            engine.register_script(
                ScriptTarget::LayerProp { layer_idx: idx, property: property.to_string() },
                &sb.source,
                &sb.properties,
                ScriptValue::Float(value.resolve(props)),
            );
        }
    };
    match &obj.kind {
        ObjectKind::Image(i) => add("brightness", &i.brightness),
        ObjectKind::Text(t) => {
            add("brightness", &t.brightness);
            add("pointsize", &t.pointsize);
            add("maxwidth", &t.max_width);
        }
        ObjectKind::Sound(s) => add("volume", &s.volume),
        _ => {}
    }
}

/// Camera and `general` values under the names scripts use for them.
pub(super) fn scene_props(scene: &SceneData, props: &UserProperties) -> AHashMap<String, ScriptValue> {
    let g = &scene.general;
    let float = |v: &DynamicVal<f32>| ScriptValue::Float(v.resolve(props));
    let color = |v: &DynamicVal<Vec3>| ScriptValue::Vec3(v.resolve(props));
    let flag = |v: &DynamicVal<bool>| ScriptValue::Bool(v.resolve(props));
    [
        ("eye", ScriptValue::Vec3(scene.camera.eye)),
        ("center", ScriptValue::Vec3(scene.camera.center)),
        ("up", ScriptValue::Vec3(scene.camera.up)),
        ("zoom", float(&g.zoom)),
        ("fov", ScriptValue::Float(g.fov)),
        ("nearz", ScriptValue::Float(g.nearz)),
        ("farz", ScriptValue::Float(g.farz)),
        ("clearcolor", color(&g.clear_color)),
        ("clearenabled", ScriptValue::Bool(g.clear_enabled)),
        ("ambientcolor", color(&g.ambient_color)),
        ("skylightcolor", color(&g.skylight_color)),
        ("bloom", flag(&g.bloom)),
        ("bloomstrength", float(&g.bloom_strength)),
        ("bloomthreshold", float(&g.bloom_threshold)),
        ("bloomtint", color(&g.bloom_tint)),
        ("cameraparallax", flag(&g.camera_parallax)),
        ("cameraparallaxamount", float(&g.camera_parallax_amount)),
        ("cameraparallaxdelay", float(&g.camera_parallax_delay)),
        ("cameraparallaxmouseinfluence", float(&g.camera_parallax_mouse_influence)),
        ("camerashake", flag(&g.camera_shake)),
        ("camerashakeamplitude", float(&g.camera_shake_amplitude)),
        ("camerashakeroughness", float(&g.camera_shake_roughness)),
        ("camerashakespeed", float(&g.camera_shake_speed)),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect()
}

impl SceneRenderer {
    /// Bring animated properties to the frame their timeline is at. Runs before the scripts, so `update(value)`
    /// gets the animated value and what it returns wins.
    pub(super) fn apply_timelines(&mut self) {
        let mut st = self.script_engine.state_mut();
        for (sl, obj) in st.layers.iter_mut().zip(&self.scene.objects) {
            for i in 0..sl.timelines.len() {
                let t = &mut sl.timelines[i];
                if !std::mem::take(&mut t.moved) {
                    continue;
                }
                let seconds = t.frame / t.fps;
                let key = t.key.clone();
                sample_timeline(sl, obj, &key, &self.user_props, seconds);
            }
        }
    }

    /// Carry out what the scripts of this frame changed beyond transforms and effect values.
    pub(super) fn apply_script_changes(&mut self) {
        self.load_created_layers();
        self.apply_scene_props();

        let mut hierarchy_changed = false;
        let mut st = self.script_engine.state_mut();
        for (idx, sl) in st.layers.iter_mut().enumerate() {
            if sl.dirty.contains(LayerDirtyFlags::PARENT) {
                hierarchy_changed = true;
                self.layers[idx].parent_idx = sl.parent_index;
                self.layers[idx].attachment = None;
            }
            let props = sl.dirty.contains(LayerDirtyFlags::PROPS);
            if !props && !sl.dirty.contains(LayerDirtyFlags::TEXT) {
                continue;
            }
            let layer = &mut self.layers[idx];
            match &mut layer.payload {
                LayerPayload::Image(i) => {
                    i.brightness_default = prop_f32(sl, "brightness");
                    i.copy_background = prop_bool(sl, "copybackground");
                    if let Some(a) = sl.props.get("alignment") {
                        i.alignment = a.as_string();
                    }
                }
                LayerPayload::Text(t) => {
                    t.brightness_default = prop_f32(sl, "brightness");
                    let font = sl.props.get("font").map(ScriptValue::as_string).unwrap_or_default();
                    if font != t.font
                        && let Ok(renderer) = TextRenderer::new(&self.gl, &self.loader.resolver, &font)
                    {
                        t.renderer.destroy(&self.gl);
                        t.renderer = renderer;
                        t.font = font;
                    }
                    t.style = text_style(sl, !t.effects.is_empty());
                    let scale = layer.world_mat.to_scale_rotation_translation().0.truncate();
                    if t.renderer.update(&self.gl, &sl.text, &t.style, scale) {
                        if let Some(old) = t.baked_fbo.take() {
                            self.fbo_pool.release(old);
                        }
                        sl.size = t.renderer.size;
                    }
                }
                LayerPayload::Group if sl.kind == ScriptLayerKind::Sound && props => {
                    if let Some(p) = &mut self.sound_player {
                        p.set_layer_volume(idx, prop_f32(sl, "volume"));
                        match sl.props.get("playback") {
                            Some(ScriptValue::String(s)) if s == "play" => p.play_layer(idx),
                            Some(ScriptValue::String(s)) if s == "pause" => p.pause_layer(idx),
                            _ => p.stop_layer(idx),
                        }
                    }
                }
                _ => {}
            }
            self.motion.touch();
        }

        // a single shot sound ends on its own
        if let Some(p) = self.sound_player.as_ref().filter(|p| p.is_output_active()) {
            for idx in p.stopped_layers() {
                if let Some(sl) = st.layers.get_mut(idx) {
                    sl.props.insert("playback".into(), ScriptValue::String("stop".into()));
                }
            }
        }
        drop(st);
        if hierarchy_changed {
            self.topo_order = build_topo_order(&self.layers);
        }
    }

    /// Scripts store positions while something is dragged, so writes are collected for a few seconds.
    pub(super) fn save_script_storage(&mut self) {
        let mut st = self.script_engine.state_mut();
        if !st.local_storage_dirty || (self.runtime_sec - self.storage_saved_at).abs() < 5.0 {
            return;
        }
        st.local_storage_dirty = false;
        self.storage_saved_at = self.runtime_sec;
        script_storage::save(&self.loader.project.id, &st.local_storage);
    }

    fn apply_scene_props(&mut self) {
        let changed = {
            let mut st = self.script_engine.state_mut();
            std::mem::take(&mut st.scene_props_dirty).then(|| st.scene_props.clone())
        };
        let Some(p) = changed else {
            return;
        };
        let float = |name: &str| p.get(name).map_or(0.0, ScriptValue::as_f32);
        let vec3 = |name: &str| p.get(name).map_or(Vec3::ZERO, ScriptValue::as_vec3);
        let flag = |name: &str| p.get(name).is_some_and(ScriptValue::as_bool);
        self.scene.camera.eye = vec3("eye");
        self.scene.camera.center = vec3("center");
        self.scene.camera.up = vec3("up");
        self.scene.general.zoom = DynamicVal::constant(float("zoom"));
        self.scene.general.fov = float("fov");
        self.scene.general.nearz = float("nearz");
        self.scene.general.farz = float("farz");
        self.scene.general.clear_enabled = flag("clearenabled");
        self.clear_color = vec3("clearcolor");
        self.bloom_enabled = !self.perf.disable_bloom && flag("bloom");
        self.bloom_strength = float("bloomstrength");
        self.bloom_threshold = float("bloomthreshold");
        self.bloom_tint = vec3("bloomtint");
        self.parallax_enabled = !self.opts.disable_parallax && flag("cameraparallax");
        self.parallax_amount = float("cameraparallaxamount");
        self.parallax_delay = float("cameraparallaxdelay");
        self.parallax_mouse_influence = float("cameraparallaxmouseinfluence");
        self.shake_enabled = flag("camerashake");
        self.shake_amplitude = float("camerashakeamplitude");
        self.shake_roughness = float("camerashakeroughness");
        self.shake_speed = float("camerashakespeed");
        self.motion.touch();
    }

    /// Load layers scripts created since the last frame and free the ones they destroyed.
    fn load_created_layers(&mut self) {
        while self.layers.len() < self.script_engine.state().layers.len() {
            let idx = self.layers.len();
            let mut sl = self.script_engine.state().layers[idx].clone();
            let mut fields = match sl.create_config.take() {
                Some(JsonValue::Object(fields)) => fields,
                _ => Default::default(),
            };
            for value in fields.values_mut() {
                if let JsonValue::String(path) = value
                    && let Some(copied) = workshop_asset(&self.loader.resolver, path, &sl.workshop_id)
                {
                    *path = copied;
                }
            }
            let obj = parse_scene_object(&fields);
            sl.create_config = Some(JsonValue::Object(fields));
            let props = &self.loader.project.properties;
            let mut shader_errors = 0;
            let mut uses_audio = false;
            let payload = match &obj.kind {
                ObjectKind::Image(img) => LayerPayload::Image(load_image_layer(
                    &self.gl,
                    &self.loader.project,
                    &self.loader.resolver,
                    &self.loader.effect_index,
                    &self.loader.disk_cache,
                    &mut self.tex_store,
                    &mut self.program_cache,
                    &self.loader.fallback_quad,
                    img,
                    self.ortho_w,
                    self.ortho_h,
                    self.opts.prefer_vaapi,
                    &mut shader_errors,
                    &mut uses_audio,
                )),
                ObjectKind::Text(t) => match load_text_layer(
                    &self.gl,
                    &self.loader.project,
                    &self.loader.resolver,
                    &self.loader.effect_index,
                    &self.loader.disk_cache,
                    &mut self.tex_store,
                    &mut self.program_cache,
                    &self.loader.fallback_quad,
                    t,
                    self.opts.prefer_vaapi,
                    &mut shader_errors,
                    &mut uses_audio,
                ) {
                    Ok(t) => LayerPayload::Text(t),
                    Err(e) => {
                        warn!(error = %e, "could not load text layer made by a script");
                        LayerPayload::Group
                    }
                },
                ObjectKind::Particle(p) if !self.opts.disable_particles => {
                    let loader = particles::ParticleLoader {
                        gl: &self.gl,
                        resolver: &self.loader.resolver,
                        props,
                        perf: &self.perf,
                        effect_index: &self.loader.effect_index,
                        disk_cache: &self.loader.disk_cache,
                        tex_store: &mut self.tex_store,
                        program_cache: &mut self.program_cache,
                        prefer_vaapi: self.opts.prefer_vaapi,
                        shader_errors: &mut shader_errors,
                        uses_audio: &mut uses_audio,
                    };
                    LayerPayload::Particle(loader.load(p))
                }
                _ => LayerPayload::Group,
            };

            // values a script set right after creating the layer win over the loaded defaults
            let set_by_script = std::mem::take(&mut sl.props);
            init_layer_state(&mut sl, &obj, &payload, props);
            sl.props.extend(set_by_script);
            match &payload {
                LayerPayload::Image(i) => {
                    if sl.size == Vec2::ZERO {
                        sl.size = i.size;
                    }
                    sl.effects = effect_states(&i.effects);
                }
                LayerPayload::Text(t) => sl.effects = effect_states(&t.effects),
                _ => {}
            }
            // rasterizes text and applies alignment and brightness below
            sl.dirty.insert(LayerDirtyFlags::PROPS);
            self.stats.shader_errors += shader_errors;
            self.stats.total_layers += 1;
            let layer = RuntimeLayer {
                parent_idx: sl.parent_index,
                attachment: obj.attachment.clone(),
                payload,
                world_mat: Mat4::IDENTITY,
                effective_visible: sl.visible,
            };
            self.motion.add_layer(&layer);
            self.layers.push(layer);
            self.scene.objects.push(obj);
            self.script_engine.state_mut().layers[idx] = sl;
            self.active_tex_mask.resize(self.tex_store.len(), false);
            self.topo_order = build_topo_order(&self.layers);
        }

        let st = self.script_engine.state();
        for (idx, sl) in st.layers.iter().enumerate() {
            if sl.destroyed && !matches!(self.layers[idx].payload, LayerPayload::Group) {
                let mut payload = std::mem::replace(&mut self.layers[idx].payload, LayerPayload::Group);
                payload.destroy(&self.gl);
            }
        }
    }

    /// Send a cursor event to the scripts of the layers it hits.
    pub(super) fn dispatch_layer_cursor_event(&mut self, kind: CursorEventKind, world_pos: Vec2) {
        for idx in self.script_engine.cursor_layers() {
            let was_inside = self.cursor_inside.contains(&idx);
            let was_pressed = self.cursor_pressed.contains(&idx);
            let inside = kind != CursorEventKind::Leave && self.layer_contains(idx, world_pos);
            let local = self.layers[idx].world_mat.inverse().transform_point3(world_pos.extend(0.0));
            let mut send = |hook: &str| self.script_engine.dispatch_cursor_event(hook, Some(idx), world_pos, local);

            if inside && !was_inside {
                self.cursor_inside.insert(idx);
                send("cursorEnter");
            }
            match kind {
                CursorEventKind::Down if inside => {
                    self.cursor_pressed.insert(idx);
                    send("cursorDown");
                }
                CursorEventKind::Move if inside || was_pressed => send("cursorMove"),
                CursorEventKind::Up if inside || was_pressed => {
                    send("cursorUp");
                    if inside && was_pressed {
                        send("cursorClick");
                    }
                    self.cursor_pressed.remove(&idx);
                }
                _ => {}
            }
            if !inside && was_inside {
                self.cursor_inside.remove(&idx);
                send("cursorLeave");
            }
        }
    }

    fn layer_contains(&self, idx: usize, world_pos: Vec2) -> bool {
        let layer = &self.layers[idx];
        let st = self.script_engine.state();
        let sl = &st.layers[idx];
        if !layer.effective_visible || !prop_bool(sl, "solid") {
            return false;
        }
        let quad = match &layer.payload {
            LayerPayload::Image(i) => {
                build_quad_model_matrix(layer.world_mat, sl.size, &i.alignment, i.fullscreen, self.ortho_w, self.ortho_h)
            }
            LayerPayload::Text(t) => {
                layer.world_mat
                    * Mat4::from_translation(text_quad_offset(&sl.horizontal_align, &sl.vertical_align, t.renderer.inner))
                    * Mat4::from_scale(sl.size.max(Vec2::ONE).extend(1.0))
            }
            _ => return false,
        };
        let (center, _) = self.camera_view();
        let shifted = Mat4::from_translation(self.parallax_shift(idx, center)) * quad;
        let p = shifted.inverse().transform_point3(world_pos.extend(0.0));
        p.x.abs() <= 0.5 && p.y.abs() <= 0.5
    }
}

/// Assets copied along with a script keep their old name in it: `models/bar.json` is stored as
/// `models/workshop/<id>/bar.json`.
fn workshop_asset(resolver: &AssetResolver, path: &str, workshop_id: &str) -> Option<String> {
    let (folder, rest) = path.split_once('/')?;
    if workshop_id.is_empty() || resolver.exists(path) {
        return None;
    }
    let copied = format!("{folder}/workshop/{workshop_id}/{rest}");
    resolver.exists(&copied).then_some(copied)
}

pub(super) fn effect_states(effects: &[CompiledEffect]) -> Vec<ScriptEffectState> {
    effects
        .iter()
        .map(|e| ScriptEffectState {
            name: e.name.clone(),
            visible: e.visible_default,
            pass_count: e.passes.len(),
            uniforms: AHashMap::new(),
        })
        .collect()
}

/// scene.json objects by id, for scripts that ask for the initial configuration of a layer.
pub(super) fn initial_configs(scene_json: &[u8]) -> AHashMap<i64, JsonValue> {
    let text = String::from_utf8_lossy(scene_json);
    let Ok(mut root) = serde_json::from_str::<JsonValue>(&wpe_core::sanitize_jsonc(&text)) else {
        return AHashMap::new();
    };
    let objects = root.get_mut("objects").and_then(|o| o.as_array_mut()).map(std::mem::take).unwrap_or_default();
    objects
        .into_iter()
        .map(|o| (o.get("id").map_or(0, |id| i64::from(i32::from_json_value(id, 0))), o))
        .collect()
}
