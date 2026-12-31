//! Decides whether the next frame of a scene can look different from the last one, so a scene
//! that stands still costs nothing. Anything not known to stand still counts as moving.

use std::hash::{Hash, Hasher};

use ahash::{AHashMap, AHasher};

use super::*;

/// What the scene needs from the render loop, see [`SceneRenderer::motion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneMotion {
    /// Something runs on its own (time, scripts, particles, video, media, settling parallax) and
    /// the scene has to be ticked. When false only a new pointer position can change it.
    pub ticks: bool,
    /// The pointer position can change the picture.
    pub uses_pointer: bool,
    /// Counts the drawn frames, stays the same while no pixel changes.
    pub drawn_frames: u64,
}

const READS_TIME: u8 = 1;
const READS_POINTER: u8 = 2;
const READS_AUDIO: u8 = 4;

pub(super) struct MotionState {
    uses_pointer: bool,
    /// Which per frame inputs a linked program really uses, from its active uniforms.
    program_inputs: AHashMap<glow::Program, u8>,
    /// Scripts can add layers later.
    known_layers: usize,
    last_state: Option<u64>,
    redraws: u8,
    /// A layer samples what a later layer draws, so it shows a change one frame late.
    lags: bool,
    moving: bool,
    drawn_frames: u64,
    draw_always: bool,
}

impl MotionState {
    pub(super) fn new(
        layers: &[RuntimeLayer],
        captures: &AHashMap<usize, Vec<String>>,
        pointer_driven: bool,
    ) -> Self {
        let has_particles = layers.iter().any(|l| matches!(l.payload, LayerPayload::Particle(Some(_))));
        let mut program_inputs = AHashMap::new();
        learn_programs(&mut program_inputs, layers);
        let shader_pointer = program_inputs.values().any(|i| i & READS_POINTER != 0);
        Self {
            uses_pointer: pointer_driven || has_particles || shader_pointer,
            known_layers: layers.len(),
            program_inputs,
            last_state: None,
            redraws: 0,
            lags: captures
                .iter()
                .any(|(&source, names)| layers[..=source].iter().any(|l| samples_any(l, names))),
            moving: true,
            drawn_frames: 0,
            draw_always: false,
        }
    }
}

impl MotionState {
    /// A script changed something the state hash does not cover.
    pub(super) fn touch(&mut self) {
        self.last_state = None;
        self.redraws = self.redraws.max(1);
    }

    pub(super) fn add_layer(&mut self, layer: &RuntimeLayer) {
        for prog in layer_programs(layer) {
            self.program_inputs.entry(prog.program).or_insert_with(|| active_inputs(prog));
        }
    }
}

fn learn_programs(inputs: &mut AHashMap<glow::Program, u8>, layers: &[RuntimeLayer]) {
    for prog in layers.iter().flat_map(layer_programs) {
        inputs.entry(prog.program).or_insert_with(|| active_inputs(prog));
    }
}

fn layer_effects(layer: &RuntimeLayer) -> &[CompiledEffect] {
    match &layer.payload {
        LayerPayload::Image(i) => &i.effects,
        LayerPayload::Text(t) => &t.effects,
        _ => &[],
    }
}

fn layer_programs(layer: &RuntimeLayer) -> impl Iterator<Item = &GlProgram> {
    let base = match &layer.payload {
        LayerPayload::Image(i) => Some(&*i.program),
        _ => None,
    };
    let passes = layer_effects(layer).iter().flat_map(|e| &e.passes);
    base.into_iter().chain(passes.filter_map(|p| p.program.as_deref()))
}

fn samples_any(layer: &RuntimeLayer, names: &[String]) -> bool {
    let is_match = |t: &TexBinding| matches!(t, TexBinding::NamedFbo(n) if names.contains(n));
    let base = match &layer.payload {
        LayerPayload::Image(i) => i.textures.iter().any(is_match),
        _ => false,
    };
    base || layer_effects(layer).iter().flat_map(|e| &e.passes).any(|p| {
        p.textures.iter().any(is_match) || p.source.as_ref().is_some_and(|s| names.contains(s))
    })
}

fn active_inputs(prog: &GlProgram) -> u8 {
    prog.uniforms.keys().fold(0, |mask, name| {
        mask | match name.as_str() {
            "g_Time" | "g_Daytime" | "g_Frametime" => READS_TIME,
            n if n.starts_with("g_Pointer") => READS_POINTER,
            n if n.starts_with("g_AudioSpectrum") => READS_AUDIO,
            _ => 0,
        }
    })
}

fn hash_floats(h: &mut AHasher, values: &[f32]) {
    h.write(bytemuck::cast_slice(values));
}

fn hash_value(h: &mut AHasher, value: &ScriptValue) {
    match value {
        ScriptValue::Null => h.write_u8(0),
        ScriptValue::Bool(b) => b.hash(h),
        ScriptValue::Float(f) => h.write_u32(f.to_bits()),
        ScriptValue::Int(i) => i.hash(h),
        ScriptValue::Vec2(v) => hash_floats(h, &v.to_array()),
        ScriptValue::Vec3(v) => hash_floats(h, &v.to_array()),
        ScriptValue::Vec4(v) => hash_floats(h, &v.to_array()),
        ScriptValue::String(s) => s.hash(h),
    }
}

impl SceneRenderer {
    /// What the scene needs from the render loop after the last [`Self::update_and_render`].
    pub fn motion(&self) -> SceneMotion {
        let m = &self.motion;
        let ticks = m.moving
            || m.redraws > 0
            || self.script_engine.script_count() > 0
            || self.mpris_monitor.is_some()
            || self.audio_capture.is_active()
            || self.scene.general.zoom.has_animation()
            || self.scene.objects.iter().any(|o| o.camera_zoom.as_ref().is_some_and(|z| z.has_animation()))
            || (self.parallax_enabled && self.parallax_pos != self.parallax_target())
            || self.layers.iter().any(|l| {
                matches!(&l.payload, LayerPayload::Image(i) if l.effective_visible && self.sprite_plays(i))
            })
            || self
                .active_tex_mask
                .iter()
                .zip(&self.tex_store.textures)
                .any(|(active, tex)| *active && tex.is_animated())
            || self.script_engine.state().layers.iter().any(|l| {
                l.anim_layers.iter().any(|a| a.playing && a.frame_count > 0.0)
                    || l.timelines.iter().any(|t| t.playing)
                    || l.tex_anim.as_ref().is_some_and(|t| t.playing)
            });
        SceneMotion {
            ticks,
            uses_pointer: m.uses_pointer && !self.opts.disable_mouse,
            drawn_frames: m.drawn_frames,
        }
    }

    /// Keep drawing frames that should not differ, to check that they really do not.
    pub fn set_draw_always(&mut self, on: bool) {
        self.motion.draw_always = on;
    }

    fn sprite_plays(&self, img: &ImageLayerRuntime) -> bool {
        matches!(img.textures[0], TexBinding::Asset(t) if self.tex_store.get(t).sprite_frames.len() > 1)
    }

    pub(super) fn parallax_target(&self) -> Vec2 {
        (self.pointer_norm - Vec2::splat(0.5)) * self.parallax_mouse_influence + Vec2::splat(0.5)
    }

    /// Runs after the simulation step. False when drawing would only repeat the last frame.
    pub(super) fn frame_differs(&mut self, audio: &AudioSpectrum, textures_changed: bool) -> bool {
        if self.motion.known_layers != self.layers.len() {
            self.motion.known_layers = self.layers.len();
            learn_programs(&mut self.motion.program_inputs, &self.layers);
        }
        let state = self.draw_state(audio);
        let changed = textures_changed || state.is_none() || state != self.motion.last_state;
        self.motion.moving = state.is_none();
        self.motion.last_state = state;
        if changed {
            let reordered = !self.composite_capture_targets.is_empty()
                && self.script_engine.state().layers.iter().enumerate().any(|(i, l)| l.sort_order != i as i32);
            self.motion.redraws = if self.motion.lags || reordered { 3 } else { 0 };
        } else if self.motion.redraws > 0 {
            self.motion.redraws -= 1;
        } else {
            return self.motion.draw_always;
        }
        self.motion.drawn_frames += 1;
        true
    }

    /// Hash of everything the draw code reads that the simulation can change, or `None` when a
    /// visible layer changes every frame anyway.
    fn draw_state(&self, audio: &AudioSpectrum) -> Option<u64> {
        // without the clear every frame draws on top of the last one
        if !self.scene.general.clear_enabled || self.scene.lights.iter().any(|l| l.origin.has_animation()) {
            return None;
        }

        let mut h = AHasher::default();
        let mut inputs = 0u8;
        let (camera_center, camera_zoom) = self.camera_view();
        let st = self.script_engine.state();
        for (idx, layer) in self.layers.iter().enumerate() {
            let Some(sl) = st.layers.get(idx) else {
                return None;
            };
            if !layer.effective_visible || sl.alpha <= 0.001 {
                continue;
            }

            match &layer.payload {
                LayerPayload::Particle(Some(_)) => return None,
                LayerPayload::Particle(None) | LayerPayload::Group => continue,
                LayerPayload::Image(i) => {
                    if i.animated_constants.iter().any(|(_, v)| v.has_animation()) {
                        return None;
                    }
                    inputs |= self.program_inputs(&i.program);
                    i.sprite_frame_idx.hash(&mut h);
                    hash_floats(&mut h, &[i.brightness_default]);
                }
                LayerPayload::Text(t) => hash_floats(&mut h, &[t.brightness_default]),
            }

            for (ei, eff) in layer_effects(layer).iter().enumerate() {
                let live = sl.effects.get(ei);
                if !live.map_or(eff.visible_default, |e| e.visible) {
                    continue;
                }
                // an effect that keeps its own buffers feeds back into itself
                if eff.fbo_specs.iter().any(|f| f.unique) {
                    return None;
                }
                for pass in &eff.passes {
                    if pass.animated_constants.iter().any(|(_, v)| v.has_animation()) {
                        return None;
                    }
                    if let Some(prog) = &pass.program {
                        inputs |= self.program_inputs(prog);
                    }
                }
                ei.hash(&mut h);
                for (name, value) in live.iter().flat_map(|e| &e.uniforms) {
                    name.hash(&mut h);
                    hash_value(&mut h, value);
                }
            }
            if inputs & READS_TIME != 0 {
                return None;
            }

            (idx, sl.sort_order).hash(&mut h);
            (&sl.text, &sl.horizontal_align, &sl.vertical_align).hash(&mut h);
            hash_floats(&mut h, &layer.world_mat.to_cols_array());
            hash_floats(&mut h, &[sl.alpha, sl.color.x, sl.color.y, sl.color.z]);
            hash_floats(&mut h, &sl.size.to_array());
            hash_floats(&mut h, &self.parallax_shift(idx, camera_center).to_array());
            for a in &sl.anim_layers {
                (a.animation_id, a.visible, a.additive).hash(&mut h);
                hash_floats(&mut h, &[a.frame, a.blend]);
            }
            for bone in &sl.bone_world_matrices {
                hash_floats(&mut h, &bone.to_cols_array());
            }
        }

        hash_floats(&mut h, &self.compute_camera_vp().to_cols_array());
        hash_floats(&mut h, &[self.parallax_pos.x, self.parallax_pos.y, camera_zoom, self.dynamic_effect_scale * self.perf.effect_fbo_scale]);
        hash_floats(&mut h, &[self.bloom_strength, self.bloom_threshold]);
        hash_floats(&mut h, &self.bloom_tint.to_array());
        hash_floats(&mut h, &self.clear_color.to_array());
        self.last_mpris_rev.hash(&mut h);
        if inputs & READS_POINTER != 0 {
            hash_floats(&mut h, &self.pointer_norm.to_array());
            hash_floats(&mut h, &self.prev_pointer_norm.to_array());
            (self.pointer_left_down, self.pointer_left_clicked).hash(&mut h);
        }
        if inputs & READS_AUDIO != 0 {
            hash_floats(&mut h, &audio.left_64);
            hash_floats(&mut h, &audio.right_64);
        }
        Some(h.finish())
    }

    fn program_inputs(&self, prog: &GlProgram) -> u8 {
        self.motion.program_inputs.get(&prog.program).copied().unwrap_or(READS_TIME)
    }
}
