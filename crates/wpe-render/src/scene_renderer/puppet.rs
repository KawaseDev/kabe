//! Puppets with effects or clipping masks. The effects run on the flat texture sheet, the way
//! their masks are painted, and the finished sheet is then drawn through the deformed mesh.

use std::ops::Range;

use super::*;

/// Mesh parts in draw order that share one clipping mask.
struct PartRun {
    indices: Range<u32>,
    clip: Option<usize>,
}

struct ClipMask {
    tex: usize,
    sources: Vec<Range<u32>>,
}

pub(super) struct PuppetComposite {
    program: Rc<GlProgram>,
    clipped_program: Option<Rc<GlProgram>>,
    mask_program: Option<Rc<GlProgram>>,
    masks: Vec<ClipMask>,
    runs: Vec<PartRun>,
}

/// Shader combos for the skeleton of `mdl`.
pub(super) fn skinning_combos(mdl: &MdlFile) -> Vec<(String, i32)> {
    if mdl.bones.is_empty() || mdl.vertex_flags & VFLAG_BLEND_WEIGHTS == 0 {
        return Vec::new();
    }
    let mut combos = vec![
        ("SKINNING".into(), 1),
        ("BONECOUNT".into(), mdl.bones.len().clamp(1, 128) as i32),
    ];
    if mdl.clips.iter().any(|c| !c.alpha_tracks.is_empty()) {
        combos.push(("SKINNING_ALPHA".into(), 1));
    }
    combos
}

impl PuppetComposite {
    /// `compile` builds a stock shader with the given combos, `load_mask` loads a mask texture.
    pub(super) fn new(
        mdl: &MdlFile,
        color_blend_mode: i32,
        mut compile: impl FnMut(&str, AHashMap<String, i32>) -> Option<Rc<GlProgram>>,
        mut load_mask: impl FnMut(&str) -> Option<usize>,
    ) -> Option<Self> {
        let skinning: AHashMap<String, i32> = skinning_combos(mdl).into_iter().collect();
        let mut combos = skinning.clone();
        if color_blend_mode > 0 {
            combos.insert("BLENDMODE".into(), color_blend_mode);
        }
        let program = compile("genericimage4", combos.clone())?;

        let part = |i: u32| {
            let p = mdl.parts.get(i as usize)?;
            Some(p.first_index..p.first_index + p.index_count)
        };
        let mut part_clip = vec![None; mdl.parts.len()];
        let mut masks: Vec<ClipMask> = Vec::new();
        for clip in &mdl.clip_masks {
            let Some(tex) = load_mask(&clip.mask) else {
                continue;
            };
            let sources: Vec<_> = clip.sources.iter().filter_map(|&s| part(s)).collect();
            let known = masks.iter().position(|m| m.tex == tex && m.sources == sources);
            let index = known.unwrap_or(masks.len());
            if known.is_none() {
                masks.push(ClipMask { tex, sources });
            }
            for &t in &clip.targets {
                if let Some(slot) = part_clip.get_mut(t as usize) {
                    *slot = Some(index);
                }
            }
        }

        let mut runs: Vec<PartRun> = Vec::new();
        for (p, &clip) in mdl.parts.iter().zip(&part_clip) {
            let end = p.first_index + p.index_count;
            match runs.last_mut() {
                Some(r) if r.clip == clip && r.indices.end == p.first_index => r.indices.end = end,
                _ => runs.push(PartRun { indices: p.first_index..end, clip }),
            }
        }
        if masks.is_empty() {
            runs = vec![PartRun { indices: 0..mdl.indices.len() as u32, clip: None }];
        }

        let (mut clipped_program, mut mask_program) = (None, None);
        if !masks.is_empty() {
            combos.insert("CLIPPINGTARGET".into(), 1);
            combos.insert("CLIPPINGUVS".into(), 1);
            clipped_program = compile("genericimage4", combos);
            mask_program = compile("clippingmaskimage4", skinning);
        }
        Some(Self { program, clipped_program, mask_program, masks, runs })
    }

    pub(super) fn has_masks(&self) -> bool {
        !self.masks.is_empty()
    }
}

impl SceneRenderer {
    /// Draw the puppet mesh of `layer_idx` into the master FBO, textured with `sheet`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draw_puppet(
        &mut self,
        layer_idx: usize,
        sheet: glow::Texture,
        mvp: Mat4,
        color4: Vec4,
        blending: BlendMode,
        color_blend_mode: i32,
        bone_worlds: &[Mat4],
    ) {
        let background = (color_blend_mode > 0).then(|| self.ensure_background_snapshot());
        let mask_fbo = match &self.layers[layer_idx].payload {
            LayerPayload::Image(i) if i.puppet_composite.as_ref().is_some_and(|c| c.has_masks()) => {
                self.fbo_pool.acquire(&self.gl, self.render_w, self.render_h, false).ok()
            }
            _ => None,
        };
        let LayerPayload::Image(ref img) = self.layers[layer_idx].payload else {
            return;
        };
        let (Some(puppet), Some(composite)) = (&img.puppet, &img.puppet_composite) else {
            return;
        };
        let skin: Vec<Mat4> = bone_worlds
            .iter()
            .zip(&puppet.mdl.bones)
            .map(|(w, b)| *w * b.bind_inverse)
            .collect();

        let gl = &self.gl;
        let scratch = &mut self.bone_scratch;
        let mut bind = |prog: &GlProgram, blend: BlendMode| {
            prog.bind(gl);
            prog.apply_defaults(gl);
            blend.apply(gl);
            prog.set_mat4(gl, "g_ModelViewProjectionMatrix", &mvp);
            prog.set_vec4(gl, "g_Color4", color4);
            if !skin.is_empty() {
                prog.set_mat4x3_array(gl, "g_Bones", &skin, scratch);
                prog.set_f32_array(gl, "g_BonesAlpha", &puppet.bone_alphas);
            }
            bind_texture(gl, 0, sheet);
            if let Some(bg) = background {
                bind_texture(gl, 4, bg);
            }
        };
        let draw = |r: &Range<u32>| unsafe {
            gl.draw_elements(glow::TRIANGLES, r.len() as i32, glow::UNSIGNED_SHORT, r.start as i32 * 2);
        };

        let blending = if color_blend_mode > 0 { BlendMode::Normal } else { blending };
        let mut draw_calls = 0;
        let mut bound: Option<Option<usize>> = None;
        unsafe { gl.bind_vertex_array(Some(puppet.vao)) };
        for run in &composite.runs {
            let clip = run.clip.filter(|_| mask_fbo.is_some());
            if bound != Some(clip) {
                let mut prog = &composite.program;
                if let (Some(c), Some(fbo), Some(clipped), Some(mask_prog)) =
                    (clip, mask_fbo, &composite.clipped_program, &composite.mask_program)
                {
                    let mask = &composite.masks[c];
                    bind(mask_prog, BlendMode::Normal);
                    bind_texture(gl, 1, self.tex_store.get(mask.tex).tex);
                    unsafe {
                        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo.fbo));
                        gl.clear_color(0.0, 0.0, 0.0, 0.0);
                        gl.clear(glow::COLOR_BUFFER_BIT);
                        // the mask shader premultiplies
                        gl.enable(glow::BLEND);
                        gl.blend_func(glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
                    }
                    mask.sources.iter().for_each(&draw);
                    draw_calls += mask.sources.len() as u32;
                    unsafe { gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.master_fbo.fbo)) };
                    bind_texture(gl, 8, fbo.tex);
                    prog = clipped;
                }
                bind(prog, blending);
                bound = Some(clip);
            }
            draw(&run.indices);
            draw_calls += 1;
        }
        unsafe { gl.bind_vertex_array(None) };
        self.stats.draw_calls += draw_calls;
        if let Some(fbo) = mask_fbo {
            self.fbo_pool.release(fbo);
        }
    }
}

fn bind_texture(gl: &glow::Context, unit: u32, tex: glow::Texture) {
    unsafe {
        gl.active_texture(glow::TEXTURE0 + unit);
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
    }
}
