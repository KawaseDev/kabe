//! Particle layers: loading, per frame simulation and drawing.
//!
//! Every frame the quads of all visible particle layers are written into one buffer, which is
//! uploaded once. A material draws as a single instanced call.

use std::sync::atomic::{AtomicU64, Ordering};

use glam::Affine3A;
use wpe_formats::{ParticleInstanceOverride, ParticleObject, ParticleRenderer, SpriteOrientation};
use wpe_particles::{
    InstanceOverride, ParticleInstance, ParticleSystem, ParticleTemplate, RopeScratch, UpdateContext,
};

use super::*;
use crate::shader_gl::ATTR_TEXCOORD_C2;

const STRIDE: i32 = std::mem::size_of::<ParticleInstance>() as i32;
const MAX_CHILD_DEPTH: usize = 4;
/// Field of view of perspective particles in scenes saved before the setting existed.
const DEFAULT_PERSPECTIVE_FOV: f32 = 95.0;
/// Part of the camera distance over which particles fade out in front of the camera.
const NEAR_FADE: f32 = 0.1;

/// Every layer gets its own sequence, or copies of one preset would move in step.
static NEXT_SEED: AtomicU64 = AtomicU64::new(1);

const SPRITE_VERT: &str = r#"#version 450 core
layout(location = 0) in vec4 a_PositionSize;
layout(location = 1) in vec4 a_RotationFrame;
layout(location = 2) in vec4 a_Color;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 u_Model2x2;
uniform vec3 u_Right;
uniform vec3 u_Up;
uniform vec3 u_Eye;
uniform vec3 u_Trail; // length, max length, min length
uniform int u_IsTrail;
uniform float u_TexRatio;
uniform vec4 u_Frames; // frame width, frame height, frames, columns
uniform int u_BlendFrames;
uniform float u_NearFade;
out vec4 v_TexCoord;
out float v_FrameBlend;
out vec4 v_Color;
out vec3 v_ScreenCoord;
out vec4 v_ScreenTangents;

void main() {
    vec2 uv = vec2(gl_VertexID & 1, gl_VertexID >> 1);
    vec3 right, up;
    if (u_IsTrail != 0) {
        vec3 velocity = a_RotationFrame.xyz;
        float speed = length(velocity);
        up = speed > 1e-4 ? velocity / speed : u_Up;
        right = cross(a_PositionSize.xyz - u_Eye, up);
        float len = length(right);
        right = len > 1e-6 ? right / len : u_Right;
        up *= max(u_Trail.z, min(speed * u_Trail.x, u_Trail.y));
    } else {
        vec3 c = cos(a_RotationFrame.xyz), s = sin(a_RotationFrame.xyz);
        vec3 r = vec3(c.z * c.y - s.z * s.x * s.y, -s.z * c.x, c.z * s.y + s.z * s.x * c.y);
        vec3 u = vec3(s.z * c.y + c.z * s.x * s.y, c.z * c.x, s.z * s.y - c.z * s.x * c.y);
        vec3 forward = cross(u_Right, u_Up);
        right = r.x * u_Right + r.y * u_Up + r.z * forward;
        up = u.x * u_Right + u.y * u_Up + u.z * forward;
    }
    float size = a_PositionSize.w;
    vec3 position = a_PositionSize.xyz + size * (right * (uv.x - 0.5) - up * (uv.y - 0.5) * u_TexRatio);
    gl_Position = g_ModelViewProjectionMatrix * vec4(position, 1.0);

    float at = a_RotationFrame.w * u_Frames.z;
    float frame = floor(at);
    float next = min(u_Frames.z - 1.0, frame + 1.0);
    v_TexCoord.xy = (vec2(mod(frame, u_Frames.w), floor(frame / u_Frames.w)) + uv) * u_Frames.xy;
    v_TexCoord.zw = (vec2(mod(next, u_Frames.w), floor(next / u_Frames.w)) + uv) * u_Frames.xy;
    v_FrameBlend = u_BlendFrames != 0 ? at - frame : 0.0;

    v_Color = a_Color;
    v_Color.a *= smoothstep(0.0, 1.0, gl_Position.w * u_NearFade);
    v_ScreenCoord = gl_Position.xyw;
    mat2 m = mat2(u_Model2x2.xy, u_Model2x2.zw);
    vec2 r2 = normalize(m * right.xy + vec2(1e-6, 0.0));
    vec2 u2 = normalize(m * up.xy + vec2(0.0, 1e-6));
    v_ScreenTangents = vec4(r2.x, u2.x, r2.y, u2.y);
}
"#;

const ROPE_VERT: &str = r#"#version 450 core
layout(location = 0) in vec4 a_Start;     // position, v
layout(location = 1) in vec4 a_StartSide; // half width, goes on
layout(location = 2) in vec4 a_StartColor;
layout(location = 3) in vec4 a_End;
layout(location = 4) in vec4 a_EndSide;
layout(location = 5) in vec4 a_EndColor;
uniform mat4 g_ModelViewProjectionMatrix;
uniform vec4 u_Model2x2;
uniform vec4 u_Frames;
uniform float u_NearFade;
out vec4 v_TexCoord;
out float v_FrameBlend;
out vec4 v_Color;
out vec3 v_ScreenCoord;
out vec4 v_ScreenTangents;

void main() {
    bool end = gl_VertexID > 1;
    float u = float(gl_VertexID & 1);
    vec4 point = end ? a_End : a_Start;
    vec3 side = end ? a_EndSide.xyz : a_StartSide.xyz;
    vec3 position = point.xyz + side * (u * 2.0 - 1.0);
    gl_Position = g_ModelViewProjectionMatrix * vec4(position, 1.0) * a_StartSide.w;
    v_TexCoord = (vec2(u, point.w) * u_Frames.xy).xyxy;
    v_FrameBlend = 0.0;
    v_Color = end ? a_EndColor : a_StartColor;
    v_Color.a *= smoothstep(0.0, 1.0, gl_Position.w * u_NearFade);
    v_ScreenCoord = gl_Position.xyw;
    mat2 m = mat2(u_Model2x2.xy, u_Model2x2.zw);
    vec2 r2 = normalize(m * side.xy + vec2(1e-6, 0.0));
    v_ScreenTangents = vec4(r2.x, -r2.y, r2.y, r2.x);
}
"#;

const PARTICLE_FRAG: &str = r#"#version 450 core
in vec4 v_TexCoord;
in float v_FrameBlend;
in vec4 v_Color;
in vec3 v_ScreenCoord;
in vec4 v_ScreenTangents;
uniform sampler2D g_Texture0;
uniform sampler2D g_Texture1;
uniform sampler2D g_Texture3;
uniform float g_Overbright;
uniform float g_RefractAmount;
uniform int u_TexFormat;
uniform int u_Tex1Format;
uniform int u_BlendFrames;
uniform int u_Refract;
uniform int u_NormalMap;
uniform vec2 u_NormalUvScale;
uniform int u_Cutout;
uniform vec3 u_CutoutRange; // start, end, opacity
layout(location = 0) out vec4 fragColor;

vec4 convertFormat(vec4 s) {
    if (u_TexFormat == 8 || u_TexFormat == 10) return s.rrrg;
    if (u_TexFormat == 9 || u_TexFormat == 11) return vec4(1.0, 1.0, 1.0, s.r);
    return s;
}

vec4 decompressNormalWithMask(vec4 n, int fmt) {
    if ((fmt >= 3 && fmt <= 7) || fmt == 12) {
        n.xw = n.wx;
        n.xy = n.xy * 2.0 - vec2(0.965, 1.0);
    } else if (fmt == 8 || fmt == 10) {
        n.xy = n.gr * 2.0 - 1.0;
        n.a = 1.0;
    } else {
        n.xw = n.wx;
        n.xy = n.xy * 2.0 - 1.0;
    }
    return n;
}

void main() {
    vec4 s = convertFormat(texture(g_Texture0, v_TexCoord.xy));
    if (u_BlendFrames != 0) {
        s = mix(s, convertFormat(texture(g_Texture0, v_TexCoord.zw)), v_FrameBlend);
    }
    vec4 c = v_Color * s;
    if (u_Refract != 0) {
        vec2 offset = vec2(0.0);
        if (u_NormalMap != 0) {
            vec4 normal = decompressNormalWithMask(texture(g_Texture1, v_TexCoord.xy * u_NormalUvScale), u_Tex1Format);
            offset = v_ScreenTangents.xy * normal.x + v_ScreenTangents.zw * normal.y;
            offset.y = -offset.y;
            offset *= g_RefractAmount * normal.a * v_Color.a;
        }
        vec2 uv = v_ScreenCoord.xy / v_ScreenCoord.z * 0.5 + 0.5 + offset;
        c.rgb *= texture(g_Texture3, clamp(uv, vec2(0.001), vec2(0.999))).rgb;
    }
    c.rgb *= g_Overbright;
    if (u_Cutout != 0) {
        c.a = smoothstep(u_CutoutRange.x, u_CutoutRange.y, c.a) * u_CutoutRange.z;
    }
    if (c.a <= 0.001) discard;
    fragColor = c;
}
"#;

/// Vertex of materials with their own shader, the layout `genericparticle.vert` documents.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CustomVertex {
    pos: [f32; 3],
    /// Corner, z rotation, size.
    uv: [f32; 4],
    color: [f32; 4],
    /// Velocity and lifetime fraction.
    velocity: [f32; 4],
    rotation: [f32; 2],
}

struct ParticleMaterial {
    renderers: Vec<ParticleRenderer>,
    perspective: bool,
    worldspace: bool,
    blend_frames: bool,
    blending: BlendMode,
    tex_idx: usize,
    normal_tex_idx: Option<usize>,
    /// Frame size in texture coordinates, frame count and columns.
    frames: Vec4,
    overbright: f32,
    refract: Option<f32>,
    cutout: Option<Vec3>,
    custom: Option<CustomShader>,
}

/// A particle material that does not use the stock shader.
struct CustomShader {
    program: Rc<GlProgram>,
    textures: [TexBinding; 9],
    constants: Vec<(String, ShaderValue)>,
}

struct Batch {
    slot: usize,
    renderer: usize,
    first: usize,
    count: usize,
}

pub(super) struct ParticleLayer {
    system: ParticleSystem,
    materials: Vec<ParticleMaterial>,
    batches: Vec<Batch>,
    source: ParticleInstanceOverride,
    base: InstanceOverride,
    applied: InstanceOverride,
    /// Control points move on a timeline.
    animated: bool,
}

/// Everything loading a particle layer needs from the renderer.
pub(super) struct ParticleLoader<'a> {
    pub gl: &'a glow::Context,
    pub resolver: &'a AssetResolver,
    pub props: &'a UserProperties,
    pub perf: &'a PerfConfig,
    pub effect_index: &'a EffectAssetIndex,
    pub disk_cache: &'a ShaderDiskCache,
    pub tex_store: &'a mut TexStore,
    pub program_cache: &'a mut ProgramCache,
    pub prefer_vaapi: bool,
    pub shader_errors: &'a mut u32,
    pub uses_audio: &'a mut bool,
}

impl ParticleLoader<'_> {
    pub(super) fn load(mut self, pobj: &ParticleObject) -> Option<ParticleLayer> {
        let def = match (&pobj.particle_path, &pobj.inline_particle) {
            (Some(path), _) => ParticleDef::load(self.resolver, path),
            (None, Some(inline)) => ParticleDef::from_json(inline),
            _ => return None,
        };
        let def = match def {
            Ok(d) => d,
            Err(e) => {
                warn!(particle = ?pobj.particle_path, error = %e, "failed loading particle system");
                return None;
            }
        };
        let source = pobj.instance_override.clone();
        let mut materials = Vec::new();
        let texture = source.override_texture.clone();
        let template = self.template(def, texture.as_deref(), 0, &mut materials);
        let base = InstanceOverride::resolve(&source, self.props);
        let system = ParticleSystem::new(
            template,
            base,
            self.perf.particle_density,
            self.perf.max_particles_per_emitter,
            NEXT_SEED.fetch_add(1, Ordering::Relaxed),
        );
        Some(ParticleLayer {
            system,
            materials,
            batches: Vec::new(),
            animated: source.controlpoints.iter().chain(&source.controlpoint_angles).flatten().any(|c| c.has_animation()),
            source,
            base,
            applied: base,
        })
    }

    /// Loads the system and its children, `materials` gets one entry per system in draw order.
    fn template(
        &mut self,
        def: ParticleDef,
        texture: Option<&str>,
        depth: usize,
        materials: &mut Vec<ParticleMaterial>,
    ) -> Arc<ParticleTemplate> {
        let slot = materials.len();
        let mut template = ParticleTemplate { def, slot, children: Vec::new() };
        *self.uses_audio |= template.uses_audio();
        let material = self.material(&template, texture);
        materials.push(material);
        if depth < MAX_CHILD_DEPTH {
            for spec in template.def.children.clone() {
                match ParticleDef::load(self.resolver, &spec.name) {
                    Ok(child) => {
                        let child = self.template(child, None, depth + 1, materials);
                        template.children.push((spec, child));
                    }
                    Err(e) => warn!(particle = %spec.name, error = %e, "failed loading child particles"),
                }
            }
        }
        Arc::new(template)
    }

    fn material(&mut self, template: &ParticleTemplate, texture: Option<&str>) -> ParticleMaterial {
        let def = &template.def;
        let pass = MaterialData::load(self.resolver, &def.material)
            .ok()
            .and_then(|m| m.passes.into_iter().next())
            .unwrap_or_else(|| MaterialPass { blending: "translucent".into(), ..Default::default() });
        let constant = |name: &str, default: f32| {
            pass.constantshadervalues
                .get(&format!("ui_editor_properties_{name}"))
                .or_else(|| pass.constantshadervalues.get(name))
                .map_or(default, |v| v.resolve(self.props).as_f32())
        };
        let combo = |name: &str| pass.combos.get(name).is_some_and(|v| *v != 0);
        let refract = combo("REFRACT").then(|| constant("refract_amount", 0.05));
        let cutout = combo("CUTOUT").then(|| {
            Vec3::new(
                constant("cutout_start", 0.1),
                constant("cutout_end", 0.2),
                constant("cutout_opacity", 1.0),
            )
        });
        let overbright = constant("overbright", 1.0);

        let slot = |i: usize| pass.textures.get(i).and_then(|t| t.as_deref()).filter(|t| !t.is_empty());
        let tex_idx = texture
            .or(slot(0))
            .and_then(|n| self.tex_store.load_asset(self.gl, self.resolver, None, n, self.prefer_vaapi))
            .unwrap_or(self.tex_store.soft_radial_glow);
        let normal_tex_idx = refract.and(slot(1)).and_then(|n| {
            self.tex_store.load_asset(self.gl, self.resolver, None, n, self.prefer_vaapi)
        });

        let rects = self.tex_store.get(tex_idx).sprite_uv_rects();
        let frames = match rects.first() {
            Some(&(u0, v0, u1, v1)) => {
                let columns = rects.iter().take_while(|r| (r.1 - v0).abs() < 1e-4).count();
                Vec4::new(u1 - u0, v1 - v0, rects.len() as f32, columns as f32)
            }
            None => Vec4::ONE,
        };
        let stock = pass.shader.is_empty()
            || matches!(pass.shader.as_str(), "genericparticle" | "genericropeparticle");
        let sprites = def.renderers.iter().all(|r| {
            matches!(r, ParticleRenderer::Sprite { .. } | ParticleRenderer::SpriteTrail { .. })
        });
        let custom = if stock {
            None
        } else if sprites {
            self.custom_shader(template, &pass, tex_idx, frames.z > 1.0)
        } else {
            warn!(shader = %pass.shader, "custom shaders on rope particles are drawn with the stock shader");
            None
        };
        ParticleMaterial {
            renderers: def.renderers.clone(),
            perspective: template.is_perspective(),
            worldspace: template.is_worldspace(),
            blend_frames: template.blends_frames() && frames.z > 1.0,
            blending: BlendMode::from_str(&pass.blending),
            tex_idx,
            normal_tex_idx,
            frames,
            overbright,
            refract,
            cutout,
            custom,
        }
    }

    fn custom_shader(
        &mut self,
        template: &ParticleTemplate,
        pass: &MaterialPass,
        tex_idx: usize,
        spritesheet: bool,
    ) -> Option<CustomShader> {
        let mut combos = pass.combos.clone();
        combos.insert("THICKFORMAT".into(), 1);
        combos.insert("SPRITESHEET".into(), spritesheet as i32);
        combos.insert("SPRITESHEETBLEND".into(), (spritesheet && template.blends_frames()) as i32);
        let trail = matches!(template.def.renderers.first(), Some(ParticleRenderer::SpriteTrail { .. }));
        combos.insert("TRAILRENDERER".into(), trail as i32);
        let mut textures: [TexBinding; 9] = std::array::from_fn(|_| TexBinding::Unbound);
        textures[0] = TexBinding::Asset(tex_idx);
        for (i, name) in pass.textures.iter().enumerate().take(9).skip(1) {
            if let Some(name) = name.as_deref().filter(|n| !n.is_empty())
                && let Some(idx) =
                    self.tex_store.load_asset(self.gl, self.resolver, None, name, self.prefer_vaapi)
            {
                textures[i] = TexBinding::Asset(idx);
            }
        }
        let program = compile_we_shader(
            self.gl,
            self.resolver,
            self.effect_index,
            self.disk_cache,
            self.program_cache,
            self.tex_store,
            None,
            &pass.shader,
            combos,
            &mut textures,
            self.prefer_vaapi,
            self.shader_errors,
            self.uses_audio,
        )?;
        let constants = pass
            .constantshadervalues
            .iter()
            .map(|(k, v)| (k.clone(), v.resolve(self.props)))
            .collect();
        Some(CustomShader { program, textures, constants })
    }
}

impl ParticleLayer {
    pub(super) fn mark_textures(&self, mask: &mut [bool]) {
        for m in &self.materials {
            mask[m.tex_idx] = true;
            if let Some(i) = m.normal_tex_idx {
                mask[i] = true;
            }
            for b in m.custom.iter().flat_map(|c| &c.textures) {
                if let TexBinding::Asset(i) = b {
                    mask[*i] = true;
                }
            }
        }
    }

    /// `set` holds the instance values as scripts, user properties and timelines left them.
    pub(super) fn update(
        &mut self,
        ctx: &UpdateContext,
        world: Mat4,
        set: &AHashMap<String, ScriptValue>,
        props: &UserProperties,
        time: f32,
    ) {
        let mut ov = self.base;
        let num = |name: &str, default: f32| {
            set.get(name).map(|v| v.as_f32()).filter(|v| v.is_finite()).map_or(default, |v| v.max(0.0))
        };
        ov.alpha = num("alpha", ov.alpha);
        ov.size = num("size", ov.size);
        ov.lifetime = num("lifetime", ov.lifetime);
        ov.rate = num("rate", ov.rate);
        ov.speed = num("speed", ov.speed);
        // A scripted count is ignored: audio scripts drive it to 100 times the maximum, which would
        // simulate hundreds of thousands of particles and the previews show nothing like that.
        if !self.source.count.as_ref().is_some_and(|c| c.is_scripted()) {
            ov.count = num("count", ov.count);
        }
        if let Some(c) = set.get("colorn") {
            let base = self.source.color.as_ref().map_or(Vec3::ONE, |v| v.resolve(props) / 255.0);
            ov.color = base * c.as_vec3();
        }
        if self.animated {
            let at = |src: &[Option<DynamicVal<Vec3>>; 8]| {
                std::array::from_fn(|i| src[i].as_ref().map(|v| v.resolve_at(props, time)))
            };
            ov.controlpoints = at(&self.source.controlpoints);
            ov.controlpoint_angles = at(&self.source.controlpoint_angles);
        }
        if ov != self.applied {
            self.system.set_override(ov);
            self.applied = ov;
        }
        self.system.update(ctx, Affine3A::from_mat4(world));
    }
}

/// Programs and the one vertex buffer all particle layers share.
pub(super) struct ParticleGpu {
    sprite: GlProgram,
    rope: GlProgram,
    vao: glow::VertexArray,
    rope_vao: glow::VertexArray,
    vbo: glow::Buffer,
    vbo_bytes: usize,
    instances: Vec<ParticleInstance>,
    scratch: RopeScratch,
    /// Vertex array, buffer and vertices for materials with their own shader.
    custom: Option<(glow::VertexArray, glow::Buffer)>,
    custom_verts: Vec<CustomVertex>,
}

impl ParticleGpu {
    pub(super) fn new(gl: &glow::Context) -> Result<Self> {
        let sprite = GlProgram::compile_builtin(gl, SPRITE_VERT, PARTICLE_FRAG)?;
        let rope = GlProgram::compile_builtin(gl, ROPE_VERT, PARTICLE_FRAG)?;
        unsafe {
            let vbo = gl.create_buffer().map_err(|e| anyhow!("create particle buffer: {e}"))?;
            let vao = gl.create_vertex_array().map_err(|e| anyhow!("create particle VAO: {e}"))?;
            let rope_vao = gl.create_vertex_array().map_err(|e| anyhow!("create particle VAO: {e}"))?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            for (vao, entries) in [(vao, 1), (rope_vao, 2)] {
                gl.bind_vertex_array(Some(vao));
                for e in 0..entries {
                    let (loc, base) = (e as u32 * 3, e * STRIDE);
                    gl.vertex_attrib_pointer_f32(loc, 4, glow::FLOAT, false, STRIDE, base);
                    gl.vertex_attrib_pointer_f32(loc + 1, 4, glow::FLOAT, false, STRIDE, base + 16);
                    gl.vertex_attrib_pointer_f32(loc + 2, 4, glow::UNSIGNED_SHORT, true, STRIDE, base + 32);
                    for i in loc..loc + 3 {
                        gl.enable_vertex_attrib_array(i);
                        gl.vertex_attrib_divisor(i, 1);
                    }
                }
            }
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            Ok(Self {
                sprite,
                rope,
                vao,
                rope_vao,
                vbo,
                vbo_bytes: 0,
                instances: Vec::new(),
                scratch: RopeScratch::default(),
                custom: None,
                custom_verts: Vec::new(),
            })
        }
    }

    pub(super) fn destroy(&self, gl: &glow::Context) {
        self.sprite.destroy(gl);
        self.rope.destroy(gl);
        unsafe {
            gl.delete_vertex_array(self.vao);
            gl.delete_vertex_array(self.rope_vao);
            gl.delete_buffer(self.vbo);
            if let Some((vao, vbo)) = self.custom {
                gl.delete_vertex_array(vao);
                gl.delete_buffer(vbo);
            }
        }
    }

    fn upload(&mut self, gl: &glow::Context) {
        if self.instances.is_empty() {
            return;
        }
        let bytes: &[u8] = bytemuck::cast_slice(&self.instances);
        // one spare entry, the last rope segment looks at the entry after it
        let needed = bytes.len() + STRIDE as usize;
        if needed > self.vbo_bytes {
            self.vbo_bytes = needed.next_power_of_two();
        }
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            gl.buffer_data_size(glow::ARRAY_BUFFER, self.vbo_bytes as i32, glow::STREAM_DRAW);
            gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, bytes);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
    }
}

impl SceneRenderer {
    /// Writes the quads of all visible particle layers and uploads them in one go.
    pub(super) fn upload_particles(&mut self) {
        let gpu = &mut self.particle_gpu;
        gpu.instances.clear();
        for layer in &mut self.layers {
            let LayerPayload::Particle(Some(p)) = &mut layer.payload else { continue };
            p.batches.clear();
            if !layer.effective_visible {
                continue;
            }
            self.stats.active_particles += p.system.active_count() as u32;
            for (slot, material) in p.materials.iter().enumerate() {
                for renderer in 0..material.renderers.len() {
                    let first = gpu.instances.len();
                    p.system.collect(slot, renderer, &mut gpu.scratch, &mut gpu.instances);
                    let count = gpu.instances.len() - first;
                    if count > 0 {
                        p.batches.push(Batch { slot, renderer, first, count });
                    }
                }
            }
        }
        gpu.upload(&self.gl);
    }

    /// Maps scene points to what the perspective camera sees at depth zero, so perspective
    /// particles line up with the flat 2D scene.
    fn particle_perspective(&self, center: Vec2) -> (Mat4, f32) {
        let general = &self.scene.general;
        let fov = general.perspective_override_fov.unwrap_or(DEFAULT_PERSPECTIVE_FOV);
        let distance = self.ortho_h * 0.5 / (fov.clamp(1.0, 170.0).to_radians() * 0.5).tan();
        let mat = Mat4::from_cols(
            Vec4::X,
            Vec4::Y,
            Vec4::new(-center.x / distance, -center.y / distance, 0.0, -1.0 / distance),
            Vec4::W,
        );
        (mat, distance)
    }

    pub(super) fn render_particle_layer(&mut self, layer_idx: usize, vp: Mat4, audio: &AudioSpectrum) {
        let LayerPayload::Particle(Some(layer)) = &self.layers[layer_idx].payload else { return };
        if layer.batches.is_empty() {
            return;
        }
        let refracts = layer.batches.iter().any(|b| {
            let m = &layer.materials[b.slot];
            m.refract.is_some()
                || m.custom.iter().flat_map(|c| &c.textures).any(|t| matches!(t, TexBinding::FullFrameBuffer))
        });
        let background = refracts.then(|| self.ensure_background_snapshot());
        let (center, _) = self.camera_view();
        let is_3d = self.scene.general.is_3d_perspective;
        let (to_plane, distance) = self.particle_perspective(center);
        let LayerPayload::Particle(Some(layer)) = &self.layers[layer_idx].payload else { return };
        let gl = &self.gl;
        let layer_mat = self.layers[layer_idx].world_mat;

        for batch in &layer.batches {
            let m = &layer.materials[batch.slot];
            let renderer = &m.renderers[batch.renderer];
            let world = if m.worldspace { Mat4::IDENTITY } else { layer_mat };
            let inv_world = world.inverse();
            let model2 = Vec4::new(world.x_axis.x, world.x_axis.y, world.y_axis.x, world.y_axis.y);
            let perspective = m.perspective && !is_3d;
            let mvp = if perspective { vp * to_plane * world } else { vp * world };
            let eye = if is_3d {
                self.scene.camera.eye
            } else {
                center.extend(if perspective { distance } else { 1.0e6 })
            };
            let eye = inv_world.transform_point3(eye);
            let (right, up) = match renderer {
                ParticleRenderer::Sprite { orientation: SpriteOrientation::Fixed, axis } if is_3d => {
                    let q = Quat::from_rotation_arc(Vec3::Z, *axis);
                    (q * Vec3::X, q * Vec3::Y)
                }
                _ if is_3d => {
                    let cam = &self.scene.camera;
                    let forward = (cam.center - cam.eye).normalize_or(Vec3::NEG_Z);
                    let side = forward.cross(cam.up).normalize_or(Vec3::X);
                    (
                        inv_world.transform_vector3(side).normalize_or(Vec3::X),
                        inv_world.transform_vector3(side.cross(forward)).normalize_or(Vec3::Y),
                    )
                }
                _ => (Vec3::X, Vec3::Y),
            };
            let tex = self.tex_store.get(m.tex_idx);
            let ratio = if m.frames.z > 1.0 {
                (m.frames.y * tex.tex_height as f32) / (m.frames.x * tex.tex_width as f32).max(1.0)
            } else {
                tex.img_height.max(1) as f32 / tex.img_width.max(1) as f32
            };
            let trail = match renderer {
                ParticleRenderer::SpriteTrail { length, minlength, maxlength } => {
                    Some(Vec3::new(*length, *maxlength, *minlength))
                }
                _ => None,
            };
            m.blending.apply(gl);

            if let Some(custom) = &m.custom {
                let first = batch.first..batch.first + batch.count;
                let gpu = &mut self.particle_gpu;
                gpu.custom_verts.clear();
                gpu.custom_verts.extend(gpu.instances[first].iter().flat_map(|i| {
                    let [x, y, z, size] = i.a;
                    let [bx, by, bz, frame] = i.b;
                    let (rot, vel) = if trail.is_some() { ([0.0; 3], [bx, by, bz]) } else { ([bx, by, bz], [0.0; 3]) };
                    [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(u, v)| CustomVertex {
                        pos: [x, y, z],
                        uv: [u, v, rot[2], size],
                        color: i.color.map(|c| c as f32 / 65535.0),
                        velocity: [vel[0], vel[1], vel[2], frame],
                        rotation: [rot[0], rot[1]],
                    })
                }));
                draw_custom(gl, gpu, custom, &self.tex_store, background, |prog| {
                    prog.set_mat4(gl, "g_ModelViewProjectionMatrix", &mvp);
                    prog.set_mat4(gl, "g_ModelMatrix", &world);
                    prog.set_mat4(gl, "g_ModelMatrixInverse", &inv_world);
                    prog.set_mat4(gl, "g_ViewProjectionMatrix", &vp);
                    prog.set_vec3(gl, "g_OrientationRight", right);
                    prog.set_vec3(gl, "g_OrientationUp", up);
                    prog.set_vec3(gl, "g_OrientationForward", right.cross(up));
                    prog.set_vec3(gl, "g_ViewRight", Vec3::X);
                    prog.set_vec3(gl, "g_ViewUp", Vec3::Y);
                    prog.set_vec3(gl, "g_EyePosition", world.transform_point3(eye));
                    prog.set_vec4(gl, "g_RenderVar0", trail.unwrap_or(Vec3::ZERO).extend(0.0));
                    prog.set_vec4(gl, "g_RenderVar1", Vec4::new(m.frames.x, m.frames.y, m.frames.z, ratio));
                    prog.set_f32(gl, "g_Time", self.runtime_sec);
                    prog.set_f32(gl, "g_Frametime", self.last_dt);
                    prog.set_vec2(gl, "g_PointerPosition", self.pointer_norm);
                    if prog.deps.reads_audio {
                        bind_audio_uniforms(gl, prog, audio);
                    }
                });
                self.stats.draw_calls += 1;
                continue;
            }

            let is_rope = matches!(renderer, ParticleRenderer::Rope { .. } | ParticleRenderer::RopeTrail { .. });
            let gpu = &self.particle_gpu;
            let prog = if is_rope { &gpu.rope } else { &gpu.sprite };
            prog.bind(gl);
            prog.set_i32(gl, "g_Texture0", 0);
            prog.set_i32(gl, "g_Texture1", 1);
            prog.set_i32(gl, "g_Texture3", 3);
            prog.set_mat4(gl, "g_ModelViewProjectionMatrix", &mvp);
            prog.set_vec4(gl, "u_Model2x2", model2);
            prog.set_vec4(gl, "u_Frames", m.frames);
            prog.set_i32(gl, "u_BlendFrames", (m.blend_frames && !is_rope) as i32);
            prog.set_f32(gl, "u_NearFade", if perspective { 1.0 / NEAR_FADE } else { 1.0e6 });
            prog.set_vec3(gl, "u_Right", right);
            prog.set_vec3(gl, "u_Up", up);
            prog.set_vec3(gl, "u_Eye", eye);
            prog.set_i32(gl, "u_IsTrail", trail.is_some() as i32);
            prog.set_vec3(gl, "u_Trail", trail.unwrap_or(Vec3::ZERO));
            prog.set_f32(gl, "u_TexRatio", ratio);
            prog.set_f32(gl, "g_Overbright", m.overbright * layer.applied.brightness);
            prog.set_i32(gl, "u_TexFormat", tex.format as i32);
            prog.set_i32(gl, "u_Refract", m.refract.is_some() as i32);
            prog.set_f32(gl, "g_RefractAmount", m.refract.unwrap_or(0.0));
            prog.set_i32(gl, "u_Cutout", m.cutout.is_some() as i32);
            prog.set_vec3(gl, "u_CutoutRange", m.cutout.unwrap_or(Vec3::ZERO));
            let normal = m.normal_tex_idx.map(|i| self.tex_store.get(i));
            prog.set_i32(gl, "u_NormalMap", normal.is_some() as i32);
            if let Some(n) = normal {
                prog.set_i32(gl, "u_Tex1Format", n.format as i32);
                let used = |t: &GpuTexture| {
                    Vec2::new(t.img_width as f32, t.img_height as f32)
                        / Vec2::new(t.tex_width.max(1) as f32, t.tex_height.max(1) as f32)
                };
                prog.set_vec2(gl, "u_NormalUvScale", used(n) / used(tex).max(Vec2::splat(1e-4)));
            }
            unsafe {
                for (unit, t) in [(1, normal.map(|n| n.tex)), (3, background), (0, Some(tex.tex))] {
                    if let Some(t) = t {
                        gl.active_texture(glow::TEXTURE0 + unit);
                        gl.bind_texture(glow::TEXTURE_2D, Some(t));
                    }
                }
                gl.bind_vertex_array(Some(if is_rope { gpu.rope_vao } else { gpu.vao }));
                gl.draw_arrays_instanced_base_instance(
                    glow::TRIANGLE_STRIP,
                    0,
                    4,
                    batch.count as i32,
                    batch.first as u32,
                );
                gl.bind_vertex_array(None);
            }
            self.stats.draw_calls += 1;
        }
    }
}

fn draw_custom(
    gl: &glow::Context,
    gpu: &mut ParticleGpu,
    custom: &CustomShader,
    textures: &TexStore,
    background: Option<glow::Texture>,
    set_uniforms: impl FnOnce(&GlProgram),
) {
    let (vao, vbo) = match gpu.custom {
        Some(c) => c,
        None => {
            let created = unsafe { (gl.create_vertex_array(), gl.create_buffer()) };
            let (Ok(vao), Ok(vbo)) = created else { return };
            let stride = std::mem::size_of::<CustomVertex>() as i32;
            unsafe {
                gl.bind_vertex_array(Some(vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                for (loc, size, offset) in [
                    (ATTR_POSITION, 3, 0),
                    (ATTR_TEXCOORD, 4, 12),
                    (ATTR_COLOR, 4, 28),
                    (ATTR_EXTRA_VEC4, 4, 44),
                    (ATTR_TEXCOORD_C2, 2, 60),
                ] {
                    gl.enable_vertex_attrib_array(loc);
                    gl.vertex_attrib_pointer_f32(loc, size, glow::FLOAT, false, stride, offset);
                }
            }
            gpu.custom = Some((vao, vbo));
            (vao, vbo)
        }
    };
    let prog = &*custom.program;
    prog.bind(gl);
    prog.apply_defaults(gl);
    for (unit, binding) in custom.textures.iter().enumerate() {
        let tex = match binding {
            TexBinding::Asset(i) => {
                let t = textures.get(*i);
                let res = Vec4::new(
                    t.tex_width as f32,
                    t.tex_height as f32,
                    t.img_width as f32,
                    t.img_height as f32,
                );
                prog.set_vec4(gl, &format!("g_Texture{unit}Resolution"), res);
                t.tex
            }
            TexBinding::FullFrameBuffer => match background {
                Some(b) => b,
                None => continue,
            },
            _ => continue,
        };
        prog.set_i32(gl, &format!("g_Texture{unit}"), unit as i32);
        unsafe {
            gl.active_texture(glow::TEXTURE0 + unit as u32);
            gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        }
    }
    set_uniforms(prog);
    for (name, value) in &custom.constants {
        prog.set_shader_value(gl, name, value);
    }
    unsafe {
        gl.bind_vertex_array(Some(vao));
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(
            glow::ARRAY_BUFFER,
            bytemuck::cast_slice(&gpu.custom_verts),
            glow::STREAM_DRAW,
        );
        gl.draw_arrays(glow::TRIANGLES, 0, gpu.custom_verts.len() as i32);
        gl.bind_vertex_array(None);
        gl.bind_buffer(glow::ARRAY_BUFFER, None);
        gl.active_texture(glow::TEXTURE0);
    }
}
