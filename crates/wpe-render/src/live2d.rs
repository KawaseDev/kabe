//! Native Live2D Cubism 3/4/5 OpenGL 4.5 Core renderer powered by `mocari` 0.4.3.
//!
//! Supports:
//! - `.model3.json` loading (or scanning a directory for `*.model3.json`)
//! - Premultiplied-alpha `Normal`, `Additive`, and `Multiplicative` blend modes
//! - 4-channel RGBA clipping mask atlas FBO (1024x1024, auto-upgraded to 2048x2048 when > 36 masks)
//!   supporting both normal and inverted masks
//! - Aspect-correct `Contain` / `Cover` / `Stretch` projection centered on default visible bounds
//! - Procedural `EyeBlink`, `Breath`, `LookAt` cursor tracking, `Physics3`, `Pose3`
//! - Smooth fade-in/fade-out `Idle` motion scheduling and hit-area tap motion reactions

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use glow::HasContext;
use mocari::ModelRuntime;
use mocari::animation::{Breath, BreathParameter, EyeBlink, LookAt, ModelAnimator};
use mocari::assets::{RuntimeModel, load_model_runtime};
use mocari::json::{Motion3, Pose3};
use mocari::moc3::{Moc3CanvasInfo, Moc3DrawableBlendMode, Moc3DrawableMesh};
use mocari::motion::{MotionPlayer, MotionPriority, load_motion};
use mocari::render::common::{
    DrawableInfo, DrawableVertex, draw_order_indices, encode_indices, encode_vertices_from_drawable,
};
use tracing::{debug, info};

const INITIAL_MASK_ATLAS_SIZE: u32 = 1024;
const LARGE_MASK_ATLAS_SIZE: u32 = 2048;
const INITIAL_CLIP_CAPACITY: usize = 36;

const BG_VS: &str = r#"#version 450 core
out vec2 v_uv;
void main() {
    vec2 positions[3] = vec2[3](
        vec2(-1.0, -3.0),
        vec2(-1.0,  1.0),
        vec2( 3.0,  1.0)
    );
    vec2 p = positions[gl_VertexID];
    gl_Position = vec4(p, 0.0, 1.0);
    v_uv = p * 0.5 + 0.5;
}
"#;

const BG_FS: &str = r#"#version 450 core
in vec2 v_uv;
uniform vec3 u_center;
uniform vec3 u_edge;
out vec4 frag_color;
void main() {
    float d = length((v_uv - vec2(0.5, 0.52)) * vec2(1.25, 1.1));
    float t = clamp(d, 0.0, 1.0);
    vec3 col = mix(u_center, u_edge, t * t);
    frag_color = vec4(col, 1.0);
}
"#;

const MASK_VS: &str = r#"#version 450 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;

uniform mat4 u_mvp;

out vec2 v_uv;
out vec4 v_clip_coord;

void main() {
    vec4 clip = u_mvp * vec4(a_pos, 0.0, 1.0);
    gl_Position = clip;
    v_uv = a_uv;
    v_clip_coord = clip;
}
"#;

const MASK_FS: &str = r#"#version 450 core
in vec2 v_uv;
in vec4 v_clip_coord;

uniform sampler2D u_tex;
uniform vec4 u_channel_flag;
uniform vec4 u_clip_bounds; // x_min, y_min, x_max, y_max in mask NDC [-1, 1]

out vec4 frag_color;

void main() {
    vec2 pos = v_clip_coord.xy / max(v_clip_coord.w, 1e-6);
    float inside = step(u_clip_bounds.x, pos.x)
        * step(u_clip_bounds.y, pos.y)
        * step(pos.x, u_clip_bounds.z)
        * step(pos.y, u_clip_bounds.w);
    float alpha = texture(u_tex, v_uv).a * inside;
    frag_color = u_channel_flag * alpha;
}
"#;

const DRAW_VS: &str = r#"#version 450 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in float a_opacity;
layout(location = 3) in vec3 a_mul;
layout(location = 4) in vec3 a_scr;

uniform mat4 u_mvp;
uniform mat4 u_clip_matrix;
uniform int u_use_mask;

out vec2 v_uv;
out float v_opacity;
out vec3 v_mul;
out vec3 v_scr;
out vec4 v_clip_coord;

void main() {
    vec4 p = vec4(a_pos, 0.0, 1.0);
    gl_Position = u_mvp * p;
    v_uv = a_uv;
    v_opacity = a_opacity;
    v_mul = a_mul;
    v_scr = a_scr;
    v_clip_coord = (u_use_mask != 0) ? (u_clip_matrix * p) : vec4(0.0, 0.0, 0.0, 1.0);
}
"#;

const DRAW_FS: &str = r#"#version 450 core
in vec2 v_uv;
in float v_opacity;
in vec3 v_mul;
in vec3 v_scr;
in vec4 v_clip_coord;

uniform sampler2D u_tex;
uniform sampler2D u_mask;
uniform int u_use_mask;
uniform vec4 u_channel_flag;
uniform float u_inverted;
uniform vec4 u_uv_bounds;
uniform vec4 u_uv_clamp;

out vec4 frag_color;

void main() {
    vec4 tex = texture(u_tex, v_uv);
    vec3 rgb_mul = tex.rgb * v_mul;
    vec3 rgb = rgb_mul + v_scr * tex.a - rgb_mul * v_scr;
    vec4 col = vec4(rgb * v_opacity, tex.a * v_opacity);

    if (u_use_mask != 0) {
        vec2 mask_uv = v_clip_coord.xy / max(v_clip_coord.w, 1e-6);
        float inside = step(u_uv_bounds.x, mask_uv.x)
            * step(u_uv_bounds.y, mask_uv.y)
            * step(mask_uv.x, u_uv_bounds.z)
            * step(mask_uv.y, u_uv_bounds.w);
        vec2 safe_uv = clamp(mask_uv, u_uv_clamp.xy, u_uv_clamp.zw);
        vec4 mask_sample = texture(u_mask, safe_uv);
        float raw_mask = clamp(dot(mask_sample, u_channel_flag), 0.0, 1.0) * inside;
        float mask_alpha = (u_inverted > 0.5) ? (1.0 - raw_mask) : raw_mask;
        col *= mask_alpha;
    }

    frag_color = col;
}
"#;

/// Viewport framing mode for Live2D models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Live2dAlignment {
    #[default]
    Contain,
    Cover,
    Stretch,
}

/// Summary report returned after loading a Live2D model.
#[derive(Debug, Clone)]
pub struct Live2dLoadReport {
    pub model_path: PathBuf,
    pub drawable_count: usize,
    pub texture_count: usize,
    pub idle_motion_count: usize,
    pub tap_motion_count: usize,
    pub has_physics: bool,
    pub hit_area_count: usize,
    pub canvas_size: [f32; 2],
}

/// Default-pose visible bounding box in model coordinates.
#[derive(Debug, Clone, Copy)]
pub struct ModelBounds {
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
}

impl ModelBounds {
    #[must_use]
    pub fn from_default_pose(canvas: Moc3CanvasInfo, meshes: &[Moc3DrawableMesh]) -> Self {
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
        for mesh in meshes {
            if mesh.opacity() <= 0.01 {
                continue;
            }
            for v in mesh.vertices() {
                let [x, y] = v.position();
                if x.is_finite() && y.is_finite() {
                    min_x = min_x.min(x);
                    min_y = min_y.min(y);
                    max_x = max_x.max(x);
                    max_y = max_y.max(y);
                }
            }
        }
        if max_x > min_x + 1e-3 && max_y > min_y + 1e-3 {
            let pad_x = (max_x - min_x) * 0.08;
            let pad_y = (max_y - min_y) * 0.08;
            return Self {
                min_x: min_x - pad_x,
                max_x: max_x + pad_x,
                min_y: min_y - pad_y,
                max_y: max_y + pad_y,
            };
        }
        let ppu = canvas.pixels_per_unit();
        let (w, h) = if ppu.is_finite() && ppu > 1e-4 {
            (
                (canvas.width() / ppu).max(0.5),
                (canvas.height() / ppu).max(0.5),
            )
        } else {
            (2.0, 2.0)
        };
        Self {
            min_x: -w * 0.5,
            max_x: w * 0.5,
            min_y: -h * 0.5,
            max_y: h * 0.5,
        }
    }

    #[must_use]
    pub fn width(self) -> f32 {
        (self.max_x - self.min_x).max(0.1)
    }

    #[must_use]
    pub fn height(self) -> f32 {
        (self.max_y - self.min_y).max(0.1)
    }

    #[must_use]
    pub fn center(self) -> (f32, f32) {
        (
            (self.min_x + self.max_x) * 0.5,
            (self.min_y + self.max_y) * 0.5,
        )
    }
}

#[derive(Clone)]
struct PreloadedMotion {
    group: String,
    motion: Arc<Motion3>,
    fade_in: Option<f32>,
    fade_out: Option<f32>,
}

struct DrawSlice {
    vertex_offset: usize,
    index_offset: usize,
    index_count: i32,
}

struct DynamicClipContext {
    masks: Vec<i32>,
    inverted: bool,
    drawable_indices: Vec<usize>,
    channel_flag: [f32; 4],
    #[allow(dead_code)]
    layout_rect: [f32; 4],
    clip_bounds: [f32; 4],
    uv_bounds: [f32; 4],
    uv_clamp: [f32; 4],
    matrix_for_mask: [f32; 16],
    matrix_for_draw: [f32; 16],
}

struct BgProgram {
    program: glow::Program,
    u_center: Option<glow::UniformLocation>,
    u_edge: Option<glow::UniformLocation>,
}

struct MaskProgram {
    program: glow::Program,
    u_mvp: Option<glow::UniformLocation>,
    u_tex: Option<glow::UniformLocation>,
    u_channel_flag: Option<glow::UniformLocation>,
    u_clip_bounds: Option<glow::UniformLocation>,
}

struct DrawProgram {
    program: glow::Program,
    u_mvp: Option<glow::UniformLocation>,
    u_clip_matrix: Option<glow::UniformLocation>,
    u_use_mask: Option<glow::UniformLocation>,
    u_tex: Option<glow::UniformLocation>,
    u_mask: Option<glow::UniformLocation>,
    u_channel_flag: Option<glow::UniformLocation>,
    u_inverted: Option<glow::UniformLocation>,
    u_uv_bounds: Option<glow::UniformLocation>,
    u_uv_clamp: Option<glow::UniformLocation>,
}

/// Native OpenGL 4.5 Core Live2D Cubism 3/4/5 renderer.
pub struct Live2dRenderer {
    gl: Arc<glow::Context>,
    runtime: ModelRuntime,
    animator: ModelAnimator,
    pose_part_indices: Vec<usize>,
    idle_motions: Vec<PreloadedMotion>,
    tap_motions: Vec<PreloadedMotion>,
    next_idle_idx: usize,
    next_tap_idx: usize,
    idle_cooldown_sec: f32,
    speed: f32,
    alignment: Live2dAlignment,
    clear_color: [f32; 3],
    viewport_w: u32,
    viewport_h: u32,
    model_bounds: ModelBounds,
    last_mvp: [f32; 16],
    report: Live2dLoadReport,

    bg_prog: BgProgram,
    mask_prog: MaskProgram,
    draw_prog: DrawProgram,
    bg_vao: glow::VertexArray,
    mesh_vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    vbo_capacity: usize,
    ebo_capacity: usize,
    textures: Vec<glow::Texture>,

    mask_fbo: glow::Framebuffer,
    mask_tex: glow::Texture,
    mask_atlas_size: u32,

    vertex_scratch: Vec<u8>,
    mesh_vertex_tmp: Vec<u8>,
    index_scratch: Vec<u8>,
    static_indices_uploaded: bool,
    static_index_offsets: Vec<usize>,
    static_index_counts: Vec<i32>,
    draw_slices: Vec<Option<DrawSlice>>,
    drawable_infos: Vec<DrawableInfo>,
    drawable_to_ctx_scratch: Vec<Option<usize>>,
    destroyed: bool,
}

impl Live2dRenderer {
    /// Loads a `.model3.json` file (or scans `path` if it is a directory for `*.model3.json`).
    pub fn load(gl: Arc<glow::Context>, path: &Path, width: u32, height: u32) -> Result<Self> {
        let model3_path = resolve_model3_path(path)?;
        let model = load_model_runtime(&model3_path)
            .map_err(|e| anyhow!("failed to load Live2D model `{}`: {e}", model3_path.display()))?;

        let (idle_motions, tap_motions) = preload_model_motions(&model);
        let pose_part_indices = collect_pose_part_indices(&model);
        let canvas = model.runtime().canvas();
        let has_physics = model.runtime().physics().is_some();
        let hit_area_count = model.runtime().model().hit_areas().len();
        let drawable_count = model.runtime().meshes().len();
        let texture_count = model.textures().len();

        let report = Live2dLoadReport {
            model_path: model3_path.clone(),
            drawable_count,
            texture_count,
            idle_motion_count: idle_motions.len(),
            tap_motion_count: tap_motions.len(),
            has_physics,
            hit_area_count,
            canvas_size: [canvas.width(), canvas.height()],
        };

        let breath = build_breath_controller(model.runtime());
        let look_at = build_look_at_controller(model.runtime());
        let mut animator = ModelAnimator {
            eye_blink: Some(EyeBlink::new(4.2, 0.09, 0.05, 0.14)),
            breath: Some(breath),
            look_at: Some(look_at),
            ..ModelAnimator::default()
        };

        let mut runtime = model.runtime().clone();
        runtime.stabilize_physics();
        let _ = animator.update(&mut runtime, 0.0);
        for &part_idx in &pose_part_indices {
            if let Some(cur) = runtime.part_opacity_by_index(part_idx) {
                runtime.set_part_opacity_by_index(part_idx, if cur >= 0.5 { 1.0 } else { 0.0 });
            }
        }
        runtime.apply_pose(10.0);
        for &part_idx in &pose_part_indices {
            runtime.set_part_opacity_by_index(part_idx, 1.0);
        }
        let _ = runtime.update_meshes();
        let model_bounds = ModelBounds::from_default_pose(canvas, runtime.meshes());

        // Compile GLSL 450 Core programs.
        let bg_program = compile_program(&gl, BG_VS, BG_FS, "live2d-bg")?;
        let mask_program = compile_program(&gl, MASK_VS, MASK_FS, "live2d-mask")?;
        let draw_program = compile_program(&gl, DRAW_VS, DRAW_FS, "live2d-draw")?;

        let bg_prog = unsafe {
            BgProgram {
                u_center: gl.get_uniform_location(bg_program, "u_center"),
                u_edge: gl.get_uniform_location(bg_program, "u_edge"),
                program: bg_program,
            }
        };
        let mask_prog = unsafe {
            MaskProgram {
                u_mvp: gl.get_uniform_location(mask_program, "u_mvp"),
                u_tex: gl.get_uniform_location(mask_program, "u_tex"),
                u_channel_flag: gl.get_uniform_location(mask_program, "u_channel_flag"),
                u_clip_bounds: gl.get_uniform_location(mask_program, "u_clip_bounds"),
                program: mask_program,
            }
        };
        let draw_prog = unsafe {
            DrawProgram {
                u_mvp: gl.get_uniform_location(draw_program, "u_mvp"),
                u_clip_matrix: gl.get_uniform_location(draw_program, "u_clip_matrix"),
                u_use_mask: gl.get_uniform_location(draw_program, "u_use_mask"),
                u_tex: gl.get_uniform_location(draw_program, "u_tex"),
                u_mask: gl.get_uniform_location(draw_program, "u_mask"),
                u_channel_flag: gl.get_uniform_location(draw_program, "u_channel_flag"),
                u_inverted: gl.get_uniform_location(draw_program, "u_inverted"),
                u_uv_bounds: gl.get_uniform_location(draw_program, "u_uv_bounds"),
                u_uv_clamp: gl.get_uniform_location(draw_program, "u_uv_clamp"),
                program: draw_program,
            }
        };

        // Upload premultiplied-alpha textures.
        let mut textures = Vec::with_capacity(model.textures().len());
        for decoded in model.textures() {
            let premul = premultiply_rgba8(decoded.rgba());
            let tex = unsafe {
                let t = gl
                    .create_texture()
                    .map_err(|e| anyhow!("glCreateTexture failed for Live2D atlas: {e}"))?;
                gl.bind_texture(glow::TEXTURE_2D, Some(t));
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
                gl.tex_image_2d(
                    glow::TEXTURE_2D,
                    0,
                    glow::RGBA8 as i32,
                    decoded.width().max(1) as i32,
                    decoded.height().max(1) as i32,
                    0,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelUnpackData::Slice(Some(&premul)),
                );
                gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MIN_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_MAG_FILTER,
                    glow::LINEAR as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_S,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.tex_parameter_i32(
                    glow::TEXTURE_2D,
                    glow::TEXTURE_WRAP_T,
                    glow::CLAMP_TO_EDGE as i32,
                );
                gl.bind_texture(glow::TEXTURE_2D, None);
                t
            };
            textures.push(tex);
        }
        // Free uncompressed CPU texture atlases right after GPU upload.
        drop(model);

        let vbo_capacity = 256 * 1024;
        let ebo_capacity = 64 * 1024;

        let (bg_vao, mesh_vao, vbo, ebo) = unsafe {
            let bg_vao = gl
                .create_vertex_array()
                .map_err(|e| anyhow!("create bg VAO failed: {e}"))?;
            let mesh_vao = gl
                .create_vertex_array()
                .map_err(|e| anyhow!("create mesh VAO failed: {e}"))?;
            let vbo = gl
                .create_buffer()
                .map_err(|e| anyhow!("create Live2D VBO failed: {e}"))?;
            let ebo = gl
                .create_buffer()
                .map_err(|e| anyhow!("create Live2D EBO failed: {e}"))?;

            gl.bind_vertex_array(Some(mesh_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_size(glow::ARRAY_BUFFER, vbo_capacity as i32, glow::DYNAMIC_DRAW);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_size(
                glow::ELEMENT_ARRAY_BUFFER,
                ebo_capacity as i32,
                glow::STATIC_DRAW,
            );

            let stride = DrawableVertex::STRIDE as i32;
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, stride, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, stride, 8);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 16);
            gl.enable_vertex_attrib_array(3);
            gl.vertex_attrib_pointer_f32(3, 3, glow::FLOAT, false, stride, 20);
            gl.enable_vertex_attrib_array(4);
            gl.vertex_attrib_pointer_f32(4, 3, glow::FLOAT, false, stride, 32);

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            (bg_vao, mesh_vao, vbo, ebo)
        };

        let (mask_fbo, mask_tex) = create_mask_fbo(&gl, INITIAL_MASK_ATLAS_SIZE)?;
        let vw = width.max(1);
        let vh = height.max(1);
        let last_mvp = compute_model_mvp(model_bounds, vw, vh, Live2dAlignment::Contain);

        info!(
            model = %report.model_path.display(),
            drawables = report.drawable_count,
            textures = report.texture_count,
            idle = report.idle_motion_count,
            tap = report.tap_motion_count,
            physics = report.has_physics,
            "loaded Live2D model"
        );

        Ok(Self {
            gl,
            runtime,
            animator,
            pose_part_indices,
            idle_motions,
            tap_motions,
            next_idle_idx: 0,
            next_tap_idx: 0,
            idle_cooldown_sec: 1.5,
            speed: 1.0,
            alignment: Live2dAlignment::Contain,
            clear_color: [0.08, 0.09, 0.12],
            viewport_w: vw,
            viewport_h: vh,
            model_bounds,
            last_mvp,
            report,
            bg_prog,
            mask_prog,
            draw_prog,
            bg_vao,
            mesh_vao,
            vbo,
            ebo,
            vbo_capacity,
            ebo_capacity,
            textures,
            mask_fbo,
            mask_tex,
            mask_atlas_size: INITIAL_MASK_ATLAS_SIZE,
            vertex_scratch: Vec::with_capacity(vbo_capacity),
            mesh_vertex_tmp: Vec::with_capacity(16 * 1024),
            index_scratch: Vec::with_capacity(ebo_capacity),
            static_indices_uploaded: false,
            static_index_offsets: Vec::with_capacity(drawable_count),
            static_index_counts: Vec::with_capacity(drawable_count),
            draw_slices: Vec::with_capacity(drawable_count),
            drawable_infos: Vec::with_capacity(drawable_count),
            drawable_to_ctx_scratch: Vec::with_capacity(drawable_count),
            destroyed: false,
        })
    }

    #[must_use]
    /// Render `frames` headless steps to an offscreen FBO and read back top-down RGBA8 pixels.
    pub fn render_to_rgba(&mut self, width: u32, height: u32, frames: u32, dt: f32) -> Result<Vec<u8>> {
        let fbo = crate::Fbo::allocate(&self.gl, width, height, false)?;
        for _ in 0..frames.max(1) {
            self.update_and_render(dt, Some(fbo.fbo), width, height);
        }
        let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
        unsafe {
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo.fbo));
            self.gl.read_pixels(
                0,
                0,
                width as i32,
                height as i32,
                glow::RGBA,
                glow::UNSIGNED_BYTE,
                glow::PixelPackData::Slice(Some(&mut rgba)),
            );
            self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        fbo.destroy(&self.gl);
        let row_bytes = (width as usize) * 4;
        for y in 0..(height as usize / 2) {
            let (top, bot) = rgba.split_at_mut((height as usize - 1 - y) * row_bytes);
            top[y * row_bytes..(y + 1) * row_bytes].swap_with_slice(&mut bot[..row_bytes]);
        }
        Ok(rgba)
    }

    pub fn report(&self) -> &Live2dLoadReport {
        &self.report
    }

    pub fn set_alignment(&mut self, alignment: Live2dAlignment) {
        self.alignment = alignment;
    }

    pub fn set_clear_color(&mut self, rgb: [f32; 3]) {
        self.clear_color = [
            rgb[0].clamp(0.0, 1.0),
            rgb[1].clamp(0.0, 1.0),
            rgb[2].clamp(0.0, 1.0),
        ];
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        self.viewport_w = w.max(1);
        self.viewport_h = h.max(1);
    }

    pub fn set_speed(&mut self, speed: f32) {
        if speed.is_finite() {
            self.speed = speed.clamp(0.0, 8.0);
        }
    }

    /// Updates cursor look-at target (`nx`, `ny` normalized in `[0.0, 1.0]`, top-left origin).
    pub fn set_cursor(&mut self, nx: f32, ny: f32) {
        if let Some(look_at) = &mut self.animator.look_at {
            let tx = (nx.clamp(0.0, 1.0) * 2.0 - 1.0).clamp(-1.0, 1.0);
            let ty = (1.0 - ny.clamp(0.0, 1.0) * 2.0).clamp(-1.0, 1.0);
            look_at.set_target(tx, ty);
        }
    }

    /// Hit-tests normalized click coordinates `(nx, ny)` and plays a matching tap motion.
    pub fn on_click(&mut self, nx: f32, ny: f32) {
        let ndc_x = nx.clamp(0.0, 1.0) * 2.0 - 1.0;
        let ndc_y = 1.0 - ny.clamp(0.0, 1.0) * 2.0;
        let sx = self.last_mvp[0];
        let sy = self.last_mvp[5];
        if sx.abs() < 1e-6 || sy.abs() < 1e-6 {
            return;
        }
        let model_x = (ndc_x - self.last_mvp[12]) / sx;
        let model_y = (ndc_y - self.last_mvp[13]) / sy;

        let hit_name = self
            .runtime
            .hit_test(model_x, model_y)
            .map(|hit| hit.name().to_ascii_lowercase());

        if self.tap_motions.is_empty() {
            return;
        }

        let chosen = if let Some(ref name) = hit_name {
            self.tap_motions
                .iter()
                .find(|m| m.group.to_ascii_lowercase().contains(name))
                .or_else(|| {
                    let idx = self.next_tap_idx % self.tap_motions.len();
                    self.next_tap_idx = self.next_tap_idx.wrapping_add(1);
                    self.tap_motions.get(idx)
                })
        } else if self.runtime.model().hit_areas().is_empty() {
            let hit_any = self.runtime.meshes().iter().any(|m| {
                m.opacity() > 0.05 && {
                    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
                    for v in m.vertices() {
                        let [vx, vy] = v.position();
                        x0 = x0.min(vx);
                        y0 = y0.min(vy);
                        x1 = x1.max(vx);
                        y1 = y1.max(vy);
                    }
                    model_x >= x0 && model_x <= x1 && model_y >= y0 && model_y <= y1
                }
            });
            if hit_any {
                let idx = self.next_tap_idx % self.tap_motions.len();
                self.next_tap_idx = self.next_tap_idx.wrapping_add(1);
                self.tap_motions.get(idx)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(motion) = chosen {
            let player = make_smooth_once_player(motion);
            self.animator.motions.play(player, MotionPriority::Normal);
            self.idle_cooldown_sec = 3.5;
        }
    }

    /// Advances animation/physics/pose by `dt * speed` and renders into `target_fbo`.
    pub fn update_and_render(
        &mut self,
        dt: f32,
        target_fbo: Option<glow::Framebuffer>,
        target_w: u32,
        target_h: u32,
    ) {
        if self.destroyed {
            return;
        }
        let step_dt = if dt.is_finite() {
            (dt.max(0.0) * self.speed).clamp(0.0, 0.1)
        } else {
            0.0
        };
        // the same frame is drawn again with dt 0 for every further monitor
        if step_dt > 0.0 {
            self.step(step_dt);
        }

        let vw = target_w.max(1);
        let vh = target_h.max(1);
        self.viewport_w = vw;
        self.viewport_h = vh;

        let mvp = compute_model_mvp(self.model_bounds, vw, vh, self.alignment);
        self.last_mvp = mvp;

        // 1. Gather drawables, sort back-to-front, and upload vertex/index buffers.
        let meshes = self.runtime.meshes();
        self.drawable_infos.clear();
        self.drawable_infos
            .extend(meshes.iter().map(DrawableInfo::from_mesh));
        let sorted_indices = draw_order_indices(&self.drawable_infos);

        let indices_dirty = !self.static_indices_uploaded
            || self.static_index_counts.len() != meshes.len()
            || meshes
                .iter()
                .zip(self.static_index_counts.iter())
                .any(|(m, &c)| m.indices().len() as i32 != c);

        self.vertex_scratch.clear();
        if indices_dirty {
            self.index_scratch.clear();
            self.static_index_offsets.clear();
            self.static_index_counts.clear();
            self.static_index_offsets.resize(meshes.len(), 0);
            self.static_index_counts.resize(meshes.len(), 0);
        }
        self.draw_slices.clear();
        self.draw_slices.resize_with(meshes.len(), || None);

        for (idx, mesh) in meshes.iter().enumerate() {
            let idx_len = mesh.indices().len();
            if mesh.vertices().is_empty() || idx_len == 0 {
                continue;
            }
            let vertex_offset = self.vertex_scratch.len();
            encode_vertices_from_drawable(mesh, &mut self.mesh_vertex_tmp);
            self.vertex_scratch.extend_from_slice(&self.mesh_vertex_tmp);

            let index_offset = if indices_dirty {
                while !self.index_scratch.len().is_multiple_of(4) {
                    self.index_scratch.push(0);
                }
                let off = self.index_scratch.len();
                let idx_bytes = encode_indices(mesh.indices());
                self.index_scratch.extend_from_slice(&idx_bytes);
                self.static_index_offsets[idx] = off;
                self.static_index_counts[idx] = idx_len as i32;
                off
            } else {
                self.static_index_offsets[idx]
            };

            self.draw_slices[idx] = Some(DrawSlice {
                vertex_offset,
                index_offset,
                index_count: idx_len as i32,
            });
        }

        let gl = &self.gl;
        unsafe {
            gl.bind_vertex_array(Some(self.mesh_vao));
            if indices_dirty {
                while !self.index_scratch.len().is_multiple_of(4) {
                    self.index_scratch.push(0);
                }
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));
                if self.index_scratch.len() > self.ebo_capacity {
                    self.ebo_capacity = self.index_scratch.len().next_power_of_two();
                    gl.buffer_data_size(
                        glow::ELEMENT_ARRAY_BUFFER,
                        self.ebo_capacity as i32,
                        glow::STATIC_DRAW,
                    );
                }
                if !self.index_scratch.is_empty() {
                    gl.buffer_sub_data_u8_slice(
                        glow::ELEMENT_ARRAY_BUFFER,
                        0,
                        &self.index_scratch,
                    );
                }
                self.static_indices_uploaded = true;
            }

            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            if self.vertex_scratch.len() > self.vbo_capacity {
                self.vbo_capacity = self.vertex_scratch.len().next_power_of_two();
                gl.buffer_data_size(
                    glow::ARRAY_BUFFER,
                    self.vbo_capacity as i32,
                    glow::DYNAMIC_DRAW,
                );
            }
            if !self.vertex_scratch.is_empty() {
                gl.buffer_sub_data_u8_slice(glow::ARRAY_BUFFER, 0, &self.vertex_scratch);
            }
        }

        // 2. Build 4-channel RGBA clipping mask plan (OpenGL bottom-up UV matches NDC).
        let mut clip_contexts = build_dynamic_clip_plan(&self.drawable_infos, self.mask_atlas_size);
        if clip_contexts.len() > INITIAL_CLIP_CAPACITY
            && self.mask_atlas_size < LARGE_MASK_ATLAS_SIZE
        {
            if let Ok((new_fbo, new_tex)) = create_mask_fbo(gl, LARGE_MASK_ATLAS_SIZE) {
                unsafe {
                    gl.delete_framebuffer(self.mask_fbo);
                    gl.delete_texture(self.mask_tex);
                }
                self.mask_fbo = new_fbo;
                self.mask_tex = new_tex;
                self.mask_atlas_size = LARGE_MASK_ATLAS_SIZE;
                clip_contexts = build_dynamic_clip_plan(&self.drawable_infos, self.mask_atlas_size);
                debug!("upgraded Live2D clipping mask atlas to 2048x2048");
            }
        }

        self.drawable_to_ctx_scratch.clear();
        self.drawable_to_ctx_scratch.resize(meshes.len(), None);
        for (ctx_idx, ctx) in clip_contexts.iter().enumerate() {
            for &d_idx in &ctx.drawable_indices {
                if let Some(slot) = self.drawable_to_ctx_scratch.get_mut(d_idx) {
                    *slot = Some(ctx_idx);
                }
            }
        }

        let stride = DrawableVertex::STRIDE as i32;
        unsafe {
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::SCISSOR_TEST);
            gl.enable(glow::BLEND);

            // 3. Render clipping mask atlas pass (when needed).
            if !clip_contexts.is_empty() {
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.mask_fbo));
                gl.viewport(
                    0,
                    0,
                    self.mask_atlas_size as i32,
                    self.mask_atlas_size as i32,
                );
                gl.clear_color(0.0, 0.0, 0.0, 0.0);
                gl.clear(glow::COLOR_BUFFER_BIT);
                gl.blend_func_separate(glow::ONE, glow::ONE, glow::ONE, glow::ONE);

                gl.use_program(Some(self.mask_prog.program));
                gl.active_texture(glow::TEXTURE0);
                gl.uniform_1_i32(self.mask_prog.u_tex.as_ref(), 0);
                gl.bind_vertex_array(Some(self.mesh_vao));
                gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));

                for ctx in &clip_contexts {
                    gl.uniform_matrix_4_f32_slice(
                        self.mask_prog.u_mvp.as_ref(),
                        false,
                        &ctx.matrix_for_mask,
                    );
                    gl.uniform_4_f32_slice(
                        self.mask_prog.u_channel_flag.as_ref(),
                        &ctx.channel_flag,
                    );
                    gl.uniform_4_f32_slice(
                        self.mask_prog.u_clip_bounds.as_ref(),
                        &ctx.clip_bounds,
                    );

                    for &raw_mask_idx in &ctx.masks {
                        let Ok(mask_idx) = usize::try_from(raw_mask_idx) else {
                            continue;
                        };
                        let Some(info) = self.drawable_infos.get(mask_idx) else {
                            continue;
                        };
                        let Ok(tex_idx) = usize::try_from(info.texture_index()) else {
                            continue;
                        };
                        let (Some(&tex), Some(slice)) = (
                            self.textures.get(tex_idx),
                            self.draw_slices.get(mask_idx).and_then(Option::as_ref),
                        ) else {
                            continue;
                        };

                        bind_vertex_offsets(gl, slice.vertex_offset as i32, stride);
                        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                        gl.draw_elements(
                            glow::TRIANGLES,
                            slice.index_count,
                            glow::UNSIGNED_SHORT,
                            slice.index_offset as i32,
                        );
                    }
                }
            }

            // 4. Main pass: studio radial backdrop + sorted Live2D drawables.
            gl.bind_framebuffer(glow::FRAMEBUFFER, target_fbo);
            gl.viewport(0, 0, vw as i32, vh as i32);
            gl.clear_color(
                self.clear_color[0],
                self.clear_color[1],
                self.clear_color[2],
                1.0,
            );
            gl.clear(glow::COLOR_BUFFER_BIT);

            // Studio vignette backdrop.
            gl.disable(glow::BLEND);
            gl.use_program(Some(self.bg_prog.program));
            let c = self.clear_color;
            gl.uniform_3_f32(
                self.bg_prog.u_center.as_ref(),
                (c[0] + 0.07).min(1.0),
                (c[1] + 0.08).min(1.0),
                (c[2] + 0.10).min(1.0),
            );
            gl.uniform_3_f32(
                self.bg_prog.u_edge.as_ref(),
                c[0] * 0.65,
                c[1] * 0.65,
                c[2] * 0.65,
            );
            gl.bind_vertex_array(Some(self.bg_vao));
            gl.draw_arrays(glow::TRIANGLES, 0, 3);

            // Sorted Live2D art meshes.
            gl.enable(glow::BLEND);
            gl.use_program(Some(self.draw_prog.program));
            gl.uniform_matrix_4_f32_slice(self.draw_prog.u_mvp.as_ref(), false, &mvp);
            gl.uniform_1_i32(self.draw_prog.u_tex.as_ref(), 0);
            gl.uniform_1_i32(self.draw_prog.u_mask.as_ref(), 1);

            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.mask_tex));
            gl.active_texture(glow::TEXTURE0);

            gl.bind_vertex_array(Some(self.mesh_vao));
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.vbo));
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(self.ebo));

            let mut last_blend: Option<Moc3DrawableBlendMode> = None;
            let mut last_tex: Option<glow::Texture> = None;
            let mut last_ctx: Option<Option<usize>> = None;

            for &d_idx in &sorted_indices {
                let Some(info) = self.drawable_infos.get(d_idx) else {
                    continue;
                };
                if !info.is_visible() {
                    continue;
                }
                let Ok(tex_idx) = usize::try_from(info.texture_index()) else {
                    continue;
                };
                let (Some(&tex), Some(slice)) = (
                    self.textures.get(tex_idx),
                    self.draw_slices.get(d_idx).and_then(Option::as_ref),
                ) else {
                    continue;
                };

                let mode = info.blend_mode();
                if last_blend != Some(mode) {
                    apply_blend_mode(gl, mode);
                    last_blend = Some(mode);
                }

                let ctx_opt = self.drawable_to_ctx_scratch.get(d_idx).copied().flatten();
                if last_ctx != Some(ctx_opt) {
                    if let Some(ctx_idx) = ctx_opt {
                        let ctx = &clip_contexts[ctx_idx];
                        gl.uniform_1_i32(self.draw_prog.u_use_mask.as_ref(), 1);
                        gl.uniform_matrix_4_f32_slice(
                            self.draw_prog.u_clip_matrix.as_ref(),
                            false,
                            &ctx.matrix_for_draw,
                        );
                        gl.uniform_4_f32_slice(
                            self.draw_prog.u_channel_flag.as_ref(),
                            &ctx.channel_flag,
                        );
                        gl.uniform_1_f32(
                            self.draw_prog.u_inverted.as_ref(),
                            if ctx.inverted { 1.0 } else { 0.0 },
                        );
                        gl.uniform_4_f32_slice(
                            self.draw_prog.u_uv_bounds.as_ref(),
                            &ctx.uv_bounds,
                        );
                        gl.uniform_4_f32_slice(
                            self.draw_prog.u_uv_clamp.as_ref(),
                            &ctx.uv_clamp,
                        );
                    } else {
                        gl.uniform_1_i32(self.draw_prog.u_use_mask.as_ref(), 0);
                    }
                    last_ctx = Some(ctx_opt);
                }

                if last_tex != Some(tex) {
                    gl.bind_texture(glow::TEXTURE_2D, Some(tex));
                    last_tex = Some(tex);
                }

                bind_vertex_offsets(gl, slice.vertex_offset as i32, stride);
                gl.draw_elements(
                    glow::TRIANGLES,
                    slice.index_count,
                    glow::UNSIGNED_SHORT,
                    slice.index_offset as i32,
                );
            }

            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
            gl.use_program(None);
        }
    }

    /// Releases all OpenGL objects owned by this renderer.
    pub fn destroy(&mut self) {
        if self.destroyed {
            return;
        }
        self.destroyed = true;
        let gl = &self.gl;
        unsafe {
            gl.delete_program(self.bg_prog.program);
            gl.delete_program(self.mask_prog.program);
            gl.delete_program(self.draw_prog.program);
            gl.delete_vertex_array(self.bg_vao);
            gl.delete_vertex_array(self.mesh_vao);
            gl.delete_buffer(self.vbo);
            gl.delete_buffer(self.ebo);
            for tex in self.textures.drain(..) {
                gl.delete_texture(tex);
            }
            gl.delete_framebuffer(self.mask_fbo);
            gl.delete_texture(self.mask_tex);
        }
    }

    fn step(&mut self, dt: f32) {
        if self.animator.motions.is_empty() && !self.idle_motions.is_empty() {
            self.idle_cooldown_sec -= dt;
            if self.idle_cooldown_sec <= 0.0 {
                let idx = self.next_idle_idx % self.idle_motions.len();
                self.next_idle_idx = self.next_idle_idx.wrapping_add(1);
                let entry = &self.idle_motions[idx];
                let duration = entry.motion.meta().duration();
                let player = make_smooth_once_player(entry);
                self.animator.motions.play(player, MotionPriority::Idle);
                self.idle_cooldown_sec = if duration < 3.0 { 4.5 } else { 1.2 };
            }
        }

        let runtime = &mut self.runtime;
        runtime.reset_parameters();
        runtime.reset_part_opacities();
        runtime.set_opacity(1.0);

        self.animator.motions.tick(dt);
        self.animator.motions.apply(runtime);
        if let Some(blink) = &mut self.animator.eye_blink {
            blink.update(runtime, &self.animator.motions, dt);
        }
        self.animator.expressions.tick(dt);
        self.animator.expressions.apply(runtime);
        if let Some(breath) = &mut self.animator.breath {
            breath.update(runtime, dt);
        }
        if let Some(look_at) = &mut self.animator.look_at {
            look_at.update(runtime, dt);
        }
        if let Some(lip_sync) = &self.animator.lip_sync {
            lip_sync.apply(runtime);
        }
        runtime.apply_parameter_overrides();
        runtime.apply_physics(dt);

        // Snap Pose3 part opacities to crisp binary before crossfading to prevent double-fade ghosting.
        for &part_idx in &self.pose_part_indices {
            if let Some(cur) = runtime.part_opacity_by_index(part_idx) {
                runtime.set_part_opacity_by_index(part_idx, if cur >= 0.5 { 1.0 } else { 0.0 });
            }
        }
        runtime.apply_pose(dt);
        for &part_idx in &self.pose_part_indices {
            runtime.set_part_opacity_by_index(part_idx, 1.0);
        }

        let _ = runtime.update_meshes();
    }
}

impl Drop for Live2dRenderer {
    fn drop(&mut self) {
        self.destroy();
    }
}

fn resolve_model3_path(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    if path.is_dir() {
        if let Some(found) = find_model3_recursive(path, 3) {
            return Ok(found);
        }
        bail!("no *.model3.json found under `{}`", path.display());
    }
    bail!("Live2D path does not exist: `{}`", path.display());
}

fn find_model3_recursive(dir: &Path, depth: u32) -> Option<PathBuf> {
    let entries = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_file() {
            if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                if name.to_ascii_lowercase().ends_with(".model3.json") {
                    return Some(p);
                }
            }
        } else if p.is_dir() && depth > 0 {
            subdirs.push(p);
        }
    }
    subdirs.sort();
    for sd in subdirs {
        if let Some(found) = find_model3_recursive(&sd, depth - 1) {
            return Some(found);
        }
    }
    None
}

unsafe fn bind_vertex_offsets(gl: &glow::Context, base: i32, stride: i32) {
    unsafe {
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, stride, base);
        gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, stride, base + 8);
        gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, base + 16);
        gl.vertex_attrib_pointer_f32(3, 3, glow::FLOAT, false, stride, base + 20);
        gl.vertex_attrib_pointer_f32(4, 3, glow::FLOAT, false, stride, base + 32);
    }
}

unsafe fn apply_blend_mode(gl: &glow::Context, mode: Moc3DrawableBlendMode) {
    unsafe {
        match mode {
            Moc3DrawableBlendMode::Normal => {
                gl.blend_func_separate(
                    glow::ONE,
                    glow::ONE_MINUS_SRC_ALPHA,
                    glow::ONE,
                    glow::ONE_MINUS_SRC_ALPHA,
                );
            }
            Moc3DrawableBlendMode::Additive => {
                gl.blend_func_separate(glow::ONE, glow::ONE, glow::ZERO, glow::ONE);
            }
            Moc3DrawableBlendMode::Multiplicative => {
                gl.blend_func_separate(
                    glow::DST_COLOR,
                    glow::ONE_MINUS_SRC_ALPHA,
                    glow::ZERO,
                    glow::ONE,
                );
            }
        }
    }
}

fn compile_program(
    gl: &glow::Context,
    vs_src: &str,
    fs_src: &str,
    label: &str,
) -> Result<glow::Program> {
    unsafe {
        let vs = gl
            .create_shader(glow::VERTEX_SHADER)
            .map_err(|e| anyhow!("{label} create vs: {e}"))?;
        gl.shader_source(vs, vs_src);
        gl.compile_shader(vs);
        if !gl.get_shader_compile_status(vs) {
            let log = gl.get_shader_info_log(vs);
            gl.delete_shader(vs);
            bail!("{label} vertex shader compile failed: {log}");
        }

        let fs = gl
            .create_shader(glow::FRAGMENT_SHADER)
            .map_err(|e| anyhow!("{label} create fs: {e}"))?;
        gl.shader_source(fs, fs_src);
        gl.compile_shader(fs);
        if !gl.get_shader_compile_status(fs) {
            let log = gl.get_shader_info_log(fs);
            gl.delete_shader(vs);
            gl.delete_shader(fs);
            bail!("{label} fragment shader compile failed: {log}");
        }

        let program = gl
            .create_program()
            .map_err(|e| anyhow!("{label} create program: {e}"))?;
        gl.attach_shader(program, vs);
        gl.attach_shader(program, fs);
        gl.link_program(program);
        gl.delete_shader(vs);
        gl.delete_shader(fs);
        if !gl.get_program_link_status(program) {
            let log = gl.get_program_info_log(program);
            gl.delete_program(program);
            bail!("{label} program link failed: {log}");
        }
        Ok(program)
    }
}

fn create_mask_fbo(gl: &glow::Context, size: u32) -> Result<(glow::Framebuffer, glow::Texture)> {
    unsafe {
        let tex = gl
            .create_texture()
            .map_err(|e| anyhow!("create mask texture: {e}"))?;
        gl.bind_texture(glow::TEXTURE_2D, Some(tex));
        gl.tex_image_2d(
            glow::TEXTURE_2D,
            0,
            glow::RGBA8 as i32,
            size as i32,
            size as i32,
            0,
            glow::RGBA,
            glow::UNSIGNED_BYTE,
            glow::PixelUnpackData::Slice(None),
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MIN_FILTER,
            glow::LINEAR as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_MAG_FILTER,
            glow::LINEAR as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_S,
            glow::CLAMP_TO_EDGE as i32,
        );
        gl.tex_parameter_i32(
            glow::TEXTURE_2D,
            glow::TEXTURE_WRAP_T,
            glow::CLAMP_TO_EDGE as i32,
        );

        let fbo = gl
            .create_framebuffer()
            .map_err(|e| anyhow!("create mask FBO: {e}"))?;
        gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
        gl.framebuffer_texture_2d(
            glow::FRAMEBUFFER,
            glow::COLOR_ATTACHMENT0,
            glow::TEXTURE_2D,
            Some(tex),
            0,
        );
        let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
        gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        gl.bind_texture(glow::TEXTURE_2D, None);
        if status != glow::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(fbo);
            gl.delete_texture(tex);
            bail!("Live2D mask FBO incomplete: 0x{status:x}");
        }
        Ok((fbo, tex))
    }
}

fn find_param_id(runtime: &ModelRuntime, candidates: &[&str]) -> Option<String> {
    for &cand in candidates {
        if let Some(found) = runtime
            .parameter_ids()
            .iter()
            .find(|id| id.eq_ignore_ascii_case(cand))
        {
            return Some(found.clone());
        }
    }
    None
}

fn build_breath_controller(runtime: &ModelRuntime) -> Breath {
    let mut params = Vec::new();
    if let Some(id) = find_param_id(runtime, &["ParamBreath", "PARAM_BREATH"]) {
        params.push(BreathParameter::new(id, 0.5, 0.5, 3.2, 1.0));
    }
    if let Some(id) = find_param_id(runtime, &["ParamAngleZ", "PARAM_ANGLE_Z"]) {
        params.push(BreathParameter::new(id, 0.0, 2.2, 6.4, 0.6));
    }
    Breath::new(params)
}

fn build_look_at_controller(runtime: &ModelRuntime) -> LookAt {
    let mut bindings = Vec::new();
    let specs: &[(&[&str], [f32; 2])] = &[
        (&["ParamAngleX", "PARAM_ANGLE_X"], [26.0, 0.0]),
        (&["ParamAngleY", "PARAM_ANGLE_Y"], [0.0, 22.0]),
        (&["ParamAngleZ", "PARAM_ANGLE_Z"], [-7.0, 0.0]),
        (&["ParamBodyAngleX", "PARAM_BODY_ANGLE_X"], [9.0, 0.0]),
        (&["ParamEyeBallX", "PARAM_EYE_BALL_X"], [1.0, 0.0]),
        (&["ParamEyeBallY", "PARAM_EYE_BALL_Y"], [0.0, 1.0]),
    ];
    for &(names, scale) in specs {
        if let Some(id) = find_param_id(runtime, names) {
            bindings.push((id, scale));
        }
    }
    let mut look = LookAt::default();
    look.set_response(7.5);
    if !bindings.is_empty() {
        look.set_bindings(bindings);
    }
    look
}

fn collect_pose_part_indices(model: &RuntimeModel) -> Vec<usize> {
    let mut indices = Vec::new();
    let (Some(model_dir), Some(pose_file)) = (model.model_dir(), model.runtime().model().pose())
    else {
        return indices;
    };
    let Ok(src) = std::fs::read_to_string(model_dir.join(pose_file)) else {
        return indices;
    };
    let Ok(pose) = Pose3::from_json_str(&src) else {
        return indices;
    };
    for group in pose.groups() {
        for part in group {
            if let Some(idx) = model.runtime().part_index(part.id())
                && !indices.contains(&idx)
            {
                indices.push(idx);
            }
            for link in part.links() {
                if let Some(idx) = model.runtime().part_index(link)
                    && !indices.contains(&idx)
                {
                    indices.push(idx);
                }
            }
        }
    }
    indices
}

fn preload_model_motions(model: &RuntimeModel) -> (Vec<PreloadedMotion>, Vec<PreloadedMotion>) {
    let mut idle = Vec::new();
    let mut tap = Vec::new();
    let Some(model_dir) = model.model_dir() else {
        return (idle, tap);
    };

    for (group, refs) in model.runtime().model().motions() {
        let is_idle = group.eq_ignore_ascii_case("idle");
        for mref in refs {
            let path = model_dir.join(mref.file());
            let Ok(motion) = load_motion(&path) else {
                continue;
            };
            let entry = PreloadedMotion {
                group: group.clone(),
                motion: Arc::new(motion),
                fade_in: mref.fade_in_time(),
                fade_out: mref.fade_out_time(),
            };
            if is_idle {
                idle.push(entry);
            } else {
                tap.push(entry);
            }
        }
    }
    (idle, tap)
}

fn make_smooth_once_player(entry: &PreloadedMotion) -> MotionPlayer {
    let duration = entry.motion.meta().duration().max(0.1);
    let max_fade = (duration * 0.28).min(0.55);
    let raw_in = entry.fade_in.unwrap_or_else(|| entry.motion.fade_in_time());
    let raw_out = entry
        .fade_out
        .unwrap_or_else(|| entry.motion.fade_out_time());
    let fade_in = raw_in.min(max_fade).max(0.18_f32.min(max_fade));
    let fade_out = raw_out.min(max_fade).max(0.22_f32.min(max_fade));
    let mut player = MotionPlayer::new_once((*entry.motion).clone());
    player.set_loop_fade_in(false);
    player.set_fade_times(fade_in, fade_out);
    player
}

/// Computes an aspect-correct column-major 4x4 projection mapping Live2D model coordinates to
/// OpenGL NDC `[-1, 1] x [-1, 1]`.
#[must_use]
pub fn compute_model_mvp(
    bounds: ModelBounds,
    viewport_width: u32,
    viewport_height: u32,
    alignment: Live2dAlignment,
) -> [f32; 16] {
    let model_w = bounds.width();
    let model_h = bounds.height();
    let (cx, cy) = bounds.center();

    let vp_aspect = (viewport_width.max(1) as f32) / (viewport_height.max(1) as f32);
    let model_aspect = model_w / model_h;

    let (scale_x, scale_y) = match alignment {
        Live2dAlignment::Stretch => (2.0 / model_w, 2.0 / model_h),
        Live2dAlignment::Cover => {
            if vp_aspect >= model_aspect {
                let sx = 2.0 / model_w;
                (sx, sx * vp_aspect)
            } else {
                let sy = 2.0 / model_h;
                (sy / vp_aspect, sy)
            }
        }
        Live2dAlignment::Contain => {
            if vp_aspect >= model_aspect {
                let sy = 2.0 / model_h;
                (sy / vp_aspect, sy)
            } else {
                let sx = 2.0 / model_w;
                (sx, sx * vp_aspect)
            }
        }
    };

    let tx = -cx * scale_x;
    let ty = -cy * scale_y;

    [
        scale_x, 0.0, 0.0, 0.0, // col 0
        0.0, scale_y, 0.0, 0.0, // col 1
        0.0, 0.0, 1.0, 0.0, // col 2
        tx, ty, 0.0, 1.0, // col 3
    ]
}

fn pack_dynamic_clip_slots(total: usize) -> Vec<([f32; 4], [f32; 4])> {
    const CHANNEL_FLAGS: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut out = Vec::with_capacity(total);
    for (ch, &flag) in CHANNEL_FLAGS.iter().enumerate() {
        let ch_count = total / 4 + usize::from(ch < total % 4);
        if ch_count == 0 {
            continue;
        }
        let (cols, rows) = match ch_count {
            1 => (1usize, 1usize),
            2 => (2, 1),
            3 | 4 => (2, 2),
            5..=9 => (3, 3),
            n => {
                let c = (n as f32).sqrt().ceil().max(1.0) as usize;
                let r = n.div_ceil(c);
                (c, r)
            }
        };
        let cell_w = 1.0 / (cols as f32);
        let cell_h = 1.0 / (rows as f32);
        for cell in 0..ch_count {
            let col = cell % cols;
            let row = cell / cols;
            out.push((
                flag,
                [col as f32 * cell_w, row as f32 * cell_h, cell_w, cell_h],
            ));
        }
    }
    out
}

/// Builds a 4-channel RGBA clipping plan using OpenGL bottom-up UV coordinates (`v=0` matches NDC `-1`).
fn build_dynamic_clip_plan(drawables: &[DrawableInfo], atlas_size: u32) -> Vec<DynamicClipContext> {
    struct Group {
        masks: Vec<i32>,
        inverted: bool,
        drawable_indices: Vec<usize>,
        bounds: [f32; 4],
    }

    let mut groups: Vec<Group> = Vec::new();
    for (d_idx, info) in drawables.iter().enumerate() {
        if !info.is_visible() || info.masks().is_empty() {
            continue;
        }
        let Some(rect) = info.bounds() else {
            continue;
        };
        let mut key: Vec<i32> = info.masks().to_vec();
        key.sort_unstable();
        key.dedup();
        let min_x = rect.x();
        let min_y = rect.y();
        let max_x = rect.x() + rect.width();
        let max_y = rect.y() + rect.height();

        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.inverted == info.inverted_mask() && g.masks == key)
        {
            g.drawable_indices.push(d_idx);
            g.bounds[0] = g.bounds[0].min(min_x);
            g.bounds[1] = g.bounds[1].min(min_y);
            g.bounds[2] = g.bounds[2].max(max_x);
            g.bounds[3] = g.bounds[3].max(max_y);
        } else {
            groups.push(Group {
                masks: key,
                inverted: info.inverted_mask(),
                drawable_indices: vec![d_idx],
                bounds: [min_x, min_y, max_x, max_y],
            });
        }
    }

    if groups.is_empty() {
        return Vec::new();
    }

    let half_texel = 0.5 / (atlas_size.max(1) as f32);
    let slots = pack_dynamic_clip_slots(groups.len());
    let mut contexts = Vec::with_capacity(groups.len());
    for (group, (channel_flag, layout_rect)) in groups.into_iter().zip(slots) {
        let raw_w = (group.bounds[2] - group.bounds[0]).max(1e-4);
        let raw_h = (group.bounds[3] - group.bounds[1]).max(1e-4);
        let margin_x = raw_w * 0.05;
        let margin_y = raw_h * 0.05;
        let bx = group.bounds[0] - margin_x;
        let by = group.bounds[1] - margin_y;
        let bw = raw_w + margin_x * 2.0;
        let bh = raw_h + margin_y * 2.0;

        let [lx, ly, lw, lh] = layout_rect;
        let sx = lw / bw;
        let sy = lh / bh;
        let tx_u = -bx * sx + lx;
        let ty_v = -by * sy + ly;

        let matrix_for_mask = [
            sx * 2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            sy * 2.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
            tx_u * 2.0 - 1.0,
            ty_v * 2.0 - 1.0,
            0.0,
            1.0,
        ];
        // OpenGL FBO texture coordinates are bottom-up, matching NDC directly.
        let matrix_for_draw = [
            sx, 0.0, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, tx_u, ty_v, 0.0, 1.0,
        ];
        let clip_bounds = [
            lx * 2.0 - 1.0,
            ly * 2.0 - 1.0,
            (lx + lw) * 2.0 - 1.0,
            (ly + lh) * 2.0 - 1.0,
        ];
        let uv_bounds = [lx, ly, lx + lw, ly + lh];
        let uv_clamp = [
            (lx + half_texel).min(lx + lw),
            (ly + half_texel).min(ly + lh),
            (lx + lw - half_texel).max(lx),
            (ly + lh - half_texel).max(ly),
        ];

        contexts.push(DynamicClipContext {
            masks: group.masks,
            inverted: group.inverted,
            drawable_indices: group.drawable_indices,
            channel_flag,
            layout_rect,
            clip_bounds,
            uv_bounds,
            uv_clamp,
            matrix_for_mask,
            matrix_for_draw,
        });
    }
    contexts
}

fn premultiply_rgba8(straight: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(straight.len());
    for px in straight.as_chunks::<4>().0 {
        let a = u16::from(px[3]);
        if a == 255 {
            out.extend_from_slice(px);
        } else if a == 0 {
            out.extend_from_slice(&[0, 0, 0, 0]);
        } else {
            let r = ((u16::from(px[0]) * a + 127) / 255) as u8;
            let g = ((u16::from(px[1]) * a + 127) / 255) as u8;
            let b = ((u16::from(px[2]) * a + 127) / 255) as u8;
            out.extend_from_slice(&[r, g, b, px[3]]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_mvp_centers_offset_model_bounds() {
        let bounds = ModelBounds {
            min_x: -0.5,
            max_x: 0.5,
            min_y: -1.0,
            max_y: 0.0,
        };
        let mvp = compute_model_mvp(bounds, 1920, 1080, Live2dAlignment::Contain);
        assert!((mvp[5] - 2.0).abs() < 1e-4);
        assert!((mvp[13] - 1.0).abs() < 1e-4);
        assert!(mvp[12].abs() < 1e-4);
    }

    #[test]
    fn dynamic_clip_slots_pack_without_overlap() {
        for count in [1usize, 36, 64, 144, 256] {
            let slots = pack_dynamic_clip_slots(count);
            assert_eq!(slots.len(), count);
            for (i, (flag_i, rect_i)) in slots.iter().enumerate() {
                assert!(rect_i[0] >= -1e-6 && rect_i[1] >= -1e-6);
                assert!(rect_i[0] + rect_i[2] <= 1.0 + 1e-5);
                assert!(rect_i[1] + rect_i[3] <= 1.0 + 1e-5);
                for (flag_j, rect_j) in slots.iter().skip(i + 1) {
                    if flag_i != flag_j {
                        continue;
                    }
                    let overlap_x = rect_i[0] + 1e-5 < rect_j[0] + rect_j[2]
                        && rect_j[0] + 1e-5 < rect_i[0] + rect_i[2];
                    let overlap_y = rect_i[1] + 1e-5 < rect_j[1] + rect_j[3]
                        && rect_j[1] + 1e-5 < rect_i[1] + rect_i[3];
                    assert!(
                        !(overlap_x && overlap_y),
                        "overlapping clip tiles for count={count}: {rect_i:?} vs {rect_j:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn premultiply_rgba8_clears_zero_alpha_rgb() {
        let straight = [255, 128, 64, 0, 200, 100, 50, 128, 10, 20, 30, 255];
        let premul = premultiply_rgba8(&straight);
        assert_eq!(&premul[0..4], &[0, 0, 0, 0]);
        assert_eq!(&premul[4..8], &[100, 50, 25, 128]);
        assert_eq!(&premul[8..12], &[10, 20, 30, 255]);
    }
}
