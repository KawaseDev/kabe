use std::rc::Rc;

use ahash::AHashMap;
use anyhow::{Result, anyhow, bail};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use glow::HasContext;
use wpe_shader::{ShaderDeps, TranspiledShader, UniformDefault};

/// Standard disjoint OpenGL vertex attribute locations bound before linking
/// every Wallpaper Engine shader so VAOs never collide across shader types.
pub const ATTR_POSITION: u32 = 0; // a_Position / a_PositionVec4
pub const ATTR_TEXCOORD: u32 = 1; // a_TexCoord / a_TexCoordVec4
pub const ATTR_NORMAL: u32 = 2; // a_Normal
pub const ATTR_TANGENT: u32 = 3; // a_Tangent4
pub const ATTR_BLEND_INDICES: u32 = 4; // a_BlendIndices
pub const ATTR_BLEND_WEIGHTS: u32 = 5; // a_BlendWeights
pub const ATTR_COLOR: u32 = 6; // a_Color
pub const ATTR_EXTRA_VEC4: u32 = 7; // a_TexCoordVec4C1
pub const ATTR_TEXCOORD_C2: u32 = 8; // a_TexCoordC2
pub const ATTR_POSITION_C1: u32 = 9; // a_PositionC1

/// Compiled OpenGL 4.5+ Core shader program with reflected uniform locations,
/// WE material-alias mappings, and static shader dependency metadata.
pub struct GlProgram {
    pub program: glow::Program,
    /// Active GLSL uniform name -> location.
    pub uniforms: AHashMap<String, glow::UniformLocation>,
    /// Wallpaper Engine material alias (exact & lowercase) -> location.
    pub material_aliases: AHashMap<String, glow::UniformLocation>,
    /// Shader metadata default values (GLSL uniform location, default value).
    pub defaults: Vec<(glow::UniformLocation, UniformDefault)>,
    /// Texture slot (0..=8) -> bound combo name.
    pub texture_combos: Vec<(usize, String)>,
    /// Static dependency metadata from `wpe-shader`.
    pub deps: ShaderDeps,
}

impl GlProgram {
    /// Compile and link a transpiled Wallpaper Engine shader pair.
    pub fn compile_transpiled(gl: &glow::Context, transpiled: &TranspiledShader) -> Result<Self> {
        let program = compile_and_link_raw(gl, &transpiled.vertex_glsl, &transpiled.fragment_glsl)?;
        let uniforms = reflect_uniforms(gl, program);

        // Bind g_Texture0..8 once to their matching texture units 0..8.
        unsafe {
            gl.use_program(Some(program));
            for slot in 0..=8i32 {
                let name = format!("g_Texture{slot}");
                if let Some(loc) = uniforms.get(&name) {
                    gl.uniform_1_i32(Some(loc), slot);
                }
            }
        }

        let mut material_aliases = AHashMap::with_capacity(transpiled.uniforms.len() * 2);
        let mut defaults = Vec::new();
        for (alias, meta) in &transpiled.uniforms {
            if let Some(loc) = uniforms.get(&meta.uniform_name) {
                material_aliases.insert(alias.clone(), loc.clone());
                material_aliases.insert(alias.to_ascii_lowercase(), loc.clone());
                material_aliases.insert(meta.uniform_name.to_ascii_lowercase(), loc.clone());
                if let Some(ref def_val) = meta.default {
                    apply_uniform_default(gl, loc, def_val);
                    defaults.push((loc.clone(), def_val.clone()));
                }
            }
        }
        unsafe {
            gl.use_program(None);
        }

        Ok(Self {
            program,
            uniforms,
            material_aliases,
            defaults,
            texture_combos: transpiled.texture_combos.clone(),
            deps: transpiled.deps.clone(),
        })
    }

    /// Compile and link a built-in GLSL 450 core shader pair (blit, bloom, particle, fallback).
    pub fn compile_builtin(gl: &glow::Context, vert_src: &str, frag_src: &str) -> Result<Self> {
        let program = compile_and_link_raw(gl, vert_src, frag_src)?;
        let uniforms = reflect_uniforms(gl, program);
        unsafe {
            gl.use_program(Some(program));
            for slot in 0..=8i32 {
                let name = format!("g_Texture{slot}");
                if let Some(loc) = uniforms.get(&name) {
                    gl.uniform_1_i32(Some(loc), slot);
                }
            }
            gl.use_program(None);
        }
        Ok(Self {
            program,
            uniforms,
            material_aliases: AHashMap::new(),
            defaults: Vec::new(),
            texture_combos: Vec::new(),
            deps: ShaderDeps::default(),
        })
    }

    #[inline]
    pub fn bind(&self, gl: &glow::Context) {
        unsafe {
            gl.use_program(Some(self.program));
        }
    }

    /// Re-apply metadata defaults before applying material/script overrides for a draw call.
    pub fn apply_defaults(&self, gl: &glow::Context) {
        for (loc, val) in &self.defaults {
            apply_uniform_default(gl, loc, val);
        }
    }

    /// Look up a uniform by exact GLSL name or WE material alias (case-insensitive fallback).
    #[inline]
    pub fn find_uniform(&self, name: &str) -> Option<&glow::UniformLocation> {
        self.uniforms
            .get(name)
            .or_else(|| self.material_aliases.get(name))
            .or_else(|| self.material_aliases.get(&name.to_ascii_lowercase()))
    }

    #[inline]
    pub fn has_uniform(&self, name: &str) -> bool {
        self.uniforms.contains_key(name)
    }

    #[inline]
    pub fn set_mat4(&self, gl: &glow::Context, name: &str, m: &Mat4) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_matrix_4_f32_slice(Some(loc), false, &m.to_cols_array());
            }
        }
    }

    #[inline]
    pub fn set_mat3(&self, gl: &glow::Context, name: &str, m: &Mat3) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_matrix_3_f32_slice(Some(loc), false, &m.to_cols_array());
            }
        }
    }

    #[inline]
    pub fn set_vec4(&self, gl: &glow::Context, name: &str, v: Vec4) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_4_f32(Some(loc), v.x, v.y, v.z, v.w);
            }
        }
    }

    #[inline]
    pub fn set_vec3(&self, gl: &glow::Context, name: &str, v: Vec3) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_3_f32(Some(loc), v.x, v.y, v.z);
            }
        }
    }

    #[inline]
    pub fn set_vec2(&self, gl: &glow::Context, name: &str, v: Vec2) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_2_f32(Some(loc), v.x, v.y);
            }
        }
    }

    #[inline]
    pub fn set_f32(&self, gl: &glow::Context, name: &str, v: f32) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_1_f32(Some(loc), v);
            }
        }
    }

    #[inline]
    pub fn set_i32(&self, gl: &glow::Context, name: &str, v: i32) {
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_1_i32(Some(loc), v);
            }
        }
    }

    #[inline]
    pub fn set_f32_array(&self, gl: &glow::Context, name: &str, vals: &[f32]) {
        if vals.is_empty() {
            return;
        }
        if let Some(loc) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_1_f32_slice(Some(loc), vals);
            }
        }
    }

    /// Upload an array of `Mat4` skin matrices as GLSL `mat4x3` (4 columns x 3 rows each).
    /// Matches WE's `mul(vec4(pos, 1.0), g_Bones[i])` where `mul(a, b) = (b) * (a)`.
    pub fn set_mat4x3_array(&self, gl: &glow::Context, name: &str, mats: &[Mat4], scratch: &mut Vec<f32>) {
        if mats.is_empty() {
            return;
        }
        let Some(loc) = self.uniforms.get(name) else {
            return;
        };
        scratch.clear();
        scratch.reserve(mats.len() * 12);
        for m in mats {
            let c0 = m.col(0);
            let c1 = m.col(1);
            let c2 = m.col(2);
            let c3 = m.col(3);
            scratch.extend_from_slice(&[
                c0.x, c0.y, c0.z,
                c1.x, c1.y, c1.z,
                c2.x, c2.y, c2.z,
                c3.x, c3.y, c3.z,
            ]);
        }
        unsafe {
            gl.uniform_matrix_4x3_f32_slice(Some(loc), false, scratch);
        }
    }

    /// Set a material alias or GLSL uniform from a `wpe_formats::ShaderValue`.
    pub fn set_shader_value(
        &self,
        gl: &glow::Context,
        key: &str,
        val: &wpe_formats::ShaderValue,
    ) {
        let Some(loc) = self.find_uniform(key) else {
            return;
        };
        unsafe {
            match *val {
                wpe_formats::ShaderValue::Float(f) => gl.uniform_1_f32(Some(loc), f),
                wpe_formats::ShaderValue::Int(i) => gl.uniform_1_i32(Some(loc), i),
                wpe_formats::ShaderValue::Vec2(v) => gl.uniform_2_f32(Some(loc), v.x, v.y),
                wpe_formats::ShaderValue::Vec3(v) => gl.uniform_3_f32(Some(loc), v.x, v.y, v.z),
                wpe_formats::ShaderValue::Vec4(v) => {
                    gl.uniform_4_f32(Some(loc), v.x, v.y, v.z, v.w)
                }
            }
        }
    }

    /// Set a material alias or GLSL uniform from a `wpe_script::ScriptValue`.
    pub fn set_script_value(
        &self,
        gl: &glow::Context,
        key: &str,
        val: &wpe_script::ScriptValue,
    ) {
        let Some(loc) = self.find_uniform(key) else {
            return;
        };
        unsafe {
            match val {
                wpe_script::ScriptValue::Float(f) => gl.uniform_1_f32(Some(loc), *f),
                wpe_script::ScriptValue::Int(i) => gl.uniform_1_f32(Some(loc), *i as f32),
                wpe_script::ScriptValue::Bool(b) => {
                    gl.uniform_1_f32(Some(loc), if *b { 1.0 } else { 0.0 })
                }
                wpe_script::ScriptValue::Vec2(v) => gl.uniform_2_f32(Some(loc), v.x, v.y),
                wpe_script::ScriptValue::Vec3(v) => gl.uniform_3_f32(Some(loc), v.x, v.y, v.z),
                wpe_script::ScriptValue::Vec4(v) => {
                    gl.uniform_4_f32(Some(loc), v.x, v.y, v.z, v.w)
                }
                _ => {}
            }
        }
    }

    pub fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_program(self.program);
        }
    }
}

/// Deduplicating cache of compiled OpenGL programs keyed by `TranspiledShader::cache_key`.
#[derive(Default)]
pub struct ProgramCache {
    programs: AHashMap<[u8; 32], Rc<GlProgram>>,
}

impl ProgramCache {
    pub fn new() -> Self {
        Self {
            programs: AHashMap::new(),
        }
    }

    pub fn compile_or_get(
        &mut self,
        gl: &glow::Context,
        transpiled: &TranspiledShader,
    ) -> Result<Rc<GlProgram>> {
        if let Some(prog) = self.programs.get(&transpiled.cache_key) {
            return Ok(prog.clone());
        }
        let compiled = Rc::new(GlProgram::compile_transpiled(gl, transpiled)?);
        self.programs.insert(transpiled.cache_key, compiled.clone());
        Ok(compiled)
    }

    pub fn len(&self) -> usize {
        self.programs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }

    pub fn destroy_all(&mut self, gl: &glow::Context) {
        for (_, prog) in self.programs.drain() {
            prog.destroy(gl);
        }
    }
}

/// Sanitize Mesa GLSL 450 compatibility issues in transpiled shader preambles:
/// Mesa rejects user overloads of `pow`/`min`/`max` whose bodies directly call `pow`/`min`/`max`
/// (treating them as forbidden recursion/ambiguity). Trampolining through `_wpe_b_*` helpers
/// declared BEFORE the overloads preserves exact built-in semantics on all drivers.
fn sanitize_glsl_for_mesa(src: &str) -> std::borrow::Cow<'_, str> {
    const MARKER: &str = "float pow(float x, int y) { return pow(x, float(y)); }";
    let Some(pos) = src.find(MARKER) else {
        return std::borrow::Cow::Borrowed(src);
    };

    const END_MARKER: &str = "vec4 min(vec4 a, int b) { return min(a, float(b)); }";
    let Some(end_rel) = src[pos..].find(END_MARKER) else {
        return std::borrow::Cow::Borrowed(src);
    };
    let end = pos + end_rel + END_MARKER.len();

    let mut out = String::with_capacity(src.len() + 768);
    out.push_str(&src[..pos]);
    out.push_str(
        r#"float _wpe_b_pow(float x, float y) { return pow(x, y); }
vec2 _wpe_b_pow(vec2 x, vec2 y) { return pow(x, y); }
vec3 _wpe_b_pow(vec3 x, vec3 y) { return pow(x, y); }
vec4 _wpe_b_pow(vec4 x, vec4 y) { return pow(x, y); }
float _wpe_b_max(float a, float b) { return max(a, b); }
vec2 _wpe_b_max(vec2 a, vec2 b) { return max(a, b); }
vec3 _wpe_b_max(vec3 a, vec3 b) { return max(a, b); }
vec4 _wpe_b_max(vec4 a, vec4 b) { return max(a, b); }
vec2 _wpe_b_max(vec2 a, float b) { return max(a, b); }
vec3 _wpe_b_max(vec3 a, float b) { return max(a, b); }
vec4 _wpe_b_max(vec4 a, float b) { return max(a, b); }
int _wpe_b_max(int a, int b) { return max(a, b); }
uint _wpe_b_max(uint a, uint b) { return max(a, b); }
ivec2 _wpe_b_max(ivec2 a, ivec2 b) { return max(a, b); }
ivec3 _wpe_b_max(ivec3 a, ivec3 b) { return max(a, b); }
ivec4 _wpe_b_max(ivec4 a, ivec4 b) { return max(a, b); }
ivec2 _wpe_b_max(ivec2 a, int b) { return max(a, b); }
ivec3 _wpe_b_max(ivec3 a, int b) { return max(a, b); }
ivec4 _wpe_b_max(ivec4 a, int b) { return max(a, b); }
float _wpe_b_min(float a, float b) { return min(a, b); }
vec2 _wpe_b_min(vec2 a, vec2 b) { return min(a, b); }
vec3 _wpe_b_min(vec3 a, vec3 b) { return min(a, b); }
vec4 _wpe_b_min(vec4 a, vec4 b) { return min(a, b); }
vec2 _wpe_b_min(vec2 a, float b) { return min(a, b); }
vec3 _wpe_b_min(vec3 a, float b) { return min(a, b); }
vec4 _wpe_b_min(vec4 a, float b) { return min(a, b); }
int _wpe_b_min(int a, int b) { return min(a, b); }
uint _wpe_b_min(uint a, uint b) { return min(a, b); }
ivec2 _wpe_b_min(ivec2 a, ivec2 b) { return min(a, b); }
ivec3 _wpe_b_min(ivec3 a, ivec3 b) { return min(a, b); }
ivec4 _wpe_b_min(ivec4 a, ivec4 b) { return min(a, b); }
ivec2 _wpe_b_min(ivec2 a, int b) { return min(a, b); }
ivec3 _wpe_b_min(ivec3 a, int b) { return min(a, b); }
ivec4 _wpe_b_min(ivec4 a, int b) { return min(a, b); }
float pow(float x, float y) { return _wpe_b_pow(x, y); }
vec2 pow(vec2 x, vec2 y) { return _wpe_b_pow(x, y); }
vec3 pow(vec3 x, vec3 y) { return _wpe_b_pow(x, y); }
vec4 pow(vec4 x, vec4 y) { return _wpe_b_pow(x, y); }
float max(float a, float b) { return _wpe_b_max(a, b); }
vec2 max(vec2 a, vec2 b) { return _wpe_b_max(a, b); }
vec3 max(vec3 a, vec3 b) { return _wpe_b_max(a, b); }
vec4 max(vec4 a, vec4 b) { return _wpe_b_max(a, b); }
vec2 max(vec2 a, float b) { return _wpe_b_max(a, b); }
vec3 max(vec3 a, float b) { return _wpe_b_max(a, b); }
vec4 max(vec4 a, float b) { return _wpe_b_max(a, b); }
int max(int a, int b) { return _wpe_b_max(a, b); }
uint max(uint a, uint b) { return _wpe_b_max(a, b); }
ivec2 max(ivec2 a, ivec2 b) { return _wpe_b_max(a, b); }
ivec3 max(ivec3 a, ivec3 b) { return _wpe_b_max(a, b); }
ivec4 max(ivec4 a, ivec4 b) { return _wpe_b_max(a, b); }
ivec2 max(ivec2 a, int b) { return _wpe_b_max(a, b); }
ivec3 max(ivec3 a, int b) { return _wpe_b_max(a, b); }
ivec4 max(ivec4 a, int b) { return _wpe_b_max(a, b); }
float min(float a, float b) { return _wpe_b_min(a, b); }
vec2 min(vec2 a, vec2 b) { return _wpe_b_min(a, b); }
vec3 min(vec3 a, vec3 b) { return _wpe_b_min(a, b); }
vec4 min(vec4 a, vec4 b) { return _wpe_b_min(a, b); }
vec2 min(vec2 a, float b) { return _wpe_b_min(a, b); }
vec3 min(vec3 a, float b) { return _wpe_b_min(a, b); }
vec4 min(vec4 a, float b) { return _wpe_b_min(a, b); }
int min(int a, int b) { return _wpe_b_min(a, b); }
uint min(uint a, uint b) { return _wpe_b_min(a, b); }
ivec2 min(ivec2 a, ivec2 b) { return _wpe_b_min(a, b); }
ivec3 min(ivec3 a, ivec3 b) { return _wpe_b_min(a, b); }
ivec4 min(ivec4 a, ivec4 b) { return _wpe_b_min(a, b); }
ivec2 min(ivec2 a, int b) { return _wpe_b_min(a, b); }
ivec3 min(ivec3 a, int b) { return _wpe_b_min(a, b); }
ivec4 min(ivec4 a, int b) { return _wpe_b_min(a, b); }
"#,
    );
    let block = src[pos..end]
        .replace("return pow(", "return _wpe_b_pow(")
        .replace("return max(", "return _wpe_b_max(")
        .replace("return min(", "return _wpe_b_min(");
    out.push_str(&block);
    out.push_str(&src[end..]);
    std::borrow::Cow::Owned(out)
}

fn compile_shader_stage(gl: &glow::Context, stage: u32, src: &str) -> Result<glow::Shader> {
    let clean = sanitize_glsl_for_mesa(src);
    #[cfg(target_os = "macos")]
    let clean: std::borrow::Cow<'_, str> = if clean.contains("#version 450 core") {
        std::borrow::Cow::Owned(clean.replace("#version 450 core", "#version 410 core"))
    } else {
        clean
    };
    unsafe {
        let sh = gl
            .create_shader(stage)
            .map_err(|e| anyhow!("glCreateShader failed: {e}"))?;
        gl.shader_source(sh, &clean);
        gl.compile_shader(sh);
        if !gl.get_shader_compile_status(sh) {
            let log = gl.get_shader_info_log(sh);
            gl.delete_shader(sh);
            let kind = if stage == glow::VERTEX_SHADER {
                "vertex"
            } else {
                "fragment"
            };
            bail!("{kind} shader compile failed:\n{log}");
        }
        Ok(sh)
    }
}

fn compile_and_link_raw(gl: &glow::Context, vert_src: &str, frag_src: &str) -> Result<glow::Program> {
    let vs = compile_shader_stage(gl, glow::VERTEX_SHADER, vert_src)?;
    let fs = match compile_shader_stage(gl, glow::FRAGMENT_SHADER, frag_src) {
        Ok(s) => s,
        Err(e) => {
            unsafe {
                gl.delete_shader(vs);
            }
            return Err(e);
        }
    };

    unsafe {
        let prog = gl
            .create_program()
            .map_err(|e| anyhow!("glCreateProgram failed: {e}"))?;
        gl.attach_shader(prog, vs);
        gl.attach_shader(prog, fs);

        // Bind deterministic disjoint attribute locations before linking.
        gl.bind_attrib_location(prog, ATTR_POSITION, "a_Position");
        gl.bind_attrib_location(prog, ATTR_POSITION, "a_PositionVec4");
        gl.bind_attrib_location(prog, ATTR_TEXCOORD, "a_TexCoord");
        gl.bind_attrib_location(prog, ATTR_TEXCOORD, "a_TexCoordVec4");
        gl.bind_attrib_location(prog, ATTR_NORMAL, "a_Normal");
        gl.bind_attrib_location(prog, ATTR_TANGENT, "a_Tangent4");
        gl.bind_attrib_location(prog, ATTR_BLEND_INDICES, "a_BlendIndices");
        gl.bind_attrib_location(prog, ATTR_BLEND_WEIGHTS, "a_BlendWeights");
        gl.bind_attrib_location(prog, ATTR_COLOR, "a_Color");
        gl.bind_attrib_location(prog, ATTR_EXTRA_VEC4, "a_TexCoordVec4C1");
        gl.bind_attrib_location(prog, ATTR_TEXCOORD_C2, "a_TexCoordC2");
        gl.bind_attrib_location(prog, ATTR_POSITION_C1, "a_PositionC1");

        gl.link_program(prog);
        gl.detach_shader(prog, vs);
        gl.detach_shader(prog, fs);
        gl.delete_shader(vs);
        gl.delete_shader(fs);

        if !gl.get_program_link_status(prog) {
            let log = gl.get_program_info_log(prog);
            gl.delete_program(prog);
            bail!("shader link failed:\n{log}");
        }
        Ok(prog)
    }
}

fn reflect_uniforms(gl: &glow::Context, program: glow::Program) -> AHashMap<String, glow::UniformLocation> {
    let mut map = AHashMap::new();
    unsafe {
        let count = gl.get_active_uniforms(program);
        for idx in 0..count {
            if let Some(info) = gl.get_active_uniform(program, idx) {
                if let Some(loc) = gl.get_uniform_location(program, &info.name) {
                    // Register exact name AND stripped array base name (`g_Bones[0]` -> `g_Bones`)
                    if let Some(base) = info.name.strip_suffix("[0]") {
                        map.insert(base.to_string(), loc.clone());
                    }
                    map.insert(info.name, loc);
                }
            }
        }
    }
    map
}

fn apply_uniform_default(gl: &glow::Context, loc: &glow::UniformLocation, val: &UniformDefault) {
    unsafe {
        match val {
            UniformDefault::Float(f) => gl.uniform_1_f32(Some(loc), *f),
            UniformDefault::Int(i) => gl.uniform_1_i32(Some(loc), *i),
            UniformDefault::Vec2(v) => gl.uniform_2_f32(Some(loc), v[0], v[1]),
            UniformDefault::Vec3(v) => gl.uniform_3_f32(Some(loc), v[0], v[1], v[2]),
            UniformDefault::Vec4(v) => gl.uniform_4_f32(Some(loc), v[0], v[1], v[2], v[3]),
            UniformDefault::String(_) => {}
        }
    }
}
