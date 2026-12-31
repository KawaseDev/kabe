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

/// An active uniform. WE writes constants by value, so setters convert to whatever type the shader
/// declared instead of relying on GL, which drops a mismatched `glUniform*` call.
#[derive(Debug, Clone)]
pub struct UniformSlot {
    pub loc: glow::UniformLocation,
    ty: u32,
    /// Fragment copy when both stages declare the name with different types.
    twin: Option<(glow::UniformLocation, u32)>,
}

impl UniformSlot {
    fn set(&self, gl: &glow::Context, v: &[f32]) {
        upload(gl, &self.loc, self.ty, v);
        if let Some((loc, ty)) = &self.twin {
            upload(gl, loc, *ty, v);
        }
    }

    fn set_mat(&self, gl: &glow::Context, m: &Mat4) {
        upload_mat(gl, &self.loc, self.ty, m);
        if let Some((loc, ty)) = &self.twin {
            upload_mat(gl, loc, *ty, m);
        }
    }
}

/// A single value fills every component, a missing alpha is 1.
fn upload(gl: &glow::Context, loc: &glow::UniformLocation, ty: u32, v: &[f32]) {
    let c = |i: usize| match v {
        [x] => *x,
        _ => v.get(i).copied().unwrap_or(if i == 3 { 1.0 } else { 0.0 }),
    };
    let n = |i: usize| c(i) as i32;
    let loc = Some(loc);
    unsafe {
        match ty {
            glow::FLOAT => gl.uniform_1_f32(loc, c(0)),
            glow::FLOAT_VEC2 => gl.uniform_2_f32(loc, c(0), c(1)),
            glow::FLOAT_VEC3 => gl.uniform_3_f32(loc, c(0), c(1), c(2)),
            glow::FLOAT_VEC4 => gl.uniform_4_f32(loc, c(0), c(1), c(2), c(3)),
            glow::INT | glow::BOOL => gl.uniform_1_i32(loc, n(0)),
            glow::INT_VEC2 | glow::BOOL_VEC2 => gl.uniform_2_i32(loc, n(0), n(1)),
            glow::INT_VEC3 | glow::BOOL_VEC3 => gl.uniform_3_i32(loc, n(0), n(1), n(2)),
            glow::INT_VEC4 | glow::BOOL_VEC4 => gl.uniform_4_i32(loc, n(0), n(1), n(2), n(3)),
            glow::UNSIGNED_INT => gl.uniform_1_u32(loc, n(0) as u32),
            _ => {}
        }
    }
}

fn upload_mat(gl: &glow::Context, loc: &glow::UniformLocation, ty: u32, m: &Mat4) {
    let loc = Some(loc);
    unsafe {
        match ty {
            glow::FLOAT_MAT4 => gl.uniform_matrix_4_f32_slice(loc, false, &m.to_cols_array()),
            glow::FLOAT_MAT3 => {
                gl.uniform_matrix_3_f32_slice(loc, false, &Mat3::from_mat4(*m).to_cols_array())
            }
            glow::FLOAT_MAT4x3 => {
                let c = m.to_cols_array_2d();
                let rows: Vec<f32> = c.iter().flat_map(|c| c[..3].to_vec()).collect();
                gl.uniform_matrix_4x3_f32_slice(loc, false, &rows);
            }
            _ => {}
        }
    }
}

/// Compiled OpenGL 4.5+ Core shader program with reflected uniform locations,
/// WE material-alias mappings, and static shader dependency metadata.
pub struct GlProgram {
    pub program: glow::Program,
    /// Active GLSL uniform name -> location and type.
    pub uniforms: AHashMap<String, UniformSlot>,
    /// Lowercase Wallpaper Engine material alias -> every uniform using it.
    pub material_aliases: AHashMap<String, Vec<UniformSlot>>,
    /// Default values from the shader annotations.
    pub defaults: Vec<(UniformSlot, Vec<f32>)>,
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
                if let Some(u) = uniforms.get(&name) {
                    gl.uniform_1_i32(Some(&u.loc), slot);
                }
            }
        }

        let mut material_aliases: AHashMap<String, Vec<UniformSlot>> = AHashMap::new();
        let mut defaults = Vec::new();
        for meta in &transpiled.uniforms {
            if let Some(u) = uniforms.get(&meta.uniform_name) {
                for alias in [&meta.material_name, &meta.uniform_name] {
                    material_aliases
                        .entry(alias.to_ascii_lowercase())
                        .or_default()
                        .push(u.clone());
                }
                if let Some(v) = meta.default.as_ref().and_then(default_components) {
                    u.set(gl, &v);
                    defaults.push((u.clone(), v));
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
                if let Some(u) = uniforms.get(&name) {
                    gl.uniform_1_i32(Some(&u.loc), slot);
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
        for (u, val) in &self.defaults {
            u.set(gl, val);
        }
    }

    /// Set every uniform with this GLSL name or, failing that, WE material name.
    pub fn set_named(&self, gl: &glow::Context, name: &str, v: &[f32]) {
        if let Some(u) = self.uniforms.get(name) {
            u.set(gl, v);
        } else if let Some(list) = self.material_aliases.get(&name.to_ascii_lowercase()) {
            for u in list {
                u.set(gl, v);
            }
        }
    }

    #[inline]
    pub fn has_uniform(&self, name: &str) -> bool {
        self.uniforms.contains_key(name)
    }

    #[inline]
    fn set(&self, gl: &glow::Context, name: &str, v: &[f32]) {
        if let Some(u) = self.uniforms.get(name) {
            u.set(gl, v);
        }
    }

    #[inline]
    pub fn set_mat4(&self, gl: &glow::Context, name: &str, m: &Mat4) {
        if let Some(u) = self.uniforms.get(name) {
            u.set_mat(gl, m);
        }
    }

    #[inline]
    pub fn set_mat3(&self, gl: &glow::Context, name: &str, m: &Mat3) {
        if let Some(u) = self.uniforms.get(name) {
            u.set_mat(gl, &Mat4::from_mat3(*m));
        }
    }

    #[inline]
    pub fn set_vec4(&self, gl: &glow::Context, name: &str, v: Vec4) {
        self.set(gl, name, &v.to_array());
    }

    #[inline]
    pub fn set_vec3(&self, gl: &glow::Context, name: &str, v: Vec3) {
        self.set(gl, name, &v.to_array());
    }

    #[inline]
    pub fn set_vec2(&self, gl: &glow::Context, name: &str, v: Vec2) {
        self.set(gl, name, &v.to_array());
    }

    #[inline]
    pub fn set_f32(&self, gl: &glow::Context, name: &str, v: f32) {
        self.set(gl, name, &[v]);
    }

    #[inline]
    pub fn set_i32(&self, gl: &glow::Context, name: &str, v: i32) {
        self.set(gl, name, &[v as f32]);
    }

    #[inline]
    pub fn set_f32_array(&self, gl: &glow::Context, name: &str, vals: &[f32]) {
        if vals.is_empty() {
            return;
        }
        if let Some(u) = self.uniforms.get(name) {
            unsafe {
                gl.uniform_1_f32_slice(Some(&u.loc), vals);
            }
        }
    }

    #[inline]
    pub fn set_vec4_array(&self, gl: &glow::Context, name: &str, vals: &[Vec4]) {
        if vals.is_empty() {
            return;
        }
        if let Some(u) = self.uniforms.get(name) {
            let flat: &[f32] = bytemuck::cast_slice(vals);
            unsafe {
                gl.uniform_4_f32_slice(Some(&u.loc), flat);
            }
        }
    }

    #[inline]
    pub fn set_vec3_array(&self, gl: &glow::Context, name: &str, vals: &[Vec3]) {
        if vals.is_empty() {
            return;
        }
        if let Some(u) = self.uniforms.get(name) {
            if u.ty == glow::FLOAT_VEC4 {
                let wide: Vec<Vec4> = vals.iter().map(|v| v.extend(1.0)).collect();
                return self.set_vec4_array(gl, name, &wide);
            }
            let flat: &[f32] = bytemuck::cast_slice(vals);
            unsafe {
                gl.uniform_3_f32_slice(Some(&u.loc), flat);
            }
        }
    }

    /// Upload an array of `Mat4` skin matrices as GLSL `mat4x3` (4 columns x 3 rows each).
    /// Matches WE's `mul(vec4(pos, 1.0), g_Bones[i])` where `mul(a, b) = (b) * (a)`.
    pub fn set_mat4x3_array(&self, gl: &glow::Context, name: &str, mats: &[Mat4], scratch: &mut Vec<f32>) {
        if mats.is_empty() {
            return;
        }
        let Some(u) = self.uniforms.get(name) else {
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
            gl.uniform_matrix_4x3_f32_slice(Some(&u.loc), false, scratch);
        }
    }

    /// Set a material alias or GLSL uniform from a `wpe_formats::ShaderValue`.
    pub fn set_shader_value(
        &self,
        gl: &glow::Context,
        key: &str,
        val: &wpe_formats::ShaderValue,
    ) {
        use wpe_formats::ShaderValue as V;
        match *val {
            V::Float(f) => self.set_named(gl, key, &[f]),
            V::Int(i) => self.set_named(gl, key, &[i as f32]),
            V::Vec2(v) => self.set_named(gl, key, &v.to_array()),
            V::Vec3(v) => self.set_named(gl, key, &v.to_array()),
            V::Vec4(v) => self.set_named(gl, key, &v.to_array()),
        }
    }

    /// Set a material alias or GLSL uniform from a `wpe_script::ScriptValue`.
    pub fn set_script_value(
        &self,
        gl: &glow::Context,
        key: &str,
        val: &wpe_script::ScriptValue,
    ) {
        use wpe_script::ScriptValue as V;
        match val {
            V::Float(f) => self.set_named(gl, key, &[*f]),
            V::Int(i) => self.set_named(gl, key, &[*i as f32]),
            V::Bool(b) => self.set_named(gl, key, &[f32::from(*b)]),
            V::Vec2(v) => self.set_named(gl, key, &v.to_array()),
            V::Vec3(v) => self.set_named(gl, key, &v.to_array()),
            V::Vec4(v) => self.set_named(gl, key, &v.to_array()),
            _ => {}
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

fn compile_shader_stage(gl: &glow::Context, stage: u32, src: &str) -> Result<glow::Shader> {
    #[cfg(target_os = "macos")]
    let src = &src.replace("#version 450 core", "#version 410 core");
    unsafe {
        let sh = gl
            .create_shader(stage)
            .map_err(|e| anyhow!("glCreateShader failed: {e}"))?;
        gl.shader_source(sh, src);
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

fn reflect_uniforms(gl: &glow::Context, program: glow::Program) -> AHashMap<String, UniformSlot> {
    let mut map = AHashMap::new();
    let mut twins = Vec::new();
    unsafe {
        for idx in 0..gl.get_active_uniforms(program) {
            let Some(info) = gl.get_active_uniform(program, idx) else {
                continue;
            };
            let Some(loc) = gl.get_uniform_location(program, &info.name) else {
                continue;
            };
            // Arrays reflect as `g_Bones[0]`.
            let name = info.name.strip_suffix("[0]").unwrap_or(&info.name).to_string();
            if let Some(orig) = name.strip_prefix(wpe_shader::FRAGMENT_COPY_PREFIX) {
                twins.push((orig.to_string(), loc, info.utype));
                continue;
            }
            map.insert(name, UniformSlot { loc, ty: info.utype, twin: None });
        }
    }
    for (name, loc, ty) in twins {
        map.entry(name)
            .and_modify(|u| u.twin = Some((loc, ty)))
            .or_insert(UniformSlot { loc, ty, twin: None });
    }
    map
}

fn default_components(val: &UniformDefault) -> Option<Vec<f32>> {
    Some(match val {
        UniformDefault::Float(f) => vec![*f],
        UniformDefault::Int(i) => vec![*i as f32],
        UniformDefault::Vec2(v) => v.to_vec(),
        UniformDefault::Vec3(v) => v.to_vec(),
        UniformDefault::Vec4(v) => v.to_vec(),
        UniformDefault::String(_) => return None,
    })
}
