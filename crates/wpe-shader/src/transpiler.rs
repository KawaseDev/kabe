use ahash::{AHashMap, AHashSet};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use wpe_core::AssetResolver;

use crate::analyzer::{analyze_shader, ShaderDeps};
use crate::cache::{compute_cache_key, ShaderDiskCache};
use crate::metadata::UniformMeta;
use crate::hlsl::{self, Ty};
use crate::preprocessor::{
    build_macro_table, expand_includes_for_metadata, extract_pair_metadata, preprocess_stage,
};
use crate::typefix::{
    find_written_variables, hoist_and_structure_stage, inject_at_main_exit, inject_at_main_start,
    rewrite_legacy_identifiers, safe_ident, tokenize, GlslType, ParsedStage, ShaderStage, TokKind, VarDeclInfo,
};

/// Prefix of the fragment stage's copy of a uniform the vertex stage declares with another type.
pub const FRAGMENT_COPY_PREFIX: &str = "_wpe_fu_";

/// Input to the Wallpaper Engine shader transpiler.
pub struct ShaderInput<'a> {
    pub shader_name: &'a str,
    pub vertex_src: &'a str,
    pub fragment_src: &'a str,
    pub combos: &'a AHashMap<String, i32>,
    /// Texture formats for `g_Texture0`..`g_Texture8` (`FORMAT_RGBA8888 = 0`, etc.).
    pub tex_formats: [i32; 9],
}

/// Output of transpiling a vertex + fragment shader pair to OpenGL 4.5 Core GLSL.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranspiledShader {
    pub vertex_glsl: String,
    pub fragment_glsl: String,
    /// Annotated uniforms. Several can share one material name.
    pub uniforms: Vec<UniformMeta>,
    /// Texture slot (0..=8) -> combo macro name triggered when bound.
    pub texture_combos: Vec<(usize, String)>,
    /// Static dependency analysis for Static Layer Caching & downsampling heuristics.
    pub deps: ShaderDeps,
    /// Deterministic 32-byte Blake3 key for disk/memory caching.
    pub cache_key: [u8; 32],
}

fn build_preamble(stage: &ParsedStage, kind: ShaderStage) -> String {
    #[cfg(target_os = "macos")]
    let mut s = String::from("#version 410 core\n");
    #[cfg(not(target_os = "macos"))]
    let mut s = String::from("#version 450 core\n");
    if cfg!(not(target_os = "macos")) && kind == ShaderStage::Vertex && stage.uses_viewport_index {
        s.push_str("#extension GL_ARB_shader_viewport_layer_array : enable\n");
    }
    if kind == ShaderStage::Fragment && (stage.uses_frag_color || !stage.has_custom_frag_out) {
        s.push_str("layout(location = 0) out vec4 _wpe_fragColor;\n");
    }
    s
}

/// Cache key over everything the output depends on. Two wallpapers can ship different versions of
/// a header the same shader includes, so the headers are part of it.
fn input_key(input: &ShaderInput<'_>, resolver: Option<&AssetResolver>) -> [u8; 32] {
    compute_cache_key(
        input.shader_name,
        input.combos,
        &input.tex_formats,
        &expand_includes_for_metadata(input.vertex_src, resolver),
        &expand_includes_for_metadata(input.fragment_src, resolver),
    )
}

/// Transpile a Wallpaper Engine shader pair with disk caching.
pub fn transpile_cached(
    input: &ShaderInput<'_>,
    resolver: Option<&AssetResolver>,
    cache: &ShaderDiskCache,
) -> Result<TranspiledShader> {
    let key = input_key(input, resolver);
    if let Some(cached) = cache.get(&key) {
        return Ok(cached);
    }
    let result = transpile(input, resolver)?;
    let _ = cache.put(&result);
    Ok(result)
}

/// Transpile a Wallpaper Engine vertex + fragment shader pair to OpenGL 4.5 Core GLSL.
pub fn transpile(
    input: &ShaderInput<'_>,
    resolver: Option<&AssetResolver>,
) -> Result<TranspiledShader> {
    let cache_key = input_key(input, resolver);

    // 1. Extract metadata from raw sources + included headers
    let meta = extract_pair_metadata(input.vertex_src, input.fragment_src, resolver);

    // 2. Build macro table (WE constants + TEXnFORMAT + combo defaults + explicit combos)
    let macros = build_macro_table(&meta, input.combos, &input.tex_formats);
    let combos: AHashSet<String> = meta
        .combo_defs
        .iter()
        .map(|c| c.name.clone())
        .chain(meta.texture_combos.iter().map(|(_, c)| c.clone()))
        .collect();

    // 3. Preprocess both stages (include expansion + #if evaluation + directive sanitization)
    let vert_pp = preprocess_stage(input.vertex_src, resolver, &macros, &combos);
    let frag_pp = preprocess_stage(input.fragment_src, resolver, &macros, &combos);

    // 4. Rename reserved words and legacy built-ins
    let vert_clean = rewrite_legacy_identifiers(&vert_pp.source, ShaderStage::Vertex);
    let frag_clean = rewrite_legacy_identifiers(&frag_pp.source, ShaderStage::Fragment);

    // 5. Structural hoisting (uniforms, ins/outs, non-constant global initializers)
    let mut vert_stage = hoist_and_structure_stage(&vert_clean, ShaderStage::Vertex);
    let mut frag_stage = hoist_and_structure_stage(&frag_clean, ShaderStage::Fragment);

    // 5b. Reconcile cross-stage uniform type mismatches (HLSL allows vertex & fragment to
    // declare the same uniform name with different types, e.g. `vec2` vs `float`, which GLSL forbids).
    reconcile_stage_uniforms(&mut vert_stage, &mut frag_stage);

    // 6. Reconcile Vert↔Frag varying interfaces + shadow writable fragment `in`s
    adopt_undeclared_varyings(&vert_stage, &mut frag_stage);
    let (vert_decls, frag_decls, vert_exit_stmts) =
        reconcile_varyings(&mut vert_stage, &mut frag_stage);

    // 7. Statements around main for shadowed inputs, non-const global inits and widened outs
    let vert_body = inject_at_main_start(&vert_stage.body, &vert_stage.main_init_stmts);
    let vert_body = inject_at_main_exit(&vert_body, &vert_exit_stmts);
    let frag_body = inject_at_main_start(&frag_stage.body, &frag_stage.main_init_stmts);

    // 8. Typed HLSL -> GLSL pass
    let vert_body = hlsl::translate(&vert_body, &build_stage_type_map(&vert_stage));
    let frag_body = hlsl::translate(&frag_body, &build_stage_type_map(&frag_stage));

    // 9. Assemble final GLSL 450 core shaders
    let vertex_glsl = assemble_stage(ShaderStage::Vertex, &vert_stage, &vert_decls, &vert_body);
    let fragment_glsl = assemble_stage(ShaderStage::Fragment, &frag_stage, &frag_decls, &frag_body);

    // 10. Static dependency analysis for Static Layer Caching
    let deps = analyze_shader(input.shader_name, &vertex_glsl, &fragment_glsl);

    let mut uniforms: Vec<UniformMeta> = meta.uniform_by_var.into_values().collect();
    uniforms.sort_unstable_by(|a, b| a.uniform_name.cmp(&b.uniform_name));
    for u in &mut uniforms {
        u.uniform_name = safe_ident(&u.uniform_name);
    }

    Ok(TranspiledShader {
        vertex_glsl,
        fragment_glsl,
        uniforms,
        texture_combos: meta.texture_combos,
        deps,
        cache_key,
    })
}

fn assemble_stage(
    kind: ShaderStage,
    stage: &ParsedStage,
    interface_decls: &str,
    body: &str,
) -> String {
    let mut out = build_preamble(stage, kind);
    out.reserve(interface_decls.len() + body.len() + 1024);

    // `#extension` lines, the only directives left after preprocessing
    for dir in &stage.directives {
        out.push_str(dir);
        out.push('\n');
    }
    if !stage.directives.is_empty() {
        out.push('\n');
    }

    // Hoisted uniforms (always above included functions like common_blur.h!)
    for u in &stage.uniforms {
        out.push_str(&format!(
            "uniform {} {}{};\n",
            u.glsl_type, u.name, u.array_suffix
        ));
    }
    if !stage.uniforms.is_empty() {
        out.push('\n');
    }

    // Hoisted interface declarations (`in`/`out` + any shadow globals)
    out.push_str(interface_decls);
    if !interface_decls.is_empty() {
        out.push('\n');
    }

    out.push_str(&hlsl::helpers(body));
    out.push_str(body);
    out
}

fn build_stage_type_map(stage: &ParsedStage) -> AHashMap<String, Ty> {
    stage
        .uniforms
        .iter()
        .chain(&stage.inputs)
        .chain(&stage.outputs)
        .chain(&stage.shadows)
        .map(|v| {
            let ty = Ty::from_name(&v.glsl_type).unwrap_or(Ty::Unknown);
            let ty = if v.array_suffix.is_empty() { ty } else { Ty::Array(Box::new(ty)) };
            (v.name.clone(), ty)
        })
        .collect()
}

fn format_interp(interp: &Option<String>) -> String {
    match interp {
        Some(q) => format!("{q} "),
        None => String::new(),
    }
}

fn array_element_count(array_suffix: &str) -> u32 {
    if array_suffix.is_empty() {
        return 1;
    }
    let mut total = 1u32;
    let mut rest = array_suffix;
    while let Some(open) = rest.find('[') {
        if let Some(close) = rest[open + 1..].find(']') {
            let inner = rest[open + 1..open + 1 + close].trim();
            if let Ok(n) = inner.parse::<u32>() {
                total = total.saturating_mul(n.max(1));
            }
            rest = &rest[open + 1 + close + 1..];
        } else {
            break;
        }
    }
    total
}

fn zero_init_expr(ty_name: &str, array_suffix: &str) -> Option<String> {
    if !array_suffix.is_empty() {
        return None;
    }
    match GlslType::from_name(ty_name) {
        GlslType::Float => Some("0.0".to_string()),
        GlslType::Int => Some("0".to_string()),
        GlslType::Uint => Some("0u".to_string()),
        GlslType::Bool => Some("false".to_string()),
        GlslType::Vec2 => Some("vec2(0.0)".to_string()),
        GlslType::Vec3 => Some("vec3(0.0)".to_string()),
        GlslType::Vec4 => Some("vec4(0.0)".to_string()),
        GlslType::Ivec2 => Some("ivec2(0)".to_string()),
        GlslType::Ivec3 => Some("ivec3(0)".to_string()),
        GlslType::Ivec4 => Some("ivec4(0)".to_string()),
        GlslType::Uvec2 => Some("uvec2(0u)".to_string()),
        GlslType::Uvec3 => Some("uvec3(0u)".to_string()),
        GlslType::Uvec4 => Some("uvec4(0u)".to_string()),
        GlslType::Mat2 => Some("mat2(0.0)".to_string()),
        GlslType::Mat3 => Some("mat3(0.0)".to_string()),
        GlslType::Mat4 => Some("mat4(0.0)".to_string()),
        _ => None,
    }
}

fn widen_expr(var_name: &str, from: GlslType, to: GlslType) -> String {
    match (from.float_vec_width(), to.float_vec_width()) {
        (Some(1), Some(2)) => format!("vec2({var_name}, 0.0)"),
        (Some(1), Some(3)) => format!("vec3({var_name}, 0.0, 0.0)"),
        (Some(1), Some(4)) => format!("vec4({var_name}, 0.0, 0.0, 0.0)"),
        (Some(2), Some(3)) => format!("vec3({var_name}, 0.0)"),
        (Some(2), Some(4)) => format!("vec4({var_name}, 0.0, 0.0)"),
        (Some(3), Some(4)) => format!("vec4({var_name}, 0.0)"),
        _ => format!("{}({var_name})", to.as_str()),
    }
}

fn narrow_expr(var_name: &str, from: GlslType, to: GlslType) -> String {
    match (from.float_vec_width(), to.float_vec_width()) {
        (Some(fw), Some(tw)) if fw > tw => match tw {
            1 => format!("{var_name}.x"),
            2 => format!("{var_name}.xy"),
            3 => format!("{var_name}.xyz"),
            _ => var_name.to_string(),
        },
        _ => format!("{}({var_name})", to.as_str()),
    }
}

/// Reconcile vertex `out`s and fragment `in`s, assign explicit `layout(location = N)` slots,
/// handle type mismatches (`vec4` vs `vec2`), and shadow writable fragment `in` variables.
fn reconcile_varyings(
    vert: &mut ParsedStage,
    frag: &mut ParsedStage,
) -> (String, String, Vec<String>) {
    let mut vert_decls = String::new();
    let mut frag_decls = String::new();
    let mut vert_exit_stmts: Vec<String> = Vec::new();

    // 1. Vertex inputs (`attribute` -> `in`), copied when the shader modifies them
    let vert_in_names: AHashSet<String> = vert.inputs.iter().map(|v| v.name.clone()).collect();
    let written_vert_ins = find_written_variables(&vert.body, &vert_in_names);
    let mut copies = Vec::new();
    for inp in &vert.inputs {
        if written_vert_ins.contains(&inp.name) {
            // The renderer binds attributes by name, so the input keeps its name.
            copies.push((inp.name.clone(), format!("_wpe_in_{}", inp.name)));
            vert_decls.push_str(&format!("{} _wpe_in_{};\n", inp.glsl_type, inp.name));
        }
        vert_decls.push_str(&format!(
            "{}in {} {}{};\n",
            format_interp(&inp.interpolation),
            inp.glsl_type,
            inp.name,
            inp.array_suffix
        ));
    }

    for (name, copy) in &copies {
        vert.body = replace_ident_whole_word(&vert.body, name, copy);
        for stmt in &mut vert.main_init_stmts {
            *stmt = replace_ident_whole_word(stmt, name, copy);
        }
    }
    for (name, copy) in copies {
        vert.main_init_stmts.insert(0, format!("{copy} = {name};"));
        let ty = vert.inputs.iter().find(|v| v.name == name).cloned();
        if let Some(mut v) = ty {
            v.name = copy;
            vert.shadows.push(v);
        }
    }

    // 2. Fragment outputs (custom `out` if any)
    for outp in &frag.outputs {
        frag_decls.push_str(&format!(
            "out {} {}{};\n",
            outp.glsl_type, outp.name, outp.array_suffix
        ));
    }

    // Detect which fragment `in`s are written to in fragment body
    let frag_in_names: AHashSet<String> = frag.inputs.iter().map(|v| v.name.clone()).collect();
    let written_frag_ins = find_written_variables(&frag.body, &frag_in_names);

    let frag_in_map: AHashMap<String, VarDeclInfo> = frag
        .inputs
        .iter()
        .map(|v| (v.name.clone(), v.clone()))
        .collect();
    let mut matched_frag_ins: AHashSet<String> = AHashSet::new();

    let mut next_loc = 0u32;

    // Prepend shadowed input initializations BEFORE any hoisted non-const global initializers
    // in fragment `main()` (since a global init might depend on `v_TexCoord`!).
    let mut frag_in_inits: Vec<String> = Vec::new();

    for vout in &vert.outputs {
        if let Some(fin) = frag_in_map.get(&vout.name) {
            matched_frag_ins.insert(vout.name.clone());
            let v_ty = GlslType::from_name(&vout.glsl_type);
            let f_ty = GlslType::from_name(&fin.glsl_type);
            let interp = format_interp(if fin.interpolation.is_some() {
                &fin.interpolation
            } else {
                &vout.interpolation
            });
            let is_written = written_frag_ins.contains(&fin.name);

            if vout.glsl_type == fin.glsl_type && vout.array_suffix == fin.array_suffix {
                // Matching types!
                let slots = v_ty.location_slots() * array_element_count(&vout.array_suffix);
                vert_decls.push_str(&format!(
                    "layout(location = {next_loc}) {interp}out {} {}{};\n",
                    vout.glsl_type, vout.name, vout.array_suffix
                ));
                if is_written {
                    let shadow = format!("_wpe_in_{}", fin.name);
                    frag_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}in {} {shadow}{};\n",
                        fin.glsl_type, fin.array_suffix
                    ));
                    frag_decls.push_str(&format!(
                        "{} {}{};\n",
                        fin.glsl_type, fin.name, fin.array_suffix
                    ));
                    frag_in_inits.push(format!("{} = {shadow};", fin.name));
                } else {
                    frag_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}in {} {}{};\n",
                        fin.glsl_type, fin.name, fin.array_suffix
                    ));
                }
                next_loc += slots;
            } else {
                // Mismatched Vert↔Frag varying types (e.g. vert `vec4` vs frag `vec2` or vice versa)!
                let vw = v_ty.float_vec_width();
                let fw = f_ty.float_vec_width();
                let (shared_ty, shared_name_str) = match (vw, fw) {
                    (Some(a), Some(b)) => {
                        let t = GlslType::float_vec_of(a.max(b));
                        (t, t.as_str().to_string())
                    }
                    _ => (v_ty, vout.glsl_type.clone()),
                };
                let slots = shared_ty.location_slots() * array_element_count(&vout.array_suffix);

                // Vertex side
                if v_ty == shared_ty {
                    vert_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}out {shared_name_str} {}{};\n",
                        vout.name, vout.array_suffix
                    ));
                } else {
                    let v_shadow = format!("_wpe_out_{}", vout.name);
                    vert_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}out {shared_name_str} {v_shadow}{};\n",
                        vout.array_suffix
                    ));
                    vert_decls.push_str(&format!(
                        "{} {}{};\n",
                        vout.glsl_type, vout.name, vout.array_suffix
                    ));
                    let conv = widen_expr(&vout.name, v_ty, shared_ty);
                    vert_exit_stmts.push(format!("{v_shadow} = {conv};"));
                }

                // Fragment side
                if f_ty == shared_ty && !is_written {
                    frag_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}in {shared_name_str} {}{};\n",
                        fin.name, fin.array_suffix
                    ));
                } else {
                    let f_shadow = format!("_wpe_in_{}", fin.name);
                    frag_decls.push_str(&format!(
                        "layout(location = {next_loc}) {interp}in {shared_name_str} {f_shadow}{};\n",
                        fin.array_suffix
                    ));
                    frag_decls.push_str(&format!(
                        "{} {}{};\n",
                        fin.glsl_type, fin.name, fin.array_suffix
                    ));
                    let conv = if f_ty == shared_ty {
                        f_shadow
                    } else {
                        narrow_expr(&f_shadow, shared_ty, f_ty)
                    };
                    frag_in_inits.push(format!("{} = {conv};", fin.name));
                }

                next_loc += slots;
            }
        } else {
            // Vertex output not read by fragment shader
            let v_ty = GlslType::from_name(&vout.glsl_type);
            let slots = v_ty.location_slots() * array_element_count(&vout.array_suffix);
            let interp = format_interp(&vout.interpolation);
            vert_decls.push_str(&format!(
                "layout(location = {next_loc}) {interp}out {} {}{};\n",
                vout.glsl_type, vout.name, vout.array_suffix
            ));
            next_loc += slots;
        }
    }

    // Any fragment `in` NOT emitted by vertex shader: turn into a zero-initialized global so
    // shader linking never fails on orphaned varyings and reads get deterministic zeros.
    for fin in &frag.inputs {
        if !matched_frag_ins.contains(&fin.name) {
            frag_decls.push_str(&format!(
                "{} {}{};\n",
                fin.glsl_type, fin.name, fin.array_suffix
            ));
            if let Some(z) = zero_init_expr(&fin.glsl_type, &fin.array_suffix) {
                frag_in_inits.push(format!("{} = {z};", fin.name));
            }
        }
    }

    if !frag_in_inits.is_empty() {
        frag_in_inits.append(&mut frag.main_init_stmts);
        frag.main_init_stmts = frag_in_inits;
    }

    (vert_decls, frag_decls, vert_exit_stmts)
}

fn replace_ident_whole_word(src: &str, old: &str, new: &str) -> String {
    let bytes = src.as_bytes();
    let old_bytes = old.as_bytes();
    let n = bytes.len();
    let m = old_bytes.len();
    if m == 0 || m > n {
        return src.to_string();
    }
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(n + 16);
    let mut i = 0usize;
    while i < n {
        if i + m <= n
            && &bytes[i..i + m] == old_bytes
            && (i == 0 || !is_id(bytes[i - 1]))
            && (i + m == n || !is_id(bytes[i + m]))
        {
            out.push_str(new);
            i += m;
        } else {
            let ch = src[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// WE hands the fragment stage every vertex output, so a fragment shader can read a varying it
/// never declared.
fn adopt_undeclared_varyings(vert: &ParsedStage, frag: &mut ParsedStage) {
    let used: AHashSet<String> = tokenize(&frag.body)
        .into_iter()
        .filter(|t| t.kind == TokKind::Ident)
        .map(|t| t.text)
        .collect();
    for out in &vert.outputs {
        let declared = frag.inputs.iter().any(|v| v.name == out.name);
        if !declared && out.name.starts_with("v_") && used.contains(&out.name) {
            frag.inputs.push(out.clone());
        }
    }
}

/// If vertex and fragment stages declare the same uniform name with different GLSL types
/// (legal in DirectX/HLSL, illegal in OpenGL GLSL linking), rename the fragment copy so
/// linking succeeds cleanly.
fn reconcile_stage_uniforms(vert: &mut ParsedStage, frag: &mut ParsedStage) {
    let mut vert_types: AHashMap<String, (String, String)> = AHashMap::new();
    for u in &vert.uniforms {
        vert_types.insert(u.name.clone(), (u.glsl_type.clone(), u.array_suffix.clone()));
    }
    for fu in &mut frag.uniforms {
        if let Some((vt, va)) = vert_types.get(&fu.name) {
            if vt != &fu.glsl_type || va != &fu.array_suffix {
                let old_name = fu.name.clone();
                let new_name = format!("{FRAGMENT_COPY_PREFIX}{old_name}");
                frag.body = replace_ident_whole_word(&frag.body, &old_name, &new_name);
                for dir in &mut frag.directives {
                    *dir = replace_ident_whole_word(dir, &old_name, &new_name);
                }
                for stmt in &mut frag.main_init_stmts {
                    *stmt = replace_ident_whole_word(stmt, &old_name, &new_name);
                }
                fu.name = new_name;
            }
        }
    }
}
