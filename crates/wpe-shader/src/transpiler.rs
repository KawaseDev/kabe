use ahash::{AHashMap, AHashSet};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use wpe_core::AssetResolver;

use crate::analyzer::{analyze_shader, ShaderDeps};
use crate::cache::{compute_cache_key, ShaderDiskCache};
use crate::metadata::UniformMeta;
use crate::preprocessor::{build_macro_table, extract_pair_metadata, preprocess_stage};
use crate::typefix::{
    find_written_variables, fix_hlsl_type_mismatches, hoist_and_structure_stage,
    inject_at_main_exit, inject_at_main_start, rewrite_legacy_identifiers,
    strip_comments_and_precision, GlslType, ParsedStage, ShaderStage, VarDeclInfo, VarType,
};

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
    /// Material alias -> uniform metadata (GLSL uniform name, type, default value).
    #[serde(with = "crate::metadata::serde_ahash_map")]
    pub uniforms: AHashMap<String, UniformMeta>,
    /// Texture slot (0..=8) -> combo macro name triggered when bound.
    pub texture_combos: Vec<(usize, String)>,
    /// Static dependency analysis for Static Layer Caching & downsampling heuristics.
    pub deps: ShaderDeps,
    /// Deterministic 32-byte Blake3 key for disk/memory caching.
    pub cache_key: [u8; 32],
}

const PREAMBLE_MACRO_NAMES: &[&str] = &[
    "GLSL",
    "HIGHPRECISION",
    "CAST2",
    "CAST3",
    "CAST4",
    "CAST3X3",
    "CASTF",
    "CASTU",
    "CASTI",
    "mul",
    "frac",
    "lerp",
    "atan2",
    "ddx",
    "ddy",
    "fmod",
    "rsqrt",
    "rcp",
    "sampler2DComparison",
    "sampler2DBackBuffer",
    "DECLARE_SAMPLER2D_PARAMETER",
    "PASS_SAMPLER2D_PARAMETER",
    "FORMAT_RGBA8888",
    "FORMAT_RGB888",
    "FORMAT_RGB565",
    "FORMAT_ETC1_RGB8",
    "FORMAT_DXT5",
    "FORMAT_ETC2_RGBA8",
    "FORMAT_DXT3",
    "FORMAT_DXT1",
    "FORMAT_RG88",
    "FORMAT_R8",
    "FORMAT_RG1616F",
    "FORMAT_R16F",
    "FORMAT_BC7",
];

fn preamble_macro_set() -> AHashSet<String> {
    PREAMBLE_MACRO_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect()
}

fn build_preamble(
    stage: ShaderStage,
    macros: &AHashMap<String, String>,
    emit_frag_color: bool,
    #[allow(unused_variables)] enable_viewport_layer: bool,
) -> String {
    let mut s = String::with_capacity(2048);
    #[cfg(target_os = "macos")]
    s.push_str("#version 410 core\n");
    #[cfg(not(target_os = "macos"))]
    {
        s.push_str("#version 450 core\n");
        if stage == ShaderStage::Vertex && enable_viewport_layer {
            s.push_str("#extension GL_ARB_shader_viewport_layer_array : enable\n");
        }
    }
    s.push_str("#define GLSL 1\n");
    s.push_str("#define HIGHPRECISION 1\n");
    s.push_str("#define CAST2(x) (vec2(x))\n");
    s.push_str("#define CAST3(x) (vec3(x))\n");
    s.push_str("#define CAST4(x) (vec4(x))\n");
    s.push_str("#define CAST3X3(x) (mat3(x))\n");
    s.push_str("#define CASTF(x) (float(x))\n");
    s.push_str("#define CASTU(x) (uint(x))\n");
    s.push_str("#define CASTI(x) (int(x))\n");
    s.push_str("#define mul(a, b) ((b) * (a))\n");
    s.push_str("#define frac fract\n");
    s.push_str("#define lerp mix\n");
    s.push_str("#define atan2 atan\n");
    s.push_str("#define ddx dFdx\n");
    s.push_str("#define ddy dFdy\n");
    s.push_str("#define fmod(a, b) ((a) - (b) * trunc((a) / (b)))\n");
    s.push_str("#define rsqrt inversesqrt\n");
    s.push_str("#define rcp(x) (1.0 / (x))\n");
    s.push_str("#define sampler2DComparison sampler2DShadow\n");
    s.push_str("#define sampler2DBackBuffer sampler2D\n");
    s.push_str("#define DECLARE_SAMPLER2D_PARAMETER(s) sampler2D s\n");
    s.push_str("#define PASS_SAMPLER2D_PARAMETER(s) s\n");
    s.push_str("#define FORMAT_RGBA8888 0\n");
    s.push_str("#define FORMAT_RGB888 1\n");
    s.push_str("#define FORMAT_RGB565 2\n");
    s.push_str("#define FORMAT_ETC1_RGB8 3\n");
    s.push_str("#define FORMAT_DXT5 4\n");
    s.push_str("#define FORMAT_ETC2_RGBA8 5\n");
    s.push_str("#define FORMAT_DXT3 6\n");
    s.push_str("#define FORMAT_DXT1 7\n");
    s.push_str("#define FORMAT_RG88 8\n");
    s.push_str("#define FORMAT_R8 9\n");
    s.push_str("#define FORMAT_RG1616F 10\n");
    s.push_str("#define FORMAT_R16F 11\n");
    s.push_str("#define FORMAT_BC7 12\n");

    // Emit active combo & TEXnFORMAT macros so shader code referencing them as numeric constants
    // (e.g. `g_Bones[BONECOUNT]`, `int mode = MODE;`, `ConvertTextureFormat(TEX0FORMAT, ...)`) works!
    let preamble_set = preamble_macro_set();
    let mut extra_macros: Vec<(&String, &String)> = macros
        .iter()
        .filter(|(k, _)| {
            !preamble_set.contains(k.as_str())
                && k.as_str() != "__VERSION__"
                && k.as_str() != "GL_core_profile"
        })
        .collect();
    extra_macros.sort_unstable_by(|a, b| a.0.cmp(b.0));
    for (k, v) in extra_macros {
        if is_valid_macro_ident(k) {
            if v.is_empty() {
                s.push_str(&format!("#define {k}\n"));
            } else {
                s.push_str(&format!("#define {k} {v}\n"));
            }
        }
    }

    // Helper functions (overloaded for HLSL compatibility)
    s.push_str(
        r#"
float saturate(float x) { return clamp(x, 0.0, 1.0); }
vec2 saturate(vec2 x) { return clamp(x, 0.0, 1.0); }
vec3 saturate(vec3 x) { return clamp(x, 0.0, 1.0); }
vec4 saturate(vec4 x) { return clamp(x, 0.0, 1.0); }

float log10(float x) { return log(x) * 0.4342944819032518; }
vec2 log10(vec2 x) { return log(x) * 0.4342944819032518; }
vec3 log10(vec3 x) { return log(x) * 0.4342944819032518; }
vec4 log10(vec4 x) { return log(x) * 0.4342944819032518; }

vec4 texSample2D(sampler2D s, vec2 uv) { return texture(s, uv); }
vec4 texSample2D(sampler2D s, vec3 uv) { return texture(s, uv.xy); }
vec4 texSample2D(sampler2D s, vec4 uv) { return texture(s, uv.xy); }
vec4 texSample2DLod(sampler2D s, vec2 uv, float lod) { return textureLod(s, uv, lod); }
vec4 texSample2DLod(sampler2D s, vec3 uv, float lod) { return textureLod(s, uv.xy, lod); }
vec4 texSample2DLod(sampler2D s, vec4 uv, float lod) { return textureLod(s, uv.xy, lod); }
vec4 texSample3D(sampler3D s, vec3 uvw) { return texture(s, uvw); }
vec4 texSample2DCompare(sampler2DShadow s, vec2 uv, float cmp) { return vec4(texture(s, vec3(uv, cmp))); }
vec4 texSample2DBackBuffer(sampler2D s, vec2 uv, vec2 res) { return texture(s, uv); }
vec4 texLoad2D(sampler2D s, vec2 uv, vec2 res) { return texelFetch(s, ivec2(uv * res), 0); }

float pow(float x, int y) { return pow(x, float(y)); }
float pow(int x, float y) { return pow(float(x), y); }
float pow(int x, int y) { return pow(float(x), float(y)); }
vec2 pow(vec2 x, float y) { return pow(x, vec2(y)); }
vec3 pow(vec3 x, float y) { return pow(x, vec3(y)); }
vec4 pow(vec4 x, float y) { return pow(x, vec4(y)); }
vec2 pow(vec2 x, int y) { return pow(x, vec2(float(y))); }
vec3 pow(vec3 x, int y) { return pow(x, vec3(float(y))); }
vec4 pow(vec4 x, int y) { return pow(x, vec4(float(y))); }
vec2 pow(float x, vec2 y) { return pow(vec2(x), y); }
vec3 pow(float x, vec3 y) { return pow(vec3(x), y); }
vec4 pow(float x, vec4 y) { return pow(vec4(x), y); }

float max(int a, float b) { return max(float(a), b); }
float max(float a, int b) { return max(a, float(b)); }
vec2 max(float a, vec2 b) { return max(vec2(a), b); }
vec3 max(float a, vec3 b) { return max(vec3(a), b); }
vec4 max(float a, vec4 b) { return max(vec4(a), b); }
vec2 max(int a, vec2 b) { return max(vec2(float(a)), b); }
vec3 max(int a, vec3 b) { return max(vec3(float(a)), b); }
vec4 max(int a, vec4 b) { return max(vec4(float(a)), b); }
vec2 max(vec2 a, int b) { return max(a, float(b)); }
vec3 max(vec3 a, int b) { return max(a, float(b)); }
vec4 max(vec4 a, int b) { return max(a, float(b)); }

float min(int a, float b) { return min(float(a), b); }
float min(float a, int b) { return min(a, float(b)); }
vec2 min(float a, vec2 b) { return min(vec2(a), b); }
vec3 min(float a, vec3 b) { return min(vec3(a), b); }
vec4 min(float a, vec4 b) { return min(vec4(a), b); }
vec2 min(int a, vec2 b) { return min(vec2(float(a)), b); }
vec3 min(int a, vec3 b) { return min(vec3(float(a)), b); }
vec4 min(int a, vec4 b) { return min(vec4(float(a)), b); }
vec2 min(vec2 a, int b) { return min(a, float(b)); }
vec3 min(vec3 a, int b) { return min(a, float(b)); }
vec4 min(vec4 a, int b) { return min(a, float(b)); }
"#,
    );

    if stage == ShaderStage::Fragment {
        s.push_str(
            r#"
void clip(float x) { if (x < 0.0) discard; }
void clip(vec2 x) { if (any(lessThan(x, vec2(0.0)))) discard; }
void clip(vec3 x) { if (any(lessThan(x, vec3(0.0)))) discard; }
void clip(vec4 x) { if (any(lessThan(x, vec4(0.0)))) discard; }
"#,
        );
        if emit_frag_color {
            s.push_str("layout(location = 0) out vec4 _wpe_fragColor;\n");
            s.push_str("#define gl_FragColor _wpe_fragColor\n");
        }
    }

    s
}

fn is_valid_macro_ident(s: &str) -> bool {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Transpile a Wallpaper Engine shader pair with disk caching.
pub fn transpile_cached(
    input: &ShaderInput<'_>,
    resolver: Option<&AssetResolver>,
    cache: &ShaderDiskCache,
) -> Result<TranspiledShader> {
    let key = compute_cache_key(
        input.shader_name,
        input.combos,
        &input.tex_formats,
        input.vertex_src,
        input.fragment_src,
    );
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
    let cache_key = compute_cache_key(
        input.shader_name,
        input.combos,
        &input.tex_formats,
        input.vertex_src,
        input.fragment_src,
    );

    // 1. Extract metadata from raw sources + included headers
    let meta = extract_pair_metadata(input.vertex_src, input.fragment_src, resolver);

    // 2. Build macro table (WE constants + TEXnFORMAT + combo defaults + explicit combos)
    let macros = build_macro_table(&meta, input.combos, &input.tex_formats);
    let mut preamble_defined = preamble_macro_set();
    for k in macros.keys() {
        preamble_defined.insert(k.clone());
    }

    // 3. Preprocess both stages (include expansion + #if evaluation + directive sanitization)
    let vert_pp = preprocess_stage(input.vertex_src, resolver, &macros, &preamble_defined);
    let frag_pp = preprocess_stage(input.fragment_src, resolver, &macros, &preamble_defined);

    // 4. Strip comments/precision + rewrite legacy GLSL identifiers
    let vert_clean = rewrite_legacy_identifiers(
        &strip_comments_and_precision(&vert_pp.source),
        ShaderStage::Vertex,
    );
    let frag_clean = rewrite_legacy_identifiers(
        &strip_comments_and_precision(&frag_pp.source),
        ShaderStage::Fragment,
    );

    // 5. Structural hoisting (uniforms, ins/outs, non-constant global initializers)
    let mut vert_stage = hoist_and_structure_stage(&vert_clean, ShaderStage::Vertex);
    let mut frag_stage = hoist_and_structure_stage(&frag_clean, ShaderStage::Fragment);

    // 5b. Reconcile cross-stage uniform type mismatches (HLSL allows vertex & fragment to
    // declare the same uniform name with different types, e.g. `vec2` vs `float`, which GLSL forbids).
    reconcile_stage_uniforms(&mut vert_stage, &mut frag_stage);

    // 6. Reconcile Vert↔Frag varying interfaces + shadow writable fragment `in`s
    let (vert_decls, frag_decls, vert_exit_stmts) =
        reconcile_varyings(&mut vert_stage, &mut frag_stage);

    // 7. Build global type maps for the type-coercion pass
    let vert_globals = build_stage_type_map(&vert_stage, &vert_pp.defines_used);
    let frag_globals = build_stage_type_map(&frag_stage, &frag_pp.defines_used);

    // 8. Inject main start/exit statements (for shadowed inputs, non-const global inits, widened outs)
    let mut vert_body = inject_at_main_start(&vert_stage.body, &vert_stage.main_init_stmts);
    vert_body = inject_at_main_exit(&vert_body, &vert_exit_stmts);
    let mut frag_body = inject_at_main_start(&frag_stage.body, &frag_stage.main_init_stmts);

    // 9. Type-aware HLSL->GLSL coercion pass
    vert_body = fix_hlsl_type_mismatches(&vert_body, &vert_globals);
    frag_body = fix_hlsl_type_mismatches(&frag_body, &frag_globals);

    // 10. Assemble final GLSL 450 core shaders
    let vert_preamble = build_preamble(
        ShaderStage::Vertex,
        &macros,
        false,
        vert_stage.uses_viewport_index,
    );
    let emit_frag_color = frag_stage.uses_frag_color || !frag_stage.has_custom_frag_out;
    let frag_preamble = build_preamble(ShaderStage::Fragment, &macros, emit_frag_color, false);

    let vertex_glsl = assemble_stage(&vert_preamble, &vert_stage, &vert_decls, &vert_body);
    let fragment_glsl = assemble_stage(&frag_preamble, &frag_stage, &frag_decls, &frag_body);

    // 11. Static dependency analysis for Static Layer Caching
    let deps = analyze_shader(input.shader_name, &vertex_glsl, &fragment_glsl);

    Ok(TranspiledShader {
        vertex_glsl,
        fragment_glsl,
        uniforms: meta.uniforms,
        texture_combos: meta.texture_combos,
        deps,
        cache_key,
    })
}

fn assemble_stage(
    preamble: &str,
    stage: &ParsedStage,
    interface_decls: &str,
    body: &str,
) -> String {
    let mut out = String::with_capacity(
        preamble.len() + interface_decls.len() + body.len() + 512,
    );
    out.push_str(preamble);
    out.push('\n');

    // Stage-local #define / #undef / #extension directives (kept above uniforms so array sizes & aliases work)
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

    out.push_str(body);
    out
}

fn build_stage_type_map(
    stage: &ParsedStage,
    defines: &AHashMap<String, String>,
) -> AHashMap<String, VarType> {
    let mut map = AHashMap::new();
    // Register simple numeric #define constants so `INVERT ? a : b` and `if (MODE)` get typed properly.
    for (k, v) in defines {
        let vt = v.trim();
        if vt.parse::<i64>().is_ok() {
            map.insert(k.clone(), VarType::scalar(GlslType::Int));
        } else if vt.parse::<f64>().is_ok() {
            map.insert(k.clone(), VarType::scalar(GlslType::Float));
        }
    }
    for u in &stage.uniforms {
        map.insert(
            u.name.clone(),
            VarType {
                ty: GlslType::from_name(&u.glsl_type),
                is_array: !u.array_suffix.is_empty(),
            },
        );
    }
    for v in &stage.inputs {
        map.insert(
            v.name.clone(),
            VarType {
                ty: GlslType::from_name(&v.glsl_type),
                is_array: !v.array_suffix.is_empty(),
            },
        );
    }
    for v in &stage.outputs {
        map.insert(
            v.name.clone(),
            VarType {
                ty: GlslType::from_name(&v.glsl_type),
                is_array: !v.array_suffix.is_empty(),
            },
        );
    }
    map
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

    // 1. Vertex inputs (`attribute` -> `in`)
    for inp in &vert.inputs {
        vert_decls.push_str(&format!(
            "{}in {} {}{};\n",
            format_interp(&inp.interpolation),
            inp.glsl_type,
            inp.name,
            inp.array_suffix
        ));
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
                let new_name = format!("_wpe_f_{old_name}");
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
