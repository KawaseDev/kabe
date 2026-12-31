use ahash::{AHashMap, AHashSet};
use wpe_core::AssetResolver;

use crate::macros::MacroTable;
use crate::metadata::{parse_metadata, ShaderMetadata};
use crate::typefix::strip_comments_and_precision;

const MAX_INCLUDE_DEPTH: usize = 32;

/// Normalize line endings (`\r\n` / `\r` -> `\n`) and strip UTF-8 BOM.
pub fn normalize_source(src: &str) -> String {
    let s = wpe_core::strip_bom(src);
    if !s.contains('\r') {
        return s.to_string();
    }
    s.replace("\r\n", "\n").replace('\r', "\n")
}

/// Resolve an `#include` path via `AssetResolver`, trying standard Wallpaper Engine shader paths.
pub fn resolve_include(
    path: &str,
    including_dir: Option<&str>,
    resolver: Option<&AssetResolver>,
) -> Option<(String, String)> {
    let resolver = resolver?;
    let clean = path.trim().replace('\\', "/");
    let clean = clean.trim_start_matches("./");
    if clean.is_empty() {
        return None;
    }

    let mut candidates: Vec<String> = Vec::with_capacity(6);
    if let Some(dir) = including_dir {
        if !dir.is_empty() {
            candidates.push(format!("{dir}/{clean}"));
        }
    }
    if !clean.starts_with("shaders/") {
        candidates.push(format!("shaders/{clean}"));
    }
    candidates.push(clean.to_string());
    candidates.push(format!("shaders/base/{clean}"));
    candidates.push(format!("shaders/effects/{clean}"));

    for cand in candidates {
        if let Ok(content) = resolver.read_string(&cand) {
            let canonical = cand.to_ascii_lowercase();
            return Some((canonical, normalize_source(&content)));
        }
    }

    // Fallback: scan `effects/<name>/shaders/<clean>` inside loose asset roots and loaded `.pkg` archives.
    let effects_suffix = format!("/shaders/{clean}").to_ascii_lowercase();
    for pkg in &resolver.pkgs {
        for entry in pkg.list_files() {
            let el = entry.to_ascii_lowercase();
            if el.starts_with("effects/") && el.ends_with(&effects_suffix) {
                if let Some(bytes) = pkg.get(entry) {
                    let content = String::from_utf8_lossy(bytes);
                    return Some((el, normalize_source(&content)));
                }
            }
        }
    }
    let mut scan_roots = vec![resolver.root_dir.join("effects"), resolver.assets_dir.join("effects")];
    if let Some(ref pdir) = resolver.preset_dir {
        scan_roots.insert(0, pdir.join("effects"));
    }
    for effects_root in scan_roots {
        if let Ok(entries) = std::fs::read_dir(&effects_root) {
            let mut dirs: Vec<_> = entries.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
            dirs.sort();
            for dir in dirs {
                let cand = dir.join("shaders").join(&clean);
                if cand.is_file() {
                    if let Ok(content) = std::fs::read_to_string(&cand) {
                        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
                        let canonical = format!("effects/{name}/shaders/{clean}").to_ascii_lowercase();
                        return Some((canonical, normalize_source(&content)));
                    }
                }
            }
        }
    }
    None
}

/// Expand `#include` directives purely for metadata extraction (visits each header at most once).
pub fn expand_includes_for_metadata(src: &str, resolver: Option<&AssetResolver>) -> String {
    let mut visited = AHashSet::new();
    let norm = normalize_source(src);
    let mut out = String::with_capacity(norm.len());
    expand_meta_rec(&norm, None, resolver, &mut visited, 0, &mut out);
    out
}

fn expand_meta_rec(
    src: &str,
    current_dir: Option<&str>,
    resolver: Option<&AssetResolver>,
    visited: &mut AHashSet<String>,
    depth: usize,
    out: &mut String,
) {
    if depth > MAX_INCLUDE_DEPTH {
        return;
    }
    for line in src.lines() {
        if let Some(inc_path) = parse_include_directive(line) {
            if let Some((canonical, content)) = resolve_include(inc_path, current_dir, resolver) {
                if visited.insert(canonical.clone()) {
                    let next_dir = canonical.rsplit_once('/').map(|(d, _)| d);
                    expand_meta_rec(&content, next_dir, resolver, visited, depth + 1, out);
                    out.push('\n');
                }
            }
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
}

fn parse_include_directive(line: &str) -> Option<&str> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix('#')?.trim_start();
    let rest = rest.strip_prefix("include")?;
    // Ensure word boundary after "include"
    if let Some(first) = rest.chars().next() {
        if first.is_ascii_alphanumeric() || first == '_' {
            return None;
        }
    }
    let rest = rest.trim();
    if let Some(inner) = rest.strip_prefix('"') {
        let end = inner.find('"')?;
        Some(&inner[..end])
    } else if let Some(inner) = rest.strip_prefix('<') {
        let end = inner.find('>')?;
        Some(&inner[..end])
    } else {
        None
    }
}

/// Result of preprocessing a shader stage.
#[derive(Debug, Clone)]
pub struct PreprocessedStage {
    pub source: String,
    pub had_lighting_v1: bool,
}

/// Build the initial macro table from WE constants, texture formats, metadata defaults, and user combos.
pub fn build_macro_table(
    metadata: &ShaderMetadata,
    combos: &AHashMap<String, i32>,
    tex_formats: &[i32; 9],
) -> AHashMap<String, String> {
    let mut macros = AHashMap::new();

    // Platform / dialect macros (GLSL active, HLSL explicitly NOT defined)
    macros.insert("GLSL".to_string(), "1".to_string());
    macros.insert("HIGHPRECISION".to_string(), "1".to_string());
    #[cfg(target_os = "macos")]
    macros.insert("__VERSION__".to_string(), "410".to_string());
    #[cfg(not(target_os = "macos"))]
    macros.insert("__VERSION__".to_string(), "450".to_string());
    macros.insert("GL_core_profile".to_string(), "1".to_string());

    // WE texture format constants (matches common_fragment.h)
    let formats = [
        ("FORMAT_RGBA8888", 0),
        ("FORMAT_RGB888", 1),
        ("FORMAT_RGB565", 2),
        ("FORMAT_ETC1_RGB8", 3),
        ("FORMAT_DXT5", 4),
        ("FORMAT_ETC2_RGBA8", 5),
        ("FORMAT_DXT3", 6),
        ("FORMAT_DXT1", 7),
        ("FORMAT_RG88", 8),
        ("FORMAT_R8", 9),
        ("FORMAT_RG1616F", 10),
        ("FORMAT_R16F", 11),
        ("FORMAT_BC7", 12),
    ];
    for (k, v) in formats {
        macros.insert(k.to_string(), v.to_string());
    }

    for (i, &fmt) in tex_formats.iter().enumerate() {
        macros.insert(format!("TEX{i}FORMAT"), fmt.to_string());
    }

    // Metadata combo defaults
    for (k, &v) in &metadata.combos {
        macros.insert(k.clone(), v.to_string());
    }

    // Explicit combo overrides from material/scene
    for (k, &v) in combos {
        macros.insert(k.clone(), v.to_string());
    }

    // If SKINNING is active and BONECOUNT wasn't provided, default to 64 so arrays compile.
    let skinning_active = macros
        .get("SKINNING")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0)
        != 0;
    if skinning_active && !macros.contains_key("BONECOUNT") {
        macros.insert("BONECOUNT".to_string(), "64".to_string());
    }

    // Internal WE puppet/blend array sizing fallback.
    if !macros.contains_key("BLENDROWCOUNT") {
        macros.insert("BLENDROWCOUNT".to_string(), "1".to_string());
    }

    macros
}

/// Extract metadata across both raw vertex and fragment sources (including their headers).
pub fn extract_pair_metadata(
    vertex_src: &str,
    fragment_src: &str,
    resolver: Option<&AssetResolver>,
) -> ShaderMetadata {
    let v_exp = expand_includes_for_metadata(vertex_src, resolver);
    let f_exp = expand_includes_for_metadata(fragment_src, resolver);
    parse_metadata(&[&v_exp, &f_exp])
}

/// What WE generates for `#require LightingV1`, reduced to point lights without shadows. Unused
/// slots have radius 0.
const LIGHTING_V1: &str = "
uniform vec4 g_LPoint_Origin[4];
uniform vec4 g_LPoint_Color[4];
vec3 PerformLighting_V1(vec3 worldPos, vec3 color, vec3 normal, vec3 viewVector, vec3 specularTint, vec3 ambient, float roughness, float metallic)
{
    vec3 light = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        if (g_LPoint_Color[i].w > 0.0) {
            light += ComputePBRLightShadow(normal, g_LPoint_Origin[i].xyz - worldPos, viewVector, color,
                g_LPoint_Color[i].rgb, g_LPoint_Color[i].w, g_LPoint_Origin[i].w, specularTint, ambient,
                roughness, metallic, 1.0);
        }
    }
    return light;
}
";

/// HLSL spellings and WE helper macros, resolved before the typed pass sees the code.
const BASE_MACROS: &[&str] = &[
    "CAST2 vec2",
    "CAST3 vec3",
    "CAST4 vec4",
    "CAST4U uvec4",
    "CAST3X3 mat3",
    "CASTF float",
    "CASTU uint",
    "CASTI int",
    "half float",
    "double float",
    "float2 vec2",
    "float3 vec3",
    "float4 vec4",
    "half2 vec2",
    "half3 vec3",
    "half4 vec4",
    "int2 ivec2",
    "int3 ivec3",
    "int4 ivec4",
    "uint2 uvec2",
    "uint3 uvec3",
    "uint4 uvec4",
    "bool2 bvec2",
    "bool3 bvec3",
    "bool4 bvec4",
    "float2x2 mat2",
    "float3x3 mat3",
    "float4x4 mat4",
    "sampler2DComparison sampler2DShadow",
    "sampler2DBackBuffer sampler2D",
    "DECLARE_SAMPLER2D_PARAMETER(s) sampler2D s",
    "DECLARE_SAMPLER2D_COMPARE_PARAMETER(s) sampler2DShadow s",
    "MAKE_SAMPLER2D_ARGUMENT(s) s",
    "MAKE_SAMPLER2D_COMPARE_ARGUMENT(s) s",
    "PASS_SAMPLER2D_PARAMETER(s) s",
];

/// Preprocess a single shader stage:
/// - Normalizes BOM and line endings, joins continued lines, strips comments
/// - Resolves `#include` recursively in active branches with cycle/duplicate guard
/// - Evaluates conditionals (fixing trailing `;` and unmatched blocks)
/// - Expands every macro, so the result has no directives besides `#extension`
///
/// `declared_combos` are the combos the shader mentions, code using one without a value reads 0.
pub fn preprocess_stage(
    raw_src: &str,
    resolver: Option<&AssetResolver>,
    initial_macros: &AHashMap<String, String>,
    declared_combos: &AHashSet<String>,
) -> PreprocessedStage {
    let mut macros = MacroTable::default();
    macros.zero = declared_combos.clone();
    for def in BASE_MACROS {
        macros.define(def);
    }
    for (name, value) in initial_macros {
        macros.define(&format!("{name} {value}"));
    }
    let mut pp = Preprocessor {
        resolver,
        macros,
        included_once: AHashSet::new(),
        pending: String::new(),
        out: String::with_capacity(raw_src.len() * 2),
        had_lighting_v1: false,
    };
    pp.process_source(&normalize_source(raw_src), None, 0);
    pp.flush();

    PreprocessedStage {
        source: pp.out,
        had_lighting_v1: pp.had_lighting_v1,
    }
}

#[derive(Debug, Clone, Copy)]
struct CondFrame {
    parent_active: bool,
    branch_taken: bool,
    currently_active: bool,
    seen_else: bool,
}

struct Preprocessor<'a> {
    resolver: Option<&'a AssetResolver>,
    macros: MacroTable,
    included_once: AHashSet<String>,
    /// Active code seen since the macro table last changed.
    pending: String,
    out: String,
    had_lighting_v1: bool,
}

impl<'a> Preprocessor<'a> {
    fn flush(&mut self) {
        if !self.pending.is_empty() {
            let expanded = self.macros.expand(&self.pending);
            self.out.push_str(&expanded);
            self.out.push('\n');
            self.pending.clear();
        }
    }

    fn process_source(&mut self, src: &str, current_dir: Option<&str>, depth: usize) {
        if depth > MAX_INCLUDE_DEPTH {
            return;
        }

        let code = strip_comments_and_precision(&join_continued_lines(src).join("\n"));
        let mut cond_stack: Vec<CondFrame> = Vec::new();

        for line in code.lines() {
            let active = cond_stack.last().map(|f| f.currently_active).unwrap_or(true);

            let trimmed = line.trim_start();
            if let Some(after_hash) = trimmed.strip_prefix('#') {
                let directive_trimmed = after_hash.trim_start();
                let (kw, rest) = split_directive_keyword(directive_trimmed);

                match kw {
                    "if" => {
                        let cond_val = if active {
                            self.eval_if_expr(rest)
                        } else {
                            false
                        };
                        cond_stack.push(CondFrame {
                            parent_active: active,
                            branch_taken: cond_val,
                            currently_active: active && cond_val,
                            seen_else: false,
                        });
                        continue;
                    }
                    "ifdef" => {
                        let name = rest.split_whitespace().next().unwrap_or("");
                        let cond_val = active && self.macros.is_defined(name);
                        cond_stack.push(CondFrame {
                            parent_active: active,
                            branch_taken: cond_val,
                            currently_active: active && cond_val,
                            seen_else: false,
                        });
                        continue;
                    }
                    "ifndef" => {
                        let name = rest.split_whitespace().next().unwrap_or("");
                        let cond_val = active && !self.macros.is_defined(name);
                        cond_stack.push(CondFrame {
                            parent_active: active,
                            branch_taken: cond_val,
                            currently_active: active && cond_val,
                            seen_else: false,
                        });
                        continue;
                    }
                    "elif" => {
                        if let Some(top) = cond_stack.last_mut() {
                            if !top.seen_else {
                                if !top.parent_active || top.branch_taken {
                                    top.currently_active = false;
                                } else {
                                    let cond_val = self.eval_if_expr(rest);
                                    top.currently_active = cond_val;
                                    if cond_val {
                                        top.branch_taken = true;
                                    }
                                }
                            } else {
                                top.currently_active = false;
                            }
                        }
                        // Stray #elif at depth 0 is dropped silently.
                        continue;
                    }
                    "else" => {
                        if let Some(top) = cond_stack.last_mut() {
                            if !top.seen_else {
                                top.seen_else = true;
                                top.currently_active = top.parent_active && !top.branch_taken;
                                if top.currently_active {
                                    top.branch_taken = true;
                                }
                            } else {
                                top.currently_active = false;
                            }
                        }
                        // Stray #else at depth 0 is dropped silently.
                        continue;
                    }
                    "endif" => {
                        // Drop stray #endif at depth 0 silently.
                        let _ = cond_stack.pop();
                        continue;
                    }
                    "include" => {
                        if active {
                            if let Some(inc_path) = parse_include_directive(line) {
                                if let Some((canonical, content)) =
                                    resolve_include(inc_path, current_dir, self.resolver)
                                {
                                    if self.included_once.insert(canonical.clone()) {
                                        let next_dir = canonical.rsplit_once('/').map(|(d, _)| d);
                                        self.process_source(&content, next_dir, depth + 1);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    "require" => {
                        if active {
                            let req = rest.trim();
                            if req.eq_ignore_ascii_case("LightingV1") && !self.had_lighting_v1 {
                                self.had_lighting_v1 = true;
                                self.pending.push_str(
                                    LIGHTING_V1,
                                );
                            }
                        }
                        continue;
                    }
                    "define" => {
                        if active {
                            self.flush();
                            self.macros.define(rest);
                        }
                        continue;
                    }
                    "undef" => {
                        if active && let Some(name) = rest.split_whitespace().next() {
                            self.flush();
                            self.macros.undef(name);
                        }
                        continue;
                    }
                    "extension" => {
                        // Drop WebGL/GLES-only extensions that fail in Desktop OpenGL Core.
                        if active
                            && !rest.contains("GL_OES_")
                            && !rest.contains("GL_EXT_shader_texture_lod")
                            && !rest.contains("GL_WEBGL_")
                        {
                            self.flush();
                            self.out.push_str(line);
                            self.out.push('\n');
                        }
                        continue;
                    }
                    // `#version`, `#pragma`, `#error`, `#line` and typos carry nothing for us.
                    _ => continue,
                }
            }

            if active {
                self.pending.push_str(line);
                self.pending.push('\n');
            }
        }
        // Any unclosed #if frames on cond_stack at EOF are automatically closed here!
    }

    fn eval_if_expr(&self, raw_expr: &str) -> bool {
        // Strip trailing semicolons (WE quirk: `#elif AUDIOSAMPLES == 32;`)
        let expr = raw_expr.trim().trim_end_matches(';').trim();
        if expr.is_empty() {
            return false;
        }
        let expanded = self.macros.expand_condition(&self.expand_defined_ops(expr));
        ExprParser::new(&expanded).parse_expr() != 0
    }

    fn expand_defined_ops(&self, expr: &str) -> String {
        let bytes = expr.as_bytes();
        let mut out = String::with_capacity(expr.len());
        let mut i = 0;
        while i < bytes.len() {
            if is_ident_start(bytes[i]) {
                let start = i;
                while i < bytes.len() && is_ident_cont(bytes[i]) {
                    i += 1;
                }
                let ident = &expr[start..i];
                if ident == "defined" {
                    let mut j = i;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let has_paren = j < bytes.len() && bytes[j] == b'(';
                    if has_paren {
                        j += 1;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                    }
                    let mstart = j;
                    while j < bytes.len() && is_ident_cont(bytes[j]) {
                        j += 1;
                    }
                    let mname = &expr[mstart..j];
                    if has_paren {
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b')' {
                            j += 1;
                        }
                    }
                    if !mname.is_empty() {
                        out.push(if self.macros.is_defined(mname) { '1' } else { '0' });
                        i = j;
                        continue;
                    }
                }
                out.push_str(ident);
            } else {
                out.push(bytes[i] as char);
                i += 1;
            }
        }
        out
    }
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn split_directive_keyword(s: &str) -> (&str, &str) {
    let end = s
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(s.len());
    (&s[..end], &s[end..])
}

/// Join backslash-continued lines (especially multi-line `#define` / `#if`).
fn join_continued_lines(src: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut buf = String::new();
    let mut continuing = false;

    for line in src.lines() {
        let trimmed_end = line.trim_end_matches(|c| c == ' ' || c == '\t');
        if let Some(without_bs) = trimmed_end.strip_suffix('\\') {
            if continuing {
                buf.push_str(without_bs);
            } else {
                buf = without_bs.to_string();
                continuing = true;
            }
        } else if continuing {
            buf.push_str(line);
            result.push(std::mem::take(&mut buf));
            continuing = false;
        } else {
            result.push(line.to_string());
        }
    }
    if continuing {
        result.push(buf);
    }
    result
}

/// Recursive-descent C/GLSL preprocessor integer expression evaluator.
/// Undefined identifiers evaluate to 0 per C/GLSL spec.
struct ExprParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> ExprParser<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            src: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn starts_with(&mut self, pat: &[u8]) -> bool {
        self.skip_ws();
        self.src[self.pos..].starts_with(pat)
    }

    fn consume(&mut self, pat: &[u8]) -> bool {
        if self.starts_with(pat) {
            self.pos += pat.len();
            true
        } else {
            false
        }
    }

    fn parse_expr(&mut self) -> i64 {
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> i64 {
        let cond = self.parse_log_or();
        if self.consume(b"?") {
            let then_v = self.parse_expr();
            let _ = self.consume(b":");
            let else_v = self.parse_ternary();
            if cond != 0 { then_v } else { else_v }
        } else {
            cond
        }
    }

    fn parse_log_or(&mut self) -> i64 {
        let mut lhs = self.parse_log_and();
        while self.consume(b"||") {
            let rhs = self.parse_log_and();
            lhs = i64::from(lhs != 0 || rhs != 0);
        }
        lhs
    }

    fn parse_log_and(&mut self) -> i64 {
        let mut lhs = self.parse_bit_or();
        while self.consume(b"&&") {
            let rhs = self.parse_bit_or();
            lhs = i64::from(lhs != 0 && rhs != 0);
        }
        lhs
    }

    fn parse_bit_or(&mut self) -> i64 {
        let mut lhs = self.parse_bit_xor();
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with(b"|") && !self.src[self.pos..].starts_with(b"||") {
                self.pos += 1;
                let rhs = self.parse_bit_xor();
                lhs |= rhs;
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_bit_xor(&mut self) -> i64 {
        let mut lhs = self.parse_bit_and();
        while self.consume(b"^") {
            let rhs = self.parse_bit_and();
            lhs ^= rhs;
        }
        lhs
    }

    fn parse_bit_and(&mut self) -> i64 {
        let mut lhs = self.parse_equality();
        loop {
            self.skip_ws();
            if self.src[self.pos..].starts_with(b"&") && !self.src[self.pos..].starts_with(b"&&") {
                self.pos += 1;
                let rhs = self.parse_equality();
                lhs &= rhs;
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_equality(&mut self) -> i64 {
        let mut lhs = self.parse_relational();
        loop {
            if self.consume(b"==") {
                let rhs = self.parse_relational();
                lhs = i64::from(lhs == rhs);
            } else if self.consume(b"!=") {
                let rhs = self.parse_relational();
                lhs = i64::from(lhs != rhs);
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_relational(&mut self) -> i64 {
        let mut lhs = self.parse_shift();
        loop {
            if self.consume(b"<=") {
                let rhs = self.parse_shift();
                lhs = i64::from(lhs <= rhs);
            } else if self.consume(b">=") {
                let rhs = self.parse_shift();
                lhs = i64::from(lhs >= rhs);
            } else if self.starts_with(b"<") && !self.starts_with(b"<<") {
                self.pos += 1;
                let rhs = self.parse_shift();
                lhs = i64::from(lhs < rhs);
            } else if self.starts_with(b">") && !self.starts_with(b">>") {
                self.pos += 1;
                let rhs = self.parse_shift();
                lhs = i64::from(lhs > rhs);
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_shift(&mut self) -> i64 {
        let mut lhs = self.parse_add();
        loop {
            if self.consume(b"<<") {
                let rhs = self.parse_add();
                lhs = lhs.wrapping_shl(rhs as u32);
            } else if self.consume(b">>") {
                let rhs = self.parse_add();
                lhs = lhs.wrapping_shr(rhs as u32);
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_add(&mut self) -> i64 {
        let mut lhs = self.parse_mul();
        loop {
            if self.consume(b"+") {
                let rhs = self.parse_mul();
                lhs = lhs.wrapping_add(rhs);
            } else if self.consume(b"-") {
                let rhs = self.parse_mul();
                lhs = lhs.wrapping_sub(rhs);
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_mul(&mut self) -> i64 {
        let mut lhs = self.parse_unary();
        loop {
            if self.consume(b"*") {
                let rhs = self.parse_unary();
                lhs = lhs.wrapping_mul(rhs);
            } else if self.consume(b"/") {
                let rhs = self.parse_unary();
                lhs = if rhs != 0 { lhs.wrapping_div(rhs) } else { 0 };
            } else if self.consume(b"%") {
                let rhs = self.parse_unary();
                lhs = if rhs != 0 { lhs.wrapping_rem(rhs) } else { 0 };
            } else {
                break;
            }
        }
        lhs
    }

    fn parse_unary(&mut self) -> i64 {
        if self.consume(b"!") {
            i64::from(self.parse_unary() == 0)
        } else if self.consume(b"~") {
            !self.parse_unary()
        } else if self.consume(b"+") {
            self.parse_unary()
        } else if self.consume(b"-") {
            self.parse_unary().wrapping_neg()
        } else {
            self.parse_primary()
        }
    }

    fn parse_primary(&mut self) -> i64 {
        let Some(b) = self.peek() else {
            return 0;
        };
        if b == b'(' {
            self.pos += 1;
            let v = self.parse_expr();
            let _ = self.consume(b")");
            return v;
        }
        if b.is_ascii_digit() {
            let start = self.pos;
            if self.src[self.pos..].starts_with(b"0x") || self.src[self.pos..].starts_with(b"0X") {
                self.pos += 2;
                let hex_start = self.pos;
                while self.pos < self.src.len() && self.src[self.pos].is_ascii_hexdigit() {
                    self.pos += 1;
                }
                let s = std::str::from_utf8(&self.src[hex_start..self.pos]).unwrap_or("0");
                // Skip integer suffixes like u/U/l/L
                while self.pos < self.src.len()
                    && matches!(self.src[self.pos], b'u' | b'U' | b'l' | b'L')
                {
                    self.pos += 1;
                }
                return i64::from_str_radix(s, 16).unwrap_or(0);
            }
            while self.pos < self.src.len()
                && (self.src[self.pos].is_ascii_digit() || self.src[self.pos] == b'.')
            {
                self.pos += 1;
            }
            let s = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("0");
            while self.pos < self.src.len()
                && matches!(self.src[self.pos], b'u' | b'U' | b'l' | b'L' | b'f' | b'F')
            {
                self.pos += 1;
            }
            if s.contains('.') {
                return s.parse::<f64>().map(|f| f as i64).unwrap_or(0);
            }
            return s.parse::<i64>().unwrap_or(0);
        }
        if is_ident_start(b) {
            let start = self.pos;
            while self.pos < self.src.len() && is_ident_cont(self.src[self.pos]) {
                self.pos += 1;
            }
            let ident = std::str::from_utf8(&self.src[start..self.pos]).unwrap_or("");
            if ident == "true" {
                return 1;
            }
            // Undefined identifiers evaluate to 0 per C/GLSL spec
            return 0;
        }
        // Unexpected char: advance to avoid infinite loop
        self.pos += 1;
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_preprocessor_directives_and_balancing() {
        let src = "\u{feff}#if GLSL\r\n#elif AUDIOSAMPLES == 32;\r\nfloat dead;\r\n#else\r\nfloat dead2;\r\n#endif\r\n#endif\r\n#if HLSL\r\nfloat4 bad;\r\n#else\r\nvec4 good;\r\n";
        let meta = ShaderMetadata::default();
        let combos = AHashMap::new();
        let macros = build_macro_table(&meta, &combos, &[0; 9]);
        let res = preprocess_stage(src, None, &macros, &AHashSet::new());
        assert!(res.source.contains("vec4 good;"));
        assert!(!res.source.contains("float4 bad;"));
        assert!(!res.source.contains("float dead"));
    }

    #[test]
    fn test_expr_precedence() {
        let meta = ShaderMetadata::default();
        let mut combos = AHashMap::new();
        combos.insert("TEX1FORMAT".to_string(), 4); // DXT5
        let macros = build_macro_table(&meta, &combos, &[0, 4, 0, 0, 0, 0, 0, 0, 0]);
        let src = r#"
#if TEX1FORMAT >= FORMAT_ETC1_RGB8 && TEX1FORMAT <= FORMAT_DXT1 || TEX1FORMAT == FORMAT_BC7
int ok = 1;
#else
int ok = 0;
#endif
"#;
        let res = preprocess_stage(src, None, &macros, &AHashSet::new());
        assert!(res.source.contains("int ok = 1;"));
        assert!(!res.source.contains("int ok = 0;"));
    }
}
