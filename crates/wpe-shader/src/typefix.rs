use ahash::{AHashMap, AHashSet};

/// GLSL stage kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderStage {
    Vertex,
    Fragment,
}

/// Simplified GLSL value type for HLSL->GLSL type coercion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlslType {
    Void,
    Bool,
    Int,
    Uint,
    Float,
    Vec2,
    Vec3,
    Vec4,
    Ivec2,
    Ivec3,
    Ivec4,
    Uvec2,
    Uvec3,
    Uvec4,
    Bvec2,
    Bvec3,
    Bvec4,
    Mat2,
    Mat3,
    Mat4,
    Mat4x3,
    Mat3x4,
    Mat2x3,
    Mat3x2,
    Mat2x4,
    Mat4x2,
    Sampler,
    Unknown,
}

impl GlslType {
    pub fn from_name(s: &str) -> Self {
        match s {
            "void" => Self::Void,
            "bool" => Self::Bool,
            "int" => Self::Int,
            "uint" => Self::Uint,
            "float" | "double" => Self::Float,
            "vec2" | "float2" | "dvec2" => Self::Vec2,
            "vec3" | "float3" | "dvec3" => Self::Vec3,
            "vec4" | "float4" | "dvec4" => Self::Vec4,
            "ivec2" | "int2" => Self::Ivec2,
            "ivec3" | "int3" => Self::Ivec3,
            "ivec4" | "int4" => Self::Ivec4,
            "uvec2" | "uint2" => Self::Uvec2,
            "uvec3" | "uint3" => Self::Uvec3,
            "uvec4" | "uint4" => Self::Uvec4,
            "bvec2" => Self::Bvec2,
            "bvec3" => Self::Bvec3,
            "bvec4" => Self::Bvec4,
            "mat2" | "mat2x2" | "float2x2" => Self::Mat2,
            "mat3" | "mat3x3" | "float3x3" => Self::Mat3,
            "mat4" | "mat4x4" | "float4x4" => Self::Mat4,
            "mat4x3" | "float4x3" => Self::Mat4x3,
            "mat3x4" | "float3x4" => Self::Mat3x4,
            "mat2x3" => Self::Mat2x3,
            "mat3x2" => Self::Mat3x2,
            "mat2x4" => Self::Mat2x4,
            "mat4x2" => Self::Mat4x2,
            s if s.contains("sampler") || s.contains("Sampler") => Self::Sampler,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Uint => "uint",
            Self::Float => "float",
            Self::Vec2 => "vec2",
            Self::Vec3 => "vec3",
            Self::Vec4 => "vec4",
            Self::Ivec2 => "ivec2",
            Self::Ivec3 => "ivec3",
            Self::Ivec4 => "ivec4",
            Self::Uvec2 => "uvec2",
            Self::Uvec3 => "uvec3",
            Self::Uvec4 => "uvec4",
            Self::Bvec2 => "bvec2",
            Self::Bvec3 => "bvec3",
            Self::Bvec4 => "bvec4",
            Self::Mat2 => "mat2",
            Self::Mat3 => "mat3",
            Self::Mat4 => "mat4",
            Self::Mat4x3 => "mat4x3",
            Self::Mat3x4 => "mat3x4",
            Self::Mat2x3 => "mat2x3",
            Self::Mat3x2 => "mat3x2",
            Self::Mat2x4 => "mat2x4",
            Self::Mat4x2 => "mat4x2",
            Self::Sampler => "sampler2D",
            Self::Unknown => "",
        }
    }

    pub fn float_vec_width(self) -> Option<u8> {
        match self {
            Self::Float => Some(1),
            Self::Vec2 => Some(2),
            Self::Vec3 => Some(3),
            Self::Vec4 => Some(4),
            _ => None,
        }
    }

    pub fn vec_width(self) -> Option<u8> {
        match self {
            Self::Float | Self::Int | Self::Uint | Self::Bool => Some(1),
            Self::Vec2 | Self::Ivec2 | Self::Uvec2 | Self::Bvec2 => Some(2),
            Self::Vec3 | Self::Ivec3 | Self::Uvec3 | Self::Bvec3 => Some(3),
            Self::Vec4 | Self::Ivec4 | Self::Uvec4 | Self::Bvec4 => Some(4),
            _ => None,
        }
    }

    pub fn is_float_vec(self) -> bool {
        matches!(self, Self::Vec2 | Self::Vec3 | Self::Vec4)
    }

    pub fn is_float_or_vec(self) -> bool {
        matches!(self, Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4)
    }

    pub fn is_int_scalar(self) -> bool {
        matches!(self, Self::Int | Self::Uint)
    }

    pub fn is_scalar(self) -> bool {
        matches!(self, Self::Float | Self::Int | Self::Uint | Self::Bool)
    }

    pub fn float_vec_of(width: u8) -> Self {
        match width {
            1 => Self::Float,
            2 => Self::Vec2,
            3 => Self::Vec3,
            4 => Self::Vec4,
            _ => Self::Unknown,
        }
    }

    pub fn same_base_with_width(self, width: u8) -> Self {
        match (self, width) {
            (Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4, 1) => Self::Float,
            (Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4, 2) => Self::Vec2,
            (Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4, 3) => Self::Vec3,
            (Self::Float | Self::Vec2 | Self::Vec3 | Self::Vec4, 4) => Self::Vec4,
            (Self::Int | Self::Ivec2 | Self::Ivec3 | Self::Ivec4, 1) => Self::Int,
            (Self::Int | Self::Ivec2 | Self::Ivec3 | Self::Ivec4, 2) => Self::Ivec2,
            (Self::Int | Self::Ivec2 | Self::Ivec3 | Self::Ivec4, 3) => Self::Ivec3,
            (Self::Int | Self::Ivec2 | Self::Ivec3 | Self::Ivec4, 4) => Self::Ivec4,
            (Self::Uint | Self::Uvec2 | Self::Uvec3 | Self::Uvec4, 1) => Self::Uint,
            (Self::Uint | Self::Uvec2 | Self::Uvec3 | Self::Uvec4, 2) => Self::Uvec2,
            (Self::Uint | Self::Uvec2 | Self::Uvec3 | Self::Uvec4, 3) => Self::Uvec3,
            (Self::Uint | Self::Uvec2 | Self::Uvec3 | Self::Uvec4, 4) => Self::Uvec4,
            (Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4, 1) => Self::Bool,
            (Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4, 2) => Self::Bvec2,
            (Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4, 3) => Self::Bvec3,
            (Self::Bool | Self::Bvec2 | Self::Bvec3 | Self::Bvec4, 4) => Self::Bvec4,
            _ => Self::Unknown,
        }
    }

    pub fn location_slots(self) -> u32 {
        match self {
            Self::Mat2 | Self::Mat2x3 | Self::Mat2x4 => 2,
            Self::Mat3 | Self::Mat3x2 | Self::Mat3x4 => 3,
            Self::Mat4 | Self::Mat4x2 | Self::Mat4x3 => 4,
            _ => 1,
        }
    }
}

/// Strip `// ...` and `/* ... */` comments (preserving newlines) and `precision ...;` statements.
pub fn strip_comments_and_precision(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut no_comments = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    no_comments.push('\n');
                }
                i += 1;
            }
            if i + 1 < bytes.len() {
                i += 2;
            }
            no_comments.push(' ');
            continue;
        }
        no_comments.push(bytes[i] as char);
        i += 1;
    }

    // Strip `precision highp/mediump/lowp <type>;` lines/statements
    let mut out = String::with_capacity(no_comments.len());
    for line in no_comments.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("precision ") && trimmed.ends_with(';') {
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokKind {
    Ident,
    Number,
    Op,
    Directive,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokKind,
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// Tokenize comment-stripped GLSL into tokens with exact byte spans.
pub fn tokenize(src: &str) -> Vec<Token> {
    let bytes = src.as_bytes();
    let mut toks = Vec::with_capacity(src.len() / 4);
    let mut i = 0;
    let mut at_line_start = true;

    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' {
            at_line_start = true;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'#' && at_line_start {
            let start = i;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            toks.push(Token {
                kind: TokKind::Directive,
                text: src[start..i].to_string(),
                start,
                end: i,
            });
            at_line_start = false;
            continue;
        }
        at_line_start = false;

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Token {
                kind: TokKind::Ident,
                text: src[start..i].to_string(),
                start,
                end: i,
            });
            continue;
        }

        if b.is_ascii_digit()
            || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit())
        {
            let start = i;
            if b == b'0' && i + 1 < bytes.len() && matches!(bytes[i + 1], b'x' | b'X') {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
            } else {
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i < bytes.len() && bytes[i] == b'.' {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            while i < bytes.len() && matches!(bytes[i], b'f' | b'F' | b'u' | b'U' | b'l' | b'L') {
                i += 1;
            }
            toks.push(Token {
                kind: TokKind::Number,
                text: src[start..i].to_string(),
                start,
                end: i,
            });
            continue;
        }

        // Multi-char operators
        let start = i;
        if i + 2 < bytes.len() {
            let s3 = &src[i..i + 3];
            if matches!(s3, "<<=" | ">>=") {
                i += 3;
                toks.push(Token {
                    kind: TokKind::Op,
                    text: s3.to_string(),
                    start,
                    end: i,
                });
                continue;
            }
        }
        if i + 1 < bytes.len() {
            let s2 = &src[i..i + 2];
            if matches!(
                s2,
                "==" | "!="
                    | "<="
                    | ">="
                    | "&&"
                    | "||"
                    | "^^"
                    | "+="
                    | "-="
                    | "*="
                    | "/="
                    | "%="
                    | "&="
                    | "|="
                    | "^="
                    | "++"
                    | "--"
                    | "<<"
                    | ">>"
            ) {
                i += 2;
                toks.push(Token {
                    kind: TokKind::Op,
                    text: s2.to_string(),
                    start,
                    end: i,
                });
                continue;
            }
        }
        i += 1;
        toks.push(Token {
            kind: TokKind::Op,
            text: src[start..i].to_string(),
            start,
            end: i,
        });
    }

    toks
}

/// A parsed top-level variable declaration (uniform, in, out, or global).
#[derive(Debug, Clone)]
pub struct VarDeclInfo {
    pub storage: Option<String>, // "uniform", "in", "out", "attribute", "varying", "const"
    pub interpolation: Option<String>, // "flat", "smooth", "noperspective"
    pub glsl_type: String,
    pub name: String,
    pub array_suffix: String,
    pub init_expr: Option<String>,
}

/// Structural breakdown of a preprocessed GLSL stage.
#[derive(Debug, Clone)]
pub struct ParsedStage {
    pub directives: Vec<String>,
    pub uniforms: Vec<VarDeclInfo>,
    pub inputs: Vec<VarDeclInfo>,
    pub outputs: Vec<VarDeclInfo>,
    pub body: String,
    pub main_init_stmts: Vec<String>,
    pub uses_frag_color: bool,
    pub has_custom_frag_out: bool,
    pub uses_viewport_index: bool,
}

fn is_precision_qual(s: &str) -> bool {
    matches!(s, "highp" | "mediump" | "lowp")
}

fn is_interp_qual(s: &str) -> bool {
    matches!(s, "flat" | "smooth" | "noperspective" | "centroid" | "sample")
}

fn is_type_name(s: &str) -> bool {
    GlslType::from_name(s) != GlslType::Unknown
}

/// Convert legacy GLSL identifiers (`texture2D`, `texture2DLod`, etc.) and strip `precision` qualifiers.
pub fn rewrite_legacy_identifiers(src: &str, stage: ShaderStage) -> String {
    let toks = tokenize(src);
    let mut edits: Vec<(usize, usize, String)> = Vec::new();

    for (idx, tok) in toks.iter().enumerate() {
        if tok.kind != TokKind::Ident {
            continue;
        }
        let next_is_lparen = toks
            .get(idx + 1)
            .map(|t| t.text == "(")
            .unwrap_or(false);
        let prev_is_dot = idx > 0 && toks[idx - 1].text == ".";
        if prev_is_dot {
            continue;
        }

        if next_is_lparen {
            let repl = match tok.text.as_str() {
                "texture2D" | "textureCube" | "texture3D" | "texture1D" => Some("texture"),
                "texture2DLod" | "textureCubeLod" | "texture3DLod" => Some("textureLod"),
                "texture2DProj" => Some("textureProj"),
                "texture2DProjLod" => Some("textureProjLod"),
                "texture2DGrad" | "texture2DGradEXT" => Some("textureGrad"),
                "shadow2D" => Some("texture"),
                _ => None,
            };
            if let Some(r) = repl {
                edits.push((tok.start, tok.end, r.to_string()));
                continue;
            }
        }

        // Convert `gl_FragData[0]` in fragment shaders
        if stage == ShaderStage::Fragment && tok.text == "gl_FragData" {
            if toks.get(idx + 1).map(|t| t.text.as_str()) == Some("[")
                && toks.get(idx + 2).map(|t| t.text.as_str()) == Some("0")
                && toks.get(idx + 3).map(|t| t.text.as_str()) == Some("]")
            {
                edits.push((tok.start, toks[idx + 3].end, "_wpe_fragColor".to_string()));
                continue;
            }
        }

        // Rename GLSL 4.00+ reserved keyword `sample` when used as an identifier (not qualifier)
        if tok.text == "sample" {
            let next_word = toks.get(idx + 1).map(|t| t.text.as_str());
            let is_interp_qualifier = matches!(
                next_word,
                Some("in" | "out" | "varying" | "attribute" | "flat" | "smooth" | "noperspective")
            );
            if !is_interp_qualifier {
                edits.push((tok.start, tok.end, "_wpe_sample".to_string()));
                continue;
            }
        }
    }

    apply_edits(src, edits)
}

/// Apply non-overlapping byte-span edits to `src`.
pub fn apply_edits(src: &str, mut edits: Vec<(usize, usize, String)>) -> String {
    if edits.is_empty() {
        return src.to_string();
    }
    edits.sort_by_key(|e| (e.0, e.1));
    let mut out = String::with_capacity(src.len() + 64);
    let mut cursor = 0usize;
    for (start, end, repl) in edits {
        if start < cursor || start > end || end > src.len() {
            continue;
        }
        out.push_str(&src[cursor..start]);
        out.push_str(&repl);
        cursor = end;
    }
    out.push_str(&src[cursor..]);
    out
}

/// Parse top-level declarations, hoist uniforms & interface variables, and move non-constant
/// global variable initializers (referencing uniforms/inputs) into `main()`.
pub fn hoist_and_structure_stage(src: &str, stage: ShaderStage) -> ParsedStage {
    let toks = tokenize(src);
    let n = toks.len();

    let mut directives = Vec::new();
    let mut uniforms: Vec<VarDeclInfo> = Vec::new();
    let mut uniform_names: AHashSet<String> = AHashSet::new();
    let mut inputs: Vec<VarDeclInfo> = Vec::new();
    let mut input_names: AHashSet<String> = AHashSet::new();
    let mut outputs: Vec<VarDeclInfo> = Vec::new();
    let mut output_names: AHashSet<String> = AHashSet::new();

    // Track non-const identifiers so we can hoist non-constant global initializers.
    let mut non_const_idents: AHashSet<String> = AHashSet::new();
    let mut main_init_stmts: Vec<String> = Vec::new();
    let mut body_parts: Vec<String> = Vec::new();

    let mut uses_frag_color = false;
    let mut uses_viewport_index = false;
    for tok in &toks {
        if tok.kind == TokKind::Ident {
            if tok.text == "gl_FragColor" || tok.text == "_wpe_fragColor" {
                uses_frag_color = true;
            } else if tok.text == "gl_ViewportIndex" {
                uses_viewport_index = true;
            }
        }
    }

    // First pass: collect all uniform & input names so transitive const checks work even if
    // a global `const` appears BEFORE a `uniform` declaration!
    {
        let mut i = 0;
        let mut brace_depth = 0i32;
        while i < n {
            if toks[i].text == "{" {
                brace_depth += 1;
                i += 1;
                continue;
            }
            if toks[i].text == "}" {
                brace_depth -= 1;
                i += 1;
                continue;
            }
            if brace_depth == 0
                && toks[i].kind == TokKind::Ident
                && matches!(
                    toks[i].text.as_str(),
                    "uniform" | "attribute" | "varying" | "in" | "out"
                )
            {
                let stmt_end = find_top_level_semi(&toks, i);
                if let Some(end_idx) = stmt_end {
                    let decls = parse_var_decl_list(src, &toks[i..=end_idx]);
                    for d in decls {
                        non_const_idents.insert(d.name);
                    }
                    i = end_idx + 1;
                    continue;
                }
            }
            i += 1;
        }
    }

    // Second pass: partition top-level items.
    let mut i = 0usize;
    while i < n {
        if toks[i].kind == TokKind::Directive {
            // Keep #define / #undef / #extension directives in directives list or inline
            // Wait: if a #define is inside/between functions, or redefines a macro, keeping it
            // at the top BEFORE uniforms ensures macros like SHADOW_ATLAS_SAMPLER and BONECOUNT
            // are visible everywhere, UNLESS it's an `#undef` following a `#define` in body!
            // Actually keeping directives in `directives` preserves their relative order at the top!
            directives.push(toks[i].text.clone());
            i += 1;
            continue;
        }

        // Find the end of this top-level item (either `;` or matching `{ ... }` block).
        let item_start = i;
        let mut brace_depth = 0i32;
        let mut paren_depth = 0i32;
        let mut has_brace_block = false;
        let mut j = i;
        while j < n {
            let t = toks[j].text.as_str();
            if t == "(" {
                paren_depth += 1;
            } else if t == ")" {
                paren_depth -= 1;
            } else if t == "{" {
                brace_depth += 1;
                has_brace_block = true;
            } else if t == "}" {
                brace_depth -= 1;
                if brace_depth == 0 {
                    // Check if followed by `;` (e.g. `struct Foo { ... };` or `uniform Block { ... } b;`)
                    let mut k = j + 1;
                    while k < n && toks[k].text != ";" && toks[k].text != "{" && toks[k].kind != TokKind::Directive {
                        // struct Foo { ... } varName;
                        if toks[k].kind == TokKind::Ident
                            && matches!(
                                toks[k].text.as_str(),
                                "void" | "float" | "vec2" | "vec3" | "vec4" | "int" | "uint"
                                    | "bool" | "mat2" | "mat3" | "mat4" | "uniform" | "in" | "out"
                                    | "attribute" | "varying" | "const" | "struct"
                            )
                        {
                            break;
                        }
                        k += 1;
                    }
                    if k < n && toks[k].text == ";" {
                        j = k;
                    }
                    break;
                }
            } else if t == ";" && brace_depth == 0 && paren_depth == 0 {
                break;
            }
            j += 1;
        }
        let item_end = j.min(n - 1);
        let item_toks = &toks[item_start..=item_end];
        let raw_text = &src[toks[item_start].start..toks[item_end].end];

        if !has_brace_block && toks[item_end].text == ";" {
            // Check if it's a variable declaration (not a function prototype like `vec3 foo(vec3);`)
            if !is_function_prototype(item_toks) {
                let decls = parse_var_decl_list(src, item_toks);
                if !decls.is_empty() {
                    let storage = decls[0].storage.as_deref();
                    match storage {
                        Some("uniform") => {
                            for d in decls {
                                if uniform_names.insert(d.name.clone()) {
                                    uniforms.push(d);
                                }
                            }
                            i = item_end + 1;
                            continue;
                        }
                        Some("attribute") => {
                            for mut d in decls {
                                if d.name.starts_with("gl_") {
                                    continue;
                                }
                                d.storage = Some("in".to_string());
                                if input_names.insert(d.name.clone()) {
                                    inputs.push(d);
                                }
                            }
                            i = item_end + 1;
                            continue;
                        }
                        Some("varying") => {
                            if stage == ShaderStage::Vertex {
                                for mut d in decls {
                                    if d.name.starts_with("gl_") {
                                        continue;
                                    }
                                    d.storage = Some("out".to_string());
                                    if output_names.insert(d.name.clone()) {
                                        outputs.push(d);
                                    }
                                }
                            } else {
                                for mut d in decls {
                                    if d.name.starts_with("gl_") {
                                        continue;
                                    }
                                    d.storage = Some("in".to_string());
                                    if input_names.insert(d.name.clone()) {
                                        inputs.push(d);
                                    }
                                }
                            }
                            i = item_end + 1;
                            continue;
                        }
                        Some("in") => {
                            for d in decls {
                                if d.name.starts_with("gl_") {
                                    continue;
                                }
                                if input_names.insert(d.name.clone()) {
                                    inputs.push(d);
                                }
                            }
                            i = item_end + 1;
                            continue;
                        }
                        Some("out") => {
                            for d in decls {
                                if d.name.starts_with("gl_") {
                                    continue;
                                }
                                if output_names.insert(d.name.clone()) {
                                    outputs.push(d);
                                }
                            }
                            i = item_end + 1;
                            continue;
                        }
                        _ => {
                            // Global variable (with or without `const`).
                            // Check if any initializer references a non-constant identifier
                            // or runtime function call (e.g. `const float FEATHER = u_Feather * 0.5;`).
                            let mut any_non_const = false;
                            for d in &decls {
                                if let Some(ref init) = d.init_expr {
                                    if expr_is_non_constant(init, &non_const_idents) {
                                        any_non_const = true;
                                        break;
                                    }
                                }
                            }
                            if any_non_const {
                                for d in &decls {
                                    non_const_idents.insert(d.name.clone());
                                    body_parts.push(format!(
                                        "{} {}{};\n",
                                        d.glsl_type, d.name, d.array_suffix
                                    ));
                                    if let Some(ref init) = d.init_expr {
                                        main_init_stmts.push(format!("{} = {};", d.name, init));
                                    }
                                }
                                i = item_end + 1;
                                continue;
                            } else {
                                // Still record non-const globals (without `const`) as non-const
                                // for subsequent globals!
                                if storage != Some("const") {
                                    for d in &decls {
                                        non_const_idents.insert(d.name.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        body_parts.push(raw_text.to_string());
        body_parts.push("\n".to_string());
        i = item_end + 1;
    }

    let has_custom_frag_out = stage == ShaderStage::Fragment && !outputs.is_empty();

    ParsedStage {
        directives,
        uniforms,
        inputs,
        outputs,
        body: body_parts.concat(),
        main_init_stmts,
        uses_frag_color,
        has_custom_frag_out,
        uses_viewport_index,
    }
}

fn find_top_level_semi(toks: &[Token], start: usize) -> Option<usize> {
    let mut paren = 0i32;
    let mut brace = 0i32;
    for (idx, t) in toks.iter().enumerate().skip(start) {
        match t.text.as_str() {
            "(" => paren += 1,
            ")" => paren -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            ";" if paren == 0 && brace == 0 => return Some(idx),
            _ => {}
        }
    }
    None
}

fn is_function_prototype(toks: &[Token]) -> bool {
    // e.g. `vec3 foo(vec3 a);` has `(` before any `=` or `;` and is not `layout(...)`
    let mut i = 0;
    // skip layout(...)
    if toks.get(i).map(|t| t.text.as_str()) == Some("layout") {
        i += 1;
        if toks.get(i).map(|t| t.text.as_str()) == Some("(") {
            let mut depth = 0;
            while i < toks.len() {
                if toks[i].text == "(" {
                    depth += 1;
                } else if toks[i].text == ")" {
                    depth -= 1;
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        }
    }
    while i < toks.len() {
        if toks[i].text == "=" || toks[i].text == "[" {
            return false;
        }
        if toks[i].text == "(" {
            return true;
        }
        i += 1;
    }
    false
}

fn parse_var_decl_list(src: &str, toks: &[Token]) -> Vec<VarDeclInfo> {
    if toks.len() < 3 {
        return Vec::new();
    }
    let mut i = 0;
    // Skip leading `layout(...)` if present (preserve raw_stmt for complex layout decls? Actually handle it)
    let mut has_layout = false;
    if toks.get(i).map(|t| t.text.as_str()) == Some("layout") {
        has_layout = true;
        i += 1;
        if toks.get(i).map(|t| t.text.as_str()) == Some("(") {
            let mut depth = 0;
            while i < toks.len() {
                if toks[i].text == "(" {
                    depth += 1;
                } else if toks[i].text == ")" {
                    depth -= 1;
                    if depth == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        }
    }
    // If `layout(...) in;` (geometry/tessellation or fragment origin_upper_left), skip
    if has_layout && toks.len() <= i + 2 {
        return Vec::new();
    }

    let mut storage: Option<String> = None;
    let mut interpolation: Option<String> = None;

    while i < toks.len() {
        let w = toks[i].text.as_str();
        if matches!(
            w,
            "uniform" | "attribute" | "varying" | "in" | "out" | "const"
        ) {
            storage = Some(w.to_string());
            i += 1;
        } else if is_interp_qual(w) {
            interpolation = Some(w.to_string());
            i += 1;
        } else if is_precision_qual(w) || matches!(w, "invariant" | "precise" | "readonly" | "writeonly" | "coherent" | "volatile" | "restrict") {
            i += 1;
        } else {
            break;
        }
    }

    if i >= toks.len() || toks[i].kind != TokKind::Ident {
        return Vec::new();
    }
    // Must be a type name (built-in or struct name, not a keyword like `return`/`struct`)
    let glsl_type = toks[i].text.clone();
    if matches!(
        glsl_type.as_str(),
        "struct" | "return" | "if" | "for" | "while" | "do" | "switch" | "discard" | "break" | "continue"
    ) {
        return Vec::new();
    }
    i += 1;

    // Handle optional type-attached array suffix like `float[4] arr;`
    let mut type_array_suffix = String::new();
    if i < toks.len() && toks[i].text == "[" {
        let arr_start = toks[i].start;
        let mut depth = 0;
        while i < toks.len() {
            if toks[i].text == "[" {
                depth += 1;
            } else if toks[i].text == "]" {
                depth -= 1;
                if depth == 0 {
                    type_array_suffix = src[arr_start..toks[i].end].to_string();
                    i += 1;
                    break;
                }
            }
            i += 1;
        }
    }

    let mut out = Vec::new();

    while i < toks.len() {
        if toks[i].text == ";" {
            break;
        }
        if toks[i].kind != TokKind::Ident {
            return Vec::new();
        }
        let name = toks[i].text.clone();
        i += 1;

        let mut array_suffix = type_array_suffix.clone();
        while i < toks.len() && toks[i].text == "[" {
            let arr_start = toks[i].start;
            let mut depth = 0;
            while i < toks.len() {
                if toks[i].text == "[" {
                    depth += 1;
                } else if toks[i].text == "]" {
                    depth -= 1;
                    if depth == 0 {
                        array_suffix.push_str(&src[arr_start..toks[i].end]);
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        }

        let mut init_expr = None;
        if i < toks.len() && toks[i].text == "=" {
            i += 1;
            if i < toks.len() {
                let expr_start = toks[i].start;
                let mut paren = 0i32;
                let mut bracket = 0i32;
                let mut brace = 0i32;
                let mut expr_end = toks[i].end;
                while i < toks.len() {
                    let t = toks[i].text.as_str();
                    if paren == 0 && bracket == 0 && brace == 0 && (t == "," || t == ";") {
                        break;
                    }
                    match t {
                        "(" => paren += 1,
                        ")" => paren -= 1,
                        "[" => bracket += 1,
                        "]" => bracket -= 1,
                        "{" => brace += 1,
                        "}" => brace -= 1,
                        _ => {}
                    }
                    expr_end = toks[i].end;
                    i += 1;
                }
                init_expr = Some(src[expr_start..expr_end].trim().to_string());
            }
        }

        out.push(VarDeclInfo {
            storage: storage.clone(),
            interpolation: interpolation.clone(),
            glsl_type: glsl_type.clone(),
            name,
            array_suffix,
            init_expr,
        });

        if i < toks.len() && toks[i].text == "," {
            i += 1;
        } else {
            break;
        }
    }

    out
}

fn expr_is_non_constant(expr: &str, non_const_idents: &AHashSet<String>) -> bool {
    let toks = tokenize(expr);
    for (idx, tok) in toks.iter().enumerate() {
        if tok.kind != TokKind::Ident {
            continue;
        }
        let prev_is_dot = idx > 0 && toks[idx - 1].text == ".";
        if prev_is_dot {
            continue;
        }
        if non_const_idents.contains(&tok.text) {
            return true;
        }
        if matches!(
            tok.text.as_str(),
            "texSample2D"
                | "texSample2DLod"
                | "texSample3D"
                | "texture"
                | "textureLod"
                | "texelFetch"
                | "dFdx"
                | "dFdy"
                | "ddx"
                | "ddy"
                | "gl_FragCoord"
        ) {
            return true;
        }
    }
    false
}

/// Detect which fragment `in` variables are assigned to anywhere in `body`.
pub fn find_written_variables(body: &str, candidates: &AHashSet<String>) -> AHashSet<String> {
    let mut written = AHashSet::new();
    if candidates.is_empty() {
        return written;
    }
    let toks = tokenize(body);
    let n = toks.len();
    for i in 0..n {
        if toks[i].kind != TokKind::Ident || !candidates.contains(&toks[i].text) {
            continue;
        }
        // Ignore member names (`.v_TexCoord`)
        if i > 0 && toks[i - 1].text == "." {
            continue;
        }
        // Prefix `++v` or `--v`
        if i > 0 && matches!(toks[i - 1].text.as_str(), "++" | "--") {
            written.insert(toks[i].text.clone());
            continue;
        }
        // Walk optional swizzle / index chain: `v.xy`, `v[0].x`
        let mut j = i + 1;
        while j < n {
            if toks[j].text == "." && j + 1 < n && toks[j + 1].kind == TokKind::Ident {
                j += 2;
            } else if toks[j].text == "[" {
                let mut depth = 0;
                while j < n {
                    if toks[j].text == "[" {
                        depth += 1;
                    } else if toks[j].text == "]" {
                        depth -= 1;
                        if depth == 0 {
                            j += 1;
                            break;
                        }
                    }
                    j += 1;
                }
            } else {
                break;
            }
        }
        if j < n {
            if matches!(
                toks[j].text.as_str(),
                "=" | "+=" | "-=" | "*=" | "/=" | "%=" | "&=" | "|=" | "^=" | "<<=" | ">>=" | "++" | "--"
            ) {
                written.insert(toks[i].text.clone());
            }
        }
    }
    written
}

/// Insert `stmts` right after the opening `{` of `void main()`.
pub fn inject_at_main_start(body: &str, stmts: &[String]) -> String {
    if stmts.is_empty() {
        return body.to_string();
    }
    let toks = tokenize(body);
    for i in 0..toks.len() {
        if toks[i].kind == TokKind::Ident && toks[i].text == "main" {
            // Confirm `void main ( ... ) {`
            if i > 0 && toks[i - 1].text == "void" {
                let mut j = i + 1;
                if toks.get(j).map(|t| t.text.as_str()) == Some("(") {
                    let mut p = 0;
                    while j < toks.len() {
                        if toks[j].text == "(" {
                            p += 1;
                        } else if toks[j].text == ")" {
                            p -= 1;
                            if p == 0 {
                                j += 1;
                                break;
                            }
                        }
                        j += 1;
                    }
                    if let Some(brace) = toks.get(j) {
                        if brace.text == "{" {
                            let insert_pos = brace.end;
                            let mut injected = String::from("\n");
                            for s in stmts {
                                injected.push_str("    ");
                                injected.push_str(s);
                                injected.push('\n');
                            }
                            let mut out = String::with_capacity(body.len() + injected.len());
                            out.push_str(&body[..insert_pos]);
                            out.push_str(&injected);
                            out.push_str(&body[insert_pos..]);
                            return out;
                        }
                    }
                }
            }
        }
    }
    body.to_string()
}

/// Insert `stmts` before every `return;` and right before the closing `}` of `void main()`.
pub fn inject_at_main_exit(body: &str, stmts: &[String]) -> String {
    if stmts.is_empty() {
        return body.to_string();
    }
    let toks = tokenize(body);
    for i in 0..toks.len() {
        if toks[i].kind == TokKind::Ident && toks[i].text == "main" && i > 0 && toks[i - 1].text == "void" {
            let mut j = i + 1;
            if toks.get(j).map(|t| t.text.as_str()) == Some("(") {
                let mut p = 0;
                while j < toks.len() {
                    if toks[j].text == "(" {
                        p += 1;
                    } else if toks[j].text == ")" {
                        p -= 1;
                        if p == 0 {
                            j += 1;
                            break;
                        }
                    }
                    j += 1;
                }
                if toks.get(j).map(|t| t.text.as_str()) == Some("{") {
                    let mut depth = 0i32;
                    let mut edits: Vec<(usize, usize, String)> = Vec::new();
                    let exit_block = stmts.join(" ");
                    let mut k = j;
                    while k < toks.len() {
                        if toks[k].text == "{" {
                            depth += 1;
                        } else if toks[k].text == "}" {
                            depth -= 1;
                            if depth == 0 {
                                edits.push((
                                    toks[k].start,
                                    toks[k].start,
                                    format!("\n    {exit_block}\n"),
                                ));
                                break;
                            }
                        } else if toks[k].kind == TokKind::Ident && toks[k].text == "return" {
                            // Replace `return;` with `{ exit_block return; }` so `if (c) return;` stays valid!
                            if toks.get(k + 1).map(|t| t.text.as_str()) == Some(";") {
                                edits.push((
                                    toks[k].start,
                                    toks[k + 1].end,
                                    format!("{{ {exit_block} return; }}"),
                                ));
                            }
                        }
                        k += 1;
                    }
                    return apply_edits(body, edits);
                }
            }
        }
    }
    body.to_string()
}

// ============================================================================
// Type-Aware HLSL -> GLSL Expression Coercion Pass
// ============================================================================

/// Variable type in symbol table, including whether it is an array (`vec2 v[13]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VarType {
    pub ty: GlslType,
    pub is_array: bool,
}

impl VarType {
    pub fn scalar(ty: GlslType) -> Self {
        Self {
            ty,
            is_array: false,
        }
    }
}

#[derive(Debug, Clone)]
struct FuncSig {
    ret: GlslType,
    params: Vec<GlslType>,
}

/// Run type-aware HLSL->GLSL coercion fixes across all function bodies in `src`.
/// `global_types` must map all declared uniforms, ins, outs, and global variables to their `VarType`.
pub fn fix_hlsl_type_mismatches(
    src: &str,
    global_types: &AHashMap<String, VarType>,
) -> String {
    // Run up to 2 passes so nested coercions (e.g. inside binary expr inside call arg) settle cleanly.
    let mut current = src.to_string();
    for _ in 0..2 {
        let next = run_typefix_pass(&current, global_types);
        if next == current {
            break;
        }
        current = next;
    }
    current
}

fn run_typefix_pass(src: &str, global_types: &AHashMap<String, VarType>) -> String {
    let toks = tokenize(src);
    let mut funcs: AHashMap<String, Vec<FuncSig>> = AHashMap::new();
    let mut all_globals = global_types.clone();

    // Pre-register known WE helper functions and global built-ins.
    all_globals.insert("gl_Position".to_string(), VarType::scalar(GlslType::Vec4));
    all_globals.insert("gl_FragCoord".to_string(), VarType::scalar(GlslType::Vec4));
    all_globals.insert("gl_FragColor".to_string(), VarType::scalar(GlslType::Vec4));
    all_globals.insert(
        "_wpe_fragColor".to_string(),
        VarType::scalar(GlslType::Vec4),
    );
    all_globals.insert(
        "gl_PointCoord".to_string(),
        VarType::scalar(GlslType::Vec2),
    );
    all_globals.insert(
        "gl_PointSize".to_string(),
        VarType::scalar(GlslType::Float),
    );
    all_globals.insert("gl_VertexID".to_string(), VarType::scalar(GlslType::Int));
    all_globals.insert("gl_InstanceID".to_string(), VarType::scalar(GlslType::Int));
    all_globals.insert(
        "gl_ViewportIndex".to_string(),
        VarType::scalar(GlslType::Int),
    );
    all_globals.insert(
        "gl_FrontFacing".to_string(),
        VarType::scalar(GlslType::Bool),
    );

    // Collect top-level global variable types and function signatures from `src`.
    collect_top_level_decls(&toks, &mut all_globals, &mut funcs);

    let mut fixer = TypeFixer {
        src,
        toks: &toks,
        funcs: &funcs,
        scopes: vec![all_globals],
        current_ret_type: GlslType::Void,
        edits: Vec::new(),
    };

    fixer.process_top_level();
    apply_edits(src, fixer.edits)
}

fn collect_top_level_decls(
    toks: &[Token],
    globals: &mut AHashMap<String, VarType>,
    funcs: &mut AHashMap<String, Vec<FuncSig>>,
) {
    let n = toks.len();
    let mut i = 0;
    while i < n {
        if toks[i].kind == TokKind::Directive {
            i += 1;
            continue;
        }
        // Skip qualifiers
        let mut j = i;
        while j < n
            && (matches!(
                toks[j].text.as_str(),
                "const" | "uniform" | "in" | "out" | "inout" | "flat" | "smooth"
                    | "noperspective" | "highp" | "mediump" | "lowp" | "invariant"
            ) || toks[j].text == "layout")
        {
            if toks[j].text == "layout" && toks.get(j + 1).map(|t| t.text.as_str()) == Some("(") {
                j += 1;
                let mut d = 0;
                while j < n {
                    if toks[j].text == "(" {
                        d += 1;
                    } else if toks[j].text == ")" {
                        d -= 1;
                        if d == 0 {
                            j += 1;
                            break;
                        }
                    }
                    j += 1;
                }
            } else {
                j += 1;
            }
        }

        if j + 2 < n && toks[j].kind == TokKind::Ident {
            let ty = GlslType::from_name(&toks[j].text);
            // Handle `float[4] name` or `float name[4]`
            let mut k = j + 1;
            let mut type_is_arr = false;
            if k < n && toks[k].text == "[" {
                type_is_arr = true;
                k = find_matching_bracket(toks, k) + 1;
            }
            if k < n && toks[k].kind == TokKind::Ident {
                let name = &toks[k].text;
                if k + 1 < n && toks[k + 1].text == "(" {
                    // Function definition or prototype
                    let (params, after_paren) = parse_func_params(toks, k + 1);
                    funcs.entry(name.clone()).or_default().push(FuncSig {
                        ret: ty,
                        params: params.into_iter().map(|(_, pt)| pt.ty).collect(),
                    });
                    i = skip_after_func_header(toks, after_paren);
                    continue;
                } else if ty != GlslType::Unknown {
                    // Global variable(s)
                    let mut m = k;
                    while m < n && toks[m].text != ";" && toks[m].text != "{" {
                        if toks[m].kind == TokKind::Ident {
                            let vname = toks[m].text.clone();
                            let var_is_arr =
                                type_is_arr || toks.get(m + 1).map(|t| t.text.as_str()) == Some("[");
                            globals.insert(
                                vname,
                                VarType {
                                    ty,
                                    is_array: var_is_arr,
                                },
                            );
                        }
                        let mut p = 0;
                        let mut b = 0;
                        let mut br = 0;
                        m += 1;
                        while m < n {
                            let t = toks[m].text.as_str();
                            if p == 0 && b == 0 && br == 0 && (t == "," || t == ";") {
                                break;
                            }
                            match t {
                                "(" => p += 1,
                                ")" => p -= 1,
                                "[" => b += 1,
                                "]" => b -= 1,
                                "{" => br += 1,
                                "}" => br -= 1,
                                _ => {}
                            }
                            m += 1;
                        }
                        if m < n && toks[m].text == "," {
                            m += 1;
                        }
                    }
                    i = (m + 1).min(n);
                    continue;
                }
            }
        }

        if toks[i].text == "{" {
            let mut d = 0;
            while i < n {
                if toks[i].text == "{" {
                    d += 1;
                } else if toks[i].text == "}" {
                    d -= 1;
                    if d == 0 {
                        i += 1;
                        break;
                    }
                }
                i += 1;
            }
        } else {
            i += 1;
        }
    }
}

fn parse_func_params(toks: &[Token], lparen_idx: usize) -> (Vec<(String, VarType)>, usize) {
    let mut params = Vec::new();
    let n = toks.len();
    let mut i = lparen_idx + 1;
    let mut depth = 1i32;

    let mut cur_param_start = i;
    while i < n && depth > 0 {
        if toks[i].text == "(" {
            depth += 1;
        } else if toks[i].text == ")" {
            depth -= 1;
            if depth == 0 {
                if i > cur_param_start {
                    if let Some(p) = parse_single_param(&toks[cur_param_start..i]) {
                        params.push(p);
                    }
                }
                return (params, i + 1);
            }
        } else if toks[i].text == "," && depth == 1 {
            if i > cur_param_start {
                if let Some(p) = parse_single_param(&toks[cur_param_start..i]) {
                    params.push(p);
                }
            }
            cur_param_start = i + 1;
        }
        i += 1;
    }
    (params, i)
}

fn parse_single_param(slice: &[Token]) -> Option<(String, VarType)> {
    // Handle `DECLARE_SAMPLER2D_PARAMETER(foo)`
    if slice.len() >= 4 && slice[0].text == "DECLARE_SAMPLER2D_PARAMETER" && slice[1].text == "(" {
        return Some((slice[2].text.clone(), VarType::scalar(GlslType::Sampler)));
    }
    let mut i = 0;
    while i < slice.len()
        && matches!(
            slice[i].text.as_str(),
            "in" | "out" | "inout" | "const" | "highp" | "mediump" | "lowp"
        )
    {
        i += 1;
    }
    if i >= slice.len() || slice[i].kind != TokKind::Ident {
        return None;
    }
    if slice[i].text == "void" && i + 1 == slice.len() {
        return None;
    }
    let ty = GlslType::from_name(&slice[i].text);
    i += 1;
    let mut is_array = false;
    // Skip optional `[N]` on type
    if i < slice.len() && slice[i].text == "[" {
        is_array = true;
        while i < slice.len() && slice[i].text != "]" {
            i += 1;
        }
        if i < slice.len() {
            i += 1;
        }
    }
    let name = if i < slice.len() && slice[i].kind == TokKind::Ident {
        let nm = slice[i].text.clone();
        if slice.get(i + 1).map(|t| t.text.as_str()) == Some("[") {
            is_array = true;
        }
        nm
    } else {
        String::new()
    };
    Some((name, VarType { ty, is_array }))
}

fn skip_after_func_header(toks: &[Token], mut idx: usize) -> usize {
    let n = toks.len();
    if idx < n && toks[idx].text == ";" {
        return idx + 1;
    }
    if idx < n && toks[idx].text == "{" {
        let mut d = 0;
        while idx < n {
            if toks[idx].text == "{" {
                d += 1;
            } else if toks[idx].text == "}" {
                d -= 1;
                if d == 0 {
                    return idx + 1;
                }
            }
            idx += 1;
        }
    }
    idx
}

struct TypeFixer<'a> {
    src: &'a str,
    toks: &'a [Token],
    funcs: &'a AHashMap<String, Vec<FuncSig>>,
    scopes: Vec<AHashMap<String, VarType>>,
    current_ret_type: GlslType,
    edits: Vec<(usize, usize, String)>,
}

impl<'a> TypeFixer<'a> {
    fn lookup_var(&self, name: &str) -> VarType {
        for scope in self.scopes.iter().rev() {
            if let Some(&ty) = scope.get(name) {
                return ty;
            }
        }
        VarType::scalar(GlslType::Unknown)
    }

    fn declare_var(&mut self, name: String, ty: VarType) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, ty);
        }
    }

    fn process_top_level(&mut self) {
        let n = self.toks.len();
        let mut i = 0;
        while i < n {
            if self.toks[i].kind == TokKind::Directive {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < n
                && matches!(
                    self.toks[j].text.as_str(),
                    "const" | "uniform" | "in" | "out" | "flat" | "smooth" | "noperspective"
                        | "highp" | "mediump" | "lowp"
                )
            {
                j += 1;
            }
            if j + 2 < n
                && self.toks[j].kind == TokKind::Ident
                && self.toks[j + 1].kind == TokKind::Ident
                && self.toks[j + 2].text == "("
            {
                let ret_ty = GlslType::from_name(&self.toks[j].text);
                let (params, after_paren) = parse_func_params(self.toks, j + 2);
                if after_paren < n && self.toks[after_paren].text == "{" {
                    self.current_ret_type = ret_ty;
                    self.scopes.push(AHashMap::new());
                    for (pname, pty) in params {
                        if !pname.is_empty() {
                            self.declare_var(pname, pty);
                        }
                    }
                    let next_i = self.process_block(after_paren);
                    self.scopes.pop();
                    i = next_i;
                    continue;
                } else {
                    i = skip_after_func_header(self.toks, after_paren);
                    continue;
                }
            }
            i += 1;
        }
    }

    fn process_block(&mut self, lbrace: usize) -> usize {
        let n = self.toks.len();
        self.scopes.push(AHashMap::new());
        let mut i = lbrace + 1;
        while i < n && self.toks[i].text != "}" {
            i = self.process_stmt(i);
        }
        self.scopes.pop();
        (i + 1).min(n)
    }

    fn process_stmt(&mut self, start: usize) -> usize {
        let n = self.toks.len();
        if start >= n {
            return n;
        }
        let t = self.toks[start].text.as_str();
        if self.toks[start].kind == TokKind::Directive {
            return start + 1;
        }
        if t == ";" {
            return start + 1;
        }
        if t == "{" {
            return self.process_block(start);
        }

        // Control flow keywords
        match t {
            "if" | "while" => {
                if self.toks.get(start + 1).map(|x| x.text.as_str()) == Some("(") {
                    let close = find_matching_paren(self.toks, start + 1);
                    if close > start + 2 {
                        let (cond_ty, _) = self.analyze_expr(start + 2, close);
                        if cond_ty == GlslType::Float {
                            self.wrap_span(
                                self.toks[start + 2].start,
                                self.toks[close - 1].end,
                                "((",
                                ") != 0.0)",
                            );
                        } else if cond_ty == GlslType::Int {
                            self.wrap_span(
                                self.toks[start + 2].start,
                                self.toks[close - 1].end,
                                "((",
                                ") != 0)",
                            );
                        } else if cond_ty == GlslType::Uint {
                            self.wrap_span(
                                self.toks[start + 2].start,
                                self.toks[close - 1].end,
                                "((",
                                ") != 0u)",
                            );
                        }
                    }
                    let mut next = self.process_stmt((close + 1).min(n));
                    if t == "if" && next < n && self.toks[next].text == "else" {
                        next = self.process_stmt(next + 1);
                    }
                    return next;
                }
                return start + 1;
            }
            "for" => {
                if self.toks.get(start + 1).map(|x| x.text.as_str()) == Some("(") {
                    let close = find_matching_paren(self.toks, start + 1);
                    self.scopes.push(AHashMap::new());
                    // Split `for (init; cond; step)` by `;` at depth 0
                    let mut semis = Vec::new();
                    let mut p = 0;
                    for k in (start + 2)..close {
                        match self.toks[k].text.as_str() {
                            "(" => p += 1,
                            ")" => p -= 1,
                            ";" if p == 0 => semis.push(k),
                            _ => {}
                        }
                    }
                    if semis.len() == 2 {
                        let s0 = semis[0];
                        let s1 = semis[1];
                        if s0 > start + 2 {
                            self.process_simple_stmt_range(start + 2, s0);
                        }
                        if s1 > s0 + 1 {
                            let _ = self.analyze_expr(s0 + 1, s1);
                        }
                        if close > s1 + 1 {
                            let _ = self.analyze_expr(s1 + 1, close);
                        }
                    }
                    let next = self.process_stmt((close + 1).min(n));
                    self.scopes.pop();
                    return next;
                }
                return start + 1;
            }
            "do" => {
                let mut next = self.process_stmt(start + 1);
                if next < n && self.toks[next].text == "while" {
                    if self.toks.get(next + 1).map(|x| x.text.as_str()) == Some("(") {
                        let close = find_matching_paren(self.toks, next + 1);
                        if close > next + 2 {
                            let _ = self.analyze_expr(next + 2, close);
                        }
                        next = (close + 1).min(n);
                        if next < n && self.toks[next].text == ";" {
                            next += 1;
                        }
                    }
                }
                return next;
            }
            "switch" => {
                if self.toks.get(start + 1).map(|x| x.text.as_str()) == Some("(") {
                    let close = find_matching_paren(self.toks, start + 1);
                    if close > start + 2 {
                        let (ty, _) = self.analyze_expr(start + 2, close);
                        if ty == GlslType::Float {
                            self.wrap_span(
                                self.toks[start + 2].start,
                                self.toks[close - 1].end,
                                "int(",
                                ")",
                            );
                        }
                    }
                    return self.process_stmt((close + 1).min(n));
                }
                return start + 1;
            }
            "case" => {
                let mut k = start + 1;
                while k < n && self.toks[k].text != ":" {
                    k += 1;
                }
                return (k + 1).min(n);
            }
            "default" => {
                if self.toks.get(start + 1).map(|x| x.text.as_str()) == Some(":") {
                    return start + 2;
                }
                return start + 1;
            }
            "return" => {
                let semi = find_stmt_semi(self.toks, start + 1);
                if semi > start + 1 && self.current_ret_type != GlslType::Void {
                    let (expr_ty, _) = self.analyze_expr(start + 1, semi);
                    self.coerce_span(
                        self.toks[start + 1].start,
                        self.toks[semi - 1].end,
                        expr_ty,
                        self.current_ret_type,
                    );
                }
                return (semi + 1).min(n);
            }
            "break" | "continue" | "discard" => {
                let semi = find_stmt_semi(self.toks, start + 1);
                return (semi + 1).min(n);
            }
            _ => {}
        }

        // Normal declaration or expression statement ending at `;`
        let semi = find_stmt_semi(self.toks, start);
        if semi > start {
            self.process_simple_stmt_range(start, semi);
        }
        (semi + 1).min(n)
    }

    fn process_simple_stmt_range(&mut self, start: usize, end: usize) {
        if start >= end {
            return;
        }
        // Check if this is a local variable declaration: `[const] [precision] <Type> <ident> ...`
        let mut i = start;
        while i < end
            && (self.toks[i].text == "const" || is_precision_qual(&self.toks[i].text))
        {
            i += 1;
        }
        if i + 1 < end
            && self.toks[i].kind == TokKind::Ident
            && is_type_name(&self.toks[i].text)
        {
            let decl_ty = GlslType::from_name(&self.toks[i].text);
            let mut k = i + 1;
            let mut type_is_arr = false;
            if k < end && self.toks[k].text == "[" {
                type_is_arr = true;
                k = find_matching_bracket(self.toks, k) + 1;
            }
            if k < end && self.toks[k].kind == TokKind::Ident {
                i = k;
                // Parse comma-separated declarators: `a = expr1, b = expr2`
                while i < end {
                    if self.toks[i].kind != TokKind::Ident {
                        break;
                    }
                    let var_name = self.toks[i].text.clone();
                    i += 1;
                    // Optional array `[N]`
                    let mut is_array = type_is_arr;
                    while i < end && self.toks[i].text == "[" {
                        is_array = true;
                        let close = find_matching_bracket(self.toks, i);
                        i = (close + 1).min(end);
                    }
                    self.declare_var(
                        var_name,
                        VarType {
                            ty: decl_ty,
                            is_array,
                        },
                    );
                    if i < end && self.toks[i].text == "=" {
                        i += 1;
                        let init_start = i;
                        let mut p = 0;
                        let mut b = 0;
                        let mut br = 0;
                        while i < end {
                            let t = self.toks[i].text.as_str();
                            if p == 0 && b == 0 && br == 0 && t == "," {
                                break;
                            }
                            match t {
                                "(" => p += 1,
                                ")" => p -= 1,
                                "[" => b += 1,
                                "]" => b -= 1,
                                "{" => br += 1,
                                "}" => br -= 1,
                                _ => {}
                            }
                            i += 1;
                        }
                        if i > init_start && !is_array {
                            let (init_ty, _) = self.analyze_expr(init_start, i);
                            self.coerce_span(
                                self.toks[init_start].start,
                                self.toks[i - 1].end,
                                init_ty,
                                decl_ty,
                            );
                        }
                    }
                    if i < end && self.toks[i].text == "," {
                        i += 1;
                    } else {
                        break;
                    }
                }
                return;
            }
        }

        // Otherwise, it's an expression statement!
        let _ = self.analyze_expr(start, end);
    }

    /// Analyze expression in `toks[start..end]`, emitting coercion edits where needed,
    /// and return `(inferred_type, is_literal)`.
    fn analyze_expr(&mut self, start: usize, end: usize) -> (GlslType, bool) {
        if start >= end {
            return (GlslType::Unknown, false);
        }

        // Strip enclosing balanced parens `( expr )`
        if self.toks[start].text == "(" && find_matching_paren(self.toks, start) == end - 1 {
            return self.analyze_expr(start + 1, end - 1);
        }

        // 1. Comma operator (lowest precedence)
        if let Some(comma) = find_top_level_op_ltr(self.toks, start, end, &[","]) {
            let _ = self.analyze_expr(start, comma);
            return self.analyze_expr(comma + 1, end);
        }

        // 2. Assignment operators (right-to-left)
        if let Some(assign) = find_top_level_op_ltr(
            self.toks,
            start,
            end,
            &["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="],
        ) {
            let op = self.toks[assign].text.as_str();
            let (lhs_ty, _) = self.analyze_expr(start, assign);
            let (rhs_ty, _) = self.analyze_expr(assign + 1, end);
            if op == "=" {
                if assign + 1 < end {
                    self.coerce_span(
                        self.toks[assign + 1].start,
                        self.toks[end - 1].end,
                        rhs_ty,
                        lhs_ty,
                    );
                }
            } else if matches!(op, "+=" | "-=" | "*=" | "/=") {
                if assign + 1 < end && rhs_ty == GlslType::Bool {
                    // GLSL 450 rejects arithmetic compound assignments with a boolean RHS
                    // (e.g. `shapeCoord.x += a - b < 0.0;`, `bar *= a > 0.0 && b < 1.0;`).
                    let cast = match lhs_ty {
                        GlslType::Int
                        | GlslType::Ivec2
                        | GlslType::Ivec3
                        | GlslType::Ivec4 => "int(",
                        GlslType::Uint
                        | GlslType::Uvec2
                        | GlslType::Uvec3
                        | GlslType::Uvec4 => "uint(",
                        _ => "float(",
                    };
                    self.wrap_span(
                        self.toks[assign + 1].start,
                        self.toks[end - 1].end,
                        cast,
                        ")",
                    );
                } else if let (Some(lw), Some(rw)) =
                    (lhs_ty.float_vec_width(), rhs_ty.float_vec_width())
                {
                    // Compound assignment `vec2 *= vec4` -> `vec2 *= (vec4).xy`
                    if rw > lw && assign + 1 < end {
                        self.coerce_span(
                            self.toks[assign + 1].start,
                            self.toks[end - 1].end,
                            rhs_ty,
                            lhs_ty,
                        );
                    }
                } else if lhs_ty.is_int_scalar() && rhs_ty.is_float_or_vec() && assign + 1 < end {
                    self.coerce_span(
                        self.toks[assign + 1].start,
                        self.toks[end - 1].end,
                        rhs_ty,
                        lhs_ty,
                    );
                }
            }
            return (lhs_ty, false);
        }

        // 3. Ternary `cond ? a : b`
        if let Some((qmark, colon)) = find_top_level_ternary(self.toks, start, end) {
            let (cty, _) = self.analyze_expr(start, qmark);
            if cty == GlslType::Float {
                self.wrap_span(
                    self.toks[start].start,
                    self.toks[qmark - 1].end,
                    "((",
                    ") != 0.0)",
                );
            } else if cty == GlslType::Int {
                self.wrap_span(
                    self.toks[start].start,
                    self.toks[qmark - 1].end,
                    "((",
                    ") != 0)",
                );
            }
            let (aty, _) = self.analyze_expr(qmark + 1, colon);
            let (bty, _) = self.analyze_expr(colon + 1, end);
            if let (Some(aw), Some(bw)) = (aty.float_vec_width(), bty.float_vec_width()) {
                if aw != bw {
                    if aw == 1 && bw > 1 {
                        self.coerce_span(
                            self.toks[qmark + 1].start,
                            self.toks[colon - 1].end,
                            aty,
                            bty,
                        );
                        return (bty, false);
                    } else if bw == 1 && aw > 1 {
                        self.coerce_span(
                            self.toks[colon + 1].start,
                            self.toks[end - 1].end,
                            bty,
                            aty,
                        );
                        return (aty, false);
                    } else {
                        let target = GlslType::float_vec_of(aw.min(bw));
                        if aw > bw {
                            self.coerce_span(
                                self.toks[qmark + 1].start,
                                self.toks[colon - 1].end,
                                aty,
                                target,
                            );
                        } else {
                            self.coerce_span(
                                self.toks[colon + 1].start,
                                self.toks[end - 1].end,
                                bty,
                                target,
                            );
                        }
                        return (target, false);
                    }
                }
            }
            return (if aty != GlslType::Unknown { aty } else { bty }, false);
        }

        // 4. Logical OR / XOR / AND
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["||"]) {
            let _ = self.analyze_expr(start, op_idx);
            let _ = self.analyze_expr(op_idx + 1, end);
            return (GlslType::Bool, false);
        }
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["^^"]) {
            let _ = self.analyze_expr(start, op_idx);
            let _ = self.analyze_expr(op_idx + 1, end);
            return (GlslType::Bool, false);
        }
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["&&"]) {
            let _ = self.analyze_expr(start, op_idx);
            let _ = self.analyze_expr(op_idx + 1, end);
            return (GlslType::Bool, false);
        }

        // 5. Bitwise | ^ &
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["|", "^", "&"]) {
            let (lt, _) = self.analyze_expr(start, op_idx);
            let _ = self.analyze_expr(op_idx + 1, end);
            return (lt, false);
        }

        // 6. Equality == !=
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["==", "!="]) {
            let (lt, _) = self.analyze_expr(start, op_idx);
            let (rt, _) = self.analyze_expr(op_idx + 1, end);
            self.fix_binary_vec_mismatch(start, op_idx, end, lt, rt);
            return (GlslType::Bool, false);
        }

        // 7. Relational < <= > >=
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["<", "<=", ">", ">="]) {
            let (lt, _) = self.analyze_expr(start, op_idx);
            let (rt, _) = self.analyze_expr(op_idx + 1, end);
            // In GLSL relational operators only work on scalars
            if lt.is_float_vec() && rt.is_scalar() {
                self.coerce_span(
                    self.toks[start].start,
                    self.toks[op_idx - 1].end,
                    lt,
                    GlslType::Float,
                );
            } else if rt.is_float_vec() && lt.is_scalar() {
                self.coerce_span(
                    self.toks[op_idx + 1].start,
                    self.toks[end - 1].end,
                    rt,
                    GlslType::Float,
                );
            }
            return (GlslType::Bool, false);
        }

        // 8. Bit shifts << >>
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["<<", ">>"]) {
            let (lt, _) = self.analyze_expr(start, op_idx);
            let _ = self.analyze_expr(op_idx + 1, end);
            return (lt, false);
        }

        // 9. Additive + - (binary only, ignore unary at start or right after another operator)
        if let Some(op_idx) = find_top_level_binary_add(self.toks, start, end) {
            let (lt, _) = self.analyze_expr(start, op_idx);
            let (rt, _) = self.analyze_expr(op_idx + 1, end);
            let res_ty = self.fix_binary_vec_mismatch(start, op_idx, end, lt, rt);
            return (res_ty, false);
        }

        // 10. Multiplicative * / %
        if let Some(op_idx) = find_top_level_op_rtl(self.toks, start, end, &["*", "/", "%"]) {
            let op = self.toks[op_idx].text.as_str();
            let (lt, _) = self.analyze_expr(start, op_idx);
            let (rt, _) = self.analyze_expr(op_idx + 1, end);
            if op == "%" {
                // GLSL `%` only accepts integer operands; HLSL allows float % int or float % float!
                if lt.is_float_or_vec() || rt.is_float_or_vec() {
                    let lhs_s = &self.src[self.toks[start].start..self.toks[op_idx - 1].end];
                    let rhs_s = &self.src[self.toks[op_idx + 1].start..self.toks[end - 1].end];
                    let lhs_fixed = if lt.is_int_scalar() {
                        format!("float({lhs_s})")
                    } else {
                        lhs_s.to_string()
                    };
                    let rhs_fixed = if rt.is_int_scalar() {
                        format!("float({rhs_s})")
                    } else {
                        rhs_s.to_string()
                    };
                    self.edits.push((
                        self.toks[start].start,
                        self.toks[end - 1].end,
                        format!("mod(({lhs_fixed}), ({rhs_fixed}))"),
                    ));
                    let res = if lt.is_float_vec() {
                        lt
                    } else if rt.is_float_vec() {
                        rt
                    } else {
                        GlslType::Float
                    };
                    return (res, false);
                }
                return (lt, false);
            }
            if op == "*" {
                // Matrix multiplication typing
                if let Some(mt) = infer_mat_mul(lt, rt) {
                    return (mt, false);
                }
            }
            let res_ty = self.fix_binary_vec_mismatch(start, op_idx, end, lt, rt);
            return (res_ty, false);
        }

        // 11. Unary prefix ops
        if matches!(
            self.toks[start].text.as_str(),
            "-" | "+" | "!" | "~" | "++" | "--"
        ) {
            let (ty, is_lit) = self.analyze_expr(start + 1, end);
            if self.toks[start].text == "!" {
                return (GlslType::Bool, false);
            }
            return (ty, is_lit);
        }

        // 12. Postfix chain: primary followed by `(...)`, `[...]`, `.swizzle`, `++`/`--`
        self.analyze_postfix(start, end)
    }

    fn fix_binary_vec_mismatch(
        &mut self,
        start: usize,
        op_idx: usize,
        end: usize,
        lt: GlslType,
        rt: GlslType,
    ) -> GlslType {
        // HLSL allows `bool * float`, `bool + float`, `bool * int`, etc.
        if lt == GlslType::Bool && rt != GlslType::Bool && rt != GlslType::Unknown {
            if rt.is_float_or_vec() {
                self.wrap_span(
                    self.toks[start].start,
                    self.toks[op_idx - 1].end,
                    "float(",
                    ")",
                );
                return rt;
            } else if rt == GlslType::Int {
                self.wrap_span(
                    self.toks[start].start,
                    self.toks[op_idx - 1].end,
                    "int(",
                    ")",
                );
                return rt;
            } else if rt == GlslType::Uint {
                self.wrap_span(
                    self.toks[start].start,
                    self.toks[op_idx - 1].end,
                    "uint(",
                    ")",
                );
                return rt;
            }
        }
        if rt == GlslType::Bool && lt != GlslType::Bool && lt != GlslType::Unknown {
            if lt.is_float_or_vec() {
                self.wrap_span(
                    self.toks[op_idx + 1].start,
                    self.toks[end - 1].end,
                    "float(",
                    ")",
                );
                return lt;
            } else if lt == GlslType::Int {
                self.wrap_span(
                    self.toks[op_idx + 1].start,
                    self.toks[end - 1].end,
                    "int(",
                    ")",
                );
                return lt;
            } else if lt == GlslType::Uint {
                self.wrap_span(
                    self.toks[op_idx + 1].start,
                    self.toks[end - 1].end,
                    "uint(",
                    ")",
                );
                return lt;
            }
        }

        // Both are float vectors of DIFFERENT widths (e.g. `vec4 * vec2`, `vec2 / vec4`)
        if let (Some(lw), Some(rw)) = (lt.float_vec_width(), rt.float_vec_width()) {
            if lw > 1 && rw > 1 && lw != rw {
                let target = GlslType::float_vec_of(lw.min(rw));
                if lw > rw {
                    self.coerce_span(
                        self.toks[start].start,
                        self.toks[op_idx - 1].end,
                        lt,
                        target,
                    );
                } else {
                    self.coerce_span(
                        self.toks[op_idx + 1].start,
                        self.toks[end - 1].end,
                        rt,
                        target,
                    );
                }
                return target;
            }
            return GlslType::float_vec_of(lw.max(rw));
        }

        // Scalar int/uint with float/vecN -> float/vecN (valid in GLSL 450 via implicit int->float)
        if lt.is_int_scalar() && rt.is_float_or_vec() {
            return rt;
        }
        if rt.is_int_scalar() && lt.is_float_or_vec() {
            return lt;
        }
        // ivecN op vecM
        if lt != GlslType::Unknown {
            lt
        } else {
            rt
        }
    }

    fn analyze_postfix(&mut self, start: usize, end: usize) -> (GlslType, bool) {
        if start >= end {
            return (GlslType::Unknown, false);
        }

        // Parse primary base
        let (mut cur_ty, mut cur_is_array, mut is_lit, mut pos) = if self.toks[start].text == "(" {
            let close = find_matching_paren(self.toks, start);
            let (ty, lit) = self.analyze_expr(start + 1, close);
            (ty, false, lit, close + 1)
        } else if self.toks[start].kind == TokKind::Number {
            let txt = self.toks[start].text.as_str();
            let ty = if txt.contains('.') || txt.contains('e') || txt.contains('E') || txt.ends_with('f') || txt.ends_with('F') {
                GlslType::Float
            } else if txt.ends_with('u') || txt.ends_with('U') {
                GlslType::Uint
            } else {
                GlslType::Int
            };
            (ty, false, true, start + 1)
        } else if self.toks[start].kind == TokKind::Ident {
            let name = self.toks[start].text.as_str();
            if name == "true" || name == "false" {
                (GlslType::Bool, false, true, start + 1)
            } else if start + 1 < end && self.toks[start + 1].text == "(" {
                let close = find_matching_paren(self.toks, start + 1);
                let ty = self.analyze_call(name, start + 1, close);
                (ty, false, false, close + 1)
            } else {
                let vt = self.lookup_var(name);
                (vt.ty, vt.is_array, false, start + 1)
            }
        } else {
            return (GlslType::Unknown, false);
        };

        // Process postfix suffixes
        while pos < end {
            match self.toks[pos].text.as_str() {
                "." => {
                    if pos + 1 < end && self.toks[pos + 1].kind == TokKind::Ident {
                        let swiz = self.toks[pos + 1].text.as_str();
                        cur_ty = apply_swizzle_type(cur_ty, swiz);
                        cur_is_array = false;
                        is_lit = false;
                        pos += 2;
                    } else {
                        break;
                    }
                }
                "[" => {
                    let close = find_matching_bracket(self.toks, pos);
                    if close > pos + 1 {
                        let (idx_ty, _) = self.analyze_expr(pos + 1, close);
                        if idx_ty == GlslType::Float {
                            self.wrap_span(
                                self.toks[pos + 1].start,
                                self.toks[close - 1].end,
                                "int(",
                                ")",
                            );
                        }
                    }
                    if cur_is_array {
                        // Unwrap array layer, keeping element type (e.g. `vec2 v[13]` -> `vec2`)!
                        cur_is_array = false;
                    } else {
                        // Indexing a matrix yields a column vector; indexing a vector yields scalar
                        cur_ty = match cur_ty {
                            GlslType::Vec2 | GlslType::Vec3 | GlslType::Vec4 => GlslType::Float,
                            GlslType::Ivec2 | GlslType::Ivec3 | GlslType::Ivec4 => GlslType::Int,
                            GlslType::Uvec2 | GlslType::Uvec3 | GlslType::Uvec4 => GlslType::Uint,
                            GlslType::Mat2 => GlslType::Vec2,
                            GlslType::Mat3 => GlslType::Vec3,
                            GlslType::Mat4 => GlslType::Vec4,
                            GlslType::Mat4x3 => GlslType::Vec3,
                            GlslType::Mat3x4 => GlslType::Vec4,
                            other => other,
                        };
                    }
                    is_lit = false;
                    pos = close + 1;
                }
                "++" | "--" => {
                    is_lit = false;
                    pos += 1;
                }
                _ => break,
            }
        }

        (cur_ty, is_lit)
    }

    fn analyze_call(&mut self, name: &str, lparen: usize, rparen: usize) -> GlslType {
        // Split arguments at depth 0
        let arg_ranges = split_call_args(self.toks, lparen, rparen);
        let mut arg_types = Vec::with_capacity(arg_ranges.len());
        for &(a, b) in &arg_ranges {
            let (ty, _) = self.analyze_expr(a, b);
            arg_types.push(ty);
        }

        // Constructors & WE CAST macros
        match name {
            "CAST2" => return GlslType::Vec2,
            "CAST3" => return GlslType::Vec3,
            "CAST4" => return GlslType::Vec4,
            "CAST3X3" => return GlslType::Mat3,
            "CASTF" => return GlslType::Float,
            "CASTU" => return GlslType::Uint,
            "CASTI" => return GlslType::Int,
            _ => {
                let ctor_ty = GlslType::from_name(name);
                if ctor_ty != GlslType::Unknown {
                    return ctor_ty;
                }
            }
        }

        // `mul(a, b)` -> `(b) * (a)`
        if name == "mul" && arg_types.len() == 2 {
            if let Some(mt) = infer_mat_mul(arg_types[1], arg_types[0]) {
                return mt;
            }
            return arg_types[0];
        }

        // Texture sampling built-ins & WE helpers
        if matches!(
            name,
            "texSample2D"
                | "texSample2DLod"
                | "texSample3D"
                | "texSample2DCompare"
                | "texSample2DBackBuffer"
                | "texLoad2D"
                | "texture"
                | "textureLod"
                | "textureProj"
                | "textureGrad"
                | "texelFetch"
        ) {
            if matches!(name, "texture" | "textureLod" | "texSample2D" | "texSample2DLod")
                && arg_types.len() >= 2
            {
                // Coerce vec4/vec3 UV to vec2 for 2D sampling (only for `texture`/`textureLod`,
                // since `texSample2D` already has overloads, though coercing doesn't hurt either!)
                if matches!(name, "texture" | "textureLod")
                    && matches!(arg_types[1], GlslType::Vec3 | GlslType::Vec4)
                {
                    let (a, b) = arg_ranges[1];
                    self.coerce_span(
                        self.toks[a].start,
                        self.toks[b - 1].end,
                        arg_types[1],
                        GlslType::Vec2,
                    );
                }
            }
            return GlslType::Vec4;
        }

        // `mix(a, b, t)` / `lerp(a, b, t)`
        if matches!(name, "mix" | "lerp") && arg_types.len() == 3 {
            let (t0, t1, t2) = (arg_types[0], arg_types[1], arg_types[2]);
            if let (Some(w0), Some(w1)) = (t0.float_vec_width(), t1.float_vec_width()) {
                let target_w = if w0 > 1 && w1 > 1 {
                    w0.min(w1)
                } else {
                    w0.max(w1)
                };
                let target = GlslType::float_vec_of(target_w);
                if w0 != target_w {
                    let (a, b) = arg_ranges[0];
                    self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t0, target);
                }
                if w1 != target_w {
                    let (a, b) = arg_ranges[1];
                    self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t1, target);
                }
                if let Some(w2) = t2.float_vec_width() {
                    if w2 > 1 && w2 != target_w {
                        let (a, b) = arg_ranges[2];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t2, target);
                    }
                }
                return target;
            }
            return if t0 != GlslType::Unknown { t0 } else { t1 };
        }

        // `clamp(x, minVal, maxVal)`
        if name == "clamp" && arg_types.len() == 3 {
            let t0 = arg_types[0];
            if let Some(w0) = t0.float_vec_width() {
                for idx in 1..=2 {
                    if let Some(wi) = arg_types[idx].float_vec_width() {
                        if wi > 1 && wi != w0 {
                            let (a, b) = arg_ranges[idx];
                            self.coerce_span(
                                self.toks[a].start,
                                self.toks[b - 1].end,
                                arg_types[idx],
                                t0,
                            );
                        }
                    }
                }
                return t0;
            }
            return t0;
        }

        // `smoothstep(edge0, edge1, x)`
        if name == "smoothstep" && arg_types.len() == 3 {
            let tx = arg_types[2];
            if let Some(wx) = tx.float_vec_width() {
                // GLSL requires edge0 and edge1 to both be float OR both match x's vec width.
                let w0 = arg_types[0].float_vec_width().unwrap_or(1);
                let w1 = arg_types[1].float_vec_width().unwrap_or(1);
                if w0 != w1 || (w0 > 1 && w0 != wx) {
                    let target = GlslType::float_vec_of(wx);
                    for idx in 0..=1 {
                        if arg_types[idx] != target {
                            let (a, b) = arg_ranges[idx];
                            self.coerce_span(
                                self.toks[a].start,
                                self.toks[b - 1].end,
                                arg_types[idx],
                                target,
                            );
                        }
                    }
                }
                return tx;
            }
            return tx;
        }

        // `step(edge, x)`
        if name == "step" && arg_types.len() == 2 {
            let (t0, t1) = (arg_types[0], arg_types[1]);
            if let (Some(w0), Some(w1)) = (t0.float_vec_width(), t1.float_vec_width()) {
                if w0 > 1 && w1 == 1 {
                    // GLSL does NOT have `step(vecN, float)` — only `step(float, vecN)` or `step(vecN, vecN)`!
                    let (a, b) = arg_ranges[1];
                    self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t1, t0);
                    return t0;
                }
                if w0 > 1 && w1 > 1 && w0 != w1 {
                    let target = GlslType::float_vec_of(w0.min(w1));
                    if w0 > w1 {
                        let (a, b) = arg_ranges[0];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t0, target);
                    } else {
                        let (a, b) = arg_ranges[1];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t1, target);
                    }
                    return target;
                }
                return t1;
            }
            return t1;
        }

        // Two-arg vector math functions with matching vector widths
        if matches!(
            name,
            "min" | "max" | "pow" | "mod" | "fmod" | "atan" | "atan2" | "reflect"
        ) && arg_types.len() == 2
        {
            let (t0, t1) = (arg_types[0], arg_types[1]);
            if let (Some(w0), Some(w1)) = (t0.float_vec_width(), t1.float_vec_width()) {
                if w0 > 1 && w1 > 1 && w0 != w1 {
                    let target = GlslType::float_vec_of(w0.min(w1));
                    if w0 > w1 {
                        let (a, b) = arg_ranges[0];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t0, target);
                    } else {
                        let (a, b) = arg_ranges[1];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t1, target);
                    }
                    return target;
                }
                return GlslType::float_vec_of(w0.max(w1));
            }
            return if t0 != GlslType::Unknown { t0 } else { t1 };
        }

        // Scalar-returning 2-arg vector ops (`dot`, `distance`)
        if matches!(name, "dot" | "distance") && arg_types.len() == 2 {
            let (t0, t1) = (arg_types[0], arg_types[1]);
            if let (Some(w0), Some(w1)) = (t0.float_vec_width(), t1.float_vec_width()) {
                if w0 != w1 {
                    let target = GlslType::float_vec_of(w0.min(w1));
                    if w0 > w1 {
                        let (a, b) = arg_ranges[0];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t0, target);
                    } else {
                        let (a, b) = arg_ranges[1];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, t1, target);
                    }
                }
            }
            return GlslType::Float;
        }

        // `cross(vec3, vec3)` -> `vec3`
        if name == "cross" && arg_types.len() == 2 {
            for idx in 0..2 {
                if arg_types[idx] == GlslType::Vec4 {
                    let (a, b) = arg_ranges[idx];
                    self.coerce_span(
                        self.toks[a].start,
                        self.toks[b - 1].end,
                        GlslType::Vec4,
                        GlslType::Vec3,
                    );
                }
            }
            return GlslType::Vec3;
        }

        // `length(x)` -> `float`
        if name == "length" {
            return GlslType::Float;
        }

        // 1-arg polymorphic float/vec math built-ins
        if matches!(
            name,
            "abs" | "sign" | "floor" | "ceil" | "trunc" | "round" | "fract" | "frac"
                | "saturate" | "sin" | "cos" | "tan" | "asin" | "acos" | "sinh" | "cosh"
                | "tanh" | "exp" | "log" | "exp2" | "log2" | "sqrt" | "inversesqrt" | "rsqrt"
                | "normalize" | "radians" | "degrees" | "dFdx" | "dFdy" | "ddx" | "ddy"
                | "fwidth" | "rcp"
        ) && arg_types.len() == 1
        {
            return if arg_types[0].is_int_scalar() {
                GlslType::Float
            } else {
                arg_types[0]
            };
        }

        // User-defined / header-defined functions (e.g. `rotateVec2`, `greyscale`, `blur13`, etc.)
        if let Some(overloads) = self.funcs.get(name) {
            let matching_arity: Vec<&FuncSig> = overloads
                .iter()
                .filter(|sig| sig.params.len() == arg_types.len())
                .collect();
            if matching_arity.len() == 1 {
                let sig = matching_arity[0];
                for (idx, &param_ty) in sig.params.iter().enumerate() {
                    let arg_ty = arg_types[idx];
                    if param_ty != GlslType::Unknown
                        && arg_ty != GlslType::Unknown
                        && param_ty != arg_ty
                    {
                        let (a, b) = arg_ranges[idx];
                        self.coerce_span(self.toks[a].start, self.toks[b - 1].end, arg_ty, param_ty);
                    }
                }
                return sig.ret;
            } else if let Some(exact) = matching_arity
                .iter()
                .find(|sig| sig.params == arg_types)
            {
                return exact.ret;
            } else if let Some(first) = matching_arity.first() {
                return first.ret;
            }
        }

        GlslType::Unknown
    }

    fn coerce_span(&mut self, start: usize, end: usize, from: GlslType, to: GlslType) {
        if from == to || from == GlslType::Unknown || to == GlslType::Unknown {
            return;
        }
        // Implicit int/uint -> float is valid in GLSL 450 core
        if matches!(from, GlslType::Int | GlslType::Uint) && to == GlslType::Float {
            return;
        }
        // Implicit ivecN/uvecN -> vecN is valid in GLSL 450 core
        if matches!(
            (from, to),
            (GlslType::Ivec2 | GlslType::Uvec2, GlslType::Vec2)
                | (GlslType::Ivec3 | GlslType::Uvec3, GlslType::Vec3)
                | (GlslType::Ivec4 | GlslType::Uvec4, GlslType::Vec4)
        ) {
            return;
        }

        // Float vector truncation: `vec4` -> `vec3` / `vec2` / `float`, `vec3` -> `vec2` / `float`, `vec2` -> `float`
        if let (Some(fw), Some(tw)) = (from.float_vec_width(), to.float_vec_width()) {
            if fw > tw {
                let swiz = match tw {
                    1 => ".x",
                    2 => ".xy",
                    3 => ".xyz",
                    _ => return,
                };
                self.wrap_span(start, end, "(", &format!("){swiz}"));
                return;
            }
            if fw == 1 && tw > 1 {
                // Scalar -> vecN promotion (HLSL `vec2 x = 0.0;` or `vec3 c = 1.0;`)
                self.wrap_span(start, end, &format!("{}(", to.as_str()), ")");
                return;
            }
        }

        // Bool -> float / float-vec
        if from == GlslType::Bool {
            if to == GlslType::Float {
                self.wrap_span(start, end, "float(", ")");
                return;
            }
            if to.is_float_vec() {
                self.wrap_span(start, end, &format!("{}(float(", to.as_str()), "))");
                return;
            }
        }

        // Int scalar -> float vector (`vec2 x = 0;` -> `vec2(0)`)
        if from.is_int_scalar() && to.is_float_vec() {
            self.wrap_span(start, end, &format!("{}(", to.as_str()), ")");
            return;
        }

        // Float / float-vec -> int / uint
        if to == GlslType::Int {
            if from == GlslType::Float || from == GlslType::Uint || from == GlslType::Bool {
                self.wrap_span(start, end, "int(", ")");
                return;
            }
            if from.is_float_vec() {
                self.wrap_span(start, end, "int((", ").x)");
                return;
            }
        }
        if to == GlslType::Uint {
            if from == GlslType::Float || from == GlslType::Int || from == GlslType::Bool {
                self.wrap_span(start, end, "uint(", ")");
                return;
            }
            if from.is_float_vec() {
                self.wrap_span(start, end, "uint((", ").x)");
                return;
            }
        }

        // Float-vec -> ivecN / uvecN
        if matches!(to, GlslType::Ivec2 | GlslType::Ivec3 | GlslType::Ivec4 | GlslType::Uvec2 | GlslType::Uvec3 | GlslType::Uvec4) {
            if let (Some(fw), Some(tw)) = (from.vec_width(), to.vec_width()) {
                if fw > tw {
                    let swiz = match tw {
                        2 => ".xy",
                        3 => ".xyz",
                        _ => "",
                    };
                    self.wrap_span(start, end, &format!("{}(", to.as_str()), &format!("{swiz})"));
                } else {
                    self.wrap_span(start, end, &format!("{}(", to.as_str()), ")");
                }
            }
        }
    }

    fn wrap_span(&mut self, start: usize, end: usize, prefix: &str, suffix: &str) {
        if start < end && end <= self.src.len() {
            // Avoid overlapping edits on the same exact span in a single pass
            let overlaps = self
                .edits
                .iter()
                .any(|(es, ee, _)| !(end <= *es || start >= *ee));
            if !overlaps {
                let inner = &self.src[start..end];
                self.edits
                    .push((start, end, format!("{prefix}{inner}{suffix}")));
            }
        }
    }
}

fn infer_mat_mul(lhs: GlslType, rhs: GlslType) -> Option<GlslType> {
    match (lhs, rhs) {
        (GlslType::Mat4, GlslType::Vec4) => Some(GlslType::Vec4),
        (GlslType::Vec4, GlslType::Mat4) => Some(GlslType::Vec4),
        (GlslType::Mat4, GlslType::Mat4) => Some(GlslType::Mat4),
        (GlslType::Mat3, GlslType::Vec3) => Some(GlslType::Vec3),
        (GlslType::Vec3, GlslType::Mat3) => Some(GlslType::Vec3),
        (GlslType::Mat3, GlslType::Mat3) => Some(GlslType::Mat3),
        (GlslType::Mat2, GlslType::Vec2) => Some(GlslType::Vec2),
        (GlslType::Vec2, GlslType::Mat2) => Some(GlslType::Vec2),
        (GlslType::Mat2, GlslType::Mat2) => Some(GlslType::Mat2),
        (GlslType::Mat4x3, GlslType::Vec4) => Some(GlslType::Vec3),
        (GlslType::Vec3, GlslType::Mat4x3) => Some(GlslType::Vec4),
        (GlslType::Mat3x4, GlslType::Vec3) => Some(GlslType::Vec4),
        (GlslType::Vec4, GlslType::Mat3x4) => Some(GlslType::Vec3),
        _ => None,
    }
}

fn apply_swizzle_type(base: GlslType, swiz: &str) -> GlslType {
    let len = swiz.len();
    if (1..=4).contains(&len)
        && swiz
            .bytes()
            .all(|b| matches!(b, b'x' | b'y' | b'z' | b'w' | b'r' | b'g' | b'b' | b'a' | b's' | b't' | b'p' | b'q'))
    {
        if base == GlslType::Unknown {
            // Almost all swizzled vectors in shaders are float vectors
            return GlslType::float_vec_of(len as u8);
        }
        return base.same_base_with_width(len as u8);
    }
    GlslType::Unknown
}

fn find_matching_paren(toks: &[Token], lparen: usize) -> usize {
    let mut d = 0i32;
    for i in lparen..toks.len() {
        if toks[i].text == "(" {
            d += 1;
        } else if toks[i].text == ")" {
            d -= 1;
            if d == 0 {
                return i;
            }
        }
    }
    toks.len().saturating_sub(1)
}

fn find_matching_bracket(toks: &[Token], lbracket: usize) -> usize {
    let mut d = 0i32;
    for i in lbracket..toks.len() {
        if toks[i].text == "[" {
            d += 1;
        } else if toks[i].text == "]" {
            d -= 1;
            if d == 0 {
                return i;
            }
        }
    }
    toks.len().saturating_sub(1)
}

fn find_stmt_semi(toks: &[Token], start: usize) -> usize {
    let mut p = 0i32;
    let mut br = 0i32;
    for i in start..toks.len() {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "{" => br += 1,
            "}" => {
                if br == 0 {
                    return i;
                }
                br -= 1;
            }
            ";" if p == 0 && br == 0 => return i,
            _ => {}
        }
    }
    toks.len()
}

fn split_call_args(toks: &[Token], lparen: usize, rparen: usize) -> Vec<(usize, usize)> {
    let mut args = Vec::new();
    if rparen <= lparen + 1 {
        return args;
    }
    let mut p = 0i32;
    let mut b = 0i32;
    let mut cur = lparen + 1;
    for i in (lparen + 1)..rparen {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "[" => b += 1,
            "]" => b -= 1,
            "," if p == 0 && b == 0 => {
                args.push((cur, i));
                cur = i + 1;
            }
            _ => {}
        }
    }
    if cur < rparen {
        args.push((cur, rparen));
    }
    args
}

fn find_top_level_op_ltr(toks: &[Token], start: usize, end: usize, ops: &[&str]) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    for i in start..end {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "[" => b += 1,
            "]" => b -= 1,
            s if p == 0 && b == 0 && ops.contains(&s) => return Some(i),
            _ => {}
        }
    }
    None
}

fn find_top_level_op_rtl(toks: &[Token], start: usize, end: usize, ops: &[&str]) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut found = None;
    for i in start..end {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "[" => b += 1,
            "]" => b -= 1,
            s if p == 0 && b == 0 && ops.contains(&s) => found = Some(i),
            _ => {}
        }
    }
    found
}

fn find_top_level_binary_add(toks: &[Token], start: usize, end: usize) -> Option<usize> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut found = None;
    for i in start..end {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "[" => b += 1,
            "]" => b -= 1,
            "+" | "-" if p == 0 && b == 0 && i > start => {
                // Only binary if previous token can end an operand (ident, number, `)`, `]`, `++`, `--`)
                let prev = &toks[i - 1];
                let prev_ends_operand = matches!(prev.kind, TokKind::Ident | TokKind::Number)
                    || matches!(prev.text.as_str(), ")" | "]" | "++" | "--");
                if prev_ends_operand {
                    found = Some(i);
                }
            }
            _ => {}
        }
    }
    found
}

fn find_top_level_ternary(toks: &[Token], start: usize, end: usize) -> Option<(usize, usize)> {
    let mut p = 0i32;
    let mut b = 0i32;
    let mut q_idx = None;
    let mut q_depth = 0i32;
    for i in start..end {
        match toks[i].text.as_str() {
            "(" => p += 1,
            ")" => p -= 1,
            "[" => b += 1,
            "]" => b -= 1,
            "?" if p == 0 && b == 0 => {
                if q_idx.is_none() {
                    q_idx = Some(i);
                }
                q_depth += 1;
            }
            ":" if p == 0 && b == 0 && q_idx.is_some() => {
                q_depth -= 1;
                if q_depth == 0 {
                    return Some((q_idx.unwrap(), i));
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compound_assign_wraps_bool_rhs_in_float() {
        let src = r#"
void main() {
    vec2 shapeCoord = vec2(0.5);
    float endAngle = 0.2;
    float startAngle = 0.8;
    float bar = 1.0;
    float x = 0.0;
    float a = 1.0;
    float b = 2.0;
    bool flag = true;
    int count = 0;

    x += a - b < 0.0;
    bar *= a > 0.0 && b < 1.0;
    shapeCoord.x += endAngle - startAngle < 0.0;
    bar *= shapeCoord.x > 0.0 && shapeCoord.x * sign(endAngle - startAngle) < 1.0;
    x -= flag;
    x /= a == b || a != 0.0;
    count += a < b;
    x += a < 0.0 ? 1.0 : 2.0;
}
"#;
        let globals = AHashMap::new();
        let fixed = fix_hlsl_type_mismatches(src, &globals);

        assert!(
            fixed.contains("x += float(a - b < 0.0);"),
            "expected float cast on relational +=, got:\n{fixed}"
        );
        assert!(
            fixed.contains("bar *= float(a > 0.0 && b < 1.0);"),
            "expected float cast on logical *=, got:\n{fixed}"
        );
        assert!(
            fixed.contains("shapeCoord.x += float(endAngle - startAngle < 0.0);"),
            "expected float cast on swizzled +=, got:\n{fixed}"
        );
        assert!(
            fixed.contains(
                "bar *= float(shapeCoord.x > 0.0 && shapeCoord.x * sign(endAngle - startAngle) < 1.0);"
            ),
            "expected float cast on Simple_Audio_Bars *=, got:\n{fixed}"
        );
        assert!(
            fixed.contains("x -= float(flag);"),
            "expected float cast on bool var -=, got:\n{fixed}"
        );
        assert!(
            fixed.contains("x /= float(a == b || a != 0.0);"),
            "expected float cast on equality/or /=, got:\n{fixed}"
        );
        assert!(
            fixed.contains("count += int(a < b);"),
            "expected int cast on int += bool, got:\n{fixed}"
        );
        assert!(
            fixed.contains("x += a < 0.0 ? 1.0 : 2.0;"),
            "ternary returning float must not be wrapped as bool, got:\n{fixed}"
        );
    }
}
