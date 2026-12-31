use ahash::AHashSet;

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

    pub fn float_vec_of(width: u8) -> Self {
        match width {
            1 => Self::Float,
            2 => Self::Vec2,
            3 => Self::Vec3,
            4 => Self::Vec4,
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
        // GLSL source is ASCII, anything else only survives in dead text.
        no_comments.push(if bytes[i].is_ascii() { bytes[i] as char } else { ' ' });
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
    /// Writable copies of vertex inputs.
    pub shadows: Vec<VarDeclInfo>,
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

/// Words GLSL 450 reserves that WE shaders (compiled as HLSL) use as plain identifiers.
fn is_reserved_word(s: &str) -> bool {
    matches!(
        s,
        "input" | "output" | "sample" | "filter" | "common" | "partition" | "active" | "fixed" | "this"
            | "class" | "union" | "enum" | "typedef" | "template" | "packed" | "goto" | "noinline"
            | "public" | "extern" | "external" | "interface" | "long" | "short" | "unsigned"
            | "superp" | "using" | "namespace" | "cast" | "sizeof" | "asm" | "resource" | "patch"
            | "subroutine" | "buffer" | "shared" | "coherent" | "volatile" | "restrict"
            | "readonly" | "writeonly" | "atomic_uint" | "smooth" | "flat" | "centroid"
            | "noperspective" | "invariant" | "precise" | "row_major"
    )
}

/// Name a shader identifier gets in the translated GLSL.
pub fn safe_ident(name: &str) -> String {
    if is_reserved_word(name) {
        format!("_wpe_kw_{name}")
    } else {
        name.to_string()
    }
}

/// Rename reserved words used as identifiers and map the legacy fragment output.
pub fn rewrite_legacy_identifiers(src: &str, stage: ShaderStage) -> String {
    let toks = tokenize(src);
    let mut edits: Vec<(usize, usize, String)> = Vec::new();

    for (idx, tok) in toks.iter().enumerate() {
        if tok.kind != TokKind::Ident || (idx > 0 && toks[idx - 1].text == ".") {
            continue;
        }
        let at = |k: usize| toks.get(idx + k).map(|t| t.text.as_str()).unwrap_or("");

        if stage == ShaderStage::Fragment {
            if tok.text == "gl_FragData" && at(1) == "[" && at(2) == "0" && at(3) == "]" {
                edits.push((tok.start, toks[idx + 3].end, "_wpe_fragColor".to_string()));
                continue;
            }
            if tok.text == "gl_FragColor" {
                edits.push((tok.start, tok.end, "_wpe_fragColor".to_string()));
                continue;
            }
        }

        if is_reserved_word(&tok.text) {
            // Interpolation and precision qualifiers sit in front of another word.
            let qualifier = toks.get(idx + 1).is_some_and(|t| t.kind == TokKind::Ident)
                && (is_interp_qual(&tok.text) || matches!(tok.text.as_str(), "invariant" | "precise"));
            if !qualifier {
                edits.push((tok.start, tok.end, safe_ident(&tok.text)));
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

    // Names called like functions right after a type are function definitions.
    let user_funcs: AHashSet<String> = toks
        .windows(3)
        .filter(|w| {
            w[0].kind == TokKind::Ident && w[1].kind == TokKind::Ident && w[2].text == "(" && w[0].text != "return"
        })
        .map(|w| w[1].text.clone())
        .collect();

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
                                    if expr_is_non_constant(init, &non_const_idents, &user_funcs) {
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
        shadows: Vec::new(),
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
        } else if w == "static" {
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

fn expr_is_non_constant(
    expr: &str,
    non_const_idents: &AHashSet<String>,
    user_funcs: &AHashSet<String>,
) -> bool {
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
        // Only built-ins are constant expressions, a call to a shader function is not.
        if user_funcs.contains(&tok.text) && toks.get(idx + 1).is_some_and(|t| t.text == "(") {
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

/// Detect which `in` variables are assigned to anywhere in `body` or passed to a function that
/// may write them.
pub fn find_written_variables(body: &str, candidates: &AHashSet<String>) -> AHashSet<String> {
    let mut written = AHashSet::new();
    if candidates.is_empty() {
        return written;
    }
    let toks = tokenize(body);
    let n = toks.len();
    let writers: AHashSet<&str> = toks
        .windows(3)
        .enumerate()
        .filter(|(i, w)| {
            w[2].text == "("
                && w[1].kind == TokKind::Ident
                && w[0].kind == TokKind::Ident
                && toks[i + 3..]
                    .iter()
                    .take_while(|t| t.text != "{" && t.text != ";")
                    .any(|t| t.text == "out" || t.text == "inout")
        })
        .map(|(_, w)| w[1].text.as_str())
        .collect();
    for i in 0..n {
        if writers.contains(toks[i].text.as_str()) {
            let mut depth = 0;
            for t in &toks[i + 1..] {
                match t.text.as_str() {
                    "(" => depth += 1,
                    ")" => depth -= 1,
                    _ => {}
                }
                if depth <= 0 {
                    break;
                }
                if candidates.contains(&t.text) {
                    written.insert(t.text.clone());
                }
            }
        }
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
