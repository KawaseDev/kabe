//! ES Module -> evaluable SceneScript transformer.
//!
//! Wallpaper Engine scripts are written as ES modules using `import * as WEMath from 'WEMath';`
//! and `export var scriptProperties = ...`, `export function init(value) { ... }`,
//! `export function update(value) { ... }`, etc.
//!
//! We rewrite top-level `import` and `export` statements using a comment/string-aware scanner
//! (preserving line numbers for accurate diagnostics and supporting non-breaking spaces `\u{00a0}`
//! found in some Steam Workshop scripts) and wrap each script in an isolated factory IIFE so that
//! `let`/`const`/`var` declarations never collide across dozens of scripts in the same scene.

use wpe_core::strip_bom;

/// Standard SceneScript lifecycle hooks exported by WE scripts.
pub const SCRIPT_HOOKS: &[&str] = &[
    "init",
    "update",
    "applyUserProperties",
    "applyGeneralSettings",
    "cursorDown",
    "cursorUp",
    "cursorMove",
    "cursorEnter",
    "cursorLeave",
    "cursorClick",
    "mediaStatusChanged",
    "mediaPlaybackChanged",
    "mediaThumbnailChanged",
    "mediaPropertiesChanged",
    "mediaTimelineChanged",
    "onCollision",
];

/// Result of transforming a Wallpaper Engine SceneScript into a factory function expression.
#[derive(Debug, Clone)]
pub struct TransformedScript {
    /// Evaluable JS expression of the form:
    /// `(function(thisScene, shared, engine, input, localStorage) { ...; return { ... }; })`
    pub factory_source: String,
    /// True if the source appears to define an `update` function.
    pub has_update_hint: bool,
}

/// Transform a Wallpaper Engine SceneScript into an isolated JS factory function.
pub fn transform_script(raw_source: &str) -> TransformedScript {
    let source = strip_bom(raw_source);
    let (rewritten, exported_names) = rewrite_module_syntax(source);

    let has_update_hint = exported_names.iter().any(|n| n == "update")
        || rewritten.contains("function update")
        || rewritten.contains("function\u{00a0}update");

    let mut out = String::with_capacity(rewritten.len() + 768);
    out.push_str(
        "(function(thisScene, shared, engine, input, localStorage) {\n",
    );
    out.push_str(&rewritten);
    out.push_str("\n;\nreturn {\n");
    for hook in SCRIPT_HOOKS {
        out.push_str("  ");
        out.push_str(hook);
        out.push_str(": typeof ");
        out.push_str(hook);
        out.push_str(" === 'function' ? ");
        out.push_str(hook);
        out.push_str(" : null,\n");
    }
    out.push_str(
        "  scriptProperties: typeof scriptProperties !== 'undefined' ? scriptProperties : null\n",
    );
    out.push_str("};\n})");

    TransformedScript {
        factory_source: out,
        has_update_hint,
    }
}

/// Transform a Wallpaper Engine JS helper module (e.g. `wemath.js`, `wevector.js`, `wecolor.js`)
/// into an IIFE returning an object with all exported bindings.
pub fn transform_module(raw_source: &str) -> String {
    let source = strip_bom(raw_source);
    let (rewritten, exported_names) = rewrite_module_syntax(source);

    let mut out = String::with_capacity(rewritten.len() + 256);
    out.push_str("(function() {\n");
    out.push_str(&rewritten);
    out.push_str("\n;\nreturn {");
    for (i, name) in exported_names.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(name);
        out.push_str(": typeof ");
        out.push_str(name);
        out.push_str(" !== 'undefined' ? ");
        out.push_str(name);
        out.push_str(" : undefined");
    }
    out.push_str("};\n})()");
    out
}

#[inline]
fn is_js_ws(c: char) -> bool {
    c == ' ' || c == '\t' || c == '\r' || c == '\u{00a0}' || c == '\u{feff}'
}

#[inline]
fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_' || c == '$'
}

#[inline]
fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$'
}

/// Rewrite top-level `import` and `export` declarations without touching comments or strings.
/// Returns `(rewritten_source, exported_identifiers)`.
fn rewrite_module_syntax(src: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(src.len() + 128);
    let mut exports = Vec::new();

    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut brace_depth: i32 = 0;
    let mut at_stmt_start = true;

    while i < len {
        // Line comment `// ...`
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&src[start..i]);
            continue;
        }

        // Block comment `/* ... */`
        if bytes[i] == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            if i + 1 < len {
                i += 2;
            } else {
                i = len;
            }
            out.push_str(&src[start..i]);
            continue;
        }

        // String literals `'...'`, `"..."`, and template literals `` `...` ``
        if bytes[i] == b'\'' || bytes[i] == b'"' || bytes[i] == b'`' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                    continue;
                }
                // Single/double quoted JS strings cannot span unescaped newlines;
                // breaking on '\n' also prevents desync on regex literals like /['"]/.
                if quote != b'`' && bytes[i] == b'\n' {
                    break;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&src[start..i]);
            at_stmt_start = false;
            continue;
        }

        // Decode next char
        let ch = src[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch == '\n' {
            out.push('\n');
            i += ch_len;
            at_stmt_start = true;
            continue;
        }

        if is_js_ws(ch) {
            out.push(if ch == '\u{00a0}' { ' ' } else { ch });
            i += ch_len;
            continue;
        }

        if ch == '{' {
            brace_depth += 1;
            out.push('{');
            i += ch_len;
            at_stmt_start = true;
            continue;
        }
        if ch == '}' {
            brace_depth = (brace_depth - 1).max(0);
            out.push('}');
            i += ch_len;
            at_stmt_start = true;
            continue;
        }
        if ch == ';' {
            out.push(';');
            i += ch_len;
            at_stmt_start = true;
            continue;
        }

        // Only rewrite top-level `import` / `export` at statement boundaries.
        if brace_depth == 0 && at_stmt_start && is_ident_start(ch) {
            let word_start = i;
            let mut word_end = i + ch_len;
            while word_end < len {
                let c = src[word_end..].chars().next().unwrap();
                if is_ident_continue(c) {
                    word_end += c.len_utf8();
                } else {
                    break;
                }
            }
            let word = &src[word_start..word_end];

            if word == "import" {
                if let Some((replacement, next_pos)) = try_rewrite_import(src, word_end) {
                    out.push_str(&replacement);
                    i = next_pos;
                    at_stmt_start = true;
                    continue;
                }
            } else if word == "export" {
                if let Some((replacement, next_pos, found_exports)) =
                    try_rewrite_export(src, word_end)
                {
                    out.push_str(&replacement);
                    exports.extend(found_exports);
                    i = next_pos;
                    at_stmt_start = false;
                    continue;
                }
            }

            out.push_str(word);
            i = word_end;
            at_stmt_start = false;
            continue;
        }

        out.push(ch);
        i += ch_len;
        at_stmt_start = false;
    }

    (out, exports)
}

fn skip_ws(src: &str, mut pos: usize) -> usize {
    while pos < src.len() {
        let c = src[pos..].chars().next().unwrap();
        if is_js_ws(c) {
            pos += c.len_utf8();
        } else {
            break;
        }
    }
    pos
}

fn read_ident(src: &str, pos: usize) -> Option<(&str, usize)> {
    if pos >= src.len() {
        return None;
    }
    let first = src[pos..].chars().next()?;
    if !is_ident_start(first) {
        return None;
    }
    let mut end = pos + first.len_utf8();
    while end < src.len() {
        let c = src[end..].chars().next().unwrap();
        if is_ident_continue(c) {
            end += c.len_utf8();
        } else {
            break;
        }
    }
    Some((&src[pos..end], end))
}

fn read_string_literal(src: &str, pos: usize) -> Option<(&str, usize)> {
    if pos >= src.len() {
        return None;
    }
    let b = src.as_bytes();
    let quote = b[pos];
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let mut p = pos + 1;
    while p < b.len() {
        if b[p] == b'\\' {
            p = (p + 2).min(b.len());
            continue;
        }
        if b[p] == quote {
            return Some((&src[pos + 1..p], p + 1));
        }
        p += 1;
    }
    None
}

fn consume_optional_semicolon(src: &str, pos: usize) -> usize {
    let p = skip_ws(src, pos);
    if p < src.len() && src.as_bytes()[p] == b';' {
        p + 1
    } else {
        pos
    }
}

/// Rewrite:
/// - `import * as X from 'Y';`
/// - `import { a, b as c } from 'Y';`
/// - `import X from 'Y';`
/// - `import 'Y';`
fn try_rewrite_import(src: &str, after_import: usize) -> Option<(String, usize)> {
    let p = skip_ws(src, after_import);
    if p >= src.len() {
        return None;
    }
    let bytes = src.as_bytes();

    // Bare side-effect import: `import 'Y';`
    if bytes[p] == b'\'' || bytes[p] == b'"' {
        let (_, end) = read_string_literal(src, p)?;
        let end = consume_optional_semicolon(src, end);
        return Some(("/* import */".to_string(), end));
    }

    // Namespace import: `import * as X from 'Y';`
    if bytes[p] == b'*' {
        let p2 = skip_ws(src, p + 1);
        let (kw_as, p3) = read_ident(src, p2)?;
        if kw_as != "as" {
            return None;
        }
        let p4 = skip_ws(src, p3);
        let (alias, p5) = read_ident(src, p4)?;
        let p6 = skip_ws(src, p5);
        let (kw_from, p7) = read_ident(src, p6)?;
        if kw_from != "from" {
            return None;
        }
        let p8 = skip_ws(src, p7);
        let (mod_name, p9) = read_string_literal(src, p8)?;
        let end = consume_optional_semicolon(src, p9);
        let escaped = mod_name.replace('\\', "\\\\").replace('\'', "\\'");
        let rep = format!(
            "const {alias} = (globalThis.__wpe_modules && globalThis.__wpe_modules['{escaped}']) || globalThis['{escaped}'] || {{}};"
        );
        return Some((rep, end));
    }

    // Named import: `import { a, b as c } from 'Y';`
    if bytes[p] == b'{' {
        let close = src[p..].find('}')? + p;
        let inner = &src[p + 1..close];
        let p2 = skip_ws(src, close + 1);
        let (kw_from, p3) = read_ident(src, p2)?;
        if kw_from != "from" {
            return None;
        }
        let p4 = skip_ws(src, p3);
        let (mod_name, p5) = read_string_literal(src, p4)?;
        let end = consume_optional_semicolon(src, p5);

        // Convert `a as b` -> `a: b`
        let destruct = inner
            .split(',')
            .map(|part| {
                let trimmed = part.trim();
                if let Some((orig, alias)) = trimmed.split_once(" as ") {
                    format!("{}: {}", orig.trim(), alias.trim())
                } else {
                    trimmed.to_string()
                }
            })
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ");
        let escaped = mod_name.replace('\\', "\\\\").replace('\'', "\\'");
        let rep = format!(
            "const {{ {destruct} }} = (globalThis.__wpe_modules && globalThis.__wpe_modules['{escaped}']) || globalThis['{escaped}'] || {{}};"
        );
        return Some((rep, end));
    }

    // Default import: `import X from 'Y';`
    if let Some((alias, p2)) = read_ident(src, p) {
        let p3 = skip_ws(src, p2);
        if let Some(("from", p4)) = read_ident(src, p3) {
            let p5 = skip_ws(src, p4);
            let (mod_name, p6) = read_string_literal(src, p5)?;
            let end = consume_optional_semicolon(src, p6);
            let escaped = mod_name.replace('\\', "\\\\").replace('\'', "\\'");
            let rep = format!(
                "const {alias} = (globalThis.__wpe_modules && globalThis.__wpe_modules['{escaped}']) || globalThis['{escaped}'] || {{}};"
            );
            return Some((rep, end));
        }
    }

    None
}

/// Rewrite:
/// - `export function NAME` / `export async function NAME`
/// - `export var/let/const NAME`
/// - `export class NAME`
/// - `export default ...`
/// - `export { a, b };`
fn try_rewrite_export(src: &str, after_export: usize) -> Option<(String, usize, Vec<String>)> {
    let p = skip_ws(src, after_export);
    if p >= src.len() {
        return None;
    }

    // `export { a, b };`
    if src.as_bytes()[p] == b'{' {
        let close = src[p..].find('}')? + p;
        let inner = &src[p + 1..close];
        let mut names = Vec::new();
        for part in inner.split(',') {
            let t = part.trim();
            if !t.is_empty() {
                if let Some((orig, _)) = t.split_once(" as ") {
                    names.push(orig.trim().to_string());
                } else {
                    names.push(t.to_string());
                }
            }
        }
        let end = consume_optional_semicolon(src, close + 1);
        return Some(("/* export */".to_string(), end, names));
    }

    let (kw, p2) = read_ident(src, p)?;
    match kw {
        "function" | "var" | "let" | "const" | "class" => {
            let p3 = skip_ws(src, p2);
            let mut names = Vec::new();
            if let Some((name, _)) = read_ident(src, p3) {
                names.push(name.to_string());
            }
            Some((format!("{kw} "), p3, names))
        }
        "async" => {
            let p3 = skip_ws(src, p2);
            if let Some(("function", p4)) = read_ident(src, p3) {
                let p5 = skip_ws(src, p4);
                let mut names = Vec::new();
                if let Some((name, _)) = read_ident(src, p5) {
                    names.push(name.to_string());
                }
                return Some(("async function ".to_string(), p5, names));
            }
            None
        }
        "default" => Some(("const __default_export = ".to_string(), skip_ws(src, p2), vec!["__default_export".into()])),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_imports_exports_and_nbsp() {
        let src = "\u{feff}'use strict';\n\
            import * as WEMath from 'WEMath';\n\
            import * as WEColor from \"WEColor\";\n\
            export\u{00a0}var\u{00a0}scriptProperties = createScriptProperties().finish();\n\
            export let __workshopId = '12345';\n\
            // export function fake() {}\n\
            /* import * as Nope from 'Nope'; */\n\
            export\u{00a0}function\u{00a0}update(value) {\n\
                const s = \"export function insideString() {}\";\n\
                return WEMath.mix(0, 1, 0.5);\n\
            }\n";

        let t = transform_script(src);
        assert!(t.has_update_hint);
        assert!(t.factory_source.contains("const WEMath = (globalThis.__wpe_modules"));
        assert!(t.factory_source.contains("const WEColor = (globalThis.__wpe_modules"));
        assert!(t.factory_source.contains("var scriptProperties ="));
        assert!(t.factory_source.contains("let __workshopId = '12345';"));
        assert!(t.factory_source.contains("function update(value)"));
        assert!(t.factory_source.contains("// export function fake() {}"));
        assert!(t.factory_source.contains("\"export function insideString() {}\""));
        assert!(!t.factory_source.contains("\nexport "));
    }

    #[test]
    fn transforms_we_modules() {
        let src = "'use strict';\nexport let deg2rad = Math.PI / 180;\nexport function mix(a, b, v) { return a + (b - a) * v; }\n";
        let m = transform_module(src);
        assert!(m.contains("let deg2rad ="));
        assert!(m.contains("function mix("));
        assert!(m.contains("deg2rad: typeof deg2rad"));
        assert!(m.contains("mix: typeof mix"));
    }
}
