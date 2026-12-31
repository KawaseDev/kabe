pub mod cli;
pub mod project;
pub mod props;
pub mod vfs;

pub use cli::{ClampMode, CliArgs, MonitorBg, PerfConfig, ScalingMode};
pub use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
pub use project::{ProjectInfo, WallpaperKind};
pub use props::{PropertyDef, PropertyType, UserProperties, UserPropValue};
pub use vfs::{AssetBytes, AssetResolver, PkgArchive};

/// Parse a Wallpaper Engine space-separated vector string like "1.0 0.5 0.0".
pub fn parse_vec2(s: &str, default: Vec2) -> Vec2 {
    let mut it = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<f32>().ok());
    let x = it.next().unwrap_or(default.x);
    let y = it.next().unwrap_or(default.y);
    Vec2::new(x, y)
}

pub fn parse_vec3(s: &str, default: Vec3) -> Vec3 {
    let mut it = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<f32>().ok());
    let x = it.next().unwrap_or(default.x);
    let y = it.next().unwrap_or(default.y);
    let z = it.next().unwrap_or(default.z);
    Vec3::new(x, y, z)
}

pub fn parse_vec4(s: &str, default: Vec4) -> Vec4 {
    let mut it = s
        .split(|c: char| c.is_ascii_whitespace() || c == ',')
        .filter(|p| !p.is_empty())
        .filter_map(|p| p.parse::<f32>().ok());
    let x = it.next().unwrap_or(default.x);
    let y = it.next().unwrap_or(default.y);
    let z = it.next().unwrap_or(default.z);
    let w = it.next().unwrap_or(default.w);
    Vec4::new(x, y, z, w)
}

/// Strip UTF-8 BOM if present.
pub fn strip_bom(s: &str) -> &str {
    s.strip_prefix('\u{feff}').unwrap_or(s)
}

/// String-literal-aware JSONC sanitizer for Wallpaper Engine JSON files.
///
/// Strips UTF-8 BOM, `//` line comments, `/* ... */` block comments outside quoted strings,
/// and trailing commas immediately before `}` or `]`.
pub fn sanitize_jsonc(input: &str) -> String {
    let src = strip_bom(input);
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut no_comments = Vec::with_capacity(len);

    // Pass 1: strip `//` and `/* ... */` comments outside JSON string literals.
    let mut i = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    while i < len {
        let b = bytes[i];
        if in_str {
            no_comments.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            no_comments.push(b);
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len {
            if bytes[i + 1] == b'/' {
                i += 2;
                while i < len && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i + 1] == b'*' {
                i += 2;
                while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    if bytes[i] == b'\n' {
                        no_comments.push(b'\n');
                    }
                    i += 1;
                }
                i = (i + 2).min(len);
                continue;
            }
        }
        no_comments.push(b);
        i += 1;
    }

    // Pass 2: remove trailing commas before `}` or `]` outside quoted strings.
    let mut out = Vec::with_capacity(no_comments.len());
    let nb = no_comments.as_slice();
    let nlen = nb.len();
    let mut j = 0usize;
    in_str = false;
    escaped = false;
    while j < nlen {
        let b = nb[j];
        if in_str {
            out.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            j += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            out.push(b);
            j += 1;
            continue;
        }
        if b == b',' {
            let mut k = j + 1;
            while k < nlen && nb[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < nlen && (nb[k] == b'}' || nb[k] == b']') {
                j += 1;
                continue;
            }
        }
        out.push(b);
        j += 1;
    }

    String::from_utf8(out).unwrap_or_else(|_| src.to_string())
}

/// Normalize a WE virtual asset path (lowercase-friendly forward slashes, no leading slash).
pub fn normalize_asset_path(p: &str) -> String {
    let s = p.replace('\\', "/");
    s.trim_start_matches('/').to_string()
}

/// Default Steam Workshop directory (`431960` = Wallpaper Engine) for the current OS.
pub fn default_workshop_dir() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let home_path = std::path::PathBuf::from(home);
    #[cfg(target_os = "macos")]
    {
        let mac_path = home_path
            .join("Library/Application Support/Steam/steamapps/workshop/content/431960");
        if mac_path.is_dir() {
            return mac_path;
        }
        let xdg_path = home_path.join(".local/share/Steam/steamapps/workshop/content/431960");
        if xdg_path.is_dir() {
            return xdg_path;
        }
        mac_path
    }
    #[cfg(not(target_os = "macos"))]
    {
        home_path.join(".local/share/Steam/steamapps/workshop/content/431960")
    }
}

/// Default Wallpaper Engine official `assets/` directory for the current OS.
pub fn default_assets_dir() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let home_path = std::path::PathBuf::from(home);
    #[cfg(target_os = "macos")]
    {
        let mac_path = home_path
            .join("Library/Application Support/Steam/steamapps/common/wallpaper_engine/assets");
        if mac_path.is_dir() {
            return mac_path;
        }
        let xdg_path = home_path
            .join(".local/share/Steam/steamapps/common/wallpaper_engine/assets");
        if xdg_path.is_dir() {
            return xdg_path;
        }
        mac_path
    }
    #[cfg(not(target_os = "macos"))]
    {
        home_path.join(".local/share/Steam/steamapps/common/wallpaper_engine/assets")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vfs::is_safe_pkg_path;

    #[test]
    fn sanitize_jsonc_strips_bom_comments_and_trailing_commas() {
        let raw = "\u{feff}{\n  // line comment\n  \"url\": \"https://example.com/*not_comment*/\",\n  /* block\n     comment */\n  \"arr\": [1, 2, 3, ],\n  \"nested\": { \"a\": \"x, }\", },\n}";
        let clean = sanitize_jsonc(raw);
        let parsed: serde_json::Value = serde_json::from_str(&clean).expect("sanitized JSONC must parse");
        assert_eq!(parsed["url"], "https://example.com/*not_comment*/");
        assert_eq!(parsed["arr"], serde_json::json!([1, 2, 3]));
        assert_eq!(parsed["nested"]["a"], "x, }");
    }

    #[test]
    fn pkg_path_safety_rejects_traversal_and_preserves_spaces() {
        assert!(!is_safe_pkg_path(""));
        assert!(!is_safe_pkg_path("../escape.txt"));
        assert!(!is_safe_pkg_path("materials/../../secret"));
        assert!(!is_safe_pkg_path("/etc/passwd"));
        assert!(!is_safe_pkg_path("C:/windows/win.ini"));
        assert!(is_safe_pkg_path("materials/Cat 5.json"));
        assert!(is_safe_pkg_path("models/My Character.mdl"));
    }
}
