pub mod cli;
pub mod project;
pub mod props;
pub mod vfs;

pub use cli::{ClampMode, CliArgs, MonitorBg, PerfConfig, ScalingMode};
pub use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
pub use project::{ProjectInfo, WallpaperKind};
pub use props::{PropertyDef, PropertyType, UserProperties, UserPropValue};
pub use vfs::{AssetResolver, PkgArchive};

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
