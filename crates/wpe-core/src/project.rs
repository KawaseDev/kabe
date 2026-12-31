use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

use crate::{sanitize_jsonc, UserProperties};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WallpaperKind {
    Scene,
    Video,
    Web,
    Application,
}

#[derive(Debug, Clone)]
pub struct ProjectInfo {
    pub id: String,
    pub title: String,
    pub kind: WallpaperKind,
    /// True when the project is a Live2D model (`type: "live2d"`, `*.model3.json` file, or dir contains `*.model3.json`).
    pub is_live2d: bool,
    /// True when the project is a static image wallpaper (`type: "image"` or static image main file).
    pub is_image: bool,
    /// The actual wallpaper root directory (for presets, this is the dependency wallpaper's dir).
    pub root_dir: PathBuf,
    /// Optional preset directory (for resolving custom `files/...` overrides in preset wallpapers!).
    pub preset_dir: Option<PathBuf>,
    /// Main file (e.g. `scene.json` or `Midnight_HeavySnow.mp4`).
    pub file: String,
    pub properties: UserProperties,
}

fn dir_contains_model3_json(dir: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return false;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        if p.is_file()
            && p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.to_ascii_lowercase().ends_with(".model3.json"))
        {
            return true;
        }
    }
    false
}

fn is_static_image_file(file: &str) -> bool {
    let lower = file.to_ascii_lowercase();
    matches!(
        Path::new(&lower).extension().and_then(|e| e.to_str()),
        Some("png" | "jpg" | "jpeg" | "webp" | "bmp" | "gif" | "tga" | "tiff" | "tif" | "hdr")
    )
}

impl ProjectInfo {
    /// Resolve a workshop ID or filesystem path into a loaded ProjectInfo (resolving preset dependencies!).
    pub fn load(
        id_or_path: &str,
        workshop_dir: &Path,
        cli_overrides: &[(String, String)],
    ) -> Result<Self> {
        let candidate = PathBuf::from(id_or_path);
        // Allow running standalone video files directly (e.g. `kabe --bg /path/to/video.mp4`).
        if candidate.is_file() {
            let ext = candidate
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "mp4" | "mov" | "m4v" | "webm" | "mkv" | "avi") {
                let root_dir = candidate
                    .parent()
                    .map(|p| p.to_path_buf())
                    .unwrap_or_else(|| PathBuf::from("."));
                let file_name = candidate
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(id_or_path)
                    .to_string();
                let stem = candidate
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&file_name)
                    .to_string();
                let mut properties = UserProperties::default();
                properties.apply_cli_overrides(cli_overrides);
                return Ok(ProjectInfo {
                    id: stem.clone(),
                    title: stem,
                    kind: WallpaperKind::Video,
                    root_dir,
                    preset_dir: None,
                    file: file_name,
                    properties,
                    is_live2d: false,
                    is_image: false,
                });
            }
        }
        let dir = if candidate.is_dir() {
            candidate
        } else {
            workshop_dir.join(id_or_path)
        };
        let proj_path = dir.join("project.json");
        let raw = std::fs::read_to_string(&proj_path)
            .with_context(|| format!("failed to read {}", proj_path.display()))?;
        let json: Value = serde_json::from_str(&sanitize_jsonc(&raw))
            .with_context(|| format!("failed to parse {}", proj_path.display()))?;

        // Check if this is a Preset wallpaper (has "dependency" + "preset")!
        if let Some(dep_id) = json.get("dependency").and_then(|d| d.as_str()) {
            let mut base = Self::load(dep_id, workshop_dir, &[])
                .with_context(|| format!("preset {id_or_path} failed to load dependency {dep_id}"))?;
            if let Some(title) = json.get("title").and_then(|t| t.as_str()) {
                if !title.is_empty() {
                    base.title = title.to_string();
                }
            }
            base.id = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(id_or_path)
                .to_string();
            base.preset_dir = Some(dir.clone());
            if let Some(preset_obj) = json.get("preset").and_then(|p| p.as_object()) {
                base.properties.apply_preset_json(preset_obj);
            }
            base.properties.apply_cli_overrides(cli_overrides);
            return Ok(base);
        }

        let kind_str = json
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("scene")
            .to_ascii_lowercase();
        let kind = match kind_str.as_str() {
            "video" => WallpaperKind::Video,
            "web" => WallpaperKind::Web,
            "application" => WallpaperKind::Application,
            _ => WallpaperKind::Scene,
        };
        let title = json
            .get("title")
            .and_then(|t| t.as_str())
            .unwrap_or(id_or_path)
            .to_string();
        let file = json
            .get("file")
            .and_then(|f| f.as_str())
            .unwrap_or(if kind == WallpaperKind::Scene && kind_str != "live2d" && kind_str != "image" {
                "scene.json"
            } else {
                ""
            })
            .to_string();

        let is_live2d = kind_str == "live2d"
            || file.to_ascii_lowercase().ends_with(".model3.json")
            || dir_contains_model3_json(&dir);
        let is_image = !is_live2d && (kind_str == "image" || is_static_image_file(&file));

        let mut properties = UserProperties::from_project_json(&json);
        properties.apply_cli_overrides(cli_overrides);

        Ok(ProjectInfo {
            id: dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(id_or_path)
                .to_string(),
            title,
            kind,
            is_live2d,
            is_image,
            root_dir: dir,
            preset_dir: None,
            file,
            properties,
        })
    }

    /// Resolve a user file property path (e.g. `files/foo.mp4` or absolute path) on disk.
    pub fn resolve_external_file(&self, rel_or_abs: &str) -> Option<PathBuf> {
        if rel_or_abs.is_empty() {
            return None;
        }
        let p = PathBuf::from(rel_or_abs);
        if p.is_file() {
            return Some(p);
        }
        let norm = rel_or_abs.replace('\\', "/");
        if let Some(ref pdir) = self.preset_dir {
            let cand = pdir.join(&norm);
            if cand.is_file() {
                return Some(cand);
            }
        }
        let cand = self.root_dir.join(&norm);
        if cand.is_file() {
            return Some(cand);
        }
        None
    }
}
