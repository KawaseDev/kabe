use std::path::{Path, PathBuf};

use ahash::AHashMap;
use anyhow::Result;

use crate::transpiler::TranspiledShader;

/// Bump this tag whenever transpiler output format or preamble changes to invalidate stale cache entries.
#[cfg(target_os = "macos")]
pub const SHADER_CACHE_VERSION_TAG: &str = "wpe-shader-v3-glsl410";
#[cfg(not(target_os = "macos"))]
pub const SHADER_CACHE_VERSION_TAG: &str = "wpe-shader-v3-glsl450";

/// Compute a deterministic 32-byte Blake3 cache key for a shader compilation request.
pub fn compute_cache_key(
    shader_name: &str,
    combos: &AHashMap<String, i32>,
    tex_formats: &[i32; 9],
    raw_vert: &str,
    raw_frag: &str,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(SHADER_CACHE_VERSION_TAG.as_bytes());
    hasher.update(&[0]);
    hasher.update(shader_name.as_bytes());
    hasher.update(&[0]);

    let mut sorted_combos: Vec<(&str, i32)> = combos
        .iter()
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    sorted_combos.sort_unstable_by(|a, b| a.0.cmp(b.0));
    hasher.update(&(sorted_combos.len() as u32).to_le_bytes());
    for (k, v) in sorted_combos {
        hasher.update(k.as_bytes());
        hasher.update(&[0]);
        hasher.update(&v.to_le_bytes());
    }

    for &fmt in tex_formats {
        hasher.update(&fmt.to_le_bytes());
    }
    hasher.update(&(raw_vert.len() as u64).to_le_bytes());
    hasher.update(raw_vert.as_bytes());
    hasher.update(&(raw_frag.len() as u64).to_le_bytes());
    hasher.update(raw_frag.as_bytes());

    *hasher.finalize().as_bytes()
}

/// Persistent disk cache for transpiled shaders in `~/.cache/kabe/shaders/`.
#[derive(Debug, Clone)]
pub struct ShaderDiskCache {
    dir: PathBuf,
}

impl ShaderDiskCache {
    /// Default cache directory (`$XDG_CACHE_HOME/kabe/shaders`, `~/Library/Caches/kabe/shaders` on macOS, or `~/.cache/kabe/shaders`).
    pub fn default_dir() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("kabe").join("shaders");
            }
        }
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
        #[cfg(target_os = "macos")]
        {
            PathBuf::from(home)
                .join("Library")
                .join("Caches")
                .join("kabe")
                .join("shaders")
        }
        #[cfg(not(target_os = "macos"))]
        {
            PathBuf::from(home).join(".cache").join("kabe").join("shaders")
        }
    }

    pub fn open_default() -> Self {
        Self::new(Self::default_dir())
    }

    pub fn new(dir: PathBuf) -> Self {
        Self { dir }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn entry_path(&self, key: &[u8; 32]) -> PathBuf {
        let hex = hex_encode(key);
        self.dir.join(format!("{hex}.json"))
    }

    pub fn get(&self, key: &[u8; 32]) -> Option<TranspiledShader> {
        let path = self.entry_path(key);
        let bytes = std::fs::read(path).ok()?;
        let parsed: TranspiledShader = serde_json::from_slice(&bytes).ok()?;
        if parsed.cache_key == *key {
            Some(parsed)
        } else {
            None
        }
    }

    pub fn put(&self, shader: &TranspiledShader) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let final_path = self.entry_path(&shader.cache_key);
        let tmp_path = final_path.with_extension(format!("tmp.{}", std::process::id()));
        let bytes = serde_json::to_vec(shader)?;
        std::fs::write(&tmp_path, bytes)?;
        std::fs::rename(&tmp_path, &final_path)?;
        Ok(())
    }
}

fn hex_encode(bytes: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
