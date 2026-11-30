use std::path::{Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;
use anyhow::{bail, Context, Result};

use crate::normalize_asset_path;

/// Parsed Wallpaper Engine `.pkg` archive (`PKGV0001`..`PKGV0024`).
#[derive(Debug, Clone)]
pub struct PkgArchive {
    pub version: String,
    data: Arc<Vec<u8>>,
    /// Normalized path (and lowercase alias) -> (offset, len) into `data`.
    entries: AHashMap<String, (usize, usize)>,
    lower_entries: AHashMap<String, (usize, usize)>,
}

impl PkgArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let data = std::fs::read(path)
            .with_context(|| format!("failed to read pkg {}", path.display()))?;
        Self::from_bytes(data)
    }

    pub fn from_bytes(data: Vec<u8>) -> Result<Self> {
        let mut pos = 0usize;
        let read_u32 = |buf: &[u8], p: &mut usize| -> Result<u32> {
            if *p + 4 > buf.len() {
                bail!("unexpected EOF reading PKG u32 at {}", *p);
            }
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };

        let ver_len = read_u32(&data, &mut pos)? as usize;
        if pos + ver_len > data.len() {
            bail!("invalid PKG version length {ver_len}");
        }
        let version = String::from_utf8_lossy(&data[pos..pos + ver_len]).into_owned();
        pos += ver_len;

        let count = read_u32(&data, &mut pos)? as usize;
        let mut raw_entries = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = read_u32(&data, &mut pos)? as usize;
            if pos + name_len > data.len() {
                bail!("invalid PKG entry name length {name_len}");
            }
            let name = String::from_utf8_lossy(&data[pos..pos + name_len]).into_owned();
            pos += name_len;
            let off = read_u32(&data, &mut pos)? as usize;
            let sz = read_u32(&data, &mut pos)? as usize;
            raw_entries.push((normalize_asset_path(&name), off, sz));
        }

        let base = pos;
        let mut entries = AHashMap::with_capacity(count);
        let mut lower_entries = AHashMap::with_capacity(count);
        for (name, off, sz) in raw_entries {
            let start = base.saturating_add(off);
            let end = start.saturating_add(sz);
            if end <= data.len() {
                lower_entries.insert(name.to_ascii_lowercase(), (start, sz));
                entries.insert(name, (start, sz));
            }
        }

        Ok(Self {
            version,
            data: Arc::new(data),
            entries,
            lower_entries,
        })
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        let norm = normalize_asset_path(path);
        if let Some(&(off, sz)) = self.entries.get(&norm) {
            return Some(&self.data[off..off + sz]);
        }
        let lower = norm.to_ascii_lowercase();
        self.lower_entries
            .get(&lower)
            .map(|&(off, sz)| &self.data[off..off + sz])
    }

    pub fn list_files(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }
}

/// Layered asset resolver:
/// 1. Preset directory (if preset)
/// 2. Wallpaper directory loose files
/// 3. Wallpaper `scene.pkg` (and any other `.pkg` in root)
/// 4. Wallpaper Engine official `assets/` directory (including `zcompat/`)
#[derive(Debug, Clone)]
pub struct AssetResolver {
    pub root_dir: PathBuf,
    pub preset_dir: Option<PathBuf>,
    pub assets_dir: PathBuf,
    pub pkgs: Vec<PkgArchive>,
}

impl AssetResolver {
    pub fn new(root_dir: PathBuf, preset_dir: Option<PathBuf>, assets_dir: PathBuf) -> Result<Self> {
        let mut pkgs = Vec::new();
        let scene_pkg = root_dir.join("scene.pkg");
        if scene_pkg.is_file() {
            pkgs.push(PkgArchive::open(&scene_pkg)?);
        } else if let Ok(rd) = std::fs::read_dir(&root_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("pkg") {
                    if let Ok(pkg) = PkgArchive::open(&p) {
                        pkgs.push(pkg);
                    }
                }
            }
        }
        Ok(Self {
            root_dir,
            preset_dir,
            assets_dir,
            pkgs,
        })
    }

    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>> {
        let norm = normalize_asset_path(rel_path);
        if norm.is_empty() {
            bail!("empty asset path");
        }

        // 0. Absolute path check (e.g. custom user file)
        let abs = Path::new(rel_path);
        if abs.is_absolute() && abs.is_file() {
            return Ok(std::fs::read(abs)?);
        }

        // 1. Preset dir
        if let Some(ref pdir) = self.preset_dir {
            let p = pdir.join(&norm);
            if p.is_file() {
                return Ok(std::fs::read(p)?);
            }
        }

        // 2. Wallpaper root loose file
        let loose = self.root_dir.join(&norm);
        if loose.is_file() {
            return Ok(std::fs::read(loose)?);
        }

        // 3. Inside scene.pkg
        for pkg in &self.pkgs {
            if let Some(slice) = pkg.get(&norm) {
                return Ok(slice.to_vec());
            }
        }

        // 4. WE official assets/ dir (exact, then lowercase, then zcompat/)
        for base in [&self.assets_dir, &self.assets_dir.join("zcompat")] {
            let p = base.join(&norm);
            if p.is_file() {
                return Ok(std::fs::read(p)?);
            }
            let lower = base.join(norm.to_ascii_lowercase());
            if lower.is_file() {
                return Ok(std::fs::read(lower)?);
            }
        }

        bail!("asset not found: {rel_path}")
    }

    pub fn read_string(&self, rel_path: &str) -> Result<String> {
        let bytes = self.read_bytes(rel_path)?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn exists(&self, rel_path: &str) -> bool {
        let norm = normalize_asset_path(rel_path);
        if norm.is_empty() {
            return false;
        }
        if let Some(ref pdir) = self.preset_dir {
            if pdir.join(&norm).is_file() {
                return true;
            }
        }
        if self.root_dir.join(&norm).is_file() {
            return true;
        }
        for pkg in &self.pkgs {
            if pkg.get(&norm).is_some() {
                return true;
            }
        }
        for base in [&self.assets_dir, &self.assets_dir.join("zcompat")] {
            if base.join(&norm).is_file() || base.join(norm.to_ascii_lowercase()).is_file() {
                return true;
            }
        }
        false
    }
}
