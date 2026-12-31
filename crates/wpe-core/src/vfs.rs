use std::fs::File;
use std::ops::{Deref, Range};
use std::os::fd::AsRawFd;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use ahash::AHashMap;
use anyhow::{bail, Context, Result};

use crate::normalize_asset_path;

/// Returns `true` if a normalized virtual `.pkg` entry path is strictly relative
/// and does not contain parent traversal (`..`), root prefixes, or drive prefixes.
pub fn is_safe_pkg_path(normalized: &str) -> bool {
    if normalized.is_empty() {
        return false;
    }
    for comp in Path::new(normalized).components() {
        match comp {
            Component::Normal(_) | Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    // Also reject raw Windows-style drive prefixes like "C:/foo" on Unix.
    let b = normalized.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        return false;
    }
    true
}

/// File contents, either on the heap or as a read-only mapping of the file.
#[derive(Debug)]
enum FileData {
    Heap(Vec<u8>),
    Mapped { ptr: *const u8, len: usize },
}

// SAFETY: the mapping is private, read-only and only unmapped on drop.
unsafe impl Send for FileData {}
unsafe impl Sync for FileData {}

impl FileData {
    fn map(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len() as usize;
        if len == 0 {
            return Ok(Self::Heap(Vec::new()));
        }
        // SAFETY: fd is valid for the call, the result is checked below.
        let ptr = unsafe {
            libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0)
        };
        if ptr == libc::MAP_FAILED {
            return std::fs::read(path).map(Self::Heap);
        }
        Ok(Self::Mapped { ptr: ptr.cast(), len })
    }
}

impl Deref for FileData {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v,
            // SAFETY: ptr/len describe a live mapping owned by self.
            Self::Mapped { ptr, len } => unsafe { std::slice::from_raw_parts(*ptr, *len) },
        }
    }
}

impl Drop for FileData {
    fn drop(&mut self) {
        if let Self::Mapped { ptr, len } = *self {
            // SAFETY: ptr/len come from a successful mmap.
            unsafe { libc::munmap(ptr.cast_mut().cast(), len) };
        }
    }
}

/// Contents of one asset without a copy, plus where they are stored on disk.
#[derive(Debug, Clone)]
pub struct AssetBytes {
    data: Arc<FileData>,
    /// Position of the asset inside `file`.
    pub range: Range<usize>,
    pub file: PathBuf,
}

impl AssetBytes {
    fn read_file(file: PathBuf) -> Result<Self> {
        let data = std::fs::read(&file)?;
        Ok(Self {
            range: 0..data.len(),
            data: Arc::new(FileData::Heap(data)),
            file,
        })
    }
}

impl Deref for AssetBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.data[self.range.clone()]
    }
}

/// Parsed Wallpaper Engine `.pkg` archive (`PKGV0001`..`PKGV0024`).
#[derive(Debug, Clone)]
pub struct PkgArchive {
    pub version: String,
    data: Arc<FileData>,
    path: PathBuf,
    /// Normalized path (and lowercase alias) -> (offset, len) into `data`.
    entries: AHashMap<String, (usize, usize)>,
    lower_entries: AHashMap<String, (usize, usize)>,
}

impl PkgArchive {
    pub fn open(path: &Path) -> Result<Self> {
        let data = FileData::map(path)
            .with_context(|| format!("failed to read pkg {}", path.display()))?;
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
            if !is_safe_pkg_path(&name) {
                continue;
            }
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
            path: path.to_path_buf(),
            entries,
            lower_entries,
        })
    }

    pub fn get(&self, path: &str) -> Option<&[u8]> {
        self.find(path).map(|range| &self.data[range])
    }

    fn find(&self, path: &str) -> Option<Range<usize>> {
        let norm = normalize_asset_path(path);
        self.entries
            .get(&norm)
            .or_else(|| self.lower_entries.get(&norm.to_ascii_lowercase()))
            .map(|&(off, sz)| off..off + sz)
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
        Self::with_primary_pkg(root_dir, preset_dir, assets_dir, None)
    }

    /// Creates an [`AssetResolver`] with deterministic `.pkg` ordering:
    /// `<primary_file stem>.pkg` (if provided), then `scene.pkg`, then sorted remaining `*.pkg`.
    pub fn with_primary_pkg(
        root_dir: PathBuf,
        preset_dir: Option<PathBuf>,
        assets_dir: PathBuf,
        primary_file: Option<&str>,
    ) -> Result<Self> {
        let mut ordered_paths: Vec<PathBuf> = Vec::new();
        let push_unique = |list: &mut Vec<PathBuf>, candidate: PathBuf| {
            if candidate.is_file() && !list.iter().any(|p| p == &candidate) {
                list.push(candidate);
            }
        };

        if let Some(pf) = primary_file {
            if let Some(stem) = Path::new(pf).file_stem().and_then(|s| s.to_str()) {
                if !stem.is_empty() {
                    push_unique(&mut ordered_paths, root_dir.join(format!("{stem}.pkg")));
                }
            }
        }

        push_unique(&mut ordered_paths, root_dir.join("scene.pkg"));

        if let Ok(rd) = std::fs::read_dir(&root_dir) {
            let mut others: Vec<PathBuf> = rd
                .flatten()
                .map(|ent| ent.path())
                .filter(|p| {
                    p.is_file()
                        && p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("pkg"))
                })
                .collect();
            others.sort();
            for p in others {
                push_unique(&mut ordered_paths, p);
            }
        }

        let mut pkgs = Vec::with_capacity(ordered_paths.len());
        for (idx, p) in ordered_paths.into_iter().enumerate() {
            if idx == 0 {
                pkgs.push(PkgArchive::open(&p)?);
            } else if let Ok(pkg) = PkgArchive::open(&p) {
                pkgs.push(pkg);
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
        self.open_asset(rel_path).map(|asset| asset.to_vec())
    }

    /// Like [`Self::read_bytes`], but assets inside a `.pkg` are not copied.
    pub fn open_asset(&self, rel_path: &str) -> Result<AssetBytes> {
        let norm = normalize_asset_path(rel_path);
        if norm.is_empty() {
            bail!("empty asset path");
        }

        // 0. Absolute path check (e.g. custom user file)
        let abs = Path::new(rel_path);
        if abs.is_absolute() && abs.is_file() {
            return AssetBytes::read_file(abs.to_path_buf());
        }

        // 1. Preset dir
        if let Some(ref pdir) = self.preset_dir {
            let p = pdir.join(&norm);
            if p.is_file() {
                return AssetBytes::read_file(p);
            }
        }

        // 2. Wallpaper root loose file
        let loose = self.root_dir.join(&norm);
        if loose.is_file() {
            return AssetBytes::read_file(loose);
        }

        // 3. Inside scene.pkg
        for pkg in &self.pkgs {
            if let Some(range) = pkg.find(&norm) {
                return Ok(AssetBytes {
                    data: Arc::clone(&pkg.data),
                    range,
                    file: pkg.path.clone(),
                });
            }
        }

        // 4. WE official assets/ dir (exact, then lowercase, then zcompat/)
        for base in [&self.assets_dir, &self.assets_dir.join("zcompat")] {
            let p = base.join(&norm);
            if p.is_file() {
                return AssetBytes::read_file(p);
            }
            let lower = base.join(norm.to_ascii_lowercase());
            if lower.is_file() {
                return AssetBytes::read_file(lower);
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
            if pkg.find(&norm).is_some() {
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
