//! SceneScript `localStorage`, one JSON file per wallpaper in `$XDG_STATE_HOME/kabe/localstorage`.

use std::path::PathBuf;

use ahash::AHashMap;
use tracing::warn;

fn path(id: &str) -> Option<PathBuf> {
    let state = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .or_else(|| Some(std::env::home_dir()?.join(".local/state")))?;
    let name: String = id.chars().filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')).collect();
    (!name.is_empty()).then(|| state.join("kabe/localstorage").join(name + ".json"))
}

pub fn load(id: &str) -> AHashMap<String, String> {
    path(id)
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<std::collections::HashMap<String, String>>(&b).ok())
        .map(|m| m.into_iter().collect())
        .unwrap_or_default()
}

pub fn save(id: &str, values: &AHashMap<String, String>) {
    let Some(path) = path(id) else {
        return;
    };
    let sorted: std::collections::BTreeMap<_, _> = values.iter().collect();
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(&path, serde_json::to_vec(&sorted)?));
    if let Err(e) = written {
        warn!(path = %path.display(), error = %e, "could not save script storage");
    }
}
