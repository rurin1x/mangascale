//! User presets and hidden stock presets, stored beside the app settings.
//!
//! The reference editor keeps these in browser storage; a desktop install
//! needs the same choices to survive a restart without a browser. Node data
//! is kept as the editor's JSON so an unknown option is preserved verbatim.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct PresetStore {
    pub user: Vec<UserPreset>,
    pub hidden_stock: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct UserPreset {
    pub id: String,
    pub name: String,
    /// Editor-shaped node objects, exactly as they were saved.
    pub nodes: Vec<serde_json::Value>,
}

impl PresetStore {
    pub fn user(&self, id: &str) -> Option<&UserPreset> {
        self.user.iter().find(|preset| preset.id == id)
    }

    pub fn save_user(&mut self, name: &str, nodes: Vec<serde_json::Value>) -> UserPreset {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_millis())
            .unwrap_or(0);
        let mut id = format!("user-{millis}");
        let mut suffix = 1;
        while self.user.iter().any(|preset| preset.id == id) {
            id = format!("user-{millis}-{suffix}");
            suffix += 1;
        }
        let preset = UserPreset {
            id,
            name: name.trim().to_string(),
            nodes,
        };
        self.user.push(preset.clone());
        preset
    }

    /// Stock presets can only be hidden; user presets are removed outright.
    pub fn delete(&mut self, id: &str) -> bool {
        if id.starts_with("user-") {
            let before = self.user.len();
            self.user.retain(|preset| preset.id != id);
            before != self.user.len()
        } else if !self.hidden_stock.iter().any(|hidden| hidden == id) {
            self.hidden_stock.push(id.to_string());
            true
        } else {
            false
        }
    }

    pub fn restore_stock(&mut self) {
        self.hidden_stock.clear();
    }
}

pub fn path() -> PathBuf {
    super::settings::config_dir().join("presets.json")
}

pub fn load() -> PresetStore {
    load_from(&path()).unwrap_or_default()
}

pub fn load_from(path: &Path) -> Result<PresetStore, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    serde_json::from_str(&text).map_err(|error| error.to_string())
}

pub fn save_to(path: &Path, store: &PresetStore) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let text = serde_json::to_string_pretty(store).map_err(|error| error.to_string())?;
    let temp = crate::fsutil::temp_path(path);
    std::fs::write(&temp, text).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        error.to_string()
    })?;
    crate::fsutil::replace_file(&temp, path).map_err(|error| {
        let _ = std::fs::remove_file(&temp);
        error.to_string()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_and_hidden_presets_survive_a_round_trip() {
        let dir = std::env::temp_dir().join(format!("mangascale-presets-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("presets.json");
        let mut store = PresetStore::default();
        let preset = store.save_user("Mine", vec![serde_json::json!({"type": "level"})]);
        store.delete("color-heavy");
        save_to(&path, &store).unwrap();
        let loaded = load_from(&path).unwrap();
        assert_eq!(loaded.user, vec![preset]);
        assert_eq!(loaded.hidden_stock, vec!["color-heavy"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn corrupt_store_falls_back_to_defaults() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-presets-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("presets.json");
        std::fs::write(&path, "{not json").unwrap();
        assert!(load_from(&path).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
