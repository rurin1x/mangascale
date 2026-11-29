//! Persisted preferences. Only choices the user made are stored; a missing or
//! damaged file falls back to defaults instead of blocking startup.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::inference::DeviceChoice;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LanguageChoice {
    #[default]
    System,
    English,
    Russian,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub language: LanguageChoice,
    pub device: DeviceChoice,
    /// ONNX is a compatibility path for existing presets. It is hidden and
    /// unavailable unless the owner explicitly enables this experimental path.
    pub beta_onnx: bool,
}

pub fn config_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("MANGASCALE_CONFIG_DIR") {
        return PathBuf::from(dir);
    }
    if cfg!(windows) {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return PathBuf::from(appdata).join("MangaScale");
        }
    } else if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME") {
        return PathBuf::from(xdg).join("mangascale");
    } else if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".config").join("mangascale");
    }
    PathBuf::from(".mangascale")
}

pub fn settings_path() -> PathBuf {
    config_dir().join("settings.json")
}

pub fn load_from(path: &Path) -> Result<Settings, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    serde_json::from_str(&text).map_err(|error| error.to_string())
}

pub fn save_to(path: &Path, settings: &Settings) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let text = serde_json::to_string_pretty(settings).map_err(|error| error.to_string())?;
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
    fn settings_round_trip() {
        let dir = std::env::temp_dir().join(format!("mangascale-settings-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        let settings = Settings {
            language: LanguageChoice::Russian,
            device: DeviceChoice::Nvidia,
            beta_onnx: true,
        };
        save_to(&path, &settings).unwrap();
        assert_eq!(load_from(&path).unwrap(), settings);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saving_twice_keeps_the_new_settings() {
        let dir = std::env::temp_dir().join(format!("mangascale-overwrite-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        save_to(
            &path,
            &Settings {
                language: LanguageChoice::English,
                device: DeviceChoice::Cpu,
                beta_onnx: false,
            },
        )
        .unwrap();
        let latest = Settings {
            language: LanguageChoice::Russian,
            device: DeviceChoice::Nvidia,
            beta_onnx: false,
        };
        save_to(&path, &latest).unwrap();
        assert_eq!(load_from(&path).unwrap(), latest);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_settings_fall_back_to_defaults() {
        let dir = std::env::temp_dir().join(format!("mangascale-missing-{}", std::process::id()));
        let path = dir.join("settings.json");
        assert!(load_from(&path).is_err());
        assert_eq!(Settings::default().language, LanguageChoice::System);
        assert_eq!(Settings::default().device, DeviceChoice::Auto);
    }
}
