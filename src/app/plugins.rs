//! Installed plugin bundles. A plugin is copied out of the folder the user
//! chose, so the bytes that were checked are the bytes the host later runs.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha384};

use crate::compat::{PluginManifest, Sandbox, parse_manifest};

pub const MAX_ENTRY_BYTES: u64 = 1024 * 1024;
pub const MAX_BUNDLE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_BUNDLE_FILES: usize = 128;

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub struct PluginStore {
    pub installed: Vec<InstalledPlugin>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct InstalledPlugin {
    pub manifest: PluginManifest,
    /// Where the user found the manifest; shown so an install can be traced.
    pub source: String,
    /// Cached manifest inside the app config directory.
    pub cached_manifest: PathBuf,
    pub enabled: bool,
    /// Capabilities the user left granted in the consent step.
    pub granted: Vec<String>,
}

impl PluginStore {
    pub fn get(&self, id: &str) -> Option<&InstalledPlugin> {
        self.installed
            .iter()
            .find(|plugin| plugin.manifest.id == id)
    }

    pub fn upsert(&mut self, plugin: InstalledPlugin) {
        if let Some(existing) = self
            .installed
            .iter_mut()
            .find(|item| item.manifest.id == plugin.manifest.id)
        {
            *existing = plugin;
        } else {
            self.installed.push(plugin);
        }
    }

    pub fn remove(&mut self, id: &str) -> Option<InstalledPlugin> {
        let index = self
            .installed
            .iter()
            .position(|item| item.manifest.id == id)?;
        Some(self.installed.remove(index))
    }

    pub fn workers(&self) -> impl Iterator<Item = &InstalledPlugin> {
        self.installed.iter().filter(|plugin| {
            plugin.enabled
                && plugin.manifest.sandbox == Sandbox::Worker
                && plugin.granted.iter().any(|cap| cap == "pipeline")
        })
    }
}

pub fn path() -> PathBuf {
    super::settings::config_dir().join("plugins.json")
}

pub fn cache_root() -> PathBuf {
    super::settings::config_dir().join("plugins")
}

pub fn load_from(path: &Path) -> Result<PluginStore, String> {
    let text = std::fs::read_to_string(path).map_err(|error| error.to_string())?;
    serde_json::from_str(&text).map_err(|error| error.to_string())
}

pub fn save_to(path: &Path, store: &PluginStore) -> Result<(), String> {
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

/// Read a manifest and its exact bytes. The bytes are what an install caches,
/// so a manifest changed after consent cannot alter the installed bundle.
pub fn read_manifest_bytes(path: &Path) -> Result<(PluginManifest, Vec<u8>), String> {
    let metadata = std::fs::metadata(path).map_err(|error| error.to_string())?;
    if metadata.len() > crate::compat::MAX_MANIFEST_BYTES as u64 {
        return Err(format!(
            "manifest is {} bytes; the limit is {}",
            metadata.len(),
            crate::compat::MAX_MANIFEST_BYTES
        ));
    }
    let bytes = std::fs::read(path).map_err(|error| error.to_string())?;
    let text = std::str::from_utf8(&bytes).map_err(|error| error.to_string())?;
    let manifest = parse_manifest(text).map_err(|error| error.to_string())?;
    Ok((manifest, bytes))
}

pub fn read_manifest(path: &Path) -> Result<PluginManifest, String> {
    read_manifest_bytes(path).map(|(manifest, _)| manifest)
}

pub fn verify_entry(manifest: &PluginManifest, source_manifest: &Path) -> Result<(), String> {
    let (_, bytes) = checked_entry(manifest, source_manifest)?;
    let _ = bytes;
    Ok(())
}

fn checked_entry(
    manifest: &PluginManifest,
    source_manifest: &Path,
) -> Result<(PathBuf, Vec<u8>), String> {
    let source_dir = source_manifest
        .parent()
        .ok_or_else(|| "the manifest has no parent folder".to_string())?;
    let root = source_dir
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let entry = root.join(&manifest.entry);
    let entry = entry.canonicalize().map_err(|error| error.to_string())?;
    if !entry.starts_with(&root) {
        return Err("the entry escapes the plugin folder".to_string());
    }
    let metadata = std::fs::metadata(&entry).map_err(|error| error.to_string())?;
    if !metadata.is_file() {
        return Err("the entry is not a regular file".to_string());
    }
    if metadata.len() > MAX_ENTRY_BYTES {
        return Err(format!(
            "the entry is {} bytes; the limit is {MAX_ENTRY_BYTES}",
            metadata.len()
        ));
    }
    let bytes = std::fs::read(&entry).map_err(|error| error.to_string())?;
    if let Some(integrity) = &manifest.integrity {
        let expected = integrity
            .strip_prefix("sha384-")
            .ok_or_else(|| "integrity must start with sha384-".to_string())?;
        let actual = base64::engine::general_purpose::STANDARD.encode(Sha384::digest(&bytes));
        if actual != expected {
            return Err("entry does not match the manifest integrity".to_string());
        }
    }
    Ok((entry, bytes))
}

pub fn install(
    manifest: PluginManifest,
    source_manifest: &Path,
    manifest_bytes: &[u8],
    granted: Vec<String>,
) -> Result<InstalledPlugin, String> {
    install_into(
        &cache_root(),
        manifest,
        source_manifest,
        manifest_bytes,
        granted,
    )
}

/// Copy the checked bundle into `cache_root/<id>`.
pub fn install_into(
    cache_root: &Path,
    manifest: PluginManifest,
    source_manifest: &Path,
    manifest_bytes: &[u8],
    granted: Vec<String>,
) -> Result<InstalledPlugin, String> {
    let source_manifest = source_manifest
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let source_dir = source_manifest
        .parent()
        .ok_or_else(|| "the manifest has no parent folder".to_string())?
        .to_path_buf();
    let (_entry, _bytes) = checked_entry(&manifest, &source_manifest)?;
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    std::fs::create_dir_all(cache_root).map_err(|error| error.to_string())?;
    let temp = cache_root.join(format!(".install-{}-{stamp}", manifest.id));
    if let Err(error) = copy_bundle(&source_dir, &temp, &manifest, manifest_bytes) {
        let _ = std::fs::remove_dir_all(&temp);
        return Err(error);
    }
    let target = cache_root.join(&manifest.id);
    if target.exists() {
        std::fs::remove_dir_all(&target).map_err(|error| error.to_string())?;
    }
    std::fs::rename(&temp, &target).map_err(|error| {
        let _ = std::fs::remove_dir_all(&temp);
        error.to_string()
    })?;
    let granted = manifest
        .caps
        .iter()
        .filter(|cap| granted.iter().any(|item| item == *cap))
        .cloned()
        .collect();
    Ok(InstalledPlugin {
        manifest,
        source: source_manifest.display().to_string(),
        cached_manifest: target.join("plugin.json"),
        enabled: true,
        granted,
    })
}

fn copy_bundle(
    source_dir: &Path,
    target_dir: &Path,
    manifest: &PluginManifest,
    manifest_bytes: &[u8],
) -> Result<(), String> {
    std::fs::create_dir_all(target_dir).map_err(|error| error.to_string())?;
    let root = source_dir
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let mut pending = vec![root.clone()];
    let mut files = 0usize;
    let mut bytes = 0u64;
    while let Some(dir) = pending.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let path = entry.path();
            let file_type = entry.file_type().map_err(|error| error.to_string())?;
            if file_type.is_symlink() {
                return Err("the plugin folder contains a symbolic link".to_string());
            }
            if file_type.is_dir() {
                pending.push(path);
                continue;
            }
            if !file_type.is_file() {
                continue;
            }
            let canonical = path.canonicalize().map_err(|error| error.to_string())?;
            if !canonical.starts_with(&root) {
                return Err("a plugin file escapes the plugin folder".to_string());
            }
            files += 1;
            if files > MAX_BUNDLE_FILES {
                return Err(format!("the plugin has more than {MAX_BUNDLE_FILES} files"));
            }
            let size = entry.metadata().map_err(|error| error.to_string())?.len();
            bytes = bytes.saturating_add(size);
            if bytes > MAX_BUNDLE_BYTES {
                return Err(format!(
                    "the plugin bundle exceeds {MAX_BUNDLE_BYTES} bytes"
                ));
            }
            let relative = canonical
                .strip_prefix(&root)
                .map_err(|_| "a plugin file escapes the plugin folder".to_string())?;
            let destination = target_dir.join(relative);
            if let Some(parent) = destination.parent() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            std::fs::copy(&canonical, &destination).map_err(|error| error.to_string())?;
        }
    }
    std::fs::write(target_dir.join("plugin.json"), manifest_bytes)
        .map_err(|error| error.to_string())?;
    // The copied entry must still be where the cached manifest says it is.
    let cached_manifest = target_dir.join("plugin.json");
    checked_entry(manifest, &cached_manifest)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_a_checked_worker_and_rejects_a_changed_entry() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-plugin-install-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let source = dir.join("source");
        std::fs::create_dir_all(&source).unwrap();
        let code = b"export default { activate() {} };\n";
        std::fs::write(source.join("index.js"), code).unwrap();
        let digest = base64::engine::general_purpose::STANDARD.encode(Sha384::digest(code));
        let manifest_text = format!(
            r#"{{"id":"test.demo","name":"Demo","version":"1.0.0","api":2,"entry":"index.js","caps":["pipeline"],"sandbox":"worker","integrity":"sha384-{digest}"}}"#
        );
        let manifest_path = source.join("plugin.json");
        std::fs::write(&manifest_path, &manifest_text).unwrap();
        let (manifest, manifest_bytes) = read_manifest_bytes(&manifest_path).unwrap();
        // The consent card approved this text; changing the source manifest
        // before install must not change the cached bytes.
        std::fs::write(&manifest_path, b"{}").unwrap();
        let cache = dir.join("cache");
        let installed = install_into(
            &cache,
            manifest.clone(),
            &manifest_path,
            &manifest_bytes,
            vec!["pipeline".into()],
        )
        .unwrap();
        assert!(installed.cached_manifest.is_file());
        assert_eq!(
            std::fs::read_to_string(&installed.cached_manifest).unwrap(),
            manifest_text
        );
        assert_eq!(installed.granted, vec!["pipeline".to_string()]);

        std::fs::write(source.join("index.js"), b"changed").unwrap();
        let error =
            install_into(&cache, manifest, &manifest_path, &manifest_bytes, vec![]).unwrap_err();
        assert!(error.contains("integrity"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn installed(id: &str, sandbox: Sandbox, enabled: bool, granted: &[&str]) -> InstalledPlugin {
        InstalledPlugin {
            manifest: PluginManifest {
                id: id.to_string(),
                name: id.to_string(),
                version: "1.0.0".to_string(),
                api: crate::compat::PLUGIN_API,
                description: None,
                descriptions: Default::default(),
                entry: "index.js".to_string(),
                integrity: None,
                caps: vec!["pipeline".to_string()],
                sandbox,
                requires: Default::default(),
            },
            source: "source".to_string(),
            cached_manifest: std::path::PathBuf::from("cached/plugin.json"),
            enabled,
            granted: granted.iter().map(|cap| cap.to_string()).collect(),
        }
    }

    #[test]
    fn workers_need_the_worker_sandbox_and_pipeline_grant() {
        let store = PluginStore {
            installed: vec![
                installed("test.page", Sandbox::Page, true, &["pipeline"]),
                installed("test.worker", Sandbox::Worker, true, &[]),
                installed("test.disabled", Sandbox::Worker, false, &["pipeline"]),
                installed("test.runner", Sandbox::Worker, true, &["pipeline"]),
            ],
        };
        let ids: Vec<&str> = store
            .workers()
            .map(|plugin| plugin.manifest.id.as_str())
            .collect();
        assert_eq!(ids, vec!["test.runner"]);
    }

    #[test]
    fn refuses_an_entry_outside_the_manifest_folder() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-plugin-escape-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("source")).unwrap();
        std::fs::write(
            dir.join("plugin.json"),
            r#"{"id":"test.escape","name":"Escape","version":"1.0.0","api":2,"entry":"../outside.js","caps":["pipeline"],"sandbox":"worker"}"#,
        )
        .unwrap();
        let path = dir.join("plugin.json");
        assert!(read_manifest(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
