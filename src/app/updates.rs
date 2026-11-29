//! Signed-by-checksum application updates from the fixed Releases source.
//!
//! A downloaded package is staged under the user config directory. The
//! executable is replaced on the next launch, after the running process no
//! longer holds a lock on it, with the previous executable kept for rollback.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use serde::{Deserialize, Serialize};

use super::downloads;
use super::runtimes;
use super::settings;

#[derive(Clone, Debug, Deserialize)]
pub struct Release {
    pub tag_name: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub body: String,
    #[serde(default)]
    pub assets: Vec<ReleaseAsset>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ReleaseAsset {
    pub name: String,
    pub size: u64,
    pub browser_download_url: String,
    #[serde(default)]
    pub digest: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PendingUpdate {
    pub version: String,
    pub staged: PathBuf,
    pub executable: PathBuf,
    pub package: String,
}

pub fn current_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

pub fn release_source() -> String {
    std::env::var("MANGASCALE_RELEASES_URL").unwrap_or_else(|_| runtimes::UPDATES_API.to_string())
}

/// Check the fixed repository release endpoint. The environment override is
/// only for controlled release fixtures and local verification.
pub fn check_latest() -> Result<Release, String> {
    let url = release_source();
    let response = ureq::get(&url)
        .header("User-Agent", "MangaScale")
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|error| format!("could not check for updates: {error}"))?;
    let body = response
        .into_body()
        .read_to_string()
        .map_err(|error| format!("could not read the update response: {error}"))?;
    serde_json::from_str(&body).map_err(|error| format!("invalid update response: {error}"))
}

pub fn latest_update(release: &Release) -> Option<&ReleaseAsset> {
    release.assets.iter().find(|asset| {
        let name = asset.name.to_ascii_lowercase();
        name.ends_with(".zip") && (name.contains("win64") || name.contains("windows"))
    })
}

pub fn is_newer(candidate: &str, current: &str) -> bool {
    fn parts(value: &str) -> Vec<u64> {
        value
            .trim_start_matches('v')
            .split(['.', '-', '+'])
            .take(3)
            .map(|part| part.parse::<u64>().unwrap_or(0))
            .collect()
    }
    let candidate = parts(candidate);
    let current = parts(current);
    candidate > current
}

fn digest_sha256(value: &Option<String>) -> Result<String, String> {
    let digest = value.as_deref().unwrap_or_default();
    let hash = digest
        .strip_prefix("sha256:")
        .ok_or_else(|| "the release asset has no SHA-256 digest".to_string())?;
    if hash.len() != 64 || !hash.chars().all(|character| character.is_ascii_hexdigit()) {
        return Err("the release asset has an invalid SHA-256 digest".to_string());
    }
    Ok(hash.to_ascii_lowercase())
}

pub fn stage_update(
    release: &Release,
    cancel: &AtomicBool,
    progress: impl FnMut(downloads::DownloadProgress),
) -> Result<PendingUpdate, String> {
    if !is_newer(&release.tag_name, current_version()) {
        return Err(format!(
            "{} is not newer than {}",
            release.tag_name,
            current_version()
        ));
    }
    let asset = latest_update(release)
        .ok_or_else(|| "this release has no Windows x64 package".to_string())?;
    let hash = digest_sha256(&asset.digest)?;
    let version = release.tag_name.trim_start_matches('v').to_string();
    let root = settings::config_dir().join("updates");
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let archive = root.join(format!("{version}.zip"));
    downloads::download_file(
        &asset.browser_download_url,
        &archive,
        Some(&hash),
        Some(asset.size),
        cancel,
        progress,
    )?;
    let staged = root.join(format!("{version}.staged"));
    let _ = fs::remove_dir_all(&staged);
    downloads::extract_zip(&archive, &staged)?;
    let executable =
        std::env::current_exe().map_err(|error| format!("could not locate MangaScale: {error}"))?;
    if !staged
        .join(executable.file_name().unwrap_or_default())
        .is_file()
    {
        return Err("the update package does not contain the MangaScale executable".to_string());
    }
    let pending = PendingUpdate {
        version,
        staged,
        executable,
        package: asset.name.clone(),
    };
    write_pending(&pending)?;
    Ok(pending)
}

pub fn pending_path() -> PathBuf {
    settings::config_dir().join("updates").join("pending.json")
}

pub fn write_pending(pending: &PendingUpdate) -> Result<(), String> {
    let path = pending_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let text = serde_json::to_string_pretty(pending).map_err(|error| error.to_string())?;
    let temporary = crate::fsutil::temp_path(&path);
    fs::write(&temporary, text).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        error.to_string()
    })?;
    crate::fsutil::replace_file(&temporary, &path).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        error.to_string()
    })
}

pub fn read_pending() -> Option<PendingUpdate> {
    let text = fs::read_to_string(pending_path()).ok()?;
    serde_json::from_str(&text).ok()
}

/// Apply a staged package before the window starts. The currently running
/// executable is moved aside, then the new files are merged into the install
/// directory. Configuration and model folders are outside the install path.
pub fn apply_pending() -> Result<Option<String>, String> {
    let Some(pending) = read_pending() else {
        return Ok(None);
    };
    apply_pending_at(&pending, Some(&pending_path()))
}

fn apply_pending_at(
    pending: &PendingUpdate,
    pending_file: Option<&Path>,
) -> Result<Option<String>, String> {
    if !pending.staged.is_dir() {
        if let Some(path) = pending_file {
            let _ = fs::remove_file(path);
        }
        return Err("the staged update is missing".to_string());
    }
    let install = pending
        .executable
        .parent()
        .ok_or_else(|| "MangaScale has no install directory".to_string())?
        .to_path_buf();
    let previous_exe = pending.executable.with_file_name(format!(
        "{}.previous",
        pending
            .executable
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("MangaScale.exe")
    ));
    let _ = fs::remove_file(&previous_exe);
    let had_executable = pending.executable.exists();
    if had_executable {
        fs::rename(&pending.executable, &previous_exe)
            .map_err(|error| format!("could not move the running executable aside: {error}"))?;
    }
    let copy_result = copy_tree(&pending.staged, &install);
    if let Err(error) = copy_result {
        if had_executable {
            let _ = fs::rename(&previous_exe, &pending.executable);
        }
        return Err(format!("could not apply the update: {error}"));
    }
    if let Some(path) = pending_file {
        let _ = fs::remove_file(path);
    }
    let _ = fs::remove_dir_all(&pending.staged);
    Ok(Some(pending.version.clone()))
}

fn copy_tree(source: &Path, destination: &Path) -> Result<(), String> {
    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    for entry in fs::read_dir(source).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path();
        let target = destination.join(entry.file_name());
        if path.is_dir() {
            copy_tree(&path, &target)?;
        } else {
            fs::copy(&path, &target)
                .map_err(|error| format!("could not write {}: {error}", target.display()))?;
        }
    }
    Ok(())
}

pub fn read_release_notes(release: &Release) -> &str {
    if release.body.trim().is_empty() {
        &release.name
    } else {
        &release.body
    }
}

/// Parse a release fixture from disk. Used by the verification harness.
#[allow(dead_code)]
pub fn read_release_fixture(path: &Path) -> Result<Release, String> {
    let mut text = String::new();
    fs::File::open(path)
        .map_err(|error| error.to_string())?
        .read_to_string(&mut text)
        .map_err(|error| error.to_string())?;
    serde_json::from_str(&text).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_compare_numerically() {
        assert!(is_newer("v0.2.0", "0.1.0"));
        assert!(is_newer("0.1.10", "0.1.9"));
        assert!(!is_newer("0.1.0", "0.1.0"));
        assert!(!is_newer("v0.0.9", "0.1.0"));
    }

    #[test]
    fn only_windows_zip_assets_are_selected() {
        let release = Release {
            tag_name: "0.2.0".into(),
            name: String::new(),
            body: String::new(),
            assets: vec![
                ReleaseAsset {
                    name: "source.tar.gz".into(),
                    size: 1,
                    browser_download_url: "x".into(),
                    digest: None,
                },
                ReleaseAsset {
                    name: "MangaScale-0.2.0-win64.zip".into(),
                    size: 2,
                    browser_download_url: "y".into(),
                    digest: Some("sha256:".to_string() + &"a".repeat(64)),
                },
            ],
        };
        assert_eq!(
            latest_update(&release).unwrap().name,
            "MangaScale-0.2.0-win64.zip"
        );
    }

    #[test]
    fn staged_tree_is_merged_without_deleting_other_files() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-update-apply-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let staged = dir.join("staged");
        let install = dir.join("install");
        fs::create_dir_all(staged.join("runtime")).unwrap();
        fs::create_dir_all(&install).unwrap();
        fs::write(staged.join("MangaScale.exe"), b"new").unwrap();
        fs::write(staged.join("runtime/new.dll"), b"dll").unwrap();
        fs::write(install.join("MangaScale.exe"), b"old").unwrap();
        fs::write(install.join("keep.txt"), b"keep").unwrap();
        copy_tree(&staged, &install).unwrap();
        assert_eq!(fs::read(install.join("MangaScale.exe")).unwrap(), b"new");
        assert_eq!(fs::read(install.join("keep.txt")).unwrap(), b"keep");
        assert!(install.join("runtime/new.dll").is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pending_update_replaces_the_executable_and_keeps_a_rollback_copy() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-update-pending-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let install = dir.join("install");
        let staged = dir.join("staged");
        fs::create_dir_all(&install).unwrap();
        fs::create_dir_all(&staged).unwrap();
        let executable = install.join("MangaScale.exe");
        fs::write(&executable, b"old").unwrap();
        fs::write(staged.join("MangaScale.exe"), b"new").unwrap();
        fs::write(install.join("settings-adjacent.txt"), b"keep").unwrap();
        let pending = PendingUpdate {
            version: "9.9.9".into(),
            staged: staged.clone(),
            executable: executable.clone(),
            package: "MangaScale-9.9.9-win64.zip".into(),
        };
        apply_pending_at(&pending, None).unwrap();
        assert_eq!(fs::read(&executable).unwrap(), b"new");
        assert_eq!(
            fs::read(install.join("MangaScale.exe.previous")).unwrap(),
            b"old"
        );
        assert_eq!(
            fs::read(install.join("settings-adjacent.txt")).unwrap(),
            b"keep"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
