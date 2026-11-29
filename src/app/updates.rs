//! Checksum-verified application updates installed alongside existing builds.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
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
    release
        .assets
        .iter()
        .find(|asset| asset.name.eq_ignore_ascii_case("MangaScale-base.zip"))
        .or_else(|| {
            release.assets.iter().find(|asset| {
                let name = asset.name.to_ascii_lowercase();
                name.ends_with(".zip") && (name.contains("win64") || name.contains("windows"))
            })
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
    let executable =
        std::env::current_exe().map_err(|error| format!("could not locate MangaScale: {error}"))?;
    let executable = read_pending()
        .filter(|previous| previous.contains_package(&executable))
        .map_or(executable, |previous| previous.executable);
    let staged = loop {
        let directory =
            crate::fsutil::temp_path(&root.join("MangaScale")).with_extension("package");
        match fs::create_dir(&directory) {
            Ok(()) => break directory,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.to_string()),
        }
    };
    let archive = staged.with_extension("zip");
    let pending = PendingUpdate {
        version,
        staged,
        executable,
        package: asset.name.clone(),
    };
    let result = (|| {
        downloads::download_file(
            &asset.browser_download_url,
            &archive,
            Some(&hash),
            Some(asset.size),
            cancel,
            progress,
        )?;
        downloads::extract_zip(&archive, &pending.staged)?;
        if !pending.package_executable().is_file() {
            return Err("the update package does not contain MangaScale.exe".to_string());
        }
        write_pending(&pending)
    })();
    let _ = fs::remove_file(&archive);
    if result.is_err() {
        let _ = fs::remove_dir_all(&pending.staged);
    }
    result?;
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

impl PendingUpdate {
    fn package_executable(&self) -> PathBuf {
        self.staged.join("MangaScale.exe")
    }

    fn contains_package(&self, executable: &Path) -> bool {
        executable
            .parent()
            .filter(|parent| parent.extension().is_some_and(|ext| ext == "package"))
            .and_then(Path::parent)
            .zip(self.staged.parent())
            .is_some_and(|(actual, expected)| same_path(actual, expected))
    }
}

fn same_path(left: &Path, right: &Path) -> bool {
    left.canonicalize()
        .is_ok_and(|left| right.canonicalize().is_ok_and(|right| left == right))
}

pub(crate) fn installation_executable() -> Option<PathBuf> {
    let current = std::env::current_exe().ok()?;
    Some(
        read_pending()
            .filter(|pending| pending.contains_package(&current))
            .map_or(current, |pending| pending.executable),
    )
}

pub fn launch_update() -> Result<bool, String> {
    let Some(pending) = read_pending() else {
        return Ok(false);
    };
    let current = std::env::current_exe().map_err(|error| error.to_string())?;
    launch_update_from(&pending, &current, std::env::args_os().skip(1))
}

fn launch_update_from(
    pending: &PendingUpdate,
    current: &Path,
    args: impl IntoIterator<Item = std::ffi::OsString>,
) -> Result<bool, String> {
    let args: Vec<_> = args.into_iter().collect();
    let target = pending.package_executable();
    if args.iter().any(|arg| arg == "--skip-update")
        || !is_newer(&pending.version, current_version())
        || !(pending.contains_package(current) || same_path(current, &pending.executable))
        || same_path(current, &target)
    {
        return Ok(false);
    }
    let target = target
        .canonicalize()
        .map_err(|error| format!("could not locate the staged update: {error}"))?;
    Command::new(target)
        .args(args)
        .spawn()
        .map_err(|error| format!("could not start the update: {error}"))?;
    Ok(true)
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
    fn prefers_the_package_produced_by_the_release_script() {
        let asset = |name: &str| ReleaseAsset {
            name: name.into(),
            size: 1,
            browser_download_url: String::new(),
            digest: None,
        };
        let release = Release {
            tag_name: "0.2.0".into(),
            name: String::new(),
            body: String::new(),
            assets: vec![asset("MangaScale-win64.zip"), asset("MangaScale-base.zip")],
        };
        assert_eq!(latest_update(&release).unwrap().name, "MangaScale-base.zip");
    }

    #[test]
    fn unusable_update_keeps_the_original_installation() {
        let dir = crate::fsutil::temp_path(&std::env::temp_dir().join("mangascale-update"));
        let install = dir.join("install");
        let staged = dir.join("staged.package");
        fs::create_dir_all(&install).unwrap();
        fs::create_dir_all(&staged).unwrap();
        let executable = install.join("MangaScale.exe");
        fs::write(&executable, b"old").unwrap();
        fs::write(install.join("settings-adjacent.txt"), b"keep").unwrap();
        let pending = PendingUpdate {
            version: "9.9.9".into(),
            staged,
            executable: executable.clone(),
            package: "MangaScale-base.zip".into(),
        };

        assert!(launch_update_from(&pending, &executable, []).is_err());
        fs::write(pending.package_executable(), b"incomplete").unwrap();
        assert!(!launch_update_from(&pending, &executable, ["--skip-update".into()]).unwrap());
        assert!(!launch_update_from(&pending, &pending.package_executable(), []).unwrap());
        assert!(launch_update_from(&pending, &executable, []).is_err());
        assert_eq!(fs::read(&executable).unwrap(), b"old");
        assert_eq!(
            fs::read(install.join("settings-adjacent.txt")).unwrap(),
            b"keep"
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
