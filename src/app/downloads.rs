//! Verified downloads and managed asset installation.
//!
//! Every network write lands in a sibling temporary path first. A runtime is
//! unpacked into a staging directory, checked for its declared entry points,
//! and only then swapped into place with the previous copy kept for rollback.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use super::runtimes::{self, ModelPackage, RuntimePackage};

const COPY_BUFFER: usize = 64 * 1024;

pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: Option<u64>,
}

pub fn verify_sha256(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|error| error.to_string())?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; COPY_BUFFER];
    loop {
        let read = file.read(&mut buffer).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_is_known(hash: &str) -> bool {
    !hash.is_empty() && hash.chars().any(|character| character != '0')
}

/// Download `url` to `destination`, cancelling between 64 KiB reads.
pub fn download_file(
    url: &str,
    destination: &Path,
    expected_sha256: Option<&str>,
    expected_size: Option<u64>,
    cancel: &AtomicBool,
    mut progress: impl FnMut(DownloadProgress),
) -> Result<(), String> {
    if url.trim().is_empty() {
        return Err("download URL is empty".to_string());
    }
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    if let Some(expected) = expected_size.filter(|size| *size > 0)
        && let Some(free) = free_space(destination)
        && free < expected.saturating_add(128 * 1024 * 1024)
    {
        return Err(format!(
            "not enough disk space: {} MB free, {} MB needed",
            free / 1_000_000,
            expected / 1_000_000
        ));
    }
    let temporary = crate::fsutil::temp_path(destination);
    let result = (|| -> Result<(), String> {
        let mut output = File::create(&temporary).map_err(|error| error.to_string())?;
        let mut hasher = Sha256::new();
        let mut downloaded = 0u64;
        let mut total = expected_size.filter(|size| *size > 0);

        if let Some(path) = file_url_path(url) {
            let mut input = File::open(&path)
                .map_err(|error| format!("could not read {}: {error}", path.display()))?;
            let length = input.metadata().ok().map(|metadata| metadata.len());
            total = length.or(total);
            copy_verified(
                &mut input,
                &mut output,
                &mut hasher,
                &mut downloaded,
                total,
                cancel,
                &mut progress,
            )?;
        } else if url.starts_with("http://") || url.starts_with("https://") {
            let agent = ureq::Agent::config_builder()
                .timeout_connect(Some(Duration::from_secs(30)))
                .timeout_recv_response(Some(Duration::from_secs(60)))
                .timeout_per_read(Some(Duration::from_secs(60)))
                .build()
                .new_agent();
            let response = agent
                .get(url)
                .header("User-Agent", "MangaScale")
                .call()
                .map_err(|error| format!("download failed: {error}"))?;
            let body = response.into_body();
            total = body.content_length().or(total);
            let mut reader = body.into_reader();
            copy_verified(
                &mut reader,
                &mut output,
                &mut hasher,
                &mut downloaded,
                total,
                cancel,
                &mut progress,
            )?;
        } else {
            return Err(format!("unsupported download URL: {url}"));
        }

        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        output.flush().map_err(|error| error.to_string())?;
        output.sync_all().map_err(|error| error.to_string())?;
        drop(output);
        if let Some(expected) = expected_size.filter(|size| *size > 0)
            && downloaded != expected
        {
            return Err(format!(
                "downloaded {downloaded} bytes, expected {expected}"
            ));
        }
        if let Some(expected) = expected_sha256.filter(|value| hash_is_known(value)) {
            let actual = format!("{:x}", hasher.finalize());
            if !actual.eq_ignore_ascii_case(expected) {
                return Err(format!(
                    "checksum mismatch: got {actual}, expected {expected}"
                ));
            }
        }
        crate::fsutil::replace_file(&temporary, destination).map_err(|error| error.to_string())?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

fn copy_verified(
    input: &mut impl Read,
    output: &mut impl Write,
    hasher: &mut Sha256,
    downloaded: &mut u64,
    total: Option<u64>,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(DownloadProgress),
) -> Result<(), String> {
    let mut buffer = [0u8; COPY_BUFFER];
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        let read = input.read(&mut buffer).map_err(|error| error.to_string())?;
        if read == 0 {
            break;
        }
        output
            .write_all(&buffer[..read])
            .map_err(|error| error.to_string())?;
        hasher.update(&buffer[..read]);
        *downloaded += read as u64;
        progress(DownloadProgress {
            downloaded: *downloaded,
            total,
        });
    }
    Ok(())
}

/// `file:///C:/...` and `file://server/share/...` are accepted for local
/// release fixtures and offline installs.
fn file_url_path(url: &str) -> Option<PathBuf> {
    let rest = url.strip_prefix("file://")?;
    if rest.is_empty() {
        return None;
    }
    let decoded = percent_decode(rest);
    #[cfg(windows)]
    {
        let bytes = decoded.as_bytes();
        if bytes.len() >= 3 && bytes[0] == b'/' && bytes[2] == b':' {
            return Some(PathBuf::from(&decoded[1..]));
        }
    }
    Some(PathBuf::from(decoded))
}

fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[index + 1]), hex(bytes[index + 2]))
        {
            decoded.push(high * 16 + low);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(windows)]
fn free_space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;

    let mut candidate = path.to_path_buf();
    while !candidate.exists() {
        candidate = candidate.parent()?.to_path_buf();
    }
    let wide: Vec<u16> = candidate
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut available = 0u64;
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut available,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(available)
}

#[cfg(not(windows))]
fn free_space(_path: &Path) -> Option<u64> {
    None
}

pub fn free_space_for(path: &Path) -> Option<u64> {
    free_space(path)
}

pub fn download_runtime(
    package: &RuntimePackage,
    cancel: &AtomicBool,
    progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    if !hash_is_known(package.sha256) || package.size == 0 {
        return Err("this runtime asset has no published checksum".to_string());
    }
    let destination = super::settings::config_dir()
        .join("downloads")
        .join(format!("{}.zip", package.id));
    download_file(
        package.url,
        &destination,
        Some(package.sha256),
        Some(package.size),
        cancel,
        progress,
    )?;
    Ok(destination)
}

pub fn install_runtime_archive(
    archive: &Path,
    package: &RuntimePackage,
) -> Result<PathBuf, String> {
    install_runtime_archive_at(archive, package, &runtimes::runtimes_dir())
}

fn install_runtime_archive_at(
    archive: &Path,
    package: &RuntimePackage,
    root: &Path,
) -> Result<PathBuf, String> {
    if !archive.is_file() {
        return Err(format!("runtime archive is missing: {}", archive.display()));
    }
    fs::create_dir_all(root).map_err(|error| error.to_string())?;
    let staging = root.join(format!(".{}-{}.install", package.id, std::process::id()));
    let _ = fs::remove_dir_all(&staging);
    let result = (|| -> Result<PathBuf, String> {
        extract_zip(archive, &staging)?;
        runtimes::validate_runtime_install(&staging, package.id)?;
        let target = root.join(package.id);
        let backup = root.join(format!(".{}-{}.previous", package.id, std::process::id()));
        let _ = fs::remove_dir_all(&backup);
        let had_previous = target.exists();
        if had_previous {
            fs::rename(&target, &backup)
                .map_err(|error| format!("could not move the previous runtime aside: {error}"))?;
        }
        if let Err(error) = fs::rename(&staging, &target) {
            if had_previous {
                let _ = fs::rename(&backup, &target);
            }
            return Err(format!("could not activate the runtime: {error}"));
        }
        let _ = fs::remove_dir_all(&backup);
        Ok(target)
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

pub fn install_model_file(
    source: &Path,
    package: Option<&ModelPackage>,
) -> Result<PathBuf, String> {
    if !source.is_file() {
        return Err(format!("model file is missing: {}", source.display()));
    }
    let filename = source
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "model file has no usable name".to_string())?;
    if !runtimes::is_installation_candidate(filename) {
        return Err(format!("unsupported model file: {filename}"));
    }
    if let Some(package) = package {
        let actual = verify_sha256(source)?;
        if !actual.eq_ignore_ascii_case(package.sha256) {
            return Err(format!(
                "model checksum mismatch: got {actual}, expected {}",
                package.sha256
            ));
        }
    }
    let directory = crate::app::models_dir();
    fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
    let destination = directory.join(filename);
    if source == destination {
        return Ok(destination);
    }
    let temporary = crate::fsutil::temp_path(&destination);
    fs::copy(source, &temporary).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        error.to_string()
    })?;
    crate::fsutil::replace_file(&temporary, &destination).map_err(|error| {
        let _ = fs::remove_file(&temporary);
        error.to_string()
    })?;
    Ok(destination)
}

pub fn download_model(
    package: &ModelPackage,
    cancel: &AtomicBool,
    progress: impl FnMut(DownloadProgress),
) -> Result<PathBuf, String> {
    let root = super::settings::config_dir().join("downloads");
    let asset_name = if package.archive {
        format!("{}.tar.xz", package.id)
    } else {
        package.filename.to_string()
    };
    let asset = root.join(asset_name);
    download_file(
        package.url,
        &asset,
        Some(package.sha256),
        Some(package.size),
        cancel,
        progress,
    )?;
    if package.archive {
        let staging = root.join(format!(".{}.unpack", package.id));
        let _ = fs::remove_dir_all(&staging);
        let result = extract_tar_xz(&asset, &staging).and_then(|_| {
            let extracted = find_file_named(&staging, package.filename)
                .ok_or_else(|| format!("archive does not contain {}", package.filename))?;
            install_model_file(&extracted, None)
        });
        let _ = fs::remove_dir_all(&staging);
        result
    } else {
        install_model_file(&asset, Some(package))
    }
}

fn find_file_named(root: &Path, name: &str) -> Option<PathBuf> {
    let mut stack = vec![root.to_path_buf()];
    while let Some(directory) = stack.pop() {
        for entry in fs::read_dir(directory).ok()?.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.file_name().and_then(|value| value.to_str()) == Some(name) {
                return Some(path);
            }
        }
    }
    None
}

fn extract_tar_xz(archive: &Path, destination: &Path) -> Result<(), String> {
    use std::io::{BufReader, Cursor};
    let mut compressed = BufReader::new(File::open(archive).map_err(|error| error.to_string())?);
    let mut unpacked = Vec::new();
    lzma_rs::xz_decompress(&mut compressed, &mut unpacked)
        .map_err(|error| format!("could not unpack xz: {error}"))?;
    let mut tar = tar::Archive::new(Cursor::new(unpacked));
    tar.set_preserve_permissions(false);
    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    for entry in tar.entries().map_err(|error| error.to_string())? {
        let mut entry = entry.map_err(|error| error.to_string())?;
        let path = entry.path().map_err(|error| error.to_string())?;
        if path.is_absolute()
            || path
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!(
                "archive entry escapes the destination: {}",
                path.display()
            ));
        }
        entry
            .unpack_in(destination)
            .map_err(|error| format!("could not unpack model archive: {error}"))?;
    }
    Ok(())
}

/// Extract a ZIP without allowing entries to escape the destination.
pub fn is_safe_archive_member(name: &str) -> bool {
    let relative = Path::new(name);
    !relative.is_absolute()
        && !relative.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir | std::path::Component::Prefix(_)
            )
        })
}

pub fn extract_zip(archive: &Path, destination: &Path) -> Result<(), String> {
    let file = File::open(archive).map_err(|error| error.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|error| error.to_string())?;
    fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|error| error.to_string())?;
        let name = entry.name().map_err(|error| error.to_string())?.to_string();
        if !is_safe_archive_member(&name) {
            return Err(format!("archive entry escapes the destination: {name}"));
        }
        let relative = Path::new(&name);
        if name.is_empty() {
            continue;
        }
        let output = destination.join(relative);
        if entry.is_dir() {
            fs::create_dir_all(&output).map_err(|error| error.to_string())?;
            continue;
        }
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let mut target = File::create(&output).map_err(|error| error.to_string())?;
        std::io::copy(&mut entry, &mut target).map_err(|error| error.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mangascale-downloads-{label}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn file_download_checks_size_and_hash() {
        let dir = temp_dir("hash");
        let source = dir.join("source.bin");
        fs::write(&source, b"mangascale").unwrap();
        let hash = verify_sha256(&source).unwrap();
        let target = dir.join("nested/target.bin");
        let cancel = AtomicBool::new(false);
        let url = format!("file:///{}", source.to_string_lossy().replace('\\', "/"));
        let mut seen = 0;
        download_file(&url, &target, Some(&hash), Some(10), &cancel, |progress| {
            seen = seen.max(progress.downloaded);
        })
        .unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"mangascale");
        assert_eq!(seen, 10);
        assert!(
            download_file(&url, &target, Some(&"1".repeat(64)), None, &cancel, |_| {}).is_err()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancelled_download_leaves_no_result() {
        let dir = temp_dir("cancel");
        let source = dir.join("source.bin");
        fs::write(&source, vec![7u8; COPY_BUFFER * 2]).unwrap();
        let target = dir.join("target.bin");
        let cancel = AtomicBool::new(true);
        let url = format!("file:///{}", source.to_string_lossy().replace('\\', "/"));
        assert!(download_file(&url, &target, None, None, &cancel, |_| {}).is_err());
        assert!(!target.exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn zip_extraction_rejects_parent_entries() {
        let dir = temp_dir("zip");
        let archive_path = dir.join("bad.zip");
        let file = File::create(&archive_path).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        zip.start_file("../escape.txt", zip::write::SimpleFileOptions::default())
            .unwrap();
        zip.write_all(b"no").unwrap();
        zip.finish().unwrap();
        let output = dir.join("out");
        assert!(extract_zip(&archive_path, &output).is_err());
        assert!(!dir.join("escape.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn runtime_archive_activates_only_after_validation() {
        let dir = temp_dir("runtime");
        let archive = dir.join("runtime.zip");
        let file = File::create(&archive).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        for (name, bytes) in [
            (
                "runtime.json",
                b"{\"id\":\"pytorch-cu130-win64-2.9.1\",\"version\":\"test\",\"backend\":\"pytorch\",\"python\":\"python/python.exe\",\"worker\":\"worker/w.py\"}".as_slice(),
            ),
            ("python/python.exe", b"python".as_slice()),
            ("worker/w.py", b"worker".as_slice()),
        ] {
            zip.start_file(name, zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.write_all(bytes).unwrap();
        }
        zip.finish().unwrap();
        let package = runtimes::runtime_packages()
            .into_iter()
            .find(|package| package.backend == runtimes::RuntimeBackend::Pytorch)
            .unwrap();
        let root = dir.join("runtimes");
        let installed = install_runtime_archive_at(&archive, &package, &root).unwrap();
        assert_eq!(installed, root.join(package.id));
        assert!(installed.join("worker/w.py").is_file());
        assert!(
            !root
                .join(format!(".{}-{}.install", package.id, std::process::id()))
                .exists()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn xz_model_archive_extracts_the_declared_file() {
        let dir = temp_dir("tarxz");
        let staging = dir.join("staging");
        fs::create_dir_all(staging.join("models")).unwrap();
        fs::write(staging.join("models").join("weights.pth"), b"weights").unwrap();
        let mut tar_bytes = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_bytes);
            builder
                .append_dir_all("models", staging.join("models"))
                .unwrap();
            builder.finish().unwrap();
        }
        let archive = dir.join("weights.tar.xz");
        let mut output = File::create(&archive).unwrap();
        lzma_rs::xz_compress(&mut &tar_bytes[..], &mut output).unwrap();
        drop(output);
        let unpacked = dir.join("unpacked");
        extract_tar_xz(&archive, &unpacked).unwrap();
        assert_eq!(
            fs::read(unpacked.join("models/weights.pth")).unwrap(),
            b"weights"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
