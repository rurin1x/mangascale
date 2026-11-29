//! First-run provisioning from pinned Python and wheel components.
//!
//! A fresh package contains no Python, PyTorch, ONNX Runtime or weights. The
//! setup screen detects the machine, chooses a supported profile, downloads
//! verified components, assembles a private environment, smoke-tests every
//! stock model and activates the runtime atomically.

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use super::downloads::{self, DownloadProgress};
use super::runtimes::{self, ModelPackage, RuntimeBackend};
use super::settings;

pub const CUDA_RUNTIME_ID: &str = runtimes::PYTORCH_RUNTIME_ID;
pub const CPU_RUNTIME_ID: &str = "pytorch-cpu-win64-2.9.1";
const PROBE_TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Clone, Debug, Deserialize)]
pub struct ProvisionLock {
    pub python_version: String,
    pub torch_version: String,
    pub cuda_version: String,
    pub minimum_driver: String,
    pub python: Component,
    pub cpu_torch: Component,
    pub wheels: Vec<Component>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Component {
    pub id: String,
    pub filename: String,
    pub url: String,
    pub sha256: String,
    pub size: u64,
    pub license: String,
}

impl ProvisionLock {
    pub fn torch(&self, kind: ProfileKind) -> &Component {
        if kind == ProfileKind::Cpu {
            &self.cpu_torch
        } else {
            self.wheels
                .iter()
                .find(|wheel| wheel.id == "torch")
                .unwrap_or(&self.cpu_torch)
        }
    }

    pub fn components(&self, kind: ProfileKind) -> Vec<&Component> {
        let torch = self.torch(kind);
        std::iter::once(&self.python)
            .chain(std::iter::once(torch))
            .chain(self.wheels.iter().filter(|wheel| wheel.id != "torch"))
            .collect()
    }

    pub fn download_bytes(&self, kind: ProfileKind) -> u64 {
        self.components(kind)
            .iter()
            .map(|component| component.size)
            .sum()
    }

    pub fn validate(&self) -> Result<(), String> {
        if !self.wheels.iter().any(|wheel| wheel.id == "torch") {
            return Err("the component lock has no CUDA torch wheel".to_string());
        }
        let all = std::iter::once(&self.python)
            .chain(std::iter::once(&self.cpu_torch))
            .chain(self.wheels.iter());
        for component in all {
            if component.size == 0
                || component.sha256.len() != 64
                || !component
                    .sha256
                    .chars()
                    .all(|value| value.is_ascii_hexdigit())
                || component.sha256.chars().all(|value| value == '0')
            {
                return Err(format!(
                    "component {} has no pinned size and checksum",
                    component.id
                ));
            }
        }
        Ok(())
    }
}

pub fn lock() -> Result<ProvisionLock, String> {
    let text = if let Some(path) = std::env::var_os("MANGASCALE_PROVISION_LOCK") {
        fs::read_to_string(PathBuf::from(path))
            .map_err(|error| format!("could not read the provisioning lock: {error}"))?
    } else {
        include_str!("../../assets/provision-lock.json").to_string()
    };
    serde_json::from_str(&text).map_err(|error| format!("invalid provisioning lock: {error}"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Apple,
    Intel,
    Other,
}

#[derive(Clone, Debug)]
pub struct Gpu {
    pub name: String,
    pub vendor: GpuVendor,
    pub driver: Option<String>,
    pub memory_mb: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Hardware {
    pub os: String,
    pub arch: String,
    pub gpus: Vec<Gpu>,
    pub selected: Option<usize>,
    pub detection_note: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProfileKind {
    Cuda,
    Cpu,
    AmdRocm,
    AppleMps,
}

#[derive(Clone, Debug)]
pub struct Profile {
    pub kind: ProfileKind,
    pub display: String,
    pub available: bool,
    pub reason: String,
    pub reason_code: &'static str,
}

pub fn detect_hardware() -> Hardware {
    let os = std::env::consts::OS.to_string();
    let arch = std::env::consts::ARCH.to_string();
    let mut gpus = Vec::new();
    let mut note = None;
    if os == "windows" {
        match nvidia_smi_gpus() {
            Ok(found) => gpus.extend(found),
            Err(error) => note = Some(error),
        }
        if gpus.is_empty() {
            gpus.extend(wmi_gpus());
        }
    } else if os == "macos" {
        gpus.push(Gpu {
            name: "Apple GPU".to_string(),
            vendor: GpuVendor::Apple,
            driver: None,
            memory_mb: None,
        });
    }
    let selected = gpus
        .iter()
        .position(|gpu| gpu.vendor == GpuVendor::Nvidia)
        .or_else(|| (!gpus.is_empty()).then_some(0));
    Hardware {
        os,
        arch,
        gpus,
        selected,
        detection_note: note,
    }
}

fn nvidia_smi_gpus() -> Result<Vec<Gpu>, String> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map_err(|error| format!("nvidia-smi is unavailable: {error}"))?;
    if !output.status.success() {
        return Err("nvidia-smi did not report a usable GPU".to_string());
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split(',').map(str::trim);
        let name = fields.next().unwrap_or("NVIDIA GPU").to_string();
        let driver = fields.next().map(str::to_string);
        let memory_mb = fields.next().and_then(|value| value.parse().ok());
        gpus.push(Gpu {
            name,
            vendor: GpuVendor::Nvidia,
            driver,
            memory_mb,
        });
    }
    Ok(gpus)
}

fn wmi_gpus() -> Vec<Gpu> {
    let script = "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + '|' + $_.DriverVersion }";
    let Ok(output) = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-Command", script])
        .output()
    else {
        return Vec::new();
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut gpus = Vec::new();
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let (name, driver) = line.split_once('|').unwrap_or((line, ""));
        let lower = name.to_ascii_lowercase();
        let vendor = if lower.contains("nvidia") {
            GpuVendor::Nvidia
        } else if lower.contains("amd") || lower.contains("radeon") {
            GpuVendor::Amd
        } else if lower.contains("intel") {
            GpuVendor::Intel
        } else {
            GpuVendor::Other
        };
        gpus.push(Gpu {
            name: name.trim().to_string(),
            vendor,
            driver: (!driver.trim().is_empty()).then(|| driver.trim().to_string()),
            memory_mb: None,
        });
    }
    gpus
}

pub fn profiles(hardware: &Hardware, lock: &ProvisionLock) -> Vec<Profile> {
    let selected = hardware.selected.and_then(|index| hardware.gpus.get(index));
    let nvidia = selected.is_some_and(|gpu| gpu.vendor == GpuVendor::Nvidia)
        || hardware
            .gpus
            .iter()
            .any(|gpu| gpu.vendor == GpuVendor::Nvidia);
    let amd = hardware.gpus.iter().any(|gpu| gpu.vendor == GpuVendor::Amd);
    let apple = hardware
        .gpus
        .iter()
        .any(|gpu| gpu.vendor == GpuVendor::Apple);
    let windows_x64 = hardware.os == "windows" && hardware.arch == "x86_64";
    let driver = selected
        .and_then(|gpu| gpu.driver.as_deref())
        .and_then(version_key);
    let minimum = version_key(&lock.minimum_driver);
    let driver_ok = driver
        .zip(minimum)
        .is_some_and(|(driver, minimum)| driver >= minimum);
    let (cuda_reason, cuda_code) = if !windows_x64 {
        (
            "This build has no verified CUDA runtime for this operating system or architecture."
                .to_string(),
            "unsupported_os",
        )
    } else if !nvidia {
        ("No NVIDIA GPU was detected.".to_string(), "no_nvidia")
    } else if selected.and_then(|gpu| gpu.driver.as_deref()).is_none() {
        (
            "The NVIDIA driver version could not be read.".to_string(),
            "driver_unknown",
        )
    } else if !driver_ok {
        (
            format!(
                "NVIDIA driver {} is older than the supported minimum {}.",
                selected
                    .and_then(|gpu| gpu.driver.clone())
                    .unwrap_or_default(),
                lock.minimum_driver
            ),
            "driver_old",
        )
    } else {
        (String::new(), "")
    };
    let mut result = vec![Profile {
        kind: ProfileKind::Cuda,
        display: format!(
            "PyTorch {} / CUDA {}",
            lock.torch_version, lock.cuda_version
        ),
        available: cuda_reason.is_empty(),
        reason: cuda_reason,
        reason_code: cuda_code,
    }];
    let cpu_available = windows_x64;
    result.push(Profile {
        kind: ProfileKind::Cpu,
        display: format!("PyTorch {} / CPU", lock.torch_version),
        available: cpu_available,
        reason: if cpu_available {
            String::new()
        } else {
            "This build has no verified CPU runtime for this operating system or architecture."
                .to_string()
        },
        reason_code: if cpu_available { "" } else { "unsupported_os" },
    });
    if amd {
        result.push(Profile {
            kind: ProfileKind::AmdRocm,
            display: "AMD ROCm".to_string(),
            available: false,
            reason: "The AMD ROCm profile is not verified for these stock models.".to_string(),
            reason_code: "amd_unverified",
        });
    }
    if apple {
        result.push(Profile {
            kind: ProfileKind::AppleMps,
            display: "Apple Silicon / MPS".to_string(),
            available: false,
            reason: "MPS operator coverage for the stock models is not verified.".to_string(),
            reason_code: "apple_unverified",
        });
    }
    result
}

fn version_key(value: &str) -> Option<Vec<u64>> {
    let parts: Vec<u64> = value
        .split('.')
        .map(|part| {
            part.chars()
                .take_while(|character| character.is_ascii_digit())
                .collect::<String>()
                .parse()
                .ok()
        })
        .collect::<Option<Vec<_>>>()?;
    (!parts.is_empty()).then_some(parts)
}

pub fn stock_models() -> Vec<ModelPackage> {
    runtimes::model_packages()
        .into_iter()
        .filter(|model| model.backend == RuntimeBackend::Pytorch && !model.beta)
        .collect()
}

pub fn setup_required() -> bool {
    runtimes::active_pytorch_runtime().is_none()
        || stock_models()
            .iter()
            .any(|model| runtimes::installed_model(model).is_none())
}

pub fn missing_models() -> Vec<ModelPackage> {
    stock_models()
        .into_iter()
        .filter(|model| runtimes::installed_model(model).is_none())
        .collect()
}

pub fn estimated_bytes(lock: &ProvisionLock, kind: ProfileKind) -> u64 {
    lock.download_bytes(kind) + stock_models().iter().map(|model| model.size).sum::<u64>()
}

fn runtime_id(kind: ProfileKind) -> &'static str {
    if kind == ProfileKind::Cpu {
        CPU_RUNTIME_ID
    } else {
        CUDA_RUNTIME_ID
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupStep {
    Idle,
    Downloading,
    Extracting,
    Model,
    Smoke,
    Ready,
}

#[derive(Clone, Debug)]
pub struct ProvisionProgress {
    pub step: SetupStep,
    pub detail: String,
    pub index: Option<(usize, usize)>,
    pub downloaded: u64,
    pub total: Option<u64>,
}

pub fn install(
    profile: &Profile,
    lock: &ProvisionLock,
    cancel: &AtomicBool,
    mut progress: impl FnMut(ProvisionProgress),
) -> Result<(), String> {
    if !profile.available {
        return Err(profile.reason.clone());
    }
    lock.validate()?;
    if !matches!(profile.kind, ProfileKind::Cuda | ProfileKind::Cpu) {
        return Err("This profile is not implemented.".to_string());
    }
    let needed = estimated_bytes(lock, profile.kind);
    if let Some(free) = downloads::free_space_for(&runtimes::runtimes_dir())
        && free < needed.saturating_add(256 * 1024 * 1024)
    {
        return Err(format!(
            "not enough disk space: {} MB free, {} MB needed",
            free / 1_000_000,
            needed / 1_000_000
        ));
    }
    let active = runtimes::active_pytorch_runtime();
    let installing_runtime = active.is_none();
    if installing_runtime {
        let staging = provision_runtime(lock, profile.kind, cancel, &mut progress)?;
        let models = install_models(cancel, &mut progress)?;
        smoke_models(&staging, &models, profile.kind, cancel, &mut progress)?;
        let version = if profile.kind == ProfileKind::Cpu {
            lock.torch_version
                .split('+')
                .next()
                .unwrap_or(&lock.torch_version)
                .to_string()
        } else {
            lock.torch_version.clone()
        };
        activate_runtime(&staging, &version, runtime_id(profile.kind))?;
    } else {
        let models = install_models(cancel, &mut progress)?;
        let runtime = active.expect("checked above");
        smoke_models(&runtime.root, &models, profile.kind, cancel, &mut progress)?;
    }
    progress(ProvisionProgress {
        step: SetupStep::Ready,
        detail: String::new(),
        index: None,
        downloaded: 0,
        total: None,
    });
    Ok(())
}

fn install_models(
    cancel: &AtomicBool,
    progress: &mut impl FnMut(ProvisionProgress),
) -> Result<Vec<PathBuf>, String> {
    let models = stock_models();
    let mut installed = Vec::new();
    for (index, model) in models.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        progress(ProvisionProgress {
            step: SetupStep::Model,
            detail: model.display.to_string(),
            index: Some((index + 1, models.len())),
            downloaded: 0,
            total: None,
        });
        if let Some(path) = runtimes::installed_model(model) {
            installed.push(path);
            continue;
        }
        let path =
            downloads::download_model(model, cancel, |DownloadProgress { downloaded, total }| {
                progress(ProvisionProgress {
                    step: SetupStep::Model,
                    detail: model.display.to_string(),
                    index: Some((index + 1, models.len())),
                    downloaded,
                    total,
                });
            })?;
        installed.push(path);
    }
    Ok(installed)
}

fn php_component_path(cache: &Path, component: &Component) -> PathBuf {
    cache.join(&component.filename)
}

fn ensure_component(
    cache: &Path,
    component: &Component,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(ProvisionProgress),
) -> Result<PathBuf, String> {
    fs::create_dir_all(cache).map_err(|error| error.to_string())?;
    let path = php_component_path(cache, component);
    if path.is_file() {
        let size_ok = fs::metadata(&path)
            .map(|metadata| metadata.len() == component.size)
            .unwrap_or(false);
        if size_ok && downloads::verify_sha256(&path)?.eq_ignore_ascii_case(&component.sha256) {
            return Ok(path);
        }
        let _ = fs::remove_file(&path);
    }
    progress(ProvisionProgress {
        step: SetupStep::Downloading,
        detail: component.id.clone(),
        index: None,
        downloaded: 0,
        total: Some(component.size),
    });
    downloads::download_file(
        &component.url,
        &path,
        Some(&component.sha256),
        Some(component.size),
        cancel,
        |DownloadProgress { downloaded, total }| {
            progress(ProvisionProgress {
                step: SetupStep::Downloading,
                detail: component.id.clone(),
                index: None,
                downloaded,
                total,
            });
        },
    )?;
    Ok(path)
}

fn provision_runtime(
    lock: &ProvisionLock,
    kind: ProfileKind,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(ProvisionProgress),
) -> Result<PathBuf, String> {
    let root = runtimes::runtimes_dir();
    fs::create_dir_all(&root).map_err(|error| error.to_string())?;
    let id = runtime_id(kind);
    let staging = root.join(format!(".{id}-{}.provision", std::process::id()));
    let _ = fs::remove_dir_all(&staging);
    let cache = settings::config_dir().join("downloads").join("provision");
    let result = (|| -> Result<PathBuf, String> {
        let python = ensure_component(&cache, &lock.python, cancel, progress)?;
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        progress(ProvisionProgress {
            step: SetupStep::Extracting,
            detail: "Python".to_string(),
            index: None,
            downloaded: python_size(&python),
            total: None,
        });
        let python_root = staging.join("python");
        downloads::extract_zip(&python, &python_root)?;
        // The official embeddable distribution ships an isolated path file.
        // Add the assembled site-packages directory without running pip.
        let path_file = python_root.join("python312._pth");
        if let Ok(text) = fs::read_to_string(&path_file) {
            if !text.contains("../site-packages") {
                fs::write(&path_file, format!("{text}\n../site-packages\n"))
                    .map_err(|error| error.to_string())?;
            }
        }
        let site_packages = staging.join("site-packages");
        fs::create_dir_all(&site_packages).map_err(|error| error.to_string())?;
        for wheel in lock
            .components(kind)
            .into_iter()
            .filter(|component| component.id != "cpython")
        {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".to_string());
            }
            let path = ensure_component(&cache, wheel, cancel, progress)?;
            progress(ProvisionProgress {
                step: SetupStep::Extracting,
                detail: wheel.id.clone(),
                index: None,
                downloaded: path.metadata().map(|metadata| metadata.len()).unwrap_or(0),
                total: None,
            });
            extract_wheel(&path, &site_packages, cancel)?;
        }
        let worker_source = worker_source()?;
        let worker_dir = staging.join("worker");
        fs::create_dir_all(&worker_dir).map_err(|error| error.to_string())?;
        fs::copy(&worker_source, worker_dir.join("gfisr-reference.py"))
            .map_err(|error| format!("could not install the worker: {error}"))?;
        fs::write(
            staging.join("runtime.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "id": id,
                "version": lock.torch_version,
                "backend": "pytorch",
                "python": "python/python.exe",
                "worker": "worker/gfisr-reference.py",
                "site_packages": "site-packages"
            }))
            .map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        runtimes::validate_runtime_install(&staging, id)?;
        Ok(staging.clone())
    })();
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    result
}

fn python_size(path: &Path) -> u64 {
    path.metadata().map(|metadata| metadata.len()).unwrap_or(0)
}

fn worker_source() -> Result<PathBuf, String> {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    if let Some(dir) = exe_dir {
        let candidate = dir.join("compat-host").join("gfisr-reference.py");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    let candidate = PathBuf::from("compat-host/gfisr-reference.py");
    candidate
        .is_file()
        .then_some(candidate)
        .ok_or_else(|| "the PyTorch worker was not found next to the application".to_string())
}

fn extract_wheel(wheel: &Path, site_packages: &Path, cancel: &AtomicBool) -> Result<(), String> {
    let file = fs::File::open(wheel).map_err(|error| error.to_string())?;
    let mut zip = zip::ZipArchive::new(file).map_err(|error| error.to_string())?;
    for index in 0..zip.len() {
        if index % 256 == 0 && cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        let mut entry = zip.by_index(index).map_err(|error| error.to_string())?;
        let raw = entry.name().map_err(|error| error.to_string())?.to_string();
        let relative = Path::new(&raw);
        if relative.is_absolute()
            || relative
                .components()
                .any(|component| matches!(component, std::path::Component::ParentDir))
        {
            return Err(format!("wheel entry escapes the destination: {raw}"));
        }
        let (name, output) = if let Some(rest) = raw.split_once(".data/purelib/") {
            (rest.1.to_string(), site_packages.join(rest.1))
        } else if let Some(rest) = raw.split_once(".data/platlib/") {
            (rest.1.to_string(), site_packages.join(rest.1))
        } else if raw.contains(".data/") {
            continue;
        } else {
            (raw.clone(), site_packages.join(relative))
        };
        if entry.is_dir() {
            fs::create_dir_all(&output).map_err(|error| error.to_string())?;
            continue;
        }
        if name.is_empty() {
            continue;
        }
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(|error| error.to_string())?;
        }
        let mut target = fs::File::create(&output).map_err(|error| error.to_string())?;
        std::io::copy(&mut entry, &mut target).map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn smoke_models(
    runtime_root: &Path,
    models: &[PathBuf],
    kind: ProfileKind,
    cancel: &AtomicBool,
    progress: &mut impl FnMut(ProvisionProgress),
) -> Result<(), String> {
    if models.is_empty() {
        return Err("the stock model set is empty".to_string());
    }
    let runtime = runtimes::read_manifest(runtime_root)
        .ok_or_else(|| "the staged runtime manifest is invalid".to_string())?;
    let python = runtime.python();
    let worker = runtime.worker();
    let site_packages = runtime.site_packages();
    for (index, model) in models.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".to_string());
        }
        progress(ProvisionProgress {
            step: SetupStep::Smoke,
            detail: model
                .file_name()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            index: Some((index + 1, models.len())),
            downloaded: 0,
            total: None,
        });
        let mut command = Command::new(&python);
        command
            .arg("-u")
            .arg(&worker)
            .arg("--probe")
            .arg("--device")
            .arg(if kind == ProfileKind::Cpu {
                "cpu"
            } else {
                "cuda"
            })
            .arg("--dtype")
            .arg("float32")
            .arg("--tile")
            .arg("896")
            .arg("--model")
            .arg(model)
            .env("PYTHONUNBUFFERED", "1")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(site) = site_packages.as_ref() {
            command.env("PYTHONPATH", site);
        }
        if let Some(dir) = python.parent() {
            command.current_dir(dir);
        }
        let output = run_with_timeout(command, PROBE_TIMEOUT)?;
        if !output.status.success() {
            return Err(format!(
                "model smoke test failed for {}: {}",
                model.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        if !String::from_utf8_lossy(&output.stdout).contains("PROBE_OK") {
            return Err(format!(
                "model smoke test did not confirm {}",
                model.display()
            ));
        }
    }
    Ok(())
}

fn run_with_timeout(
    mut command: Command,
    timeout: Duration,
) -> Result<std::process::Output, String> {
    let mut child = command
        .spawn()
        .map_err(|error| format!("could not start the smoke test: {error}"))?;
    let started = Instant::now();
    loop {
        match child.try_wait().map_err(|error| error.to_string())? {
            Some(status) => {
                let mut stdout = Vec::new();
                let mut stderr = Vec::new();
                if let Some(mut stream) = child.stdout.take() {
                    stream.read_to_end(&mut stdout).ok();
                }
                if let Some(mut stream) = child.stderr.take() {
                    stream.read_to_end(&mut stderr).ok();
                }
                return Ok(std::process::Output {
                    status,
                    stdout,
                    stderr,
                });
            }
            None if started.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("the model smoke test timed out".to_string());
            }
            None => std::thread::sleep(Duration::from_millis(100)),
        }
    }
}

fn activate_runtime(staging: &Path, version: &str, id: &str) -> Result<(), String> {
    let target = runtimes::runtime_dir(id);
    let root = runtimes::runtimes_dir();
    let backup = root.join(format!(".{id}-{}.previous", std::process::id()));
    let _ = fs::remove_dir_all(&backup);
    let had_previous = target.exists();
    if had_previous {
        fs::rename(&target, &backup)
            .map_err(|error| format!("could not preserve the previous runtime: {error}"))?;
    }
    if let Err(error) = fs::rename(staging, &target) {
        if had_previous {
            let _ = fs::rename(&backup, &target);
        }
        return Err(format!("could not activate the runtime: {error}"));
    }
    let _ = fs::remove_dir_all(&backup);
    fs::write(
        runtimes::runtimes_dir().join("active.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "id": id,
            "torch": version
        }))
        .map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(vendor: GpuVendor, driver: &str) -> Gpu {
        Gpu {
            name: "test".into(),
            vendor,
            driver: Some(driver.into()),
            memory_mb: Some(12282),
        }
    }

    fn lock() -> ProvisionLock {
        serde_json::from_str(include_str!("../../assets/provision-lock.json")).unwrap()
    }

    #[test]
    fn driver_and_vendor_select_cuda() {
        let hardware = Hardware {
            os: "windows".into(),
            arch: "x86_64".into(),
            gpus: vec![gpu(GpuVendor::Nvidia, "610.62")],
            selected: Some(0),
            detection_note: None,
        };
        let selected_profiles = profiles(&hardware, &lock());
        assert!(selected_profiles[0].available);
        assert_eq!(selected_profiles[0].kind, ProfileKind::Cuda);
    }

    #[test]
    fn cpu_profile_is_available_without_a_vendor_gpu() {
        let hardware = Hardware {
            os: "windows".into(),
            arch: "x86_64".into(),
            gpus: Vec::new(),
            selected: None,
            detection_note: None,
        };
        let selected_profiles = profiles(&hardware, &lock());
        let cpu = selected_profiles
            .iter()
            .find(|profile| profile.kind == ProfileKind::Cpu)
            .unwrap();
        assert!(cpu.available);
        assert!(cpu.reason.is_empty());
    }

    #[test]
    fn old_driver_and_amd_are_reported_unavailable() {
        let hardware = Hardware {
            os: "windows".into(),
            arch: "x86_64".into(),
            gpus: vec![gpu(GpuVendor::Nvidia, "400.00")],
            selected: Some(0),
            detection_note: None,
        };
        let selected_profiles = profiles(&hardware, &lock());
        assert!(!selected_profiles[0].available);
        assert!(selected_profiles[0].reason.contains("older"));
        let amd = Hardware {
            os: "windows".into(),
            arch: "x86_64".into(),
            gpus: vec![gpu(GpuVendor::Amd, "1")],
            selected: Some(0),
            detection_note: None,
        };
        let amd_profiles = profiles(&amd, &lock());
        assert!(
            amd_profiles
                .iter()
                .any(|profile| profile.kind == ProfileKind::AmdRocm)
        );
    }

    #[test]
    fn setup_models_cover_every_stock_preset_model() {
        let ids: Vec<_> = stock_models().into_iter().map(|model| model.id).collect();
        assert!(ids.contains(&"4x_wtp_MangaScale_GfisrV2"));
        assert!(ids.contains(&"2x_enhancr_da_smosr_v1"));
        assert!(ids.contains(&"4x_IllustrationJaNai_V3detail_DAT2_28k_bf16"));
    }

    #[test]
    fn the_production_lock_is_pinned() {
        lock().validate().unwrap();
    }

    #[test]
    fn wheel_extraction_handles_purelib_and_rejects_traversal() {
        let directory =
            std::env::temp_dir().join(format!("mangascale-wheel-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        let wheel_path = directory.join("test.whl");
        {
            let file = fs::File::create(&wheel_path).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            zip.start_file("pkg/__init__.py", zip::write::SimpleFileOptions::default())
                .unwrap();
            use std::io::Write;
            zip.write_all(b"value = 1\n").unwrap();
            zip.start_file(
                "test-1.0.data/purelib/extra.py",
                zip::write::SimpleFileOptions::default(),
            )
            .unwrap();
            zip.write_all(b"extra = 2\n").unwrap();
            zip.finish().unwrap();
        }
        let site = directory.join("site-packages");
        let cancel = AtomicBool::new(false);
        extract_wheel(&wheel_path, &site, &cancel).unwrap();
        assert!(site.join("pkg/__init__.py").is_file());
        assert!(site.join("extra.py").is_file());
        let bad = directory.join("bad.whl");
        {
            let file = fs::File::create(&bad).unwrap();
            let mut zip = zip::ZipWriter::new(file);
            zip.start_file("../escape.py", zip::write::SimpleFileOptions::default())
                .unwrap();
            zip.finish().unwrap();
        }
        assert!(extract_wheel(&bad, &site, &cancel).is_err());
        assert!(!directory.join("escape.py").exists());
        let _ = fs::remove_dir_all(&directory);
    }
}
