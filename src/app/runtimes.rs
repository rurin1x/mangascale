//! Managed inference runtimes and model downloads.
//!
//! The base application ships without a Python installation, PyTorch or ONNX
//! Runtime. Runtimes and weights are separate, versioned assets. Nothing in
//! this module assumes an interpreter or GPU library on the user's PATH.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::settings;

pub const UPDATES_REPOSITORY: &str = "rurin1x/mangascale";
pub const UPDATES_API: &str = "https://api.github.com/repos/rurin1x/mangascale/releases/latest";
pub const RUNTIME_RELEASE_TAG: &str = "pytorch-runtime-2.7.1-cu118";
pub const MODEL_RELEASE_TAG: &str = "models-v1";
pub const PYTORCH_RUNTIME_ID: &str = "pytorch-cu118-win64-2.7.1";
pub const ONNX_RUNTIME_ID: &str = "onnxruntime-cu12-win64-1.23.2";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeBackend {
    Pytorch,
    Onnx,
}

impl RuntimeBackend {
    pub fn label(self) -> &'static str {
        match self {
            RuntimeBackend::Pytorch => "PyTorch",
            RuntimeBackend::Onnx => "ONNX Runtime",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuntimePackage {
    pub id: &'static str,
    pub display: &'static str,
    pub version: &'static str,
    pub backend: RuntimeBackend,
    pub platform: &'static str,
    pub accelerator: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub installed_size: u64,
    pub license: &'static str,
    /// Advertised ONNX compatibility path. Hidden while Beta ONNX is off.
    pub beta: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPackage {
    pub id: &'static str,
    pub display: &'static str,
    pub runtime: &'static str,
    pub backend: RuntimeBackend,
    pub filename: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
    pub license: &'static str,
    pub source: &'static str,
    pub origin: &'static str,
    /// The URL is a `.tar.xz` containing `filename`.
    pub archive: bool,
    pub beta: bool,
}

/// Release asset URL for an asset in this repository. The tag is pinned so a
/// renamed latest release cannot silently change what is installed.
pub fn release_url(tag: &str, asset: &str) -> String {
    format!("https://github.com/{UPDATES_REPOSITORY}/releases/download/{tag}/{asset}")
}

pub fn runtime_packages() -> Vec<RuntimePackage> {
    vec![
        RuntimePackage {
            id: PYTORCH_RUNTIME_ID,
            display: "PyTorch CUDA",
            version: "2.7.1 / CUDA 11.8",
            backend: RuntimeBackend::Pytorch,
            platform: "Windows x64",
            accelerator: "NVIDIA CUDA",
            url: "https://github.com/rurin1x/mangascale/releases/download/pytorch-runtime-2.7.1-cu118/runtime-pytorch-2.7.1-cu118-win64.zip",
            // Filled by scripts/build-runtime.py and verified by install.
            sha256: "5ff409de545f2aa5ceba9bb3fe9958e08ec244dae07a8e64b29d6d1b08a3635b",
            size: 2_787_483_932,
            installed_size: 4_600_000_000,
            license: "BSD-3-Clause and component licenses",
            beta: false,
        },
        RuntimePackage {
            id: ONNX_RUNTIME_ID,
            display: "ONNX Runtime CUDA",
            version: "1.23.2 / CUDA 12",
            backend: RuntimeBackend::Onnx,
            platform: "Windows x64",
            accelerator: "NVIDIA CUDA",
            url: "https://github.com/rurin1x/mangascale/releases/download/onnx-runtime-1.23.2/runtime-onnx-cu12-1.23.2-win64.zip",
            sha256: "bab4f9c720816403f5749c641205f19cb32166ebd07776a3bb9d85b16c82beeb",
            size: 1_730_833_390,
            installed_size: 2_400_000_000,
            license: "MIT / NVIDIA component licenses",
            beta: true,
        },
    ]
}
pub fn model_packages() -> Vec<ModelPackage> {
    vec![
        ModelPackage {
            id: "4x_wtp_MangaScale_GfisrV2",
            display: "MangaScale GFISR v2",
            runtime: PYTORCH_RUNTIME_ID,
            backend: RuntimeBackend::Pytorch,
            filename: "4x_wtp_MangaScale_GfisrV2.pth",
            url: "https://bucket.yor.ovh/torch_models/4x_wtp_MangaScale_GfisrV2.tar.xz",
            sha256: "719c9d8239db74a54b8c0cb1c24109b74241813adc65564383db4b8a5fd5ec46",
            size: 15_580_580,
            license: "Upstream model terms",
            source: "MangaScale GFISR v2",
            origin: "https://bucket.yor.ovh/torch_models/4x_wtp_MangaScale_GfisrV2.tar.xz",
            archive: true,
            beta: false,
        },
        ModelPackage {
            id: "2x_MangaScaleV3",
            display: "MangaScale v3 2x",
            runtime: PYTORCH_RUNTIME_ID,
            backend: RuntimeBackend::Pytorch,
            filename: "2x_MangaScaleV3.pth",
            url: "https://bucket.yor.ovh/torch_models/2x_MangaScaleV3.tar.xz",
            sha256: "830aeea04de00a3a0eeb4ddf5d0738adf8f34578aa2e2ae27108aad9ff1c6821",
            size: 61_441_276,
            license: "Upstream model terms",
            source: "MangaScale v3",
            origin: "https://bucket.yor.ovh/torch_models/2x_MangaScaleV3.tar.xz",
            archive: true,
            beta: false,
        },
        ModelPackage {
            id: "4x_dwtp_ds_moesr_v2",
            display: "DWT-MoESR v2 4x",
            runtime: PYTORCH_RUNTIME_ID,
            backend: RuntimeBackend::Pytorch,
            filename: "4x_dwtp_ds_moesr_v2.pth",
            url: "https://bucket.yor.ovh/torch_models/4x_dwtp_ds_moesr_v2.tar.xz",
            sha256: "da6ccfb571c3bad400a4fdc1ab8cf192ab2a63599bcd7eadd39756a137d2945d",
            size: 61_042_040,
            license: "Upstream model terms",
            source: "DWT-MoESR v2",
            origin: "https://bucket.yor.ovh/torch_models/4x_dwtp_ds_moesr_v2.tar.xz",
            archive: true,
            beta: false,
        },
        ModelPackage {
            id: "2x_enhancr_da_smosr_v1",
            display: "Enhancr SMoSR 2x",
            runtime: PYTORCH_RUNTIME_ID,
            backend: RuntimeBackend::Pytorch,
            filename: "2x_enhancr_da_smosr_v1.safetensors",
            url: "https://bucket.yor.ovh/torch_models/2x_enhancr_da_smosr_v1.safetensors",
            sha256: "4efe1771547cdf44b0fa85ef9a3e37ccaa4db18758698dd5e6f0691be6209b7f",
            size: 22_041_912,
            license: "Upstream model terms",
            source: "Enhancr da smosr",
            origin: "https://bucket.yor.ovh/torch_models/2x_enhancr_da_smosr_v1.safetensors",
            archive: false,
            beta: false,
        },
        ModelPackage {
            id: "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16",
            display: "IllustrationJaNai DAT2 4x",
            runtime: PYTORCH_RUNTIME_ID,
            backend: RuntimeBackend::Pytorch,
            filename: "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.safetensors",
            url: "https://bucket.yor.ovh/torch_models/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.tar.xz",
            sha256: "af520b7b17aedacc4c7baadc9b0f216f86e7ed629fa11b7ce3c127732562221e",
            size: 41_551_596,
            license: "Upstream model terms",
            source: "IllustrationJaNai",
            origin: "https://bucket.yor.ovh/torch_models/4x_IllustrationJaNai_V3detail_DAT2_28k_bf16.tar.xz",
            archive: true,
            beta: false,
        },
        ModelPackage {
            id: "4x_wtp_MangaScale_GfisrV2-onnx",
            display: "MangaScale GFISR v2 (ONNX Beta)",
            runtime: ONNX_RUNTIME_ID,
            backend: RuntimeBackend::Onnx,
            filename: "4x_wtp_MangaScale_GfisrV2-cufft.onnx",
            url: "https://github.com/rurin1x/mangascale/releases/download/models-v1/4x_wtp_MangaScale_GfisrV2-cufft.onnx",
            sha256: "9f4bc06264dee1bd2691cce63df861aaaa6d84612c98c6d9959db63c66c8bafb",
            size: 21_453_579,
            license: "See model source",
            source: "MangaScale GFISR v2, verified cuFFT export",
            origin: "https://github.com/rurin1x/mangascale/releases",
            archive: false,
            beta: true,
        },
    ]
}

pub fn model_package(name: &str) -> Option<ModelPackage> {
    model_packages().into_iter().find(|package| {
        package.id == name
            || package.filename == name
            || Path::new(name).file_name().and_then(|name| name.to_str()) == Some(package.filename)
            || Path::new(name).file_stem().and_then(|name| name.to_str())
                == Path::new(package.filename)
                    .file_stem()
                    .and_then(|name| name.to_str())
    })
}

pub fn is_installation_candidate(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".pth") || lower.ends_with(".safetensors") || lower.ends_with(".onnx")
}

/// Installed runtime metadata read from `<runtime>/runtime.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct RuntimeManifest {
    pub id: String,
    pub version: String,
    pub backend: RuntimeBackend,
    #[serde(default)]
    pub python: Option<PathBuf>,
    #[serde(default)]
    pub worker: Option<PathBuf>,
    #[serde(default)]
    pub dll: Option<PathBuf>,
    #[serde(default)]
    pub site_packages: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct InstalledRuntime {
    pub root: PathBuf,
    pub manifest: RuntimeManifest,
}

impl InstalledRuntime {
    pub fn python(&self) -> PathBuf {
        self.root
            .join(self.manifest.python.as_deref().unwrap_or(Path::new("")))
    }

    pub fn worker(&self) -> PathBuf {
        self.root
            .join(self.manifest.worker.as_deref().unwrap_or(Path::new("")))
    }

    pub fn dll(&self) -> PathBuf {
        self.root.join(
            self.manifest
                .dll
                .as_deref()
                .unwrap_or(Path::new("onnxruntime.dll")),
        )
    }

    pub fn site_packages(&self) -> Option<PathBuf> {
        self.manifest
            .site_packages
            .as_ref()
            .map(|path| self.root.join(path))
    }
}

pub fn runtimes_dir() -> PathBuf {
    settings::config_dir().join("runtimes")
}

pub fn runtime_dir(id: &str) -> PathBuf {
    runtimes_dir().join(id)
}

pub fn active_pytorch_runtime() -> Option<InstalledRuntime> {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(runtimes_dir())
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            !path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'))
        })
        .collect();
    candidates.sort();
    candidates.reverse();
    candidates.into_iter().find_map(|root| {
        let runtime = read_manifest(&root)?;
        (runtime.manifest.backend == RuntimeBackend::Pytorch).then_some(runtime)
    })
}

/// The checkout can opt into an external development worker. User installs
/// must go through the managed runtime directory.
pub fn reference_available() -> bool {
    if active_pytorch_runtime().is_some() {
        return true;
    }
    let worker = std::env::var_os("MANGASCALE_PYTORCH_WORKER").map(PathBuf::from);
    let model = std::env::var_os("MANGASCALE_PYTORCH_MODEL").map(PathBuf::from);
    matches!((worker, model), (Some(worker), Some(model)) if worker.is_file() && model.is_file())
}

pub fn installed_runtime(id: &str) -> Option<InstalledRuntime> {
    let runtime = read_manifest(&runtime_dir(id))?;
    (runtime.manifest.id == id).then_some(runtime)
}

pub fn active_onnx_runtime() -> Option<InstalledRuntime> {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(runtimes_dir())
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .filter(|path| {
            !path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with('.'))
        })
        .collect();
    candidates.sort();
    candidates.reverse();
    candidates.into_iter().find_map(|root| {
        let runtime = read_manifest(&root)?;
        (runtime.manifest.backend == RuntimeBackend::Onnx).then_some(runtime)
    })
}

pub fn read_manifest(root: &Path) -> Option<InstalledRuntime> {
    let text = std::fs::read_to_string(root.join("runtime.json")).ok()?;
    let manifest: RuntimeManifest = serde_json::from_str(&text).ok()?;
    let runtime = InstalledRuntime {
        root: root.to_path_buf(),
        manifest,
    };
    let entry_points_present = match runtime.manifest.backend {
        RuntimeBackend::Pytorch => runtime.python().is_file() && runtime.worker().is_file(),
        RuntimeBackend::Onnx => runtime.dll().is_file(),
    };
    entry_points_present.then_some(runtime)
}

/// Record installed runtimes without trusting a directory name.
pub fn validate_runtime_install(root: &Path, id: &str) -> Result<InstalledRuntime, String> {
    let runtime =
        read_manifest(root).ok_or_else(|| "runtime.json is missing or invalid".to_string())?;
    if runtime.manifest.id != id {
        return Err(format!(
            "runtime manifest id is {}, expected {id}",
            runtime.manifest.id
        ));
    }
    if runtime.manifest.version.trim().is_empty() {
        return Err("runtime version is empty".to_string());
    }
    Ok(runtime)
}

/// Resolve a model by its catalogue name, preferring the managed PyTorch
/// checkpoint and falling back to the legacy ONNX filename.
pub fn model_path(name: &str) -> Option<PathBuf> {
    let path = Path::new(name);
    if path.is_file() {
        return Some(path.to_path_buf());
    }
    let dir = crate::app::models_dir();
    for extension in ["pth", "safetensors", "onnx"] {
        let candidate = dir.join(format!("{name}.{extension}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    for package in model_packages() {
        if package.id == name || package.filename == name {
            let candidate = dir.join(package.filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn installed_model(package: &ModelPackage) -> Option<PathBuf> {
    let path = crate::app::models_dir().join(package.filename);
    path.is_file().then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_with_missing_entry_points_is_not_installed() {
        let root = std::env::temp_dir().join(format!(
            "mangascale-runtime-manifest-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("runtime.json"),
            r#"{"id":"x","version":"1","backend":"pytorch","python":"python/python.exe","worker":"worker/w.py"}"#,
        )
        .unwrap();
        assert!(read_manifest(&root).is_none());
        assert!(validate_runtime_install(&root, "x").is_err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn model_names_are_stable_for_paths_and_catalogue_ids() {
        assert!(
            model_packages()
                .iter()
                .any(|model| model.id == "4x_wtp_MangaScale_GfisrV2")
        );
        assert!(is_installation_candidate("weights.pth"));
        assert!(is_installation_candidate("weights.safetensors"));
        assert!(!is_installation_candidate("weights.txt"));
    }
}
