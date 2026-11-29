//! Neural upscaling through ONNX Runtime.
//!
//! The runtime is loaded from a `runtime/` folder next to the executable (or
//! `MANGASCALE_RUNTIME_DIR`), so the base executable stays separate from the
//! vendor libraries and model weights. CUDA is used only when it actually
//! loads; an explicit NVIDIA choice never falls back silently.

#[cfg(windows)]
pub mod fft;
mod reference;
pub mod tiling;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use image::RgbImage;
use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::builder::SessionBuilder;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

use crate::pipeline::frame::Frame;
use crate::pipeline::{
    MAX_IMAGE_PIXELS, Progress, ProgressFn, RunError, TILE_OVERLAP, Tiler, UpscaleBackend,
};
use tiling::{Axis, TileBlender, split_into_segments};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceChoice {
    #[default]
    Auto,
    Nvidia,
    Cpu,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineChoice {
    #[default]
    Auto,
    OnnxCuda,
    OnnxCpu,
    #[serde(rename = "pytorch_cuda")]
    PyTorchCuda,
}

#[derive(Clone, Debug)]
pub enum RuntimeError {
    MissingDll(PathBuf),
    Load(String),
}

impl std::fmt::Display for RuntimeError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RuntimeError::MissingDll(path) => write!(
                formatter,
                "ONNX Runtime is not installed: {} is missing",
                path.display()
            ),
            RuntimeError::Load(detail) => {
                write!(formatter, "ONNX Runtime failed to load: {detail}")
            }
        }
    }
}

pub struct RuntimeInfo {
    environment: Environment,
    dll: PathBuf,
    cuda_dll_error: Option<String>,
}

static RUNTIME: OnceLock<RuntimeInfo> = OnceLock::new();
static RUNTIME_INIT: Mutex<()> = Mutex::new(());

pub fn runtime_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("MANGASCALE_RUNTIME_DIR") {
        return PathBuf::from(dir);
    }
    if let Some(runtime) = crate::app::runtimes::active_onnx_runtime() {
        return runtime.root;
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let portable = exe_dir.join("runtime");
    if portable.is_dir() { portable } else { exe_dir }
}

fn runtime() -> Result<&'static RuntimeInfo, RuntimeError> {
    if let Some(info) = RUNTIME.get() {
        return Ok(info);
    }
    // A failed lookup is not cached: installing `runtime/` after a first
    // failure should fix the next run without restarting the application.
    let _guard = RUNTIME_INIT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(info) = RUNTIME.get() {
        return Ok(info);
    }
    let dir = runtime_dir();
    let dll = resolve_dll_chain(&dir)?;
    let cuda_dll_error = add_runtime_dll_directories(&dir);
    let builder = ort::init_from(&dll).map_err(|error| RuntimeError::Load(error.to_string()))?;
    let environment = builder
        .build()
        .map_err(|error| RuntimeError::Load(error.to_string()))?;
    let info = RuntimeInfo {
        environment,
        dll,
        cuda_dll_error,
    };
    Ok(RUNTIME.get_or_init(|| info))
}

/// Prefer the portable layout (`runtime/cuda`, `runtime/cudnn`), then flat
/// files next to the runtime DLL, then the system path.
fn resolve_dll_chain(dir: &Path) -> Result<PathBuf, RuntimeError> {
    let dll = dir.join("onnxruntime.dll");
    if dll.is_file() {
        Ok(dll)
    } else {
        Err(RuntimeError::MissingDll(dll))
    }
}

/// Let the CUDA provider find its CUDA/cuDNN libraries from the portable
/// runtime folder without touching the machine-wide `PATH`. Mirrors what the
/// Python package does with `os.add_dll_directory`.
#[cfg(windows)]
fn add_runtime_dll_directories(dir: &Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{
        AddDllDirectory, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_USER_DIRS,
        SetDefaultDllDirectories,
    };

    let flags = LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS;
    if unsafe { SetDefaultDllDirectories(flags) } == 0 {
        return Some(format!(
            "could not enable the runtime library search path: {}",
            std::io::Error::last_os_error()
        ));
    }
    for subdirectory in ["", "cuda", "cudnn"] {
        let path = if subdirectory.is_empty() {
            dir.to_path_buf()
        } else {
            dir.join(subdirectory)
        };
        if !path.is_dir() {
            continue;
        }
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        if unsafe { AddDllDirectory(wide.as_ptr()) }.is_null() {
            return Some(format!(
                "could not add {} to the runtime library search path: {}",
                path.display(),
                std::io::Error::last_os_error()
            ));
        }
    }
    None
}

#[cfg(not(windows))]
fn add_runtime_dll_directories(_dir: &Path) -> Option<String> {
    None
}

#[derive(Clone, Debug)]
pub struct RuntimeStatus {
    pub dll: PathBuf,
    pub loaded: bool,
    pub error: Option<String>,
    pub cuda_libraries: bool,
    pub cuda_dll_error: Option<String>,
}

pub fn runtime_status() -> RuntimeStatus {
    let dir = runtime_dir();
    let cuda_libraries = dir.join("cuda").join("cudart64_12.dll").is_file()
        && dir.join("cudnn").join("cudnn64_9.dll").is_file();
    match runtime() {
        Ok(info) => RuntimeStatus {
            dll: info.dll.clone(),
            loaded: true,
            error: None,
            cuda_libraries,
            cuda_dll_error: info.cuda_dll_error.clone(),
        },
        Err(error) => RuntimeStatus {
            dll: dir.join("onnxruntime.dll"),
            loaded: false,
            error: Some(error.to_string()),
            cuda_libraries,
            cuda_dll_error: None,
        },
    }
}

/// Inference models available in `dir`, sorted by display name.
pub fn scan_models(dir: &Path) -> Vec<PathBuf> {
    let mut models: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| {
                    extension.eq_ignore_ascii_case("onnx")
                        || extension.eq_ignore_ascii_case("pth")
                        || extension.eq_ignore_ascii_case("safetensors")
                })
                .unwrap_or(false)
        })
        .collect();
    models.sort_by_key(|path| {
        path.file_stem()
            .map(|stem| stem.to_string_lossy().to_lowercase())
            .unwrap_or_default()
    });
    models
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    pub name: String,
    pub scale: u32,
    pub channels: u32,
    /// Fixed input height/width of an exported model, if it has static spatial
    /// dimensions. Dynamic exports leave both as `None`.
    pub input_height: Option<u32>,
    pub input_width: Option<u32>,
}

#[derive(Clone, Debug)]
pub enum OpenError {
    Runtime(RuntimeError),
    MissingFile(PathBuf),
    UnsupportedChannels(u32),
    Session {
        device: DeviceChoice,
        detail: String,
    },
    Metadata(String),
}

impl From<RuntimeError> for OpenError {
    fn from(error: RuntimeError) -> Self {
        OpenError::Runtime(error)
    }
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Runtime(error) => error.fmt(formatter),
            Self::MissingFile(path) => write!(formatter, "model not found: {}", path.display()),
            Self::UnsupportedChannels(channels) => {
                write!(
                    formatter,
                    "model has unsupported input channels: {channels}"
                )
            }
            Self::Session { device, detail } => {
                write!(
                    formatter,
                    "could not open the model on {device:?}: {detail}"
                )
            }
            Self::Metadata(detail) => write!(formatter, "model metadata error: {detail}"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActiveDevice {
    Cuda,
    Cpu,
}

impl ActiveDevice {
    pub fn label(self) -> &'static str {
        match self {
            ActiveDevice::Cuda => "NVIDIA CUDA",
            ActiveDevice::Cpu => "CPU",
        }
    }
}

struct OnnxUpscaler {
    session: Session,
    info: ModelInfo,
    device: ActiveDevice,
    pad_even: bool,
}

#[cfg(windows)]
#[allow(clippy::result_large_err)] // ORT's builder error wraps the whole builder.
fn cuda_options(builder: SessionBuilder) -> Result<SessionBuilder, ort::Error<SessionBuilder>> {
    let domain =
        crate::inference::fft::domain().expect("the static custom FFT domain is always valid");
    // The CUDA arena measured 11.4 GB for a 896 px GFISR tile with memory
    // pattern reuse, then ran the next tile 6.5x slower. Plain allocation
    // kept the tile at 2.3 s and avoided that cliff.
    builder.with_operators(domain)?.with_memory_pattern(false)
}

enum Backend {
    Onnx(OnnxUpscaler),
    Reference(reference::ReferenceUpscaler),
}

pub struct Upscaler {
    backend: Backend,
}

impl Upscaler {
    pub fn open(path: &Path, choice: DeviceChoice) -> Result<Self, OpenError> {
        Self::open_with_engine(path, choice, EngineChoice::Auto)
    }

    pub fn open_with_engine(
        path: &Path,
        preference: DeviceChoice,
        engine: EngineChoice,
    ) -> Result<Self, OpenError> {
        Self::open_with_engine_dtype(path, preference, engine, "F32")
    }

    pub fn open_with_engine_dtype(
        path: &Path,
        preference: DeviceChoice,
        engine: EngineChoice,
        dtype: &str,
    ) -> Result<Self, OpenError> {
        Self::open_with_engine_tile(path, preference, engine, dtype, 896)
    }

    pub fn open_with_engine_tile(
        path: &Path,
        preference: DeviceChoice,
        engine: EngineChoice,
        dtype: &str,
        tile: u32,
    ) -> Result<Self, OpenError> {
        let device = match engine {
            EngineChoice::Auto => preference,
            EngineChoice::OnnxCuda | EngineChoice::PyTorchCuda => DeviceChoice::Nvidia,
            EngineChoice::OnnxCpu => DeviceChoice::Cpu,
        };
        let torch_checkpoint = path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                extension.eq_ignore_ascii_case("pth")
                    || extension.eq_ignore_ascii_case("safetensors")
            });
        if matches!(engine, EngineChoice::Auto | EngineChoice::PyTorchCuda) {
            if let Some(reference) = reference::ReferenceUpscaler::open(path, device, dtype, tile)?
            {
                return Ok(Self {
                    backend: Backend::Reference(reference),
                });
            }
            if engine == EngineChoice::PyTorchCuda || torch_checkpoint {
                return Err(OpenError::Session {
                    device,
                    detail: if device == DeviceChoice::Cpu {
                        "PyTorch models require NVIDIA CUDA in this build.".to_string()
                    } else {
                        "the managed PyTorch runtime is not installed. Open Downloads and install it."
                            .to_string()
                    },
                });
            }
        }
        if dtype != "F32" {
            return Err(OpenError::Session {
                device,
                detail: format!("ONNX supports FP32 only in this build, got {dtype}"),
            });
        }
        if !onnx_beta_enabled() {
            return Err(OpenError::Session {
                device,
                detail: "ONNX is a beta compatibility path. Enable Beta ONNX in Settings."
                    .to_string(),
            });
        }
        Ok(Self {
            backend: Backend::Onnx(OnnxUpscaler::open(path, device)?),
        })
    }
}

impl UpscaleBackend for Upscaler {
    fn device_label(&self) -> &str {
        match &self.backend {
            Backend::Onnx(backend) => backend.device_label(),
            Backend::Reference(backend) => backend.device_label(),
        }
    }

    fn scale(&self) -> u32 {
        match &self.backend {
            Backend::Onnx(backend) => backend.scale(),
            Backend::Reference(backend) => backend.scale(),
        }
    }

    fn upscale(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<RgbImage, RunError> {
        match &mut self.backend {
            Backend::Onnx(backend) => backend.upscale(input, tiler, tile, progress, cancel),
            Backend::Reference(backend) => backend.upscale(input, tiler, tile, progress, cancel),
        }
    }

    fn upscale_float(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<Frame, RunError> {
        match &mut self.backend {
            Backend::Onnx(backend) => backend.upscale_float(input, tiler, tile, progress, cancel),
            Backend::Reference(backend) => {
                backend.upscale_float(input, tiler, tile, progress, cancel)
            }
        }
    }
}

impl OnnxUpscaler {
    pub fn open(path: &Path, choice: DeviceChoice) -> Result<Self, OpenError> {
        if !path.is_file() {
            return Err(OpenError::MissingFile(path.to_path_buf()));
        }
        let runtime = runtime()?;
        let mut builder = Session::builder(&runtime.environment)
            .map_err(|error| session_error(choice, error.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|error| session_error(choice, error.to_string()))?;

        let mut device = ActiveDevice::Cpu;
        match choice {
            DeviceChoice::Cpu => {}
            DeviceChoice::Nvidia => {
                builder = builder
                    .with_execution_providers([cuda_provider()])
                    .map_err(|error| session_error(choice, error.to_string()))?;
                device = ActiveDevice::Cuda;
            }
            DeviceChoice::Auto => {
                // Probe CUDA on this exact model; fall back only when the
                // provider could not attach, and never when CUDA was asked for.
                let cuda_builder = Session::builder(&runtime.environment)
                    .map_err(|error| session_error(choice, error.to_string()))?
                    .with_optimization_level(GraphOptimizationLevel::All)
                    .map_err(|error| session_error(choice, error.to_string()))?
                    .with_execution_providers([cuda_provider()]);
                #[cfg(windows)]
                let cuda_builder = cuda_builder.and_then(cuda_options);
                match cuda_builder {
                    Ok(mut candidate) => match candidate.commit_from_file(path) {
                        Ok(session) => {
                            return Self::from_session(session, path, ActiveDevice::Cuda);
                        }
                        Err(_) => {
                            builder = Session::builder(&runtime.environment)
                                .map_err(|error| session_error(choice, error.to_string()))?
                                .with_optimization_level(GraphOptimizationLevel::All)
                                .map_err(|error| session_error(choice, error.to_string()))?;
                        }
                    },
                    Err(_) => {
                        builder = Session::builder(&runtime.environment)
                            .map_err(|error| session_error(choice, error.to_string()))?
                            .with_optimization_level(GraphOptimizationLevel::All)
                            .map_err(|error| session_error(choice, error.to_string()))?;
                    }
                }
            }
        }

        #[cfg(windows)]
        if device == ActiveDevice::Cuda {
            builder =
                cuda_options(builder).map_err(|error| session_error(choice, error.to_string()))?;
        }
        let session = builder
            .commit_from_file(path)
            .map_err(|error| session_error(choice, error.to_string()))?;
        Self::from_session(session, path, device)
    }

    fn from_session(
        session: Session,
        path: &Path,
        device: ActiveDevice,
    ) -> Result<Self, OpenError> {
        let (name, scale, channels, input_height, input_width) = {
            let metadata = session
                .metadata()
                .map_err(|error| OpenError::Metadata(error.to_string()))?;
            let name = metadata
                .name()
                .filter(|name| !name.is_empty())
                .or_else(|| {
                    path.file_stem()
                        .map(|stem| stem.to_string_lossy().into_owned())
                })
                .unwrap_or_else(|| "model".to_string());
            let scale = metadata
                .custom("scale")
                .and_then(|value| value.parse::<u32>().ok())
                .filter(|scale| (1..=8).contains(scale))
                .unwrap_or(4);
            let input_channels = match session.inputs().first() {
                Some(outlet) => match outlet.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } => shape
                        .get(1)
                        .copied()
                        .filter(|dimension| *dimension > 0)
                        .map(|dimension| dimension as u32),
                    _ => None,
                },
                None => None,
            };
            let channels = metadata
                .custom("channels")
                .and_then(|value| value.parse::<u32>().ok())
                .or(input_channels)
                .unwrap_or(3);
            let (input_height, input_width) = match session.inputs().first() {
                Some(outlet) => match outlet.dtype() {
                    ort::value::ValueType::Tensor { shape, .. } if shape.len() == 4 => (
                        (shape[2] > 0).then_some(shape[2] as u32),
                        (shape[3] > 0).then_some(shape[3] as u32),
                    ),
                    _ => (None, None),
                },
                None => (None, None),
            };
            (name, scale, channels, input_height, input_width)
        };
        if channels != 3 {
            return Err(OpenError::UnsupportedChannels(channels));
        }
        let pad_even = session
            .metadata()
            .ok()
            .and_then(|metadata| metadata.custom("fft"))
            .is_some();
        Ok(Self {
            session,
            info: ModelInfo {
                name,
                scale,
                channels,
                input_height,
                input_width,
            },
            device,
            pad_even,
        })
    }

    fn run_tile(&mut self, tile: &RgbImage) -> Result<(u32, u32, Vec<f32>), RunError> {
        let (original_width, original_height) = tile.dimensions();
        let mut padded_storage = None;
        let target = if let (Some(input_height), Some(input_width)) =
            (self.info.input_height, self.info.input_width)
        {
            if original_height > input_height || original_width > input_width {
                return Err(RunError::Backend {
                    detail: format!(
                        "tile {}x{} exceeds the model's fixed input {}x{}",
                        original_width, original_height, input_width, input_height
                    ),
                });
            }
            Some((input_width, input_height))
        } else if self.pad_even {
            Some((
                original_width + (original_width & 1),
                original_height + (original_height & 1),
            ))
        } else {
            None
        };
        if let Some((target_width, target_height)) = target
            && (target_width != original_width || target_height != original_height)
        {
            let mut padded = RgbImage::new(target_width, target_height);
            for y in 0..target_height {
                for x in 0..target_width {
                    let source_x = x.min(original_width - 1);
                    let source_y = y.min(original_height - 1);
                    padded.put_pixel(x, y, *tile.get_pixel(source_x, source_y));
                }
            }
            padded_storage = Some(padded);
        }
        let tile = padded_storage.as_ref().unwrap_or(tile);
        let (width, height) = tile.dimensions();
        let mut input = vec![0.0f32; (width as usize) * (height as usize) * 3];
        let scale = self.info.scale;
        let source = tile.as_raw();
        for channel in 0..3usize {
            for y in 0..height as usize {
                for x in 0..width as usize {
                    let pixel = (y * width as usize + x) * 3 + channel;
                    input[(channel * (width as usize) * (height as usize))
                        + (y * width as usize)
                        + x] = source[pixel] as f32 / 255.0;
                }
            }
        }

        let tensor = Tensor::from_array((vec![1i64, 3, height as i64, width as i64], input))
            .map_err(|error| RunError::Backend {
                detail: error.to_string(),
            })?;
        let outputs =
            self.session
                .run(ort::inputs![tensor])
                .map_err(|error| RunError::Backend {
                    detail: error.to_string(),
                })?;
        let (shape, data) =
            outputs[0]
                .try_extract_tensor::<f32>()
                .map_err(|error| RunError::Backend {
                    detail: error.to_string(),
                })?;
        let out_shape: Vec<i64> = shape.iter().copied().collect();
        if out_shape.len() != 4 {
            return Err(RunError::Backend {
                detail: format!("model returned a tensor of rank {}", out_shape.len()),
            });
        }
        if out_shape[0] != 1 || out_shape[1] != 3 {
            return Err(RunError::Backend {
                detail: format!(
                    "model returned shape [{}], expected [1, 3, h, w]",
                    out_shape
                        .iter()
                        .map(|value| value.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            });
        }
        let expected = (height * scale, width * scale);
        let out_height = out_shape[2].max(0) as u32;
        let out_width = out_shape[3].max(0) as u32;
        if (out_height, out_width) != expected {
            return Err(RunError::Backend {
                detail: format!(
                    "model returned {out_width}x{out_height}, expected {}x{} for a {scale}x scale",
                    expected.1, expected.0
                ),
            });
        }
        // Convert planar NCHW to interleaved RGB without copying the tensor
        // slice first: the output value stays alive until this returns.
        let plane = (out_width as usize) * (out_height as usize);
        let mut interleaved = vec![0.0f32; plane * 3];
        for channel in 0..3usize {
            let channel_base = channel * plane;
            for y in 0..out_height as usize {
                let row = y * out_width as usize;
                for x in 0..out_width as usize {
                    interleaved[(row + x) * 3 + channel] = data[channel_base + row + x];
                }
            }
        }
        let crop_width = original_width * scale;
        let crop_height = original_height * scale;
        if crop_width != out_width || crop_height != out_height {
            let mut cropped = vec![0.0f32; (crop_width as usize) * (crop_height as usize) * 3];
            for y in 0..crop_height as usize {
                let source = y * out_width as usize * 3;
                let target = y * crop_width as usize * 3;
                cropped[target..target + crop_width as usize * 3]
                    .copy_from_slice(&interleaved[source..source + crop_width as usize * 3]);
            }
            return Ok((crop_width, crop_height, cropped));
        }
        Ok((out_width, out_height, interleaved))
    }
}

fn cuda_provider() -> ort::ep::ExecutionProviderDispatch {
    ort::ep::CUDA::default()
        .with_device_id(0)
        .build()
        .error_on_failure()
}

fn onnx_beta_enabled() -> bool {
    crate::app::settings::load_from(&crate::app::settings::settings_path())
        .map(|settings| settings.beta_onnx)
        .unwrap_or(false)
}

fn session_error(device: DeviceChoice, detail: String) -> OpenError {
    OpenError::Session { device, detail }
}

impl UpscaleBackend for OnnxUpscaler {
    fn device_label(&self) -> &str {
        self.device.label()
    }

    fn scale(&self) -> u32 {
        self.info.scale
    }

    fn upscale(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<RgbImage, RunError> {
        Ok(self
            .upscale_float(input, tiler, tile, progress, cancel)?
            .to_rgb8())
    }

    fn upscale_float(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> Result<Frame, RunError> {
        let scale = self.info.scale;
        let (width, height) = input.dimensions();
        let output_pixels = (width as u64 * scale as u64) * (height as u64 * scale as u64);
        if output_pixels > MAX_IMAGE_PIXELS {
            return Err(RunError::OutputTooLarge {
                width: width * scale,
                height: height * scale,
            });
        }
        let tile = match tiler {
            Tiler::Exact => tile,
            Tiler::Max => width.max(height) + 1,
        };
        if tiler == Tiler::Exact && tile <= TILE_OVERLAP * 2 {
            return Err(RunError::Backend {
                detail: format!("tile size {tile} must exceed 64 px"),
            });
        }

        let x_segments = split_into_segments(width, tile, TILE_OVERLAP);
        let y_segments = split_into_segments(height, tile, TILE_OVERLAP);
        let total = (x_segments.len() * y_segments.len()) as u32;
        let mut done = 0u32;
        progress(Progress::Tiles { done, total });

        if total == 1 {
            let (out_width, out_height, data) = self.run_tile(input)?;
            progress(Progress::Tiles { done: 1, total });
            return Ok(Frame::new(out_width, out_height, 3, data));
        }

        let mut result = TileBlender::new(width * scale, height * scale, 3, Axis::Y);
        for y_segment in &y_segments {
            let y_start = y_segment.start - y_segment.start_padding;
            let y_end = y_segment.end + y_segment.end_padding;
            let band_height = (y_end - y_start) * scale;
            let mut row = TileBlender::new(width * scale, band_height, 3, Axis::X);
            for x_segment in &x_segments {
                if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err(RunError::Cancelled);
                }
                let x_start = x_segment.start - x_segment.start_padding;
                let x_end = x_segment.end + x_segment.end_padding;
                let crop = image::imageops::crop_imm(
                    input,
                    x_start,
                    y_start,
                    x_end - x_start,
                    y_end - y_start,
                )
                .to_image();
                let (tile_width, tile_height, data) = self.run_tile(&crop)?;
                row.add_tile(
                    &data,
                    tile_width,
                    tile_height,
                    x_segment.start_padding * scale,
                    x_segment.end_padding * scale,
                );
                done += 1;
                progress(Progress::Tiles { done, total });
            }
            let row_data = row.into_data();
            result.add_tile(
                &row_data,
                width * scale,
                band_height,
                y_segment.start_padding * scale,
                y_segment.end_padding * scale,
            );
        }

        Ok(Frame::new(
            width * scale,
            height * scale,
            3,
            result.into_data(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_models_filters_by_extension() {
        let dir = std::env::temp_dir().join(format!("mangascale-models-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("b.onnx"), b"").unwrap();
        std::fs::write(dir.join("a.ONNX"), b"").unwrap();
        std::fs::write(dir.join("notes.txt"), b"").unwrap();
        let models = scan_models(&dir);
        assert_eq!(models.len(), 2);
        assert!(models[0].ends_with("a.ONNX"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
