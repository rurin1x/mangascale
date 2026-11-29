//! Exact PyTorch backend backed by the original model worker.
//!
//! The base application does not depend on Python. A managed runtime archive
//! supplies an isolated interpreter, the reference packages and the worker.
//! Development builds may still point at an external worker with the
//! `MANGASCALE_PYTORCH_*` variables.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use image::RgbImage;

use super::{DeviceChoice, OpenError};
use crate::pipeline::frame::Frame;
use crate::pipeline::{ProgressFn, RunError, Tiler, UpscaleBackend};

const DEFAULT_TILE: u32 = 896;
const WORKER_MAGIC: &[u8; 4] = b"MSW1";

pub struct ReferenceUpscaler {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    scale: u32,
    tile: u32,
    label: String,
}

struct Launch {
    python: PathBuf,
    worker: PathBuf,
    checkpoint: PathBuf,
    site_packages: Option<PathBuf>,
    tile: u32,
    label: String,
    cpu_only: bool,
}

impl ReferenceUpscaler {
    /// Opens the reference backend when the selected model is a PyTorch
    /// checkpoint. `None` means this backend does not handle the model; the
    /// caller must then report the missing runtime instead of loading it with
    /// another engine.
    pub fn open(
        model: &Path,
        choice: DeviceChoice,
        dtype: &str,
        tile: u32,
    ) -> Result<Option<Self>, OpenError> {
        if !is_torch_checkpoint(model) {
            return Ok(None);
        }
        let Some(mut launch) = launch_for(model, tile) else {
            return Ok(None);
        };
        let device = if choice == DeviceChoice::Auto && launch.cpu_only {
            DeviceChoice::Cpu
        } else {
            choice
        };
        if device == DeviceChoice::Nvidia && launch.cpu_only {
            return Err(OpenError::Session {
                device,
                detail: "this runtime contains the CPU PyTorch build; select CPU or Auto."
                    .to_string(),
            });
        }
        if device == DeviceChoice::Cpu {
            launch.label = launch.label.replace("NVIDIA CUDA", "CPU");
        }
        if !launch.checkpoint.is_file() {
            return Err(OpenError::MissingFile(launch.checkpoint));
        }
        if !launch.python.is_file() {
            return Err(OpenError::Session {
                device,
                detail: format!(
                    "the managed PyTorch interpreter is missing: {}",
                    launch.python.display()
                ),
            });
        }
        if !launch.worker.is_file() {
            return Err(OpenError::Session {
                device,
                detail: format!("the PyTorch worker is missing: {}", launch.worker.display()),
            });
        }
        let mut command = Command::new(&launch.python);
        let log_path = crate::app::settings::config_dir()
            .join("logs")
            .join("pytorch-worker.log");
        if let Some(parent) = log_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let stderr = std::fs::File::create(&log_path);
        let stderr: Stdio = match stderr {
            Ok(file) => Stdio::from(file),
            Err(_) => Stdio::null(),
        };
        let worker_dtype = match dtype {
            "F16" => "float16",
            "BF16" => "bfloat16",
            _ => "float32",
        };
        command
            .arg("-u")
            .arg(&launch.worker)
            .arg("--model")
            .arg(&launch.checkpoint)
            .arg("--tile")
            .arg(launch.tile.to_string())
            .arg("--dtype")
            .arg(worker_dtype)
            .arg("--device")
            .arg(if device == DeviceChoice::Cpu {
                "cpu"
            } else {
                "cuda"
            })
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(stderr);
        if let Some(site_packages) = launch.site_packages.as_ref() {
            command.env("PYTHONPATH", site_packages);
        }
        if let Some(directory) = launch.python.parent() {
            let mut paths = vec![directory.to_path_buf()];
            paths.push(directory.join("DLLs"));
            paths.push(directory.join("Lib").join("bin"));
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            if let Ok(path) = std::env::join_paths(paths) {
                command.env("PATH", path);
            }
            command.current_dir(directory);
        }
        let mut child = command.spawn().map_err(|error| OpenError::Session {
            device,
            detail: format!("could not start the PyTorch worker: {error}"),
        })?;
        let stdin = child.stdin.take().ok_or_else(|| OpenError::Session {
            device,
            detail: "PyTorch worker has no stdin".to_string(),
        })?;
        let mut stdout = child.stdout.take().ok_or_else(|| OpenError::Session {
            device,
            detail: "PyTorch worker has no stdout".to_string(),
        })?;
        let mut ready = [0u8; 16];
        if let Err(error) = stdout.read_exact(&mut ready) {
            let _ = child.kill();
            let _ = child.wait();
            let log = std::fs::read_to_string(&log_path)
                .ok()
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty())
                .map(|text| format!(" Worker log: {text}"))
                .unwrap_or_default();
            return Err(OpenError::Session {
                device,
                detail: format!(
                    "the PyTorch worker exited before it was ready: {error}.{log} \
                     Install or repair the runtime from Downloads."
                ),
            });
        }
        if &ready[0..4] != WORKER_MAGIC {
            let _ = child.kill();
            let _ = child.wait();
            return Err(OpenError::Session {
                device,
                detail: "the PyTorch worker returned an incompatible handshake".to_string(),
            });
        }
        let scale = u32::from_le_bytes(ready[4..8].try_into().expect("four bytes"));
        let channels = u32::from_le_bytes(ready[8..12].try_into().expect("four bytes"));
        let tile = u32::from_le_bytes(ready[12..16].try_into().expect("four bytes"));
        if channels != 3 {
            let _ = child.kill();
            let _ = child.wait();
            return Err(OpenError::UnsupportedChannels(channels));
        }
        if !(1..=8).contains(&scale) || tile == 0 {
            let _ = child.kill();
            let _ = child.wait();
            return Err(OpenError::Session {
                device,
                detail: format!("invalid worker metadata: scale {scale}, tile {tile}"),
            });
        }
        eprintln!(
            "MangaScale: PyTorch model {} ready on {} (scale {scale}, tile {tile})",
            launch.checkpoint.display(),
            launch.label
        );
        Ok(Some(Self {
            child,
            stdin,
            stdout,
            scale,
            tile,
            label: launch.label,
        }))
    }

    fn request(
        &mut self,
        input: &RgbImage,
        tile: u32,
        cancel: &AtomicBool,
    ) -> Result<Frame, RunError> {
        if tile != self.tile {
            return Err(RunError::Backend {
                detail: format!(
                    "PyTorch worker was started with {} px tiles, got {tile}",
                    self.tile
                ),
            });
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(RunError::Cancelled);
        }
        let (width, height) = input.dimensions();
        let header = [
            width.to_le_bytes(),
            height.to_le_bytes(),
            3u32.to_le_bytes(),
        ];
        for part in header {
            self.stdin
                .write_all(&part)
                .map_err(|error| RunError::Backend {
                    detail: format!("PyTorch worker write failed: {error}"),
                })?;
        }
        self.stdin
            .write_all(input.as_raw())
            .map_err(|error| RunError::Backend {
                detail: format!("PyTorch worker image write failed: {error}"),
            })?;
        self.stdin.flush().map_err(|error| RunError::Backend {
            detail: format!("PyTorch worker flush failed: {error}"),
        })?;

        let mut out_header = [0u8; 8];
        self.stdout
            .read_exact(&mut out_header)
            .map_err(|error| RunError::Backend {
                detail: format!("PyTorch worker header read failed: {error}"),
            })?;
        let out_width = u32::from_le_bytes(out_header[0..4].try_into().unwrap());
        let out_height = u32::from_le_bytes(out_header[4..8].try_into().unwrap());
        if out_width != width * self.scale || out_height != height * self.scale {
            return Err(RunError::Backend {
                detail: format!(
                    "PyTorch worker returned {out_width}x{out_height}, expected {}x{}",
                    width * self.scale,
                    height * self.scale
                ),
            });
        }
        let count = (out_width as usize) * (out_height as usize) * 3;
        let mut bytes = vec![0u8; count * 4];
        self.stdout
            .read_exact(&mut bytes)
            .map_err(|error| RunError::Backend {
                detail: format!("PyTorch worker output read failed: {error}"),
            })?;
        let mut data = Vec::with_capacity(count);
        for part in bytes.as_chunks::<4>().0 {
            data.push(f32::from_le_bytes(*part));
        }
        if cancel.load(Ordering::Relaxed) {
            return Err(RunError::Cancelled);
        }
        Ok(Frame::new(out_width, out_height, 3, data))
    }
}

fn is_torch_checkpoint(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("pth") || extension.eq_ignore_ascii_case("safetensors")
        })
}

fn launch_for(model: &Path, tile: u32) -> Option<Launch> {
    let tile = if tile == 0 { DEFAULT_TILE } else { tile };
    if let (Some(worker), Some(checkpoint)) = (
        std::env::var_os("MANGASCALE_PYTORCH_WORKER").map(PathBuf::from),
        std::env::var_os("MANGASCALE_PYTORCH_MODEL").map(PathBuf::from),
    ) {
        let python = std::env::var_os("MANGASCALE_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("python"));
        return Some(Launch {
            python,
            worker,
            checkpoint,
            site_packages: None,
            tile,
            label: "PyTorch / NVIDIA CUDA".to_string(),
            cpu_only: false,
        });
    }
    let runtime = crate::app::runtimes::active_pytorch_runtime()?;
    Some(Launch {
        python: runtime.python(),
        worker: runtime.worker(),
        checkpoint: model.to_path_buf(),
        site_packages: runtime.site_packages(),
        tile,
        label: format!("PyTorch {} / NVIDIA CUDA", runtime.manifest.version),
        cpu_only: runtime.cpu_only(),
    })
}

impl Drop for ReferenceUpscaler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl UpscaleBackend for ReferenceUpscaler {
    fn device_label(&self) -> &str {
        &self.label
    }

    fn scale(&self) -> u32 {
        self.scale
    }

    fn upscale(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        _progress: ProgressFn<'_>,
        cancel: &AtomicBool,
    ) -> Result<RgbImage, RunError> {
        if tiler != Tiler::Exact {
            return Err(RunError::Backend {
                detail: "PyTorch runtime supports the exact tiler".to_string(),
            });
        }
        Ok(self.request(input, tile, cancel)?.to_rgb8())
    }

    fn upscale_float(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        _progress: ProgressFn<'_>,
        cancel: &AtomicBool,
    ) -> Result<Frame, RunError> {
        if tiler != Tiler::Exact {
            return Err(RunError::Backend {
                detail: "PyTorch runtime supports the exact tiler".to_string(),
            });
        }
        self.request(input, tile, cancel)
    }
}
