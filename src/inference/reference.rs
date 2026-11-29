//! Optional exact GFISR backend backed by the original PyTorch model.
//!
//! The worker is an external compatibility runtime: the base executable and
//! ONNX path do not depend on Python or torch. It is selected when the owner
//! points `MANGASCALE_PYTORCH_WORKER` and `MANGASCALE_PYTORCH_MODEL` at the
//! worker script and checkpoint.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};

use image::RgbImage;

use super::{DeviceChoice, OpenError};
use crate::pipeline::frame::Frame;
use crate::pipeline::{ProgressFn, RunError, Tiler, UpscaleBackend};

const SCALE: u32 = 4;
const TILE: u32 = 896;

pub struct ReferenceUpscaler {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl ReferenceUpscaler {
    pub fn open_if_enabled(model: &Path, choice: DeviceChoice) -> Result<Option<Self>, OpenError> {
        if choice == DeviceChoice::Cpu {
            return Ok(None);
        }
        // The worker only knows the GFISR architecture. Do not redirect other
        // model choices when the owner has the optional environment set.
        if !model
            .file_stem()
            .and_then(|stem| stem.to_str())
            .is_some_and(|stem| stem.contains("GfisrV2"))
        {
            return Ok(None);
        }
        let Some(worker) = std::env::var_os("MANGASCALE_PYTORCH_WORKER").map(PathBuf::from) else {
            return Ok(None);
        };
        let Some(checkpoint) = std::env::var_os("MANGASCALE_PYTORCH_MODEL").map(PathBuf::from)
        else {
            return Ok(None);
        };
        if !worker.is_file() || !checkpoint.is_file() {
            return Err(OpenError::Session {
                device: choice,
                detail: format!(
                    "PyTorch reference worker or model is missing: {} / {}",
                    worker.display(),
                    checkpoint.display()
                ),
            });
        }
        let python = std::env::var_os("MANGASCALE_PYTHON").unwrap_or_else(|| "python".into());
        let mut command = Command::new(python);
        command
            .arg("-u")
            .arg(&worker)
            .arg("--model")
            .arg(&checkpoint)
            .arg("--tile")
            .arg(TILE.to_string())
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        let mut child = command.spawn().map_err(|error| OpenError::Session {
            device: choice,
            detail: format!("could not start the PyTorch reference worker: {error}"),
        })?;
        let stdin = child.stdin.take().ok_or_else(|| OpenError::Session {
            device: choice,
            detail: "PyTorch reference worker has no stdin".to_string(),
        })?;
        let stdout = child.stdout.take().ok_or_else(|| OpenError::Session {
            device: choice,
            detail: "PyTorch reference worker has no stdout".to_string(),
        })?;
        Ok(Some(Self {
            child,
            stdin,
            stdout,
        }))
    }

    fn request(
        &mut self,
        input: &RgbImage,
        tile: u32,
        cancel: &AtomicBool,
    ) -> Result<Frame, RunError> {
        if tile != TILE {
            return Err(RunError::Backend {
                detail: format!("PyTorch reference worker supports {TILE} px tiles, got {tile}"),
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
        if out_width != width * SCALE || out_height != height * SCALE {
            return Err(RunError::Backend {
                detail: format!(
                    "PyTorch worker returned {out_width}x{out_height}, expected {}x{}",
                    width * SCALE,
                    height * SCALE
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

impl Drop for ReferenceUpscaler {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl UpscaleBackend for ReferenceUpscaler {
    fn device_label(&self) -> &str {
        "NVIDIA CUDA (PyTorch)"
    }

    fn scale(&self) -> u32 {
        SCALE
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
                detail: "PyTorch reference worker supports the exact tiler".to_string(),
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
                detail: "PyTorch reference worker supports the exact tiler".to_string(),
            });
        }
        self.request(input, tile, cancel)
    }
}
