//! Ordered folder batches. One worker opens the model once and processes one
//! image at a time, so memory stays bounded by a single decoded page.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use image::RgbImage;

use super::{JobFailure, decode_image, downscale};
use crate::inference::{DeviceChoice, Upscaler};
use crate::pipeline::{self, Node, NodeOptions, OutputFormat, Progress, RunError, UpscaleBackend};

/// More files than this would make the queue itself the memory problem.
pub const MAX_BATCH_FILES: usize = 2000;

pub fn is_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg"
            )
        })
}

#[derive(Clone, Debug)]
pub struct FolderScan {
    pub files: Vec<PathBuf>,
    pub truncated: bool,
}

/// Deterministic, non-recursive by default. Unreadable entries are skipped;
/// a corrupt image still enters the queue so the batch reports it per file.
pub fn scan_folder(dir: &Path, recursive: bool) -> Result<FolderScan, String> {
    let mut stack = vec![dir.to_path_buf()];
    let mut visited = HashSet::new();
    let mut files = Vec::new();
    let mut truncated = false;
    while let Some(current) = stack.pop() {
        let key = current.canonicalize().unwrap_or_else(|_| current.clone());
        if !visited.insert(key) {
            continue;
        }
        let entries = std::fs::read_dir(&current).map_err(|error| error.to_string())?;
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if file_type.is_dir() {
                if recursive {
                    stack.push(path);
                }
            } else if file_type.is_file() && is_image_path(&path) {
                if files.len() >= MAX_BATCH_FILES {
                    truncated = true;
                    break;
                }
                files.push(path);
            }
        }
        if truncated {
            break;
        }
    }
    files.sort_by_cached_key(|path| path.to_string_lossy().to_ascii_lowercase());
    Ok(FolderScan { files, truncated })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueueStatus {
    Pending,
    Running,
    Done {
        width: u32,
        height: u32,
        elapsed_ms: u64,
    },
    Failed(String),
    Cancelled,
}

#[derive(Clone, Debug)]
pub struct QueueItem {
    pub input: PathBuf,
    /// Path relative to the input root; kept for recursive output folders.
    pub relative: PathBuf,
    pub output: PathBuf,
    pub status: QueueStatus,
}

/// Reserve one output name per input. Existing files and earlier inputs win;
/// later clashes get `-2`, `-3`, so a batch never overwrites its own inputs or
/// an earlier result.
pub fn plan_queue(
    root: &Path,
    files: Vec<PathBuf>,
    output_dir: &Path,
    recursive: bool,
    format: OutputFormat,
) -> Vec<QueueItem> {
    let mut reserved: HashSet<String> = HashSet::new();
    let mut queue = Vec::with_capacity(files.len());
    for input in files {
        let relative = input
            .strip_prefix(root)
            .map(Path::to_path_buf)
            .unwrap_or_else(|_| {
                input
                    .file_name()
                    .map(PathBuf::from)
                    .unwrap_or_else(|| PathBuf::from("image"))
            });
        let parent = if recursive {
            relative.parent().unwrap_or(Path::new(""))
        } else {
            Path::new("")
        };
        let stem = input
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "image".to_string());
        let directory = output_dir.join(parent);
        let mut attempt = 1u32;
        let output = loop {
            let name = if attempt == 1 {
                format!("{stem}.{}", format.extension())
            } else {
                format!("{stem}-{attempt}.{}", format.extension())
            };
            let candidate = directory.join(name);
            let key = candidate.to_string_lossy().to_ascii_lowercase();
            if !candidate.exists() && reserved.insert(key) {
                break candidate;
            }
            attempt += 1;
        };
        queue.push(QueueItem {
            input,
            relative,
            output,
            status: QueueStatus::Pending,
        });
    }
    queue
}

pub struct BatchRequest {
    /// `(queue index, input path, output path)`.
    pub items: Vec<(usize, PathBuf, PathBuf)>,
    pub nodes: Vec<Node>,
    pub model: PathBuf,
    pub device: DeviceChoice,
}

#[derive(Clone, Debug)]
pub enum BatchEvent {
    LoadingModel,
    Device(String),
    FileStarted {
        index: usize,
    },
    Progress {
        index: usize,
        progress: Progress,
    },
    FileDone {
        index: usize,
        output: PathBuf,
        width: u32,
        height: u32,
        elapsed: Duration,
        preview: RgbImage,
    },
    FileFailed {
        index: usize,
        detail: String,
    },
    Finished {
        done: usize,
        failed: usize,
        elapsed: Duration,
    },
    Cancelled,
    Fatal {
        failure: JobFailure,
        elapsed: Duration,
    },
}

pub struct BatchJob {
    pub events: Receiver<BatchEvent>,
    pub cancel: Arc<AtomicBool>,
}

/// Run selected queue entries in order. A failed decode is reported and the
/// batch continues; cancellation stops at the next check.
pub fn start_batch(request: BatchRequest) -> BatchJob {
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let (sender, events) = mpsc::channel();
    std::thread::Builder::new()
        .name("mangascale-batch".to_string())
        .spawn(move || {
            let started = Instant::now();
            let _ = sender.send(BatchEvent::LoadingModel);
            let mut upscaler = match Upscaler::open(&request.model, request.device) {
                Ok(upscaler) => upscaler,
                Err(error) => {
                    let _ = sender.send(BatchEvent::Fatal {
                        failure: JobFailure::Open(error),
                        elapsed: started.elapsed(),
                    });
                    return;
                }
            };
            let _ = sender.send(BatchEvent::Device(upscaler.device_label().to_string()));
            let mut done = 0usize;
            let mut failed = 0usize;
            for (index, input, output) in request.items {
                if worker_cancel.load(Ordering::Relaxed) {
                    let _ = sender.send(BatchEvent::Cancelled);
                    return;
                }
                let _ = sender.send(BatchEvent::FileStarted { index });
                let image: RgbImage = match decode_image(&input) {
                    Ok(image) => image,
                    Err(error) => {
                        failed += 1;
                        let _ = sender.send(BatchEvent::FileFailed {
                            index,
                            detail: format!("{} — {}", error.path.display(), error.detail),
                        });
                        continue;
                    }
                };
                let mut nodes = request.nodes.clone();
                for node in &mut nodes {
                    match &mut node.options {
                        NodeOptions::Source { path, folder, .. } => {
                            *path = Some(input.clone());
                            *folder = false;
                        }
                        NodeOptions::Output { path, folder, .. } => {
                            *path = Some(output.clone());
                            *folder = false;
                        }
                        _ => {}
                    }
                }
                let file_started = Instant::now();
                let progress_sender = sender.clone();
                let mut progress = move |event: Progress| {
                    let _ = progress_sender.send(BatchEvent::Progress {
                        index,
                        progress: event,
                    });
                };
                match pipeline::run_preserving_existing(
                    &nodes,
                    &image,
                    &mut upscaler,
                    &mut progress,
                    &worker_cancel,
                ) {
                    Ok(outcome) => {
                        done += 1;
                        let preview = downscale(&outcome.image, 1600);
                        let _ = sender.send(BatchEvent::FileDone {
                            index,
                            output: outcome.output,
                            width: outcome.width,
                            height: outcome.height,
                            elapsed: file_started.elapsed(),
                            preview,
                        });
                    }
                    Err(RunError::Cancelled) => {
                        let _ = sender.send(BatchEvent::Cancelled);
                        return;
                    }
                    Err(error) => {
                        failed += 1;
                        let _ = sender.send(BatchEvent::FileFailed {
                            index,
                            detail: run_error_detail(&error),
                        });
                    }
                }
            }
            let _ = sender.send(BatchEvent::Finished {
                done,
                failed,
                elapsed: started.elapsed(),
            });
        })
        .expect("batch thread");
    BatchJob { events, cancel }
}

fn run_error_detail(error: &RunError) -> String {
    match error {
        RunError::Cancelled => "cancelled".to_string(),
        RunError::Invalid(issues) => format!("invalid pipeline: {issues:?}"),
        RunError::Decode { path, detail } => format!("{} — {detail}", path.display()),
        RunError::Backend { detail }
        | RunError::Io { detail, .. }
        | RunError::Encode { detail, .. } => detail.clone(),
        RunError::OutputExists(path) => format!("output already exists: {}", path.display()),
        RunError::OutputTooLarge { width, height } => {
            format!("result {width}x{height} exceeds the 40 MP limit")
        }
    }
}

/// Directory chosen when a folder is opened without a preset: a sibling, so
/// the input folder is never written into by default.
pub fn default_output_dir(source: &Path) -> PathBuf {
    let name = source
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "images".to_string());
    source.with_file_name(format!("{name}_mangascale"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("mangascale-batch-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn scanning_filters_and_sorts_images() {
        let dir = temp_dir("scan");
        std::fs::write(dir.join("b.PNG"), b"x").unwrap();
        std::fs::write(dir.join("a.jpg"), b"x").unwrap();
        std::fs::write(dir.join("notes.txt"), b"x").unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/c.png"), b"x").unwrap();
        let flat = scan_folder(&dir, false).unwrap();
        assert_eq!(flat.files.len(), 2);
        assert!(flat.files[0].ends_with("a.jpg"));
        assert!(flat.files[1].ends_with("b.PNG"));
        let deep = scan_folder(&dir, true).unwrap();
        assert_eq!(deep.files.len(), 3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn output_plan_avoids_existing_and_duplicate_names() {
        let dir = temp_dir("plan");
        let input = dir.join("input");
        std::fs::create_dir_all(&input).unwrap();
        let a = input.join("page.png");
        let b = input.join("page.jpg");
        std::fs::write(&a, b"x").unwrap();
        std::fs::write(&b, b"x").unwrap();
        let output = dir.join("out");
        std::fs::create_dir_all(&output).unwrap();
        std::fs::write(output.join("page.png"), b"old").unwrap();
        let queue = plan_queue(
            &input,
            vec![a.clone(), b.clone()],
            &output,
            false,
            OutputFormat::Png,
        );
        assert_eq!(queue.len(), 2);
        assert!(queue[0].output.ends_with("page-2.png"));
        assert!(queue[1].output.ends_with("page-3.png"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn recursive_plan_keeps_relative_directories() {
        let dir = temp_dir("recursive");
        let input = dir.join("in");
        let nested = input.join("chapter 1");
        std::fs::create_dir_all(&nested).unwrap();
        let page = nested.join("01.png");
        std::fs::write(&page, b"x").unwrap();
        let output = dir.join("out");
        let queue = plan_queue(&input, vec![page], &output, true, OutputFormat::Jpeg);
        assert!(queue[0].output.ends_with("chapter 1/01.jpg"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
