//! Application state and job coordination. No GPUI dependency: the UI layer
//! translates input into these methods and paints the typed state it returns.

pub mod batch;
pub mod downloads;
pub mod plugins;
pub mod presets;
pub mod provision;
pub mod runtimes;
pub mod settings;
pub mod updates;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

use image::RgbImage;

use crate::inference::{self, DeviceChoice, OpenError, Upscaler};
use crate::pipeline::preset::{ExportExtras, PresetError, PresetNode, PresetTiler};
use crate::pipeline::{
    self, Issue, Node, NodeKind, NodeOptions, Progress, RunError, RunOutcome, Stage, Tiler,
    UpscaleBackend,
};
use batch::{BatchEvent, QueueItem, QueueStatus};

pub use settings::{LanguageChoice, Settings};

/// Longest preview side kept in memory for the window.
const PREVIEW_SIDE: u32 = 1600;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageError {
    pub path: PathBuf,
    pub detail: String,
}

pub fn decode_image(path: &Path) -> Result<RgbImage, ImageError> {
    let error = |detail: String| ImageError {
        path: path.to_path_buf(),
        detail,
    };
    let dimensions = image::ImageReader::open(path)
        .map_err(|error| error.to_string())
        .and_then(|reader| {
            reader
                .with_guessed_format()
                .map_err(|error| error.to_string())
        })
        .and_then(|reader| reader.into_dimensions().map_err(|error| error.to_string()))
        .map_err(error)?;
    check_dimensions(path, dimensions.0, dimensions.1)?;
    let image = image::ImageReader::open(path)
        .map_err(|error| error.to_string())
        .and_then(|reader| {
            reader
                .with_guessed_format()
                .map_err(|error| error.to_string())
        })
        .and_then(|reader| reader.decode().map_err(|error| error.to_string()))
        .map_err(error)?;
    Ok(image.to_rgb8())
}

fn check_dimensions(path: &Path, width: u32, height: u32) -> Result<(), ImageError> {
    let pixels = u64::from(width) * u64::from(height);
    if pixels > pipeline::MAX_IMAGE_PIXELS {
        return Err(ImageError {
            path: path.to_path_buf(),
            detail: format!(
                "image is {width}x{height} ({} MP); the limit is {} MP",
                pixels / 1_000_000,
                pipeline::MAX_IMAGE_PIXELS / 1_000_000
            ),
        });
    }
    Ok(())
}

/// Display copy of a decoded image; built on the decode thread so the window
/// never resamples a multi-megapixel page itself.
pub fn preview(image: &RgbImage) -> RgbImage {
    downscale(image, PREVIEW_SIDE)
}

/// Downscale for display only; the full-resolution image stays for saving.
pub fn downscale(image: &RgbImage, max_side: u32) -> RgbImage {
    let (width, height) = image.dimensions();
    let longest = width.max(height);
    if longest <= max_side {
        return image.clone();
    }
    let scale = max_side as f32 / longest as f32;
    let width = ((width as f32 * scale).round() as u32).max(1);
    let height = ((height as f32 * scale).round() as u32).max(1);
    image::imageops::resize(image, width, height, image::imageops::FilterType::Triangle)
}

pub fn models_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("MANGASCALE_MODELS_DIR") {
        return PathBuf::from(dir);
    }
    let exe_models = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("models");
    if exe_models.is_dir() {
        exe_models
    } else {
        settings::config_dir().join("models")
    }
}

#[derive(Clone, Debug)]
pub enum JobFailure {
    Open(OpenError),
    Run(RunError),
}

#[derive(Clone, Debug)]
pub enum JobEvent {
    LoadingModel,
    Device(String),
    Progress(Progress),
    Finished {
        outcome: RunOutcome,
        preview: RgbImage,
    },
    Cancelled,
    Failed {
        failure: JobFailure,
        elapsed: Duration,
    },
}

pub struct JobRequest {
    pub nodes: Vec<Node>,
    pub source: Arc<RgbImage>,
    pub model: PathBuf,
    pub device: DeviceChoice,
}

pub struct Job {
    pub events: Receiver<JobEvent>,
    pub cancel: Arc<AtomicBool>,
}

/// Start a run on its own thread; progress arrives as typed events.
pub fn start_job(request: JobRequest) -> Job {
    let cancel = Arc::new(AtomicBool::new(false));
    let (sender, events) = mpsc::channel();
    let worker_cancel = Arc::clone(&cancel);
    let thread_sender = sender.clone();
    std::thread::Builder::new()
        .name("mangascale-run".to_string())
        .spawn(move || {
            let started = Instant::now();
            let _ = thread_sender.send(JobEvent::LoadingModel);
            let mut upscaler = match Upscaler::open(&request.model, request.device) {
                Ok(upscaler) => upscaler,
                Err(error) => {
                    let _ = thread_sender.send(JobEvent::Failed {
                        failure: JobFailure::Open(error),
                        elapsed: started.elapsed(),
                    });
                    return;
                }
            };
            let _ = thread_sender.send(JobEvent::Device(upscaler.device_label().to_string()));
            let progress_sender = thread_sender.clone();
            let mut progress = move |event: Progress| {
                let _ = progress_sender.send(JobEvent::Progress(event));
            };
            match pipeline::run(
                &request.nodes,
                &request.source,
                &mut upscaler,
                &mut progress,
                &worker_cancel,
            ) {
                Ok(outcome) => {
                    let preview = downscale(&outcome.image, PREVIEW_SIDE);
                    let _ = thread_sender.send(JobEvent::Finished { outcome, preview });
                }
                Err(RunError::Cancelled) => {
                    let _ = thread_sender.send(JobEvent::Cancelled);
                }
                Err(error) => {
                    let _ = thread_sender.send(JobEvent::Failed {
                        failure: JobFailure::Run(error),
                        elapsed: started.elapsed(),
                    });
                }
            }
        })
        .expect("run thread");
    Job { events, cancel }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ImportReport {
    pub skipped_preprocess: usize,
    pub skipped_nodes: usize,
    pub unresolved_model: Option<String>,
    /// Node types kept verbatim but not executed.
    pub unsupported: Vec<String>,
    pub folder: bool,
    pub truncated: bool,
}

#[derive(Clone, Debug)]
pub struct RunSummary {
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub device: String,
    pub elapsed: Duration,
}

#[derive(Clone, Debug)]
pub struct ResultView {
    pub summary: RunSummary,
    pub image: Arc<RgbImage>,
    pub preview: Arc<RgbImage>,
}

#[derive(Clone, Debug)]
pub struct BatchView {
    pub current: Option<usize>,
    pub failed: usize,
    pub model_loading: bool,
    pub device: Option<String>,
    pub stage: Stage,
    pub tiles_done: u32,
    pub tiles_total: u32,
    pub started: Instant,
    pub finished: bool,
    pub cancelled: bool,
    pub cancel: Arc<AtomicBool>,
}

#[derive(Clone, Debug)]
pub struct Running {
    pub stage: Stage,
    pub model_loading: bool,
    pub device: Option<String>,
    pub tiles_done: u32,
    pub tiles_total: u32,
    pub started: Instant,
    pub cancel: Arc<AtomicBool>,
}

impl Running {
    pub fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

#[derive(Clone, Debug)]
pub enum Failure {
    Open(OpenError),
    Run(RunError),
}

pub struct AppState {
    pub nodes: Vec<Node>,
    pub selected: Option<u64>,
    next_id: u64,
    pub source_path: Option<PathBuf>,
    pub source: Option<Arc<RgbImage>>,
    pub source_error: Option<ImageError>,
    pub models: Vec<PathBuf>,
    pub models_dir: PathBuf,
    pub settings: Settings,
    pub issues: Vec<Issue>,
    pub running: Option<Running>,
    pub result: Option<ResultView>,
    pub failure: Option<Failure>,
    pub cancelled: bool,
    pub queue: Vec<QueueItem>,
    pub batch: Option<BatchView>,
    pub batch_job: Option<batch::BatchJob>,
    pub batch_preview: Option<Arc<RgbImage>>,
    pub preset_extras: ExportExtras,
    preset_baseline: String,
    auto_output: Option<PathBuf>,
    pub job: Option<Job>,
}

impl AppState {
    pub fn new(settings: Settings) -> Self {
        let models_dir = models_dir();
        let models = inference::scan_models(&models_dir);
        let mut nodes = pipeline::default_nodes();
        if let Some(model) = models.first()
            && let Some(upscale) = nodes
                .iter_mut()
                .find(|node| matches!(node.options, NodeOptions::Upscale { .. }))
        {
            upscale.options = NodeOptions::Upscale {
                model: Some(model.clone()),
                tiler: Tiler::Exact,
                tile: pipeline::DEFAULT_TILE_SIZE,
            };
        }
        let selected = nodes
            .iter()
            .find(|node| matches!(node.options, NodeOptions::Upscale { .. }))
            .map(|node| node.id);
        let issues = pipeline::validate(&nodes);
        let mut state = Self {
            nodes,
            selected,
            next_id: 4,
            source_path: None,
            source: None,
            source_error: None,
            models,
            models_dir,
            settings,
            issues,
            running: None,
            result: None,
            failure: None,
            cancelled: false,
            queue: Vec::new(),
            batch: None,
            batch_job: None,
            batch_preview: None,
            preset_extras: ExportExtras::default(),
            preset_baseline: String::new(),
            auto_output: None,
            job: None,
        };
        state.preset_baseline = state.export_preset_text();
        state
    }

    pub fn preset_dirty(&self) -> bool {
        self.export_preset_text() != self.preset_baseline
    }

    pub fn mark_preset_saved(&mut self) {
        self.preset_baseline = self.export_preset_text();
    }

    /// Replace the stack with a reference-format preset. Unknown nodes are
    /// preserved for the next save and listed in the report. Paths are kept as
    /// written; model names resolve against the installed `.onnx` files.
    pub fn import_preset(&mut self, text: &str) -> Result<ImportReport, PresetError> {
        let preset = pipeline::preset::parse_preset_lenient(text)?;
        let enabled_flags = preset.enabled.clone();
        let raw_indices = preset.indices.clone();
        let mut report = ImportReport {
            skipped_preprocess: preset.preprocess.len(),
            unsupported: preset
                .unsupported
                .iter()
                .map(|node| node.node_type.clone())
                .collect(),
            ..ImportReport::default()
        };
        let mut nodes = Vec::new();
        let mut next_id = 1u64;
        let mut has_reader = false;
        let mut has_writer = false;
        let mut folder_source: Option<(PathBuf, bool, String)> = None;
        let mut kept_indices = Vec::new();
        for ((node, enabled), raw_index) in preset
            .nodes
            .iter()
            .cloned()
            .zip(enabled_flags)
            .zip(raw_indices)
        {
            let before = nodes.len();
            match node {
                PresetNode::FileReader { path, mode } => {
                    if has_reader {
                        report.skipped_nodes += 1;
                        continue;
                    }
                    has_reader = true;
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Source {
                            path: Some(path),
                            folder: false,
                            recursive: false,
                            mode,
                        },
                        enabled,
                    ));
                    next_id += 1;
                }
                PresetNode::FolderReader {
                    path,
                    recursive,
                    mode,
                } => {
                    if has_reader {
                        report.skipped_nodes += 1;
                        continue;
                    }
                    has_reader = true;
                    report.folder = true;
                    folder_source = Some((path.clone(), recursive, mode.clone()));
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Source {
                            path: Some(path),
                            folder: true,
                            recursive,
                            mode,
                        },
                        enabled,
                    ));
                    next_id += 1;
                }
                PresetNode::ResizePercent { percent } => {
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Resize { percent },
                        enabled,
                    ));
                    next_id += 1;
                }
                PresetNode::Upscale { model, tiler, tile } => {
                    let (resolved, found) = self.resolve_preset_model(&model);
                    if !found {
                        report.unresolved_model = Some(model);
                    }
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Upscale {
                            model: Some(resolved),
                            tiler: match tiler {
                                PresetTiler::Exact => Tiler::Exact,
                                PresetTiler::Max | PresetTiler::None => Tiler::Max,
                            },
                            tile: tile.unwrap_or(pipeline::DEFAULT_TILE_SIZE),
                        },
                        enabled,
                    ));
                    next_id += 1;
                }
                PresetNode::FileWriter { path } => {
                    if has_writer {
                        report.skipped_nodes += 1;
                        continue;
                    }
                    has_writer = true;
                    let format = pipeline::OutputFormat::from_path(&path);
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Output {
                            path: Some(path),
                            format,
                            folder: false,
                        },
                        enabled,
                    ));
                    next_id += 1;
                }
                PresetNode::FolderWriter { path, format } => {
                    if has_writer {
                        report.skipped_nodes += 1;
                        continue;
                    }
                    has_writer = true;
                    nodes.push(node_with_enabled(
                        next_id,
                        NodeOptions::Output {
                            path: Some(path),
                            format,
                            folder: true,
                        },
                        enabled,
                    ));
                    next_id += 1;
                }
            }
            if nodes.len() > before {
                kept_indices.push(raw_index);
            }
        }
        if nodes.is_empty() {
            return Err(PresetError::NoNodes);
        }
        self.nodes = nodes;
        self.next_id = next_id;
        self.queue.clear();
        self.batch = None;
        self.batch_job = None;
        self.batch_preview = None;
        self.selected = self
            .nodes
            .iter()
            .find(|node| node.kind() == NodeKind::Upscale)
            .or_else(|| self.nodes.first())
            .map(|node| node.id);
        self.result = None;
        self.failure = None;
        self.cancelled = false;
        self.auto_output = None;
        self.preset_extras = ExportExtras {
            preprocess: preset.preprocess,
            unsupported: preset
                .unsupported
                .into_iter()
                .map(|node| {
                    let position = kept_indices
                        .iter()
                        .filter(|index| **index < node.index)
                        .count();
                    (position, node.raw)
                })
                .collect(),
        };
        if let Some((path, _, _)) = folder_source {
            self.source_path = Some(path);
            self.source = None;
            self.source_error = None;
            match self.rescan_queue() {
                Ok(scan) => report.truncated = scan.truncated,
                Err(detail) => {
                    self.source_error = Some(ImageError {
                        path: self.source_path.clone().unwrap_or_default(),
                        detail,
                    })
                }
            }
        }
        self.refresh_issues();
        self.mark_preset_saved();
        Ok(report)
    }

    fn resolve_preset_model(&self, model: &str) -> (PathBuf, bool) {
        let direct = PathBuf::from(model);
        if direct.is_file() {
            return (direct, true);
        }
        let stem = direct
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or(model);
        for candidate in &self.models {
            if candidate.file_stem().and_then(|stem| stem.to_str()) == Some(stem) {
                return (candidate.clone(), true);
            }
        }
        (self.models_dir.join(format!("{stem}.onnx")), false)
    }

    pub fn is_folder_source(&self) -> bool {
        self.nodes.iter().any(|node| {
            node.enabled && matches!(&node.options, NodeOptions::Source { folder: true, .. })
        })
    }

    fn source_folder(&self) -> Option<(PathBuf, bool)> {
        self.nodes.iter().find_map(|node| match &node.options {
            NodeOptions::Source {
                path: Some(path),
                folder: true,
                recursive,
                ..
            } => Some((path.clone(), *recursive)),
            _ => None,
        })
    }

    fn output_folder(&self) -> Option<(PathBuf, pipeline::OutputFormat, bool)> {
        self.nodes.iter().find_map(|node| match &node.options {
            NodeOptions::Output {
                path,
                format,
                folder,
                ..
            } => Some((path.clone().unwrap_or_default(), *format, *folder)),
            _ => None,
        })
    }

    /// Rebuild the ordered queue from the current folder source and output
    /// settings. Existing queue statuses are discarded.
    pub fn rescan_queue(&mut self) -> Result<batch::FolderScan, String> {
        let Some((source, recursive)) = self.source_folder() else {
            self.queue.clear();
            return Ok(batch::FolderScan {
                files: Vec::new(),
                truncated: false,
            });
        };
        let scan = batch::scan_folder(&source, recursive)?;
        let (mut output, format, _folder) =
            self.output_folder()
                .unwrap_or((PathBuf::new(), pipeline::OutputFormat::Png, true));
        if output.as_os_str().is_empty() {
            output = batch::default_output_dir(&source);
        }
        let truncated = scan.truncated;
        let queue = batch::plan_queue(&source, scan.files, &output, recursive, format);
        self.queue = queue;
        self.refresh_issues();
        Ok(batch::FolderScan {
            files: Vec::new(),
            truncated,
        })
    }

    /// Open a directory as the source; the first supported image is previewed
    /// by the UI, not decoded here.
    pub fn set_folder_source(&mut self, path: PathBuf, recursive: bool, mode: String) -> bool {
        self.source_path = Some(path.clone());
        self.source = None;
        self.source_error = None;
        self.result = None;
        self.failure = None;
        self.cancelled = false;
        self.batch = None;
        self.batch_job = None;
        self.preset_extras = ExportExtras::default();
        for node in &mut self.nodes {
            match &mut node.options {
                NodeOptions::Source {
                    path: node_path,
                    folder,
                    recursive: node_recursive,
                    mode: node_mode,
                } => {
                    *node_path = Some(path.clone());
                    *folder = true;
                    *node_recursive = recursive;
                    *node_mode = mode.clone();
                }
                NodeOptions::Output {
                    path: node_path,
                    folder,
                    ..
                } => {
                    *folder = true;
                    let auto =
                        node_path.is_none() || self.auto_output.as_deref() == node_path.as_deref();
                    if auto {
                        let output = batch::default_output_dir(&path);
                        *node_path = Some(output.clone());
                        self.auto_output = Some(output);
                    }
                }
                _ => {}
            }
        }
        let truncated = match self.rescan_queue() {
            Ok(scan) => scan.truncated,
            Err(detail) => {
                self.source_error = Some(ImageError { path, detail });
                false
            }
        };
        self.refresh_issues();
        truncated
    }

    pub fn export_preset_text(&self) -> String {
        pipeline::preset::export_preset(&self.nodes, &self.preset_extras)
    }

    /// Queue entries for a run: all not-yet-done rows, or exactly `indices`
    /// (used by Retry failed).
    pub fn batch_request(
        &mut self,
        indices: Option<Vec<usize>>,
    ) -> Result<batch::BatchRequest, Vec<Issue>> {
        self.refresh_issues_or_return()?;
        if !self.is_folder_source() {
            return Err(vec![Issue::NoSourceNode]);
        }
        let Some((_, _, folder)) = self.output_folder() else {
            return Err(vec![Issue::NoOutputNode]);
        };
        if !folder {
            return Err(vec![Issue::OutputNotFolder(PathBuf::new())]);
        }
        let model = self
            .nodes
            .iter()
            .find_map(|node| match &node.options {
                NodeOptions::Upscale {
                    model: Some(path), ..
                } => Some(path.clone()),
                _ => None,
            })
            .ok_or_else(|| vec![Issue::MissingModel])?;
        let selected = indices.unwrap_or_else(|| {
            self.queue
                .iter()
                .enumerate()
                .filter(|(_, item)| !matches!(item.status, QueueStatus::Done { .. }))
                .map(|(index, _)| index)
                .collect()
        });
        let items = selected
            .into_iter()
            .filter_map(|index| {
                self.queue
                    .get(index)
                    .map(|item| (index, item.input.clone(), item.output.clone()))
            })
            .collect();
        Ok(batch::BatchRequest {
            items,
            nodes: self.nodes.clone(),
            model,
            device: self.settings.device,
        })
    }

    pub fn apply_batch_event(&mut self, event: BatchEvent) -> bool {
        match event {
            BatchEvent::LoadingModel => {
                if let Some(batch) = &mut self.batch {
                    batch.model_loading = true;
                }
                false
            }
            BatchEvent::Device(label) => {
                if let Some(batch) = &mut self.batch {
                    batch.device = Some(label);
                }
                false
            }
            BatchEvent::FileStarted { index } => {
                if let Some(batch) = &mut self.batch {
                    batch.current = Some(index);
                    batch.model_loading = false;
                    batch.stage = Stage::Decode;
                    batch.tiles_done = 0;
                    batch.tiles_total = 0;
                }
                if let Some(item) = self.queue.get_mut(index) {
                    item.status = QueueStatus::Running;
                }
                false
            }
            BatchEvent::Progress { index, progress } => {
                if let Some(batch) = &mut self.batch {
                    batch.current = Some(index);
                    match progress {
                        Progress::Stage(stage) => {
                            batch.stage = stage;
                            batch.model_loading = false;
                        }
                        Progress::Tiles { done, total } => {
                            batch.tiles_done = done;
                            batch.tiles_total = total;
                        }
                    }
                }
                false
            }
            BatchEvent::FileDone {
                index,
                output: _,
                width,
                height,
                elapsed,
                preview,
            } => {
                if let Some(batch) = &mut self.batch {
                    batch.current = None;
                }
                if let Some(item) = self.queue.get_mut(index) {
                    item.status = QueueStatus::Done {
                        width,
                        height,
                        elapsed_ms: elapsed.as_millis() as u64,
                    };
                }
                self.batch_preview = Some(Arc::new(preview));
                false
            }
            BatchEvent::FileFailed { index, detail } => {
                if let Some(batch) = &mut self.batch {
                    batch.failed += 1;
                    batch.current = None;
                }
                if let Some(item) = self.queue.get_mut(index) {
                    item.status = QueueStatus::Failed(detail);
                }
                false
            }
            BatchEvent::Finished { .. } => {
                if let Some(batch) = &mut self.batch {
                    batch.finished = true;
                    batch.current = None;
                }
                true
            }
            BatchEvent::Cancelled => {
                if let Some(batch) = &mut self.batch {
                    batch.finished = true;
                    batch.cancelled = true;
                    if let Some(index) = batch.current
                        && let Some(item) = self.queue.get_mut(index)
                    {
                        item.status = QueueStatus::Cancelled;
                    }
                    batch.current = None;
                }
                true
            }
            BatchEvent::Fatal { failure, .. } => {
                if let Some(batch) = &mut self.batch {
                    batch.finished = true;
                    batch.current = None;
                }
                self.failure = Some(match failure {
                    JobFailure::Open(error) => Failure::Open(error),
                    JobFailure::Run(error) => Failure::Run(error),
                });
                true
            }
        }
    }

    pub fn fail_batch_thread(&mut self) {
        if let Some(batch) = &mut self.batch
            && !batch.finished
        {
            batch.finished = true;
            batch.current = None;
            self.failure = Some(Failure::Run(RunError::Backend {
                detail: "the batch thread stopped without a result".to_string(),
            }));
        }
    }

    pub fn refresh_issues(&mut self) {
        self.issues = pipeline::validate(&self.nodes);
        if self.is_folder_source() && self.queue.is_empty() {
            self.issues.push(Issue::SourceEmpty);
        }
    }

    pub fn refresh_models(&mut self) {
        self.models = inference::scan_models(&self.models_dir);
        let first = self.models.first().cloned();
        for node in &mut self.nodes {
            if let NodeOptions::Upscale { model, tiler, tile } = &node.options
                && model.as_ref().is_none_or(|path| !path.is_file())
                && let Some(candidate) = first.clone()
            {
                let (tiler, tile) = (*tiler, *tile);
                node.options = NodeOptions::Upscale {
                    model: Some(candidate),
                    tiler,
                    tile,
                };
            }
        }
        self.refresh_issues();
    }

    pub fn select(&mut self, id: u64) {
        if self.nodes.iter().any(|node| node.id == id) {
            self.selected = Some(id);
        }
    }

    pub fn selected_node(&self) -> Option<&Node> {
        let selected = self.selected?;
        self.nodes.iter().find(|node| node.id == selected)
    }

    pub fn selected_node_mut(&mut self) -> Option<&mut Node> {
        let selected = self.selected?;
        self.nodes.iter_mut().find(|node| node.id == selected)
    }

    pub fn toggle_enabled(&mut self, id: u64) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            node.enabled = !node.enabled;
        }
        self.refresh_issues();
    }

    pub fn add_node(&mut self, kind: NodeKind) {
        // One writer is the run's contract; select the existing one instead of
        // silently adding a destination the pipeline would never execute.
        if kind == NodeKind::Output
            && let Some(index) = self
                .nodes
                .iter()
                .position(|node| node.kind() == NodeKind::Output)
        {
            let node = &mut self.nodes[index];
            node.enabled = true;
            self.selected = Some(node.id);
            self.refresh_issues();
            return;
        }
        let options = match kind {
            NodeKind::Source => NodeOptions::Source {
                path: None,
                folder: false,
                recursive: false,
                mode: "rgb".to_string(),
            },
            NodeKind::Resize => NodeOptions::Resize { percent: 100 },
            NodeKind::Upscale => NodeOptions::Upscale {
                model: self.models.first().cloned(),
                tiler: Tiler::Exact,
                tile: pipeline::DEFAULT_TILE_SIZE,
            },
            NodeKind::Output => {
                let path = self
                    .source_path
                    .as_ref()
                    .map(|path| default_output_path(path, pipeline::OutputFormat::Png));
                NodeOptions::Output {
                    path,
                    format: pipeline::OutputFormat::Png,
                    folder: false,
                }
            }
        };
        let id = self.next_id;
        self.next_id += 1;
        // Insert before the output node so adding processing steps feels like
        // extending the chain rather than appending after the writer.
        let position = self
            .nodes
            .iter()
            .position(|node| node.kind() == NodeKind::Output && kind != NodeKind::Output)
            .unwrap_or(self.nodes.len());
        self.nodes.insert(position, Node::new(id, options));
        self.selected = Some(id);
        self.refresh_issues();
    }

    pub fn remove_node(&mut self, id: u64) {
        self.nodes.retain(|node| node.id != id);
        if self.selected == Some(id) {
            self.selected = self.nodes.first().map(|node| node.id);
        }
        self.refresh_issues();
    }

    pub fn move_node(&mut self, id: u64, delta: i32) {
        let Some(index) = self.nodes.iter().position(|node| node.id == id) else {
            return;
        };
        let target = index as i32 + delta;
        if target < 0 || target as usize >= self.nodes.len() {
            return;
        }
        let node = self.nodes.remove(index);
        self.nodes.insert(target as usize, node);
        self.refresh_issues();
    }

    pub fn set_source(&mut self, path: PathBuf, image: RgbImage) {
        self.source_path = Some(path.clone());
        self.source = Some(Arc::new(image));
        self.source_error = None;
        self.queue.clear();
        self.batch = None;
        self.batch_job = None;
        self.batch_preview = None;
        self.preset_extras = ExportExtras::default();
        let mode = self
            .nodes
            .iter()
            .find_map(|node| match &node.options {
                NodeOptions::Source { mode, .. } => Some(mode.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "rgb".to_string());
        if let Some(node) = self
            .nodes
            .iter_mut()
            .find(|node| matches!(node.options, NodeOptions::Source { .. }))
        {
            node.options = NodeOptions::Source {
                path: Some(path.clone()),
                folder: false,
                recursive: false,
                mode,
            };
        }
        let format = self
            .nodes
            .iter()
            .find_map(|node| match node.options {
                NodeOptions::Output { format, .. } => Some(format),
                _ => None,
            })
            .unwrap_or(pipeline::OutputFormat::Png);
        let auto = default_output_path(&path, format);
        let output = self
            .nodes
            .iter_mut()
            .find_map(|node| match &mut node.options {
                NodeOptions::Output { path, folder, .. } => {
                    *folder = false;
                    Some(path)
                }
                _ => None,
            });
        if let Some(output) = output {
            let should_replace = output.is_none() || *output == self.auto_output;
            if should_replace {
                *output = Some(auto.clone());
                self.auto_output = Some(auto);
            }
        }
        self.refresh_issues();
    }

    pub fn set_recursive(&mut self, recursive: bool) {
        if self.running.is_some() || self.batch_job.is_some() {
            return;
        }
        if self.source_folder().is_some()
            && let Some(node) = self
                .nodes
                .iter_mut()
                .find(|node| matches!(node.options, NodeOptions::Source { folder: true, .. }))
            && let NodeOptions::Source {
                recursive: node_recursive,
                ..
            } = &mut node.options
        {
            *node_recursive = recursive;
            if let Err(detail) = self.rescan_queue() {
                self.source_error = Some(ImageError {
                    path: self.source_path.clone().unwrap_or_default(),
                    detail,
                });
            }
        }
        self.refresh_issues();
    }

    pub fn set_output_format(&mut self, format: pipeline::OutputFormat) {
        if self.running.is_some() || self.batch_job.is_some() {
            return;
        }
        let mut previous_auto = self.auto_output.clone();
        for node in &mut self.nodes {
            if let NodeOptions::Output {
                path,
                format: node_format,
                folder,
                ..
            } = &mut node.options
            {
                *node_format = format;
                if !*folder
                    && path.is_some()
                    && *path == previous_auto
                    && let Some(current) = path.as_ref()
                {
                    let next = current.with_extension(format.extension());
                    *path = Some(next.clone());
                    previous_auto = Some(next);
                }
            }
        }
        self.auto_output = previous_auto;
        if self.is_folder_source() {
            let _ = self.rescan_queue();
        }
        self.refresh_issues();
    }

    pub fn set_model(&mut self, id: u64, path: PathBuf) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
            && let NodeOptions::Upscale { model, .. } = &mut node.options
        {
            *model = Some(path);
        }
        self.refresh_issues();
    }

    pub fn set_tiler(&mut self, id: u64, tiler: Tiler) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
            && let NodeOptions::Upscale {
                tiler: node_tiler, ..
            } = &mut node.options
        {
            *node_tiler = tiler;
        }
        self.refresh_issues();
    }

    pub fn set_tile(&mut self, id: u64, tile: u32) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
            && let NodeOptions::Upscale {
                tile: node_tile, ..
            } = &mut node.options
        {
            *node_tile = tile;
        }
    }

    pub fn set_resize(&mut self, id: u64, percent: u32) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
            && let NodeOptions::Resize {
                percent: node_percent,
            } = &mut node.options
        {
            *node_percent = percent;
        }
        self.refresh_issues();
    }

    pub fn set_output_path(&mut self, id: u64, path: PathBuf) {
        if self.running.is_some() || self.batch_job.is_some() {
            return;
        }
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
            && let NodeOptions::Output {
                path: node_path, ..
            } = &mut node.options
        {
            *node_path = Some(path);
            // An explicit destination stops following the source file name.
            self.auto_output = None;
        }
        if self.is_folder_source() {
            let _ = self.rescan_queue();
        }
        self.refresh_issues();
    }

    /// The worker vanished without a terminal event (a panic, for example):
    /// leave the editor usable and say what happened instead of staying busy.
    pub fn fail_run_thread(&mut self) {
        if self.running.is_some() {
            self.running = None;
            self.failure = Some(Failure::Run(RunError::Backend {
                detail: "the run thread stopped without a result".to_string(),
            }));
        }
    }

    pub fn clear_result(&mut self) {
        self.result = None;
        self.failure = None;
    }

    pub fn job_request(&self) -> Result<JobRequest, Vec<Issue>> {
        self.refresh_issues_or_return().map(|_| JobRequest {
            nodes: self.nodes.clone(),
            source: Arc::clone(self.source.as_ref().expect("checked by validation")),
            model: self
                .nodes
                .iter()
                .find_map(|node| match &node.options {
                    NodeOptions::Upscale {
                        model: Some(path), ..
                    } => Some(path.clone()),
                    _ => None,
                })
                .expect("checked by validation"),
            device: self.settings.device,
        })
    }

    fn refresh_issues_or_return(&self) -> Result<(), Vec<Issue>> {
        let issues = pipeline::validate(&self.nodes);
        if issues.is_empty() {
            Ok(())
        } else {
            Err(issues)
        }
    }

    /// Apply one event from the run thread; returns true when the run ended.
    pub fn apply_event(&mut self, event: JobEvent) -> bool {
        match event {
            JobEvent::LoadingModel => {
                if let Some(running) = &mut self.running {
                    running.model_loading = true;
                }
                false
            }
            JobEvent::Device(label) => {
                if let Some(running) = &mut self.running {
                    running.device = Some(label);
                }
                false
            }
            JobEvent::Progress(Progress::Stage(stage)) => {
                if let Some(running) = &mut self.running {
                    running.stage = stage;
                    running.model_loading = false;
                }
                false
            }
            JobEvent::Progress(Progress::Tiles { done, total }) => {
                if let Some(running) = &mut self.running {
                    running.tiles_done = done;
                    running.tiles_total = total;
                }
                false
            }
            JobEvent::Finished { outcome, preview } => {
                self.running = None;
                self.failure = None;
                self.cancelled = false;
                self.result = Some(ResultView {
                    summary: RunSummary {
                        output: outcome.output,
                        width: outcome.width,
                        height: outcome.height,
                        device: outcome.device,
                        elapsed: outcome.elapsed,
                    },
                    image: Arc::new(outcome.image),
                    preview: Arc::new(preview),
                });
                true
            }
            JobEvent::Cancelled => {
                self.running = None;
                self.cancelled = true;
                true
            }
            JobEvent::Failed { failure, .. } => {
                self.running = None;
                self.cancelled = false;
                self.failure = Some(match failure {
                    JobFailure::Open(error) => Failure::Open(error),
                    JobFailure::Run(error) => Failure::Run(error),
                });
                true
            }
        }
    }
}

pub fn node_with_enabled(id: u64, options: NodeOptions, enabled: bool) -> Node {
    let mut node = Node::new(id, options);
    node.enabled = enabled;
    node
}

fn default_output_path(source: &Path, format: pipeline::OutputFormat) -> PathBuf {
    let stem = source
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "result".to_string());
    source.with_file_name(format!("{stem}_mangascale.{}", format.extension()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    fn state() -> AppState {
        AppState::new(Settings::default())
    }

    #[test]
    fn default_output_follows_the_source() {
        let path = PathBuf::from("C:/art/page 01.png");
        let output = default_output_path(&path, pipeline::OutputFormat::Png);
        assert_eq!(output, PathBuf::from("C:/art/page 01_mangascale.png"));
        let jpeg = default_output_path(&path, pipeline::OutputFormat::Jpeg);
        assert_eq!(jpeg, PathBuf::from("C:/art/page 01_mangascale.jpg"));
    }

    #[test]
    fn changing_the_file_keeps_the_reader_mode() {
        let mut state = state();
        for node in &mut state.nodes {
            if let NodeOptions::Source { mode, .. } = &mut node.options {
                *mode = "gray".to_string();
            }
        }
        state.set_source(PathBuf::from("C:/art/page.png"), RgbImage::new(1, 1));
        assert!(state.nodes.iter().any(|node| matches!(
            &node.options,
            NodeOptions::Source { mode, .. } if mode == "gray"
        )));
    }

    #[test]
    fn adding_nodes_keeps_the_writer_last() {
        let mut state = state();
        let output_id = state
            .nodes
            .iter()
            .find(|node| node.kind() == NodeKind::Output)
            .unwrap()
            .id;
        state.add_node(NodeKind::Resize);
        assert_eq!(state.nodes.last().unwrap().id, output_id);
        assert_eq!(state.nodes.len(), 4);
    }

    #[test]
    fn event_sequence_finishes_the_run() {
        let mut state = state();
        state.running = Some(Running {
            stage: Stage::Upscale,
            model_loading: false,
            device: None,
            tiles_done: 0,
            tiles_total: 0,
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        assert!(!state.apply_event(JobEvent::Device("CPU".to_string())));
        assert!(!state.apply_event(JobEvent::Progress(Progress::Tiles { done: 1, total: 4 })));
        assert_eq!(state.running.as_ref().unwrap().tiles_done, 1);
        assert!(state.apply_event(JobEvent::Cancelled));
        assert!(state.running.is_none());
    }

    #[test]
    fn oversized_sources_are_refused_before_decoding() {
        let path = Path::new("page.png");
        assert!(check_dimensions(path, 4000, 4000).is_ok());
        let error = check_dimensions(path, 20_000, 20_000).unwrap_err();
        assert!(error.detail.contains("400 MP"));
    }

    #[test]
    fn a_dead_worker_clears_the_busy_state() {
        let mut state = state();
        state.running = Some(Running {
            stage: Stage::Upscale,
            model_loading: false,
            device: None,
            tiles_done: 1,
            tiles_total: 2,
            started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        });
        state.fail_run_thread();
        assert!(state.running.is_none());
        assert!(matches!(
            state.failure,
            Some(Failure::Run(RunError::Backend { .. }))
        ));
    }

    #[test]
    fn folder_preset_scans_the_queue_and_exports_folders() {
        let dir = std::env::temp_dir().join(format!("mangascale-folder-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let input = dir.join("in");
        let output = dir.join("out");
        std::fs::create_dir_all(&input).unwrap();
        std::fs::create_dir_all(&output).unwrap();
        RgbImage::new(4, 3).save(input.join("b.png")).unwrap();
        RgbImage::new(2, 2).save(input.join("a.jpg")).unwrap();
        let model = dir.join("model.onnx");
        std::fs::write(&model, b"").unwrap();
        let preset = serde_json::json!([
            {"type": "folder_reader", "options": {"path": input, "recursive": false, "mode": "rgb"}},
            {"type": "upscale", "options": {"model": model, "tiler": "exact", "exact_tiler_size": 256, "dtype": "F32"}},
            {"type": "folder_writer", "options": {"path": output, "format": "jpeg"}}
        ])
        .to_string();
        let mut state = state();
        let report = state.import_preset(&preset).unwrap();
        assert!(report.folder);
        assert!(state.is_folder_source());
        assert_eq!(state.queue.len(), 2);
        assert!(state.queue.iter().all(|item| {
            item.output
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jpg"))
        }));
        assert!(state.queue[0].output.starts_with(&output));
        assert_eq!(state.issues, Vec::new());

        let exported = state.export_preset_text();
        let reopened = pipeline::preset::parse_preset_lenient(&exported).unwrap();
        assert!(matches!(reopened.nodes[0], PresetNode::FolderReader { .. }));
        assert!(matches!(
            reopened.nodes[2],
            PresetNode::FolderWriter {
                format: pipeline::OutputFormat::Jpeg,
                ..
            }
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn batch_events_stop_at_the_running_row() {
        let mut state = state();
        state.queue = ["a", "b", "c"]
            .into_iter()
            .map(|stem| batch::QueueItem {
                input: PathBuf::from(format!("{stem}.png")),
                relative: PathBuf::from(format!("{stem}.png")),
                output: PathBuf::from(format!("out/{stem}.png")),
                status: batch::QueueStatus::Pending,
            })
            .collect();
        state.batch = Some(BatchView {
            current: None,
            failed: 0,
            model_loading: true,
            device: None,
            stage: Stage::Decode,
            tiles_done: 0,
            tiles_total: 0,
            started: Instant::now(),
            finished: false,
            cancelled: false,
            cancel: Arc::new(AtomicBool::new(false)),
        });
        state.apply_batch_event(batch::BatchEvent::FileStarted { index: 0 });
        state.apply_batch_event(batch::BatchEvent::FileFailed {
            index: 0,
            detail: "broken".to_string(),
        });
        state.apply_batch_event(batch::BatchEvent::FileStarted { index: 1 });
        state.apply_batch_event(batch::BatchEvent::Cancelled);
        assert!(matches!(
            state.queue[0].status,
            batch::QueueStatus::Failed(_)
        ));
        assert!(matches!(
            state.queue[1].status,
            batch::QueueStatus::Cancelled
        ));
        assert!(matches!(state.queue[2].status, batch::QueueStatus::Pending));
        assert!(state.batch.as_ref().unwrap().cancelled);
    }

    #[test]
    fn unsupported_nodes_survive_import_and_export() {
        let dir = std::env::temp_dir().join(format!("mangascale-extras-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let image = dir.join("in.png");
        RgbImage::new(1, 1).save(&image).unwrap();
        let preset = serde_json::json!([
            {"type": "file_reader", "options": {"path": image}},
            {"type": "level", "options": {"gamma": 1.2}},
            {"type": "file_writer", "options": {"path": dir.join("out.png")}}
        ])
        .to_string();
        let mut state = state();
        let report = state.import_preset(&preset).unwrap();
        assert_eq!(report.unsupported, vec!["level".to_string()]);
        let exported = state.export_preset_text();
        let document: Value = serde_json::from_str(&exported).unwrap();
        let types: Vec<&str> = document
            .as_array()
            .unwrap()
            .iter()
            .map(|node| node["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, vec!["file_reader", "level", "file_writer"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn duplicate_reader_keeps_unknown_nodes_before_the_writer() {
        let dir =
            std::env::temp_dir().join(format!("mangascale-duplicates-{}", std::process::id()));
        let preset = serde_json::json!([
            {"type": "file_reader", "options": {"path": dir.join("a.png")}},
            {"type": "file_reader", "options": {"path": dir.join("b.png")}},
            {"type": "level", "options": {"gamma": 1.2}},
            {"type": "file_writer", "options": {"path": dir.join("out.png")}}
        ])
        .to_string();
        let mut state = state();
        let report = state.import_preset(&preset).unwrap();
        assert_eq!(report.skipped_nodes, 1);
        let exported = state.export_preset_text();
        let document: Value = serde_json::from_str(&exported).unwrap();
        let types: Vec<&str> = document
            .as_array()
            .unwrap()
            .iter()
            .map(|node| node["type"].as_str().unwrap())
            .collect();
        assert_eq!(types, vec!["file_reader", "level", "file_writer"]);
    }

    #[test]
    fn import_keeps_a_disabled_node_disabled() {
        let preset = r#"[
            {"type":"file_reader","options":{"path":"a.png"},"enabled":false},
            {"type":"file_writer","options":{"path":"b.png"}}
        ]"#;
        let mut state = state();
        state.import_preset(preset).unwrap();
        assert!(!state.nodes[0].enabled);
        assert!(state.nodes[1].enabled);
        let exported = state.export_preset_text();
        let document: Value = serde_json::from_str(&exported).unwrap();
        assert_eq!(document[0]["enabled"], Value::Bool(false));
    }

    #[test]
    fn language_and_device_survive_json() {
        let dir = std::env::temp_dir().join(format!("mangascale-app-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("settings.json");
        let settings = Settings {
            language: LanguageChoice::English,
            device: DeviceChoice::Cpu,
            beta_onnx: true,
        };
        settings::save_to(&path, &settings).unwrap();
        assert_eq!(settings::load_from(&path).unwrap(), settings);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
