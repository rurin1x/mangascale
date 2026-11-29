//! Typed image pipeline: nodes, validation, ordered processing and saving.
//!
//! This module must stay usable without a window: the app and the tests drive
//! it through plain values. Neural upscaling lives behind [`UpscaleBackend`].

pub mod effects;
pub mod frame;
pub mod ops;
pub mod parity;
pub mod preset;

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use image::imageops::FilterType;
use image::{ImageEncoder, RgbImage};

/// Largest result this build allocates, checked before a resize or upscale.
pub const MAX_IMAGE_PIXELS: u64 = 100_000_000;
/// Fixed overlap used by the reference tiler between neighbouring tiles.
pub const TILE_OVERLAP: u32 = 32;
/// Tile size the editor starts with, matching the reference default.
pub const DEFAULT_TILE_SIZE: u32 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tiler {
    Exact,
    Max,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputFormat {
    Png,
    Jpeg,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            OutputFormat::Png => "png",
            OutputFormat::Jpeg => "jpg",
        }
    }

    pub fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| extension.to_ascii_lowercase())
            .as_deref()
        {
            Some("jpg" | "jpeg") => OutputFormat::Jpeg,
            _ => OutputFormat::Png,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum NodeOptions {
    Source {
        path: Option<PathBuf>,
        /// Read every supported image in `path` when it is a directory.
        folder: bool,
        recursive: bool,
        /// Reference reader mode (`rgb`, `gray`, `dynamic`). The native
        /// decoder always produces RGB; this is kept for preset round-trips.
        mode: String,
    },
    Resize {
        percent: u32,
    },
    Upscale {
        model: Option<PathBuf>,
        tiler: Tiler,
        tile: u32,
    },
    Output {
        path: Option<PathBuf>,
        format: OutputFormat,
        /// Treat `path` as a directory and write one file per input.
        folder: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Source,
    Resize,
    Upscale,
    Output,
}

impl NodeOptions {
    pub fn kind(&self) -> NodeKind {
        match self {
            NodeOptions::Source { .. } => NodeKind::Source,
            NodeOptions::Resize { .. } => NodeKind::Resize,
            NodeOptions::Upscale { .. } => NodeKind::Upscale,
            NodeOptions::Output { .. } => NodeKind::Output,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: u64,
    pub enabled: bool,
    pub options: NodeOptions,
}

impl Node {
    pub fn new(id: u64, options: NodeOptions) -> Self {
        Self {
            id,
            enabled: true,
            options,
        }
    }

    pub fn kind(&self) -> NodeKind {
        self.options.kind()
    }
}

/// A runnable starting pipeline: read one image, upscale it, write the result.
pub fn default_nodes() -> Vec<Node> {
    vec![
        Node::new(
            1,
            NodeOptions::Source {
                path: None,
                folder: false,
                recursive: false,
                mode: "rgb".to_string(),
            },
        ),
        Node::new(
            2,
            NodeOptions::Upscale {
                model: None,
                tiler: Tiler::Exact,
                tile: DEFAULT_TILE_SIZE,
            },
        ),
        Node::new(
            3,
            NodeOptions::Output {
                path: None,
                format: OutputFormat::Png,
                folder: false,
            },
        ),
    ]
}

/// A pipeline problem, kept as an identifier so the UI can localize it.
#[derive(Clone, Debug, PartialEq)]
pub enum Issue {
    NoSourceNode,
    NoSourceFile,
    SourceNotFound(PathBuf),
    NoOutputNode,
    NoOutputPath,
    MissingModel,
    ModelNotFound(PathBuf),
    ModelNotOnnx(PathBuf),
    InvalidResize(u32),
    SourceEmpty,
    OutputNotFolder(PathBuf),
    UnsupportedOption {
        node: u64,
        field: &'static str,
        value: String,
    },
}

/// Everything that stops a run before or during processing.
#[derive(Clone, Debug, PartialEq)]
pub enum RunError {
    Cancelled,
    Invalid(Vec<Issue>),
    Decode { path: PathBuf, detail: String },
    Backend { detail: String },
    Encode { path: PathBuf, detail: String },
    Io { path: PathBuf, detail: String },
    OutputExists(PathBuf),
    OutputTooLarge { width: u32, height: u32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Decode,
    Resize,
    Upscale,
    Write,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Progress {
    Stage(Stage),
    Tiles { done: u32, total: u32 },
}

pub type ProgressFn<'a> = &'a mut dyn FnMut(Progress);

/// Neural upscaling, implemented by `crate::inference`.
pub trait UpscaleBackend {
    /// Human-readable device name, e.g. `NVIDIA CUDA 0` or `CPU`.
    fn device_label(&self) -> &str;
    /// The fixed scale factor the loaded model applies.
    fn scale(&self) -> u32;
    fn upscale(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &AtomicBool,
    ) -> Result<RgbImage, RunError>;

    /// Keep the model's float output until the writer, as the reference does.
    fn upscale_float(
        &mut self,
        input: &RgbImage,
        tiler: Tiler,
        tile: u32,
        progress: ProgressFn<'_>,
        cancel: &AtomicBool,
    ) -> Result<frame::Frame, RunError> {
        let image = self.upscale(input, tiler, tile, progress, cancel)?;
        Ok(frame::Frame::from_rgb8(&image))
    }
}

#[derive(Clone, Debug)]
pub struct RunOutcome {
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub device: String,
    pub elapsed: Duration,
    pub image: RgbImage,
}

pub fn validate(nodes: &[Node]) -> Vec<Issue> {
    let mut issues = Vec::new();
    let enabled = nodes.iter().filter(|node| node.enabled);

    let mut sources = enabled.clone().filter_map(|node| match &node.options {
        NodeOptions::Source { path, folder, .. } => Some((path, *folder)),
        _ => None,
    });
    match sources.next() {
        None => issues.push(Issue::NoSourceNode),
        Some((None, _)) => issues.push(Issue::NoSourceFile),
        Some((Some(path), folder)) => {
            let exists = if folder {
                path.is_dir()
            } else {
                path.is_file()
            };
            if !exists {
                issues.push(Issue::SourceNotFound(path.clone()));
            }
        }
    }

    for node in nodes.iter().filter(|node| node.enabled) {
        match &node.options {
            NodeOptions::Upscale { model, .. } => match model {
                None => issues.push(Issue::MissingModel),
                Some(path) => {
                    let extension = path.extension().and_then(|value| value.to_str());
                    if !extension.is_some_and(|value| value.eq_ignore_ascii_case("onnx")) {
                        issues.push(Issue::ModelNotOnnx(path.clone()));
                    } else if !path.is_file() {
                        issues.push(Issue::ModelNotFound(path.clone()));
                    }
                }
            },
            NodeOptions::Resize { percent } if !(10..=800).contains(percent) => {
                issues.push(Issue::InvalidResize(*percent));
            }
            _ => {}
        }
    }

    let outputs: Vec<_> = nodes
        .iter()
        .filter(|node| node.enabled)
        .filter_map(|node| match &node.options {
            NodeOptions::Output { path, folder, .. } => Some((path, *folder)),
            _ => None,
        })
        .collect();
    if outputs.is_empty() {
        issues.push(Issue::NoOutputNode);
    } else if outputs.iter().any(|(path, _)| path.is_none()) {
        issues.push(Issue::NoOutputPath);
    } else {
        for (path, folder) in outputs {
            if let Some(path) = path
                && path.exists()
                && (folder != path.is_dir())
            {
                issues.push(Issue::OutputNotFolder(path.clone()));
            }
        }
    }

    issues
}

/// Run every enabled node in order. The source image is decoded by the caller
/// so a preview and the run share one decode.
pub fn run(
    nodes: &[Node],
    source: &RgbImage,
    backend: &mut dyn UpscaleBackend,
    progress: ProgressFn<'_>,
    cancel: &AtomicBool,
) -> Result<RunOutcome, RunError> {
    run_with_policy(nodes, source, backend, progress, cancel, true)
}

/// Queue entries reserve their output names at scan time. A file that appears
/// after planning must fail the item instead of being replaced.
pub fn run_preserving_existing(
    nodes: &[Node],
    source: &RgbImage,
    backend: &mut dyn UpscaleBackend,
    progress: ProgressFn<'_>,
    cancel: &AtomicBool,
) -> Result<RunOutcome, RunError> {
    run_with_policy(nodes, source, backend, progress, cancel, false)
}

fn run_with_policy(
    nodes: &[Node],
    source: &RgbImage,
    backend: &mut dyn UpscaleBackend,
    progress: ProgressFn<'_>,
    cancel: &AtomicBool,
    overwrite: bool,
) -> Result<RunOutcome, RunError> {
    let started = Instant::now();
    let issues = validate(nodes);
    if !issues.is_empty() {
        return Err(RunError::Invalid(issues));
    }

    let mut image = source.clone();
    if nodes.iter().any(|node| {
        node.enabled
            && matches!(
                &node.options,
                NodeOptions::Source {
                    mode,
                    ..
                } if mode == "gray"
            )
    }) {
        for pixel in image.pixels_mut() {
            let [r, g, b] = pixel.0;
            let luma = (0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b))
                .round() as u8;
            *pixel = image::Rgb([luma, luma, luma]);
        }
    }
    let mut written: Option<(PathBuf, u32, u32)> = None;

    for node in nodes.iter().filter(|node| node.enabled) {
        if cancel.load(Ordering::Relaxed) {
            return Err(RunError::Cancelled);
        }
        match &node.options {
            NodeOptions::Source { .. } => {}
            NodeOptions::Resize { percent } => {
                progress(Progress::Stage(Stage::Resize));
                let scale = *percent as f32 / 100.0;
                let width = ((image.width() as f32 * scale).round() as u32).max(1);
                let height = ((image.height() as f32 * scale).round() as u32).max(1);
                if (width as u64) * (height as u64) > MAX_IMAGE_PIXELS {
                    return Err(RunError::OutputTooLarge { width, height });
                }
                image = image::imageops::resize(&image, width, height, FilterType::Lanczos3);
            }
            NodeOptions::Upscale { tiler, tile, .. } => {
                progress(Progress::Stage(Stage::Upscale));
                image = backend.upscale(&image, *tiler, *tile, progress, cancel)?;
            }
            NodeOptions::Output { path, format, .. } => {
                let Some(path) = path else {
                    return Err(RunError::Invalid(vec![Issue::NoOutputPath]));
                };
                progress(Progress::Stage(Stage::Write));
                if cancel.load(Ordering::Relaxed) {
                    return Err(RunError::Cancelled);
                }
                if !overwrite && path.exists() {
                    return Err(RunError::OutputExists(path.clone()));
                }
                save_image_with_policy(&image, path, *format, overwrite)?;
                written = Some((path.clone(), image.width(), image.height()));
                // A writer closes the chain: later nodes would change an image
                // that is already on disk, and the preview would stop matching
                // the saved file.
                break;
            }
        }
    }

    let (path, width, height) = written.ok_or(RunError::Invalid(vec![Issue::NoOutputNode]))?;
    Ok(RunOutcome {
        output: path,
        width,
        height,
        device: backend.device_label().to_string(),
        elapsed: started.elapsed(),
        image,
    })
}

/// Encode to a sibling temporary file and move it into place, so a failure
/// never leaves a half-written result behind.
pub fn save_image(image: &RgbImage, path: &Path, format: OutputFormat) -> Result<(), RunError> {
    save_image_with_policy(image, path, format, true)
}

fn save_image_with_policy(
    image: &RgbImage,
    path: &Path,
    format: OutputFormat,
    overwrite: bool,
) -> Result<(), RunError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|error| RunError::Io {
            path: parent.to_path_buf(),
            detail: error.to_string(),
        })?;
    }

    let temp = crate::fsutil::temp_path(path);

    let encode = || -> Result<(), RunError> {
        let file = std::fs::File::create(&temp).map_err(|error| RunError::Io {
            path: temp.clone(),
            detail: error.to_string(),
        })?;
        let mut writer = std::io::BufWriter::new(file);
        let encode_error = |error: image::ImageError| RunError::Encode {
            path: path.to_path_buf(),
            detail: error.to_string(),
        };
        match format {
            OutputFormat::Png => image::codecs::png::PngEncoder::new(&mut writer)
                .write_image(
                    image.as_raw(),
                    image.width(),
                    image.height(),
                    image::ExtendedColorType::Rgb8,
                )
                .map_err(encode_error)?,
            OutputFormat::Jpeg => {
                let mut encoder =
                    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut writer, 92);
                encoder
                    .encode(
                        image.as_raw(),
                        image.width(),
                        image.height(),
                        image::ExtendedColorType::Rgb8,
                    )
                    .map_err(encode_error)?
            }
        }
        // The encoders may leave their last bytes in the buffer; a failed
        // flush must not be hidden by a successful move.
        let io_error = |error: std::io::Error| RunError::Io {
            path: path.to_path_buf(),
            detail: error.to_string(),
        };
        writer.flush().map_err(io_error)?;
        writer.get_ref().sync_all().map_err(io_error)?;
        Ok(())
    };

    if let Err(error) = encode() {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    if overwrite {
        crate::fsutil::replace_file(&temp, path).map_err(|error| {
            let _ = std::fs::remove_file(&temp);
            RunError::Io {
                path: path.to_path_buf(),
                detail: error.to_string(),
            }
        })?;
    } else if let Err(error) = publish_without_replace(&temp, path) {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    } else {
        let _ = std::fs::remove_file(&temp);
    }
    Ok(())
}

/// Publishes `temp` under a name that must still be free.
///
/// A hard link is atomic and cannot replace a name that appeared after
/// planning. Filesystems without hard links (exFAT, FAT32, some network
/// shares) cannot publish that way; fall back to an atomic `create_new` name
/// reservation followed by a copy, which also cannot replace an existing file.
fn publish_without_replace(temp: &Path, path: &Path) -> Result<(), RunError> {
    match std::fs::hard_link(temp, path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists || path.exists() => {
            Err(RunError::OutputExists(path.to_path_buf()))
        }
        Err(link_error) => copy_new_file(temp, path).map_err(|error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists || path.exists() {
                RunError::OutputExists(path.to_path_buf())
            } else {
                RunError::Io {
                    path: path.to_path_buf(),
                    detail: format!("hard link failed ({link_error}); copy failed ({error})"),
                }
            }
        }),
    }
}

/// Copies `temp` into a newly created, non-replaceable target file.
///
/// Shortcut: the copy is not atomic, so a process crash can leave a partial
/// target; normal copy errors remove it. The target name is never replaced and
/// the next run will report it instead of overwriting it.
fn copy_new_file(temp: &Path, path: &Path) -> std::io::Result<()> {
    let mut target = OpenOptions::new().write(true).create_new(true).open(path)?;
    let result = (|| {
        let mut source = File::open(temp)?;
        std::io::copy(&mut source, &mut target)?;
        target.sync_all()
    })();
    if result.is_err() {
        drop(target);
        let _ = std::fs::remove_file(path);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    struct PassthroughBackend;

    impl UpscaleBackend for PassthroughBackend {
        fn device_label(&self) -> &str {
            "test"
        }
        fn scale(&self) -> u32 {
            1
        }
        fn upscale(
            &mut self,
            input: &RgbImage,
            _tiler: Tiler,
            _tile: u32,
            _progress: ProgressFn<'_>,
            _cancel: &AtomicBool,
        ) -> Result<RgbImage, RunError> {
            Ok(input.clone())
        }
    }

    fn temp_dir() -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "mangascale-test-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn default_pipeline_runs_and_saves() {
        let dir = temp_dir();
        let input = dir.join("in.png");
        let output = dir.join("out.png");
        let model = dir.join("model.onnx");
        std::fs::write(&model, b"").unwrap();
        let image = RgbImage::from_fn(3, 2, |x, y| image::Rgb([x as u8 * 10, y as u8 * 20, 7]));
        image.save(&input).unwrap();

        let mut nodes = default_nodes();
        nodes[0].options = NodeOptions::Source {
            path: Some(input.clone()),
            folder: false,
            recursive: false,
            mode: "rgb".to_string(),
        };
        nodes[1].options = NodeOptions::Upscale {
            model: Some(model),
            tiler: Tiler::Exact,
            tile: DEFAULT_TILE_SIZE,
        };
        nodes[2].options = NodeOptions::Output {
            path: Some(output.clone()),
            format: OutputFormat::Png,
            folder: false,
        };

        let mut progress = Vec::new();
        let cancel = AtomicBool::new(false);
        let outcome = run(
            &nodes,
            &image,
            &mut PassthroughBackend,
            &mut |event| progress.push(event),
            &cancel,
        )
        .unwrap();

        assert_eq!(outcome.width, 3);
        assert_eq!(outcome.height, 2);
        assert_eq!(progress.first(), Some(&Progress::Stage(Stage::Upscale)));
        assert_eq!(progress.last(), Some(&Progress::Stage(Stage::Write)));
        let saved = image::open(&output).unwrap().to_rgb8();
        assert_eq!(saved, image);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn resize_node_scales_geometry() {
        let dir = temp_dir();
        let input = dir.join("in.png");
        let output = dir.join("out.png");
        let image = RgbImage::from_pixel(20, 10, image::Rgb([9, 8, 7]));
        image.save(&input).unwrap();
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Source {
                    path: Some(input),
                    folder: false,
                    recursive: false,
                    mode: "rgb".to_string(),
                },
            ),
            Node::new(2, NodeOptions::Resize { percent: 50 }),
            Node::new(
                3,
                NodeOptions::Output {
                    path: Some(output.clone()),
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
        ];
        let mut backend = PassthroughBackend;
        let cancel = AtomicBool::new(false);
        let outcome = run(&nodes, &image, &mut backend, &mut |_| {}, &cancel).unwrap();
        assert_eq!((outcome.width, outcome.height), (10, 5));
        let saved = image::open(&output).unwrap().to_rgb8();
        assert_eq!(saved.dimensions(), (10, 5));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gray_source_mode_writes_neutral_pixels() {
        let dir = temp_dir();
        let output = dir.join("gray.png");
        let input = dir.join("in.png");
        let image = RgbImage::from_pixel(1, 1, image::Rgb([200, 100, 50]));
        image.save(&input).unwrap();
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Source {
                    path: Some(input),
                    folder: false,
                    recursive: false,
                    mode: "gray".to_string(),
                },
            ),
            Node::new(
                2,
                NodeOptions::Output {
                    path: Some(output.clone()),
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
        ];
        let mut backend = PassthroughBackend;
        let cancel = AtomicBool::new(false);
        run(&nodes, &image, &mut backend, &mut |_| {}, &cancel).unwrap();
        let saved = image::open(&output).unwrap().to_rgb8();
        let pixel = saved.get_pixel(0, 0);
        assert_eq!(pixel.0, [118, 118, 118]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn preserving_existing_output_refuses_to_replace_it() {
        let dir = temp_dir();
        let input = dir.join("in.png");
        let output = dir.join("out.png");
        let image = RgbImage::from_pixel(1, 1, image::Rgb([1, 2, 3]));
        image.save(&input).unwrap();
        std::fs::write(&output, b"old").unwrap();
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Source {
                    path: Some(input),
                    folder: false,
                    recursive: false,
                    mode: "rgb".to_string(),
                },
            ),
            Node::new(
                2,
                NodeOptions::Output {
                    path: Some(output.clone()),
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
        ];
        let mut backend = PassthroughBackend;
        let cancel = AtomicBool::new(false);
        let error = run_preserving_existing(&nodes, &image, &mut backend, &mut |_| {}, &cancel)
            .unwrap_err();
        assert_eq!(error, RunError::OutputExists(output.clone()));
        assert_eq!(std::fs::read(&output).unwrap(), b"old");
        let error = save_image_with_policy(&image, &output, OutputFormat::Png, false).unwrap_err();
        assert_eq!(error, RunError::OutputExists(output.clone()));
        assert_eq!(std::fs::read(&output).unwrap(), b"old");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn copy_fallback_reserves_a_new_name_without_replacing() {
        let dir = temp_dir();
        let temp = dir.join("temp.png");
        let target = dir.join("target.png");
        std::fs::write(&temp, b"new image").unwrap();
        copy_new_file(&temp, &target).unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"new image");
        let error = copy_new_file(&temp, &target).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::AlreadyExists);
        assert_eq!(std::fs::read(&target).unwrap(), b"new image");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn failed_copy_leaves_no_reserved_target() {
        let dir = temp_dir();
        let missing = dir.join("missing.png");
        let target = dir.join("target.png");
        let error = copy_new_file(&missing, &target).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        assert!(!target.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cancellation_stops_before_writing() {
        let image = RgbImage::new(2, 2);
        let dir = temp_dir();
        let output = dir.join("cancelled.png");
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Output {
                    path: Some(output.clone()),
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
            Node::new(
                2,
                NodeOptions::Source {
                    path: Some(PathBuf::from("Cargo.toml")),
                    folder: false,
                    recursive: false,
                    mode: "rgb".to_string(),
                },
            ),
        ];
        let mut backend = PassthroughBackend;
        let cancel = AtomicBool::new(true);
        let error = run(&nodes, &image, &mut backend, &mut |_| {}, &cancel).unwrap_err();
        assert_eq!(error, RunError::Cancelled);
        assert!(!output.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn uppercase_model_extensions_validate() {
        let dir = temp_dir();
        let model = dir.join("MODEL.ONNX");
        std::fs::write(&model, b"").unwrap();
        let source = dir.join("in.png");
        RgbImage::new(1, 1).save(&source).unwrap();
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Source {
                    path: Some(source),
                    folder: false,
                    recursive: false,
                    mode: "rgb".to_string(),
                },
            ),
            Node::new(
                2,
                NodeOptions::Upscale {
                    model: Some(model),
                    tiler: Tiler::Exact,
                    tile: DEFAULT_TILE_SIZE,
                },
            ),
            Node::new(
                3,
                NodeOptions::Output {
                    path: Some(dir.join("out.png")),
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
        ];
        assert_eq!(validate(&nodes), Vec::new());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saving_over_an_existing_file_keeps_the_new_result() {
        let dir = temp_dir();
        let path = dir.join("overwrite.png");
        let first = RgbImage::from_pixel(2, 2, image::Rgb([1, 2, 3]));
        let second = RgbImage::from_pixel(3, 1, image::Rgb([9, 8, 7]));
        save_image(&first, &path, OutputFormat::Png).unwrap();
        save_image(&second, &path, OutputFormat::Png).unwrap();
        let saved = image::open(&path).unwrap().to_rgb8();
        assert_eq!(saved.dimensions(), (3, 1));
        assert_eq!(saved.get_pixel(0, 0), &image::Rgb([9, 8, 7]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn validate_reports_missing_pieces() {
        let nodes = vec![
            Node::new(
                1,
                NodeOptions::Source {
                    path: None,
                    folder: false,
                    recursive: false,
                    mode: "rgb".to_string(),
                },
            ),
            Node::new(
                2,
                NodeOptions::Output {
                    path: None,
                    format: OutputFormat::Png,
                    folder: false,
                },
            ),
        ];
        let issues = validate(&nodes);
        assert!(issues.contains(&Issue::NoSourceFile));
        assert!(issues.contains(&Issue::NoOutputPath));
    }
}
