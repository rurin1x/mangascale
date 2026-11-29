//! Typed editor graph for the pinned ReLine presets.
//!
//! This module is deliberately separate from the older compact pipeline while
//! the GPUI editor is moved to the reference node set. It carries the exact
//! node order and option values from reline-web-v2 and executes on float frames.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::inference::{EngineChoice, Upscaler};

use super::effects;
use super::frame::Frame;
use super::ops;
pub use super::ops::{CvtColorType, ResizeFilter};
use super::{MAX_IMAGE_PIXELS, OutputFormat, ProgressFn, RunError, Tiler, UpscaleBackend};

#[derive(Clone, Debug, PartialEq)]
pub struct SharpOptions {
    pub low_input: f32,
    pub high_input: f32,
    pub gamma: f32,
    pub diapason_white: f32,
    pub diapason_black: f32,
    pub canny: bool,
    pub canny_type: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScreentoneOptions {
    pub mode: String,
    pub dot_size: Vec<u32>,
    pub angle: Vec<f32>,
    pub dot_type: Vec<String>,
    pub ssaa_scale: Option<f32>,
    pub ssaa_filter: ResizeFilter,
    pub disable_auto_dot: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelRef {
    Named(String),
    Path(PathBuf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsdFit {
    Original,
    Fit,
    Cover,
    Stretch,
}

impl PsdFit {
    pub fn wire(self) -> &'static str {
        match self {
            Self::Original => "original",
            Self::Fit => "fit",
            Self::Cover => "cover",
            Self::Stretch => "stretch",
        }
    }

    pub fn from_wire(value: &str) -> Option<Self> {
        Some(match value {
            "original" => Self::Original,
            "fit" => Self::Fit,
            "cover" => Self::Cover,
            "stretch" => Self::Stretch,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PsdOptions {
    pub source_path: String,
    pub fit: PsdFit,
    pub enabled: bool,
    pub delete_originals: bool,
}

impl Default for PsdOptions {
    fn default() -> Self {
        Self {
            source_path: String::new(),
            fit: PsdFit::Original,
            enabled: false,
            delete_originals: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum EditorNode {
    Reader {
        path: Option<PathBuf>,
        mode: String,
        recursive: bool,
        unarchive: bool,
        folder: bool,
    },
    Upscale {
        model: ModelRef,
        engine: EngineChoice,
        dtype: String,
        tiler: Tiler,
        exact_tiler_size: u32,
        target_scale: Option<f32>,
        allow_cpu_upscale: bool,
    },
    Sharp {
        low_input: f32,
        high_input: f32,
        gamma: f32,
        diapason_white: f32,
        diapason_black: f32,
        canny: bool,
        canny_type: String,
    },
    Screentone {
        mode: String,
        dot_size: Vec<u32>,
        angle: Vec<f32>,
        dot_type: Vec<String>,
        ssaa_scale: Option<f32>,
        ssaa_filter: ResizeFilter,
        disable_auto_dot: bool,
    },
    Resize {
        resize_type: String,
        width: Option<u32>,
        height: Option<u32>,
        percent: Option<f32>,
        filter: ResizeFilter,
        spread: bool,
        spread_size: u32,
    },
    Level {
        low_input: f32,
        high_input: f32,
        low_output: f32,
        high_output: f32,
        gamma: f32,
    },
    CvtColor {
        cvt_type: CvtColorType,
    },
    HystNorm {
        blur_n: u32,
        window_radius: u32,
        min_prominence: f32,
        min_distance: u32,
        percentage: f32,
    },
    Noise {
        a: f32,
        b: f32,
        alpha: f32,
        mode: String,
        th_min: u8,
        th_max: u8,
        seed: Option<u64>,
    },
    Writer {
        path: Option<PathBuf>,
        format: OutputFormat,
        folder: bool,
        clean_before: bool,
        psd: Option<PsdOptions>,
    },
}

impl EditorNode {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Reader { .. } => "folder_reader",
            Self::Upscale { .. } => "upscale",
            Self::Sharp { .. } => "sharp",
            Self::Screentone { .. } => "screentone",
            Self::Resize { .. } => "resize",
            Self::Level { .. } => "level",
            Self::CvtColor { .. } => "cvt_color",
            Self::HystNorm { .. } => "hyst_norm",
            Self::Noise { .. } => "noise",
            Self::Writer { .. } => "folder_writer",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EditorPipelineNode {
    pub id: u64,
    pub enabled: bool,
    pub name: Option<String>,
    pub collapsed: bool,
    pub node: EditorNode,
}

impl EditorPipelineNode {
    pub fn new(id: u64, node: EditorNode) -> Self {
        Self {
            id,
            enabled: true,
            name: None,
            collapsed: true,
            node,
        }
    }
}

fn reader(mode: &str) -> EditorPipelineNode {
    EditorPipelineNode::new(
        1,
        EditorNode::Reader {
            path: None,
            mode: mode.to_string(),
            recursive: false,
            unarchive: false,
            folder: true,
        },
    )
}

fn upscale(model: &str, dtype: &str, size: u32) -> EditorPipelineNode {
    EditorPipelineNode::new(
        2,
        EditorNode::Upscale {
            model: ModelRef::Named(model.to_string()),
            engine: EngineChoice::Auto,
            dtype: dtype.to_string(),
            tiler: Tiler::Exact,
            exact_tiler_size: size,
            target_scale: None,
            allow_cpu_upscale: false,
        },
    )
}

fn level() -> EditorPipelineNode {
    EditorPipelineNode::new(
        6,
        EditorNode::Level {
            low_input: 0.0,
            high_input: 253.0,
            low_output: 0.0,
            high_output: 255.0,
            gamma: 1.0,
        },
    )
}

fn resize(filter: ResizeFilter) -> EditorPipelineNode {
    EditorPipelineNode::new(
        5,
        EditorNode::Resize {
            resize_type: "width".to_string(),
            width: Some(2000),
            height: None,
            percent: None,
            filter,
            spread: true,
            spread_size: 2800,
        },
    )
}

fn writer() -> EditorPipelineNode {
    EditorPipelineNode::new(
        7,
        EditorNode::Writer {
            path: None,
            format: OutputFormat::Png,
            folder: true,
            clean_before: false,
            psd: None,
        },
    )
}

fn cvt() -> EditorPipelineNode {
    EditorPipelineNode::new(
        8,
        EditorNode::CvtColor {
            cvt_type: CvtColorType::Rgb2Gray2020,
        },
    )
}

fn sharp() -> EditorPipelineNode {
    EditorPipelineNode::new(
        3,
        EditorNode::Sharp {
            low_input: 2.0,
            high_input: 253.0,
            gamma: 1.0,
            diapason_white: 2.0,
            diapason_black: -1.0,
            canny: true,
            canny_type: "unsharp".to_string(),
        },
    )
}

fn screentone() -> EditorPipelineNode {
    EditorPipelineNode::new(
        4,
        EditorNode::Screentone {
            mode: "gray".to_string(),
            dot_size: vec![7],
            angle: vec![0.0],
            dot_type: vec!["circle".to_string()],
            ssaa_scale: Some(2.0),
            ssaa_filter: ResizeFilter::Shamming4,
            disable_auto_dot: false,
        },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StockPreset {
    Default,
    Mangascale,
    ColorMosrl,
    ColorHeavy,
}

impl StockPreset {
    pub fn id(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Mangascale => "mangascale",
            Self::ColorMosrl => "color-mosrl",
            Self::ColorHeavy => "color-heavy",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Mangascale => "Mangascale",
            Self::ColorMosrl => "Default color",
            Self::ColorHeavy => "Heavy color",
        }
    }

    pub fn nodes(self) -> Vec<EditorPipelineNode> {
        match self {
            Self::Default => vec![
                reader("gray"),
                upscale("4x_dwtp_ds_moesr_v2", "F32", 896),
                sharp(),
                screentone(),
                resize(ResizeFilter::Slinear4),
                level(),
                writer(),
            ],
            Self::Mangascale => vec![
                reader("gray"),
                upscale("4x_wtp_MangaScale_GfisrV2", "F32", 896),
                level(),
                resize(ResizeFilter::Shamming4),
                cvt(),
                writer(),
            ],
            Self::ColorMosrl => vec![
                reader("rgb"),
                upscale("2x_enhancr_da_smosr_v1", "F32", 896),
                level(),
                resize(ResizeFilter::Icatmullrom),
                writer(),
            ],
            Self::ColorHeavy => vec![
                reader("rgb"),
                upscale("4x_IllustrationJaNai_V3detail_DAT2_28k_bf16", "BF16", 600),
                level(),
                resize(ResizeFilter::Icatmullrom),
                writer(),
            ],
        }
    }

    pub fn all() -> [Self; 4] {
        [
            Self::Default,
            Self::Mangascale,
            Self::ColorMosrl,
            Self::ColorHeavy,
        ]
    }
}

/// Parse a reference editor/config export. Accepts both the stack shape
/// (`{"nodes": [...]}`) and the bare config array; unknown node types are an
/// explicit error so a newer plugin node is never silently dropped.
fn parse_psd(value: Option<&serde_json::Value>) -> Option<PsdOptions> {
    let mut value = value?;
    if value.get("psd").is_some() {
        value = value.get("psd")?;
    }
    let object = value.as_object()?;
    Some(PsdOptions {
        source_path: object
            .get("source_path")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string(),
        fit: object
            .get("fit")
            .and_then(serde_json::Value::as_str)
            .and_then(PsdFit::from_wire)
            .unwrap_or(PsdFit::Original),
        enabled: object
            .get("enabled")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        delete_originals: object
            .get("delete_originals")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
    })
}

pub fn nodes_from_json(text: &str) -> Result<Vec<EditorPipelineNode>, String> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|error| error.to_string())?;
    let items = match &value {
        serde_json::Value::Array(items) => items,
        serde_json::Value::Object(object) => object
            .get("nodes")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "preset has no nodes array".to_string())?,
        _ => return Err("preset must be an array or an object with nodes".to_string()),
    };
    let mut nodes = Vec::with_capacity(items.len());
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| format!("node {index} is not an object"))?;
        let kind = object
            .get("type")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("node {index} has no type"))?;
        let options = object
            .get("options")
            .and_then(serde_json::Value::as_object)
            .ok_or_else(|| format!("node {index} has no options"))?;
        let number = |key: &str| -> Option<f32> {
            options
                .get(key)
                .and_then(serde_json::Value::as_f64)
                .map(|v| v as f32)
        };
        let integer = |key: &str| -> Option<u32> {
            options
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32)
        };
        let boolean =
            |key: &str| -> Option<bool> { options.get(key).and_then(serde_json::Value::as_bool) };
        let string = |key: &str| -> Option<String> {
            options
                .get(key)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        };
        let vec_ints = |key: &str| -> Option<Vec<u32>> {
            match options.get(key)? {
                serde_json::Value::Number(value) => Some(vec![value.as_u64()? as u32]),
                serde_json::Value::Array(values) => Some(
                    values
                        .iter()
                        .filter_map(|value| value.as_u64().map(|v| v as u32))
                        .collect(),
                ),
                _ => None,
            }
        };
        let vec_floats = |key: &str| -> Option<Vec<f32>> {
            match options.get(key)? {
                serde_json::Value::Number(value) => Some(vec![value.as_f64()? as f32]),
                serde_json::Value::Array(values) => Some(
                    values
                        .iter()
                        .filter_map(|value| value.as_f64().map(|v| v as f32))
                        .collect(),
                ),
                _ => None,
            }
        };
        let vec_strings = |key: &str| -> Option<Vec<String>> {
            match options.get(key)? {
                serde_json::Value::String(value) => Some(vec![value.clone()]),
                serde_json::Value::Array(values) => Some(
                    values
                        .iter()
                        .filter_map(|value| value.as_str().map(str::to_string))
                        .collect(),
                ),
                _ => None,
            }
        };
        let model = |key: &str| -> ModelRef {
            match string(key) {
                Some(value)
                    if value.contains('/')
                        || value.contains('\\')
                        || value.to_ascii_lowercase().ends_with(".onnx") =>
                {
                    ModelRef::Path(PathBuf::from(value))
                }
                Some(value) => ModelRef::Named(value),
                None => ModelRef::Named("4x_dwtp_ds_moesr_v2".to_string()),
            }
        };
        let filter = |key: &str, fallback: ResizeFilter| -> Result<ResizeFilter, String> {
            match string(key) {
                Some(value) => ResizeFilter::from_wire(&value)
                    .ok_or_else(|| format!("node {index}: unknown {key} {value}")),
                None => Ok(fallback),
            }
        };
        let node = match kind {
            "folder_reader" | "file_reader" => EditorNode::Reader {
                path: string("path").map(PathBuf::from),
                mode: string("mode").unwrap_or_else(|| "gray".to_string()),
                recursive: boolean("recursive").unwrap_or(false),
                unarchive: boolean("unarchive").unwrap_or(false),
                folder: kind == "folder_reader",
            },
            "upscale" => EditorNode::Upscale {
                engine: object
                    .get("meta")
                    .and_then(|meta| meta.get("mangascale_engine"))
                    .map(|value| {
                        serde_json::from_value(value.clone())
                            .map_err(|error| format!("node {index} has an invalid engine: {error}"))
                    })
                    .transpose()?
                    .unwrap_or_default(),
                model: {
                    let selected = model("model");
                    if boolean("is_own_model").unwrap_or(false) {
                        match selected {
                            ModelRef::Named(name) => ModelRef::Path(PathBuf::from(name)),
                            other => other,
                        }
                    } else {
                        selected
                    }
                },
                dtype: string("dtype").unwrap_or_else(|| "F32".to_string()),
                tiler: match string("tiler").as_deref() {
                    Some("max") => Tiler::Max,
                    Some("no_tiling") => Tiler::Max,
                    _ => Tiler::Exact,
                },
                exact_tiler_size: integer("exact_tiler_size").unwrap_or(896),
                target_scale: number("target_scale"),
                allow_cpu_upscale: boolean("allow_cpu_upscale").unwrap_or(false),
            },
            "sharp" => EditorNode::Sharp {
                low_input: number("low_input").unwrap_or(0.0),
                high_input: number("high_input").unwrap_or(255.0),
                gamma: number("gamma").unwrap_or(1.0),
                diapason_white: number("diapason_white").unwrap_or(-1.0),
                diapason_black: number("diapason_black").unwrap_or(-1.0),
                canny: boolean("canny").unwrap_or(false),
                canny_type: string("canny_type").unwrap_or_else(|| "normal".to_string()),
            },
            "screentone" | "halftone" => EditorNode::Screentone {
                mode: string("halftone_mode")
                    .or_else(|| string("mode"))
                    .unwrap_or_else(|| "gray".to_string()),
                dot_size: vec_ints("dot_size").unwrap_or_else(|| vec![7]),
                angle: vec_floats("angle").unwrap_or_else(|| vec![0.0]),
                dot_type: vec_strings("dot_type").unwrap_or_else(|| vec!["circle".to_string()]),
                ssaa_scale: number("ssaa_scale"),
                ssaa_filter: filter("ssaa_filter", ResizeFilter::Shamming4)?,
                disable_auto_dot: boolean("disable_auto_dot").unwrap_or(false),
            },
            "resize" => {
                let width = integer("width");
                let height = integer("height");
                let percent = number("percent").map(percent_points);
                let resize_type = string("resize_type").unwrap_or_else(|| {
                    match (width.is_some(), height.is_some(), percent.is_some()) {
                        (true, false, _) => "width".to_string(),
                        (false, true, _) => "height".to_string(),
                        (true, true, _) => "absolute".to_string(),
                        (false, false, true) => "percent".to_string(),
                        _ => "absolute".to_string(),
                    }
                });
                EditorNode::Resize {
                    resize_type,
                    width,
                    height,
                    percent,
                    filter: filter("filter", ResizeFilter::CatmullRom)?,
                    spread: boolean("spread").unwrap_or(false),
                    spread_size: integer("spread_size").unwrap_or(2800),
                }
            }
            "level" => EditorNode::Level {
                low_input: number("low_input").unwrap_or(0.0),
                high_input: number("high_input").unwrap_or(255.0),
                low_output: number("low_output").unwrap_or(0.0),
                high_output: number("high_output").unwrap_or(255.0),
                gamma: number("gamma").unwrap_or(1.0),
            },
            "cvt_color" => EditorNode::CvtColor {
                cvt_type: string("cvt_type")
                    .and_then(|value| CvtColorType::from_wire(&value))
                    .unwrap_or(CvtColorType::Rgb2Gray2020),
            },
            "hyst_norm" => EditorNode::HystNorm {
                blur_n: integer("blur_n").unwrap_or(3),
                window_radius: integer("window_radius").unwrap_or(3),
                min_prominence: number("min_prominence").unwrap_or(0.5),
                min_distance: integer("min_distance").unwrap_or(10),
                percentage: number("percentage").unwrap_or(0.22),
            },
            "noise" => EditorNode::Noise {
                a: number("a").unwrap_or(1.0),
                b: number("b").unwrap_or(1.0),
                alpha: number("alpha").unwrap_or(0.1),
                mode: string("noise_mode").unwrap_or_else(|| "rgb".to_string()),
                th_min: integer("th_min").unwrap_or(1) as u8,
                th_max: integer("th_max").unwrap_or(254) as u8,
                seed: options.get("seed").and_then(serde_json::Value::as_u64),
            },
            "folder_writer" | "file_writer" => EditorNode::Writer {
                path: string("path").map(PathBuf::from),
                format: match string("format").as_deref() {
                    Some("jpeg") => OutputFormat::Jpeg,
                    _ => OutputFormat::Png,
                },
                folder: kind == "folder_writer",
                clean_before: boolean("clean_before").unwrap_or(false),
                psd: parse_psd(options.get("postprocess").or_else(|| options.get("psd"))),
            },
            other => return Err(format!("unknown node type: {other}")),
        };
        let mut item = EditorPipelineNode::new(index as u64 + 1, node);
        let meta = object.get("meta").and_then(serde_json::Value::as_object);
        let meta_bool = |key: &str| {
            meta.and_then(|meta| meta.get(key))
                .and_then(serde_json::Value::as_bool)
        };
        item.enabled = object
            .get("enabled")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| meta_bool("disabled").map(|disabled| !disabled))
            .or_else(|| boolean("enabled"))
            .unwrap_or(true);
        item.collapsed = object
            .get("collapsed")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        item.name = object
            .get("name")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string)
            .or_else(|| string("name"));
        nodes.push(item);
    }
    if nodes.is_empty() {
        return Err("preset has no nodes".to_string());
    }
    let postprocess = value
        .get("postprocess")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let preprocess = value
        .get("preprocess")
        .and_then(serde_json::Value::as_array)
        .cloned()
        .unwrap_or_default();
    for entry in postprocess {
        if entry.get("type").and_then(serde_json::Value::as_str) != Some("psd_postprocess") {
            continue;
        }
        let options = entry.get("options");
        let path = options
            .and_then(|options| options.get("path"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        let Some(mut psd) = parse_psd(options) else {
            continue;
        };
        psd.enabled = true;
        let index = nodes
            .iter()
            .position(|item| {
                matches!(
                    &item.node,
                    EditorNode::Writer { path: Some(target), .. }
                        if target.display().to_string() == path
                )
            })
            .or_else(|| {
                nodes
                    .iter()
                    .position(|item| matches!(item.node, EditorNode::Writer { .. }))
            });
        if let Some(index) = index
            && let EditorNode::Writer { psd: target, .. } = &mut nodes[index].node
        {
            *target = Some(psd);
        }
    }
    for entry in preprocess {
        if entry.get("type").and_then(serde_json::Value::as_str) != Some("cleandir") {
            continue;
        }
        let path = entry
            .get("options")
            .and_then(|options| options.get("path"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default();
        for item in &mut nodes {
            if let EditorNode::Writer {
                path: Some(target),
                clean_before,
                ..
            } = &mut item.node
                && target.display().to_string() == path
            {
                *clean_before = true;
            }
        }
    }
    Ok(nodes)
}

/// Editor-facing JSON in the reference preset shape.
pub fn nodes_json(nodes: &[EditorPipelineNode]) -> String {
    let value: Vec<serde_json::Value> = nodes
        .iter()
        .map(|item| {
            let mut options = serde_json::Map::new();
            match &item.node {
                EditorNode::Reader {
                    path,
                    mode,
                    recursive,
                    unarchive,
                    folder,
                } => {
                    if let Some(path) = path {
                        options.insert("path".into(), path.display().to_string().into());
                    }
                    options.insert("mode".into(), mode.clone().into());
                    options.insert("recursive".into(), (*recursive).into());
                    options.insert("unarchive".into(), (*unarchive).into());
                    let _ = folder;
                }
                EditorNode::Upscale {
                    model,
                    dtype,
                    tiler,
                    exact_tiler_size,
                    target_scale,
                    allow_cpu_upscale,
                    ..
                } => {
                    options.insert(
                        "model".into(),
                        match model {
                            ModelRef::Named(name) => name.clone().into(),
                            ModelRef::Path(path) => path.display().to_string().into(),
                        },
                    );
                    options.insert(
                        "is_own_model".into(),
                        matches!(model, ModelRef::Path(_)).into(),
                    );
                    if let ModelRef::Named(name) = model
                        && let Some(url) = model_download_url(name)
                    {
                        options.insert("model_url".into(), url.into());
                    }
                    options.insert("dtype".into(), dtype.clone().into());
                    options.insert(
                        "tiler".into(),
                        match tiler {
                            Tiler::Exact => "exact".into(),
                            Tiler::Max => "no_tiling".to_string().into(),
                        },
                    );
                    options.insert("exact_tiler_size".into(), (*exact_tiler_size).into());
                    options.insert(
                        "target_scale".into(),
                        target_scale
                            .map(|value| value.into())
                            .unwrap_or(serde_json::Value::Null),
                    );
                    options.insert("allow_cpu_upscale".into(), (*allow_cpu_upscale).into());
                }
                EditorNode::Sharp {
                    low_input,
                    high_input,
                    gamma,
                    diapason_white,
                    diapason_black,
                    canny,
                    canny_type,
                } => {
                    options.insert("low_input".into(), (*low_input).into());
                    options.insert("high_input".into(), (*high_input).into());
                    options.insert("gamma".into(), (*gamma).into());
                    options.insert("diapason_white".into(), (*diapason_white).into());
                    options.insert("diapason_black".into(), (*diapason_black).into());
                    options.insert("canny".into(), (*canny).into());
                    options.insert("canny_type".into(), canny_type.clone().into());
                }
                EditorNode::Screentone {
                    mode,
                    dot_size,
                    angle,
                    dot_type,
                    ssaa_scale,
                    ssaa_filter,
                    disable_auto_dot,
                } => {
                    options.insert("halftone_mode".into(), mode.clone().into());
                    let single = mode == "gray" || mode == "hsv";
                    let scalar_or_array = |values: Vec<serde_json::Value>| {
                        if single {
                            values.first().cloned().unwrap_or(serde_json::Value::Null)
                        } else {
                            serde_json::Value::Array(values)
                        }
                    };
                    options.insert(
                        "dot_size".into(),
                        scalar_or_array(
                            dot_size
                                .iter()
                                .map(|value| serde_json::Value::from(*value))
                                .collect(),
                        ),
                    );
                    options.insert(
                        "angle".into(),
                        scalar_or_array(
                            angle
                                .iter()
                                .map(|value| serde_json::Value::from(f64::from(*value)))
                                .collect(),
                        ),
                    );
                    options.insert(
                        "dot_type".into(),
                        scalar_or_array(
                            dot_type
                                .iter()
                                .map(|value| serde_json::Value::from(value.clone()))
                                .collect(),
                        ),
                    );
                    options.insert(
                        "ssaa_scale".into(),
                        ssaa_scale
                            .map(|value| value.into())
                            .unwrap_or(serde_json::Value::Null),
                    );
                    options.insert("ssaa_filter".into(), ssaa_filter.wire().into());
                    options.insert("disable_auto_dot".into(), (*disable_auto_dot).into());
                }
                EditorNode::Resize {
                    resize_type,
                    width,
                    height,
                    percent,
                    filter,
                    spread,
                    spread_size,
                } => {
                    let _ = resize_type;
                    if let Some(value) = width {
                        options.insert("width".into(), (*value).into());
                    }
                    if let Some(value) = height {
                        options.insert("height".into(), (*value).into());
                    }
                    if let Some(value) = percent {
                        options.insert("percent".into(), (*value / 100.0).into());
                    }
                    options.insert("filter".into(), filter.wire().into());
                    options.insert("spread".into(), (*spread).into());
                    options.insert("spread_size".into(), (*spread_size).into());
                }
                EditorNode::Level {
                    low_input,
                    high_input,
                    low_output,
                    high_output,
                    gamma,
                } => {
                    options.insert("low_input".into(), (*low_input).into());
                    options.insert("high_input".into(), (*high_input).into());
                    options.insert("low_output".into(), (*low_output).into());
                    options.insert("high_output".into(), (*high_output).into());
                    options.insert("gamma".into(), (*gamma).into());
                }
                EditorNode::CvtColor { cvt_type } => {
                    options.insert("cvt_type".into(), cvt_type.wire().into());
                }
                EditorNode::HystNorm {
                    blur_n,
                    window_radius,
                    min_prominence,
                    min_distance,
                    percentage,
                } => {
                    options.insert("blur_n".into(), (*blur_n).into());
                    options.insert("window_radius".into(), (*window_radius).into());
                    options.insert("min_prominence".into(), (*min_prominence).into());
                    options.insert("min_distance".into(), (*min_distance).into());
                    options.insert("percentage".into(), (*percentage).into());
                }
                EditorNode::Noise {
                    a,
                    b,
                    alpha,
                    mode,
                    th_min,
                    th_max,
                    seed,
                } => {
                    options.insert("a".into(), (*a).into());
                    options.insert("b".into(), (*b).into());
                    options.insert("alpha".into(), (*alpha).into());
                    options.insert("noise_mode".into(), mode.clone().into());
                    options.insert("th_min".into(), (*th_min).into());
                    options.insert("th_max".into(), (*th_max).into());
                    options.insert(
                        "seed".into(),
                        seed.map(|value| value.into())
                            .unwrap_or(serde_json::Value::Null),
                    );
                }
                EditorNode::Writer {
                    path,
                    format,
                    folder,
                    clean_before,
                    psd,
                } => {
                    let _ = folder;
                    if let Some(path) = path {
                        options.insert("path".into(), path.display().to_string().into());
                    }
                    options.insert(
                        "format".into(),
                        match format {
                            OutputFormat::Png => "png".into(),
                            OutputFormat::Jpeg => "jpeg".to_string().into(),
                        },
                    );
                    options.insert("clean_before".into(), (*clean_before).into());
                    if let Some(psd) = psd {
                        options.insert(
                            "postprocess".into(),
                            serde_json::json!({
                                "psd": {
                                    "source_path": psd.source_path,
                                    "fit": psd.fit.wire(),
                                    "enabled": psd.enabled,
                                    "delete_originals": psd.delete_originals,
                                }
                            }),
                        );
                    }
                }
            }
            let mut node = serde_json::json!({
                "type": item.node.kind(),
                "name": item.name,
                "enabled": item.enabled,
                "collapsed": item.collapsed,
                "options": options,
            });
            if let EditorNode::Upscale { engine, .. } = &item.node
                && *engine != EngineChoice::Auto
            {
                node["meta"] = serde_json::json!({"mangascale_engine": engine});
            }
            node
        })
        .collect();
    serde_json::to_string_pretty(&serde_json::json!({ "nodes": value }))
        .unwrap_or_else(|_| "{\"nodes\": []}".to_string())
}

/// Download link for the models published in the reference catalogue. Model
/// database entries outside this pinned set have no stable URL in the build.
pub fn model_download_url(name: &str) -> Option<String> {
    let extension = match name {
        "2x_enhancr_da_smosr_v1" => "safetensors",
        "4x_dwtp_ds_moesr_v2"
        | "4x_wtp_MangaScale_GfisrV2"
        | "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16"
        | "2x_MangaScaleV3"
        | "4x_MangaScale_v1_mosr" => "tar.xz",
        _ => return None,
    };
    Some(format!(
        "https://bucket.yor.ovh/torch_models/{name}.{extension}"
    ))
}

/// The config exactly as the runner receives it: no editor-only name,
/// enabled/collapsed flags, and no null optional target scale.
pub fn config_json(nodes: &[EditorPipelineNode]) -> String {
    let mut value: serde_json::Value = serde_json::from_str(&nodes_json(nodes))
        .unwrap_or_else(|_| serde_json::json!({"nodes": []}));
    let mut preprocess = Vec::new();
    if let Some(items) = value
        .get_mut("nodes")
        .and_then(serde_json::Value::as_array_mut)
    {
        for (index, object) in items.iter_mut().enumerate() {
            let Some(object) = object.as_object_mut() else {
                continue;
            };
            object.remove("name");
            object.remove("enabled");
            object.remove("collapsed");
            if nodes.get(index).is_some_and(|node| !node.enabled) {
                object
                    .entry("meta")
                    .or_insert_with(|| serde_json::json!({}))["disabled"] =
                    serde_json::Value::Bool(true);
            }
            if let Some(options) = object
                .get_mut("options")
                .and_then(serde_json::Value::as_object_mut)
            {
                options.remove("is_own_model");
                options.remove("clean_before");
                options.remove("postprocess");
                if options
                    .get("target_scale")
                    .is_some_and(serde_json::Value::is_null)
                {
                    options.remove("target_scale");
                }
            }
            if nodes.get(index).is_some_and(|node| node.enabled)
                && object.get("type").and_then(serde_json::Value::as_str) == Some("upscale")
                && let Some(model) = object
                    .get("options")
                    .and_then(|options| options.get("model"))
                    .and_then(serde_json::Value::as_str)
                && !model.contains('/')
                && !model.contains('\\')
            {
                let Some(url) = model_download_url(model) else {
                    continue;
                };
                let uid = nodes.iter().find_map(|node| match &node.node {
                    EditorNode::Upscale {
                        model: ModelRef::Named(name),
                        ..
                    } if name == model => Some(node.id),
                    _ => None,
                });
                preprocess.push(serde_json::json!({
                    "type": "download",
                    "options": {"name": model, "url": url},
                    "meta": uid.map(|uid| serde_json::json!({"parents": [uid.to_string()]})),
                }));
            }
        }
    }
    let mut postprocess = Vec::new();
    for item in nodes.iter().filter(|item| item.enabled) {
        if let EditorNode::Writer {
            path,
            clean_before: true,
            ..
        } = &item.node
            && let Some(path) = path
        {
            preprocess.push(serde_json::json!({
                "type": "cleandir",
                "options": {"path": path.display().to_string()},
                "meta": {"parents": [item.id.to_string()]},
            }));
        }
        if let EditorNode::Writer {
            path: Some(path),
            psd: Some(psd),
            ..
        } = &item.node
            && psd.enabled
        {
            postprocess.push(serde_json::json!({
                "type": "psd_postprocess",
                "options": {
                    "path": path.display().to_string(),
                    "source_path": psd.source_path,
                    "fit": psd.fit.wire(),
                    "delete_originals": psd.delete_originals,
                },
                "meta": {"parents": [item.id.to_string()]},
            }));
        }
    }
    if let Some(object) = value.as_object_mut() {
        object.insert("preprocess".into(), serde_json::Value::Array(preprocess));
        object.insert("postprocess".into(), serde_json::Value::Array(postprocess));
    }
    serde_json::to_string_pretty(&value).unwrap_or_else(|_| "{\"nodes\": []}".to_string())
}

pub struct EditorRunOutcome {
    pub output: PathBuf,
    pub width: u32,
    pub height: u32,
    pub device: String,
    pub elapsed: std::time::Duration,
    pub frame: Frame,
}

pub fn run(
    nodes: &[EditorPipelineNode],
    source: &Frame,
    backend: &mut dyn UpscaleBackend,
    progress: ProgressFn<'_>,
    cancel: &AtomicBool,
    overwrite: bool,
) -> Result<EditorRunOutcome, RunError> {
    let started = Instant::now();
    let mut frame = source.clone();
    let mut written = None;
    let active: Vec<&EditorPipelineNode> = nodes.iter().filter(|node| node.enabled).collect();
    for item in active.iter() {
        if cancel.load(Ordering::Relaxed) {
            return Err(RunError::Cancelled);
        }
        match &item.node {
            EditorNode::Reader { .. } => {}
            EditorNode::Upscale {
                model,
                tiler,
                exact_tiler_size,
                dtype,
                ..
            } => {
                if dtype != "F32" {
                    return Err(RunError::Invalid(vec![super::Issue::UnsupportedOption {
                        node: item.id,
                        field: "dtype",
                        value: dtype.clone(),
                    }]));
                }
                // The local DAT ONNX export keeps 64x64 window constants even
                // though its input axes are dynamic. Fail clearly instead of
                // letting ONNX Runtime throw a reshape error.
                if matches!(model, ModelRef::Named(name) if name.contains("IllustrationJaNai_V3detail_DAT2"))
                    && (frame.width > 64 || frame.height > 64)
                {
                    return Err(RunError::Invalid(vec![super::Issue::UnsupportedOption {
                        node: item.id,
                        field: "model",
                        value: "DAT export supports only 64x64 input".to_string(),
                    }]));
                }
                progress(super::Progress::Stage(super::Stage::Upscale));
                let target_scale = match &item.node {
                    EditorNode::Upscale { target_scale, .. } => *target_scale,
                    _ => None,
                };
                let model_scale = backend.scale();
                if let Some(target) = target_scale
                    && (target <= 0.0 || target > model_scale as f32)
                {
                    return Err(RunError::Invalid(vec![super::Issue::UnsupportedOption {
                        node: item.id,
                        field: "target_scale",
                        value: format!("{target}; this model supports up to {model_scale}"),
                    }]));
                }
                let rgb = frame.to_rgb8();
                frame = backend.upscale_float(&rgb, *tiler, *exact_tiler_size, progress, cancel)?;
                if let Some(target) = target_scale
                    && (target - model_scale as f32).abs() > f32::EPSILON
                {
                    let width = ((frame.width as f32 * target / model_scale as f32) as u32).max(1);
                    let height =
                        ((frame.height as f32 * target / model_scale as f32) as u32).max(1);
                    frame = ops::resize(&frame, width, height, ResizeFilter::CatmullRom);
                }
            }
            EditorNode::Resize {
                resize_type,
                width,
                height,
                percent,
                filter,
                spread,
                spread_size,
            } => {
                progress(super::Progress::Stage(super::Stage::Resize));
                let (w, h) = resize_target(
                    frame.width,
                    frame.height,
                    resize_type,
                    *width,
                    *height,
                    *percent,
                    *spread,
                    *spread_size,
                )?;
                if (w as u64) * (h as u64) > MAX_IMAGE_PIXELS {
                    return Err(RunError::OutputTooLarge {
                        width: w,
                        height: h,
                    });
                }
                frame = ops::resize(&frame, w, h, *filter);
            }
            EditorNode::Level {
                low_input,
                high_input,
                low_output,
                high_output,
                gamma,
            } => ops::level(
                &mut frame,
                *low_input,
                *high_input,
                *low_output,
                *high_output,
                *gamma,
            ),
            EditorNode::CvtColor { cvt_type } => ops::cvt_color(&mut frame, *cvt_type),
            EditorNode::Sharp {
                low_input,
                high_input,
                gamma,
                diapason_white,
                diapason_black,
                canny,
                canny_type,
            } => {
                progress(super::Progress::Stage(super::Stage::Resize));
                effects::sharp(
                    &mut frame,
                    &SharpOptions {
                        low_input: *low_input,
                        high_input: *high_input,
                        gamma: *gamma,
                        diapason_white: *diapason_white,
                        diapason_black: *diapason_black,
                        canny: *canny,
                        canny_type: canny_type.clone(),
                    },
                );
            }
            EditorNode::Screentone {
                mode,
                dot_size,
                angle,
                dot_type,
                ssaa_scale,
                ssaa_filter,
                disable_auto_dot,
            } => {
                progress(super::Progress::Stage(super::Stage::Resize));
                let scale = ssaa_scale.unwrap_or(1.0).clamp(1.0, 16.0);
                let canvas = f64::from(frame.width)
                    * f64::from(frame.height)
                    * f64::from(scale)
                    * f64::from(scale);
                if canvas > MAX_IMAGE_PIXELS as f64 {
                    return Err(RunError::Invalid(vec![super::Issue::UnsupportedOption {
                        node: item.id,
                        field: "ssaa_scale",
                        value: format!("{scale}; screentone canvas is too large"),
                    }]));
                }
                effects::screentone(
                    &mut frame,
                    &ScreentoneOptions {
                        mode: mode.clone(),
                        dot_size: dot_size.clone(),
                        angle: angle.clone(),
                        dot_type: dot_type.clone(),
                        ssaa_scale: *ssaa_scale,
                        ssaa_filter: *ssaa_filter,
                        disable_auto_dot: *disable_auto_dot,
                    },
                );
            }
            EditorNode::HystNorm {
                blur_n,
                window_radius,
                min_prominence,
                min_distance,
                percentage,
            } => {
                progress(super::Progress::Stage(super::Stage::Resize));
                effects::hyst_norm(
                    &mut frame,
                    *blur_n,
                    *window_radius,
                    *min_prominence,
                    *min_distance,
                    *percentage,
                );
            }
            EditorNode::Noise {
                a,
                b,
                alpha,
                mode,
                th_min,
                th_max,
                seed,
            } => {
                progress(super::Progress::Stage(super::Stage::Resize));
                effects::noise(&mut frame, *a, *b, *alpha, mode, *th_min, *th_max, *seed);
            }
            EditorNode::Writer {
                path,
                format,
                folder,
                ..
            } => {
                let Some(path) = path else {
                    return Err(RunError::Invalid(vec![super::Issue::NoOutputPath]));
                };
                progress(super::Progress::Stage(super::Stage::Write));
                if !overwrite && path.exists() {
                    return Err(RunError::OutputExists(path.clone()));
                }
                frame.save(path, *format)?;
                written = Some((path.clone(), frame.width, frame.height));
                let _ = folder;
                break;
            }
        }
    }
    let (output, width, height) =
        written.ok_or(RunError::Invalid(vec![super::Issue::NoOutputNode]))?;
    Ok(EditorRunOutcome {
        output,
        width,
        height,
        device: backend.device_label().to_string(),
        elapsed: started.elapsed(),
        frame,
    })
}

/// Accept both a fraction (0.5) and editor points (50) for a resize percent.
fn percent_points(value: f32) -> f32 {
    let points = if (0.01..=8.0).contains(&value) {
        value * 100.0
    } else {
        value
    };
    points.clamp(0.0, 800.0)
}

#[allow(clippy::too_many_arguments)]
fn resize_target(
    src_w: u32,
    src_h: u32,
    resize_type: &str,
    width: Option<u32>,
    height: Option<u32>,
    percent: Option<f32>,
    spread: bool,
    spread_size: u32,
) -> Result<(u32, u32), RunError> {
    let invalid = || {
        RunError::Invalid(vec![super::Issue::UnsupportedOption {
            node: 0,
            field: "resize",
            value: resize_type.to_string(),
        }])
    };
    match resize_type {
        "width" => {
            let w = if spread && src_w > src_h {
                spread_size
            } else {
                width.ok_or_else(invalid)?
            };
            // The reference truncates the proportional side.
            let h = (f64::from(src_h) * f64::from(w) / f64::from(src_w)) as u32;
            Ok((w.max(1), h.max(1)))
        }
        "height" => {
            let h = height.ok_or_else(invalid)?;
            let w = (f64::from(src_w) * f64::from(h) / f64::from(src_h)) as u32;
            Ok((w.max(1), h.max(1)))
        }
        "absolute" => Ok((
            width.ok_or_else(invalid)?.max(1),
            height.ok_or_else(invalid)?.max(1),
        )),
        "percent" => {
            let p = percent.ok_or_else(invalid)? / 100.0;
            Ok((
                ((src_w as f64 * f64::from(p)) as u32).max(1),
                ((src_h as f64 * f64::from(p)) as u32).max(1),
            ))
        }
        _ => Err(invalid()),
    }
}

pub fn run_file(
    nodes: &[EditorPipelineNode],
    input: &Path,
    output: &Path,
    models_dir: &Path,
    device: crate::inference::DeviceChoice,
    overwrite: bool,
) -> Result<EditorRunOutcome, RunError> {
    let image = image::open(input).map_err(|error| RunError::Decode {
        path: input.to_path_buf(),
        detail: error.to_string(),
    })?;
    let mode = nodes
        .iter()
        .filter(|node| node.enabled)
        .find_map(|node| match &node.node {
            EditorNode::Reader { mode, .. } => Some(mode.as_str()),
            _ => None,
        })
        .unwrap_or("rgb");
    let frame = Frame::from_dynamic(&image, mode);
    let upscale_nodes: Vec<&EditorPipelineNode> = nodes
        .iter()
        .filter(|node| node.enabled && matches!(node.node, EditorNode::Upscale { .. }))
        .collect();
    if let Some(first) = upscale_nodes.first()
        && let EditorNode::Upscale { model, engine, .. } = &first.node
        && upscale_nodes.iter().any(
            |node| matches!(&node.node, EditorNode::Upscale { model: other, engine: other_engine, .. } if other != model || other_engine != engine),
        )
    {
        return Err(RunError::Invalid(vec![super::Issue::UnsupportedOption {
            node: first.id,
            field: "model",
            value: "different models or backends in one pipeline".to_string(),
        }]));
    }
    let model = upscale_nodes.first().and_then(|node| match &node.node {
        EditorNode::Upscale { model, engine, .. } => Some((model.clone(), *engine)),
        _ => None,
    });
    let mut nodes = nodes.to_vec();
    for node in &mut nodes {
        if let EditorNode::Writer { path, .. } = &mut node.node {
            *path = Some(output.to_path_buf());
        }
    }
    let mut backend = match model {
        Some((ModelRef::Named(name), engine)) => {
            let path = models_dir.join(format!("{name}.onnx"));
            Upscaler::open_with_engine(&path, device, engine).map_err(|error| {
                RunError::Backend {
                    detail: error.to_string(),
                }
            })?
        }
        Some((ModelRef::Path(path), engine)) => Upscaler::open_with_engine(&path, device, engine)
            .map_err(|error| RunError::Backend {
            detail: error.to_string(),
        })?,
        None => return Err(RunError::Invalid(vec![super::Issue::MissingModel])),
    };
    let cancel = AtomicBool::new(false);
    run(
        &nodes,
        &frame,
        &mut backend,
        &mut |_| {},
        &cancel,
        overwrite,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_upscale_engine_survives_preset_and_runner_config() {
        let mut nodes = StockPreset::Mangascale.nodes();
        let upscale = nodes
            .iter_mut()
            .find(|node| matches!(node.node, EditorNode::Upscale { .. }))
            .unwrap();
        let EditorNode::Upscale { engine, .. } = &mut upscale.node else {
            unreachable!()
        };
        *engine = EngineChoice::PyTorchCuda;
        upscale.enabled = false;
        for json in [nodes_json(&nodes), config_json(&nodes)] {
            let imported = nodes_from_json(&json).unwrap();
            assert!(imported.iter().any(|node| !node.enabled
                && matches!(
                    node.node,
                    EditorNode::Upscale {
                        engine: EngineChoice::PyTorchCuda,
                        ..
                    }
                )));
        }
    }

    #[test]
    fn editor_json_round_trips_every_stock_preset() {
        for preset in StockPreset::all() {
            let original = preset.nodes();
            let json = nodes_json(&original);
            let parsed = nodes_from_json(&json).unwrap();
            assert_eq!(parsed.len(), original.len());
            for (left, right) in original.iter().zip(&parsed) {
                assert_eq!(left.node, right.node);
                assert_eq!(left.enabled, right.enabled);
            }
        }
    }

    #[test]
    fn writer_psd_options_round_trip_through_config() {
        let mut nodes = StockPreset::Default.nodes();
        for node in &mut nodes {
            if let EditorNode::Writer { path, psd, .. } = &mut node.node {
                *path = Some(PathBuf::from("out"));
                *psd = Some(PsdOptions {
                    source_path: "raw".to_string(),
                    fit: PsdFit::Cover,
                    enabled: true,
                    delete_originals: true,
                });
            }
        }
        let stack = nodes_json(&nodes);
        let parsed = nodes_from_json(&stack).expect("stack parse");
        let writer = parsed
            .iter()
            .find_map(|node| match &node.node {
                EditorNode::Writer { psd, .. } => psd.clone(),
                _ => None,
            })
            .expect("psd block");
        assert_eq!(writer.fit, PsdFit::Cover);
        assert!(writer.enabled && writer.delete_originals);
        let config: serde_json::Value =
            serde_json::from_str(&config_json(&nodes)).expect("config parse");
        let entries = config["postprocess"].as_array().expect("postprocess");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["options"]["fit"], "cover");
        let imported = nodes_from_json(&config.to_string()).expect("config import");
        assert!(imported.iter().any(|node| matches!(
            &node.node,
            EditorNode::Writer { psd: Some(psd), .. } if psd.enabled && psd.fit == PsdFit::Cover
        )));
    }

    #[test]
    fn screentone_gray_wire_is_scalar_and_keeps_fractional_angle() {
        let mut nodes = StockPreset::Default.nodes();
        for node in &mut nodes {
            if let EditorNode::Screentone { angle, .. } = &mut node.node {
                angle[0] = 22.5;
            }
        }
        let config: serde_json::Value =
            serde_json::from_str(&config_json(&nodes)).expect("config parse");
        let halftone = config["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["type"] == "screentone")
            .unwrap();
        assert!(halftone["options"]["dot_size"].is_number());
        assert_eq!(halftone["options"]["angle"], 22.5);
    }

    #[test]
    fn disabled_and_renamed_nodes_round_trip() {
        let mut nodes = StockPreset::Default.nodes();
        nodes[2].enabled = false;
        nodes[2].collapsed = false;
        nodes[2].name = Some("off".to_string());
        let parsed = nodes_from_json(&nodes_json(&nodes)).expect("round trip");
        assert!(!parsed[2].enabled);
        assert!(!parsed[2].collapsed);
        assert_eq!(parsed[2].name.as_deref(), Some("off"));
        let config: serde_json::Value =
            serde_json::from_str(&config_json(&nodes)).expect("config parse");
        let node = &config["nodes"][2];
        assert_eq!(node["meta"]["disabled"], true);
        assert!(node.get("enabled").is_none());
        assert!(node.get("name").is_none());
        let writer = config["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["type"] == "folder_writer")
            .unwrap();
        assert!(writer["options"].get("clean_before").is_none());
        assert!(writer["options"].get("postprocess").is_none());
        let upscale = config["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["type"] == "upscale")
            .unwrap();
        assert!(upscale["options"].get("is_own_model").is_none());
        let imported = nodes_from_json(&config.to_string()).expect("config import");
        assert!(!imported[2].enabled);
    }

    #[test]
    fn unknown_resize_filter_is_an_error() {
        let text = r#"{"nodes":[{"type":"resize","options":{"width":100,"filter":"bicubic"}}]}"#;
        let error = nodes_from_json(text).unwrap_err();
        assert!(error.contains("unknown filter"));
    }

    #[test]
    fn config_json_drops_editor_only_fields() {
        let nodes = StockPreset::Default.nodes();
        let config: serde_json::Value =
            serde_json::from_str(&config_json(&nodes)).expect("config json");
        let first = &config["nodes"][0];
        assert_eq!(first["type"], "folder_reader");
        assert!(first.get("name").is_none());
        assert!(first.get("enabled").is_none());
        assert!(first.get("collapsed").is_none());
        let upscale = config["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|node| node["type"] == "upscale")
            .unwrap();
        assert!(upscale["options"].get("target_scale").is_none());
        assert_eq!(config["preprocess"][0]["type"], "download");
        assert_eq!(
            config["preprocess"][0]["options"]["name"],
            "4x_dwtp_ds_moesr_v2"
        );
        assert_eq!(config["postprocess"].as_array().unwrap().len(), 0);
    }

    struct FourXBackend;
    impl crate::pipeline::UpscaleBackend for FourXBackend {
        fn device_label(&self) -> &str {
            "test"
        }
        fn scale(&self) -> u32 {
            4
        }
        fn upscale(
            &mut self,
            input: &image::RgbImage,
            _: crate::pipeline::Tiler,
            _: u32,
            _: crate::pipeline::ProgressFn<'_>,
            _: &AtomicBool,
        ) -> Result<image::RgbImage, RunError> {
            Ok(image::imageops::resize(
                input,
                input.width() * 4,
                input.height() * 4,
                image::imageops::FilterType::Nearest,
            ))
        }
    }

    #[test]
    fn target_scale_downscales_the_model_output() {
        let source = Frame::new(4, 4, 3, vec![0.5; 4 * 4 * 3]);
        let path =
            std::env::temp_dir().join(format!("mangascale-target-{}.png", std::process::id()));
        let nodes = nodes_from_json(&format!(
            r#"{{"nodes":[{{"type":"upscale","options":{{"model":"x","dtype":"F32","tiler":"exact","exact_tiler_size":64,"target_scale":2,"allow_cpu_upscale":false}}}},{{"type":"file_writer","options":{{"path":{path:?}}}}}]}}"#,
            path = path.display().to_string()
        ))
        .unwrap();
        let cancel = AtomicBool::new(false);
        let outcome = run(
            &nodes,
            &source,
            &mut FourXBackend,
            &mut |_| {},
            &cancel,
            true,
        )
        .unwrap();
        assert_eq!((outcome.width, outcome.height), (8, 8));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn unknown_preset_node_is_an_error() {
        let json = r#"{"nodes":[{"type":"plugin_only","options":{}}]}"#;
        let error = nodes_from_json(json).unwrap_err();
        assert!(error.contains("plugin_only"));
    }

    #[test]
    fn grayscale_resize_optimization_matches_the_node_order() {
        let mut source = Frame::new(
            33,
            21,
            3,
            (0..33 * 21 * 3)
                .map(|value| (value % 251) as f32 / 250.0)
                .collect(),
        );
        let direct = ops::resize(&source, 19, 13, ResizeFilter::Shamming4);
        let mut direct = direct;
        ops::cvt_color(&mut direct, CvtColorType::Rgb2Gray2020);
        ops::cvt_color(&mut source, CvtColorType::Rgb2Gray2020);
        let optimized = ops::resize(&source, 19, 13, ResizeFilter::Shamming4);
        assert_eq!(direct.channels, optimized.channels);
        let max = direct
            .data
            .iter()
            .zip(&optimized.data)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max < 1e-4, "optimized resize differs by {max}");
    }

    #[test]
    fn pure_reference_nodes_import() {
        let json = r#"[
            {"type":"folder_reader","options":{"path":"in","mode":"gray","recursive":true}},
            {"type":"halftone","options":{"halftone_mode":"gray","dot_size":7,"angle":0,"dot_type":"circle","ssaa_scale":2}},
            {"type":"resize","options":{"height":1200,"filter":"icatmullrom"}},
            {"type":"folder_writer","options":{"path":"out","format":"jpeg"}}
        ]"#;
        let nodes = nodes_from_json(json).unwrap();
        assert!(matches!(
            &nodes[0].node,
            EditorNode::Reader {
                recursive: true,
                ..
            }
        ));
        assert!(matches!(
            &nodes[1].node,
            EditorNode::Screentone {
                ssaa_scale: Some(2.0),
                ..
            }
        ));
        assert!(
            matches!(&nodes[2].node, EditorNode::Resize { resize_type, height: Some(1200), .. } if resize_type == "height")
        );
        assert!(matches!(
            &nodes[3].node,
            EditorNode::Writer {
                format: OutputFormat::Jpeg,
                ..
            }
        ));
    }

    #[test]
    fn stock_presets_have_the_pinned_order() {
        let mangascale = StockPreset::Mangascale.nodes();
        let kinds: Vec<_> = mangascale.iter().map(|node| node.node.kind()).collect();
        assert_eq!(
            kinds,
            [
                "folder_reader",
                "upscale",
                "level",
                "resize",
                "cvt_color",
                "folder_writer"
            ]
        );
        let heavy = StockPreset::ColorHeavy.nodes();
        assert!(matches!(
            &heavy[1].node,
            EditorNode::Upscale { dtype, exact_tiler_size: 600, .. } if dtype == "BF16"
        ));
        let default = StockPreset::Default.nodes();
        assert!(matches!(
            &default[2].node,
            EditorNode::Sharp {
                low_input: 2.0,
                high_input: 253.0,
                diapason_white: 2.0,
                canny: true,
                ..
            }
        ));
        assert!(matches!(
            &default[3].node,
            EditorNode::Screentone { dot_size, ssaa_scale: Some(2.0), .. } if dot_size == &[7]
        ));
        assert!(matches!(
            &default[4].node,
            EditorNode::Resize {
                filter: ResizeFilter::Slinear4,
                spread: true,
                ..
            }
        ));
        assert!(matches!(
            &default[5].node,
            EditorNode::Level {
                high_input: 253.0,
                ..
            }
        ));
    }
    #[test]
    fn percent_resize_uses_percentage_points_and_exports_a_fraction() {
        assert_eq!(
            resize_target(100, 50, "percent", None, None, Some(50.0), false, 2800).unwrap(),
            (50, 25)
        );
        let nodes = nodes_from_json(
            r#"[{"type":"resize","options":{"resize_type":"percent","percent":0.5,"filter":"catmullrom","spread":false,"spread_size":2800}}]"#,
        )
        .unwrap();
        assert!(matches!(
            &nodes[0].node,
            EditorNode::Resize { percent: Some(value), .. } if (*value - 50.0).abs() < f32::EPSILON
        ));
        assert!(nodes_json(&nodes).contains("\"percent\": 0.5"));
    }
}
