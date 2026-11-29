//! Preset import/export: the reference runner's config format, parsed into
//! typed nodes with errors that name the node, the field and the supported
//! subset. Unknown node types are preserved in lenient imports so saving a
//! preset does not silently delete work this build cannot execute.

use std::path::PathBuf;

use serde_json::{Value, json};

use super::{Node, NodeOptions, OutputFormat};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PresetTiler {
    Exact,
    Max,
    None,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PresetNode {
    FileReader {
        path: PathBuf,
        mode: String,
    },
    FolderReader {
        path: PathBuf,
        recursive: bool,
        mode: String,
    },
    ResizePercent {
        percent: u32,
    },
    Upscale {
        model: String,
        tiler: PresetTiler,
        tile: Option<u32>,
    },
    FileWriter {
        path: PathBuf,
    },
    FolderWriter {
        path: PathBuf,
        format: OutputFormat,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct UnsupportedNode {
    pub index: usize,
    pub node_type: String,
    pub raw: Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    pub nodes: Vec<PresetNode>,
    /// `enabled` flags aligned with `nodes`.
    pub enabled: Vec<bool>,
    /// Original document indices aligned with `nodes`.
    pub indices: Vec<usize>,
    /// Nodes kept verbatim but not executed; filled by `parse_preset_lenient`.
    pub unsupported: Vec<UnsupportedNode>,
    /// `preprocess` entries kept verbatim. This build does not run downloads or
    /// archive extraction.
    pub preprocess: Vec<Value>,
}

#[derive(Clone, Debug, Default)]
pub struct ExportExtras {
    pub preprocess: Vec<Value>,
    /// Unsupported nodes with their original document index.
    pub unsupported: Vec<(usize, Value)>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum PresetError {
    Json(String),
    NotAnArray,
    NoNodes,
    NodeNotObject(usize),
    MissingField {
        index: usize,
        node_type: String,
        field: &'static str,
    },
    InvalidField {
        index: usize,
        node_type: String,
        field: &'static str,
        detail: String,
    },
    UnknownType {
        index: usize,
        node_type: String,
    },
    UnsupportedNode {
        index: usize,
        node_type: String,
        detail: &'static str,
    },
}

impl PresetError {
    fn is_preservable(&self) -> bool {
        matches!(
            self,
            PresetError::UnknownType { .. } | PresetError::UnsupportedNode { .. }
        )
    }
}

fn field<'a>(options: &'a serde_json::Map<String, Value>, name: &str) -> Option<&'a Value> {
    options.get(name)
}

fn mode(options: &serde_json::Map<String, Value>) -> String {
    field(options, "mode")
        .and_then(Value::as_str)
        .unwrap_or("dynamic")
        .to_string()
}

fn parse_node(
    index: usize,
    node_type: &str,
    options: &serde_json::Map<String, Value>,
) -> Result<PresetNode, PresetError> {
    let invalid = |field: &'static str, detail: String| PresetError::InvalidField {
        index,
        node_type: node_type.to_string(),
        field,
        detail,
    };
    match node_type {
        "file_reader" => {
            let path = match field(options, "path") {
                Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                Some(Value::String(_)) | Some(_) | None => {
                    return Err(PresetError::MissingField {
                        index,
                        node_type: node_type.to_string(),
                        field: "path",
                    });
                }
            };
            let mode = mode(options);
            if !matches!(mode.as_str(), "rgb" | "gray" | "dynamic") {
                return Err(invalid(
                    "mode",
                    format!("expected rgb, gray or dynamic; got {mode}"),
                ));
            }
            Ok(PresetNode::FileReader { path, mode })
        }
        "folder_reader" => {
            let path = match field(options, "path") {
                Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                Some(Value::String(_)) | Some(_) | None => {
                    return Err(PresetError::MissingField {
                        index,
                        node_type: node_type.to_string(),
                        field: "path",
                    });
                }
            };
            let recursive = field(options, "recursive")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let mode = mode(options);
            if !matches!(mode.as_str(), "rgb" | "gray" | "dynamic") {
                return Err(invalid(
                    "mode",
                    format!("expected rgb, gray or dynamic; got {mode}"),
                ));
            }
            Ok(PresetNode::FolderReader {
                path,
                recursive,
                mode,
            })
        }
        "file_writer" => {
            let path = match field(options, "path") {
                Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                Some(Value::String(_)) | Some(_) | None => {
                    return Err(PresetError::MissingField {
                        index,
                        node_type: node_type.to_string(),
                        field: "path",
                    });
                }
            };
            Ok(PresetNode::FileWriter { path })
        }
        "folder_writer" => {
            let path = match field(options, "path") {
                Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                Some(Value::String(_)) | Some(_) | None => {
                    return Err(PresetError::MissingField {
                        index,
                        node_type: node_type.to_string(),
                        field: "path",
                    });
                }
            };
            let format = match field(options, "format").and_then(Value::as_str) {
                None | Some("png") => OutputFormat::Png,
                Some("jpeg" | "jpg") => OutputFormat::Jpeg,
                Some(other) => {
                    return Err(invalid(
                        "format",
                        format!("expected png or jpeg, found “{other}”"),
                    ));
                }
            };
            Ok(PresetNode::FolderWriter { path, format })
        }
        "upscale" => {
            let model = match field(options, "model") {
                Some(Value::String(model)) if !model.is_empty() => model.clone(),
                Some(Value::String(_)) => {
                    return Err(invalid("model", "the model name is empty".to_string()));
                }
                Some(_) | None => {
                    return Err(PresetError::MissingField {
                        index,
                        node_type: node_type.to_string(),
                        field: "model",
                    });
                }
            };
            let tiler = match field(options, "tiler").and_then(Value::as_str) {
                None | Some("exact") => PresetTiler::Exact,
                Some("max") => PresetTiler::Max,
                Some("no_tiling") => PresetTiler::None,
                Some(other) => {
                    return Err(invalid("tiler", format!("unknown tiler “{other}”")));
                }
            };
            if let Some(target) = field(options, "target_scale")
                && !target.is_null()
            {
                return Err(PresetError::UnsupportedNode {
                    index,
                    node_type: node_type.to_string(),
                    detail: "target_scale is not implemented; the model scale is used",
                });
            }
            if let Some(dtype) = field(options, "dtype").and_then(Value::as_str)
                && !matches!(dtype, "F32" | "F16" | "BF16")
            {
                return Err(PresetError::UnsupportedNode {
                    index,
                    node_type: node_type.to_string(),
                    detail: "only F32, F16 and BF16 are implemented",
                });
            }
            let tile = field(options, "exact_tiler_size")
                .or_else(|| field(options, "tile"))
                .map(|value| {
                    let minimum = if tiler == PresetTiler::Exact { 65 } else { 16 };
                    value
                        .as_u64()
                        .filter(|size| (minimum..=8192).contains(size))
                        .map(|size| size as u32)
                        .ok_or_else(|| {
                            invalid(
                                "exact_tiler_size",
                                format!("expected a tile size from {minimum} to 8192"),
                            )
                        })
                })
                .transpose()?;
            Ok(PresetNode::Upscale { model, tiler, tile })
        }
        "resize" => {
            // The reference editor's percent field is 0..100 while the Python
            // runner multiplies by the raw number; presets from both eras are
            // accepted by treating 0.01..=8 as a fraction and 9..=800 as points.
            let Some(percent) = field(options, "percent").and_then(Value::as_f64) else {
                return Err(PresetError::UnsupportedNode {
                    index,
                    node_type: node_type.to_string(),
                    detail: "only percentage resize is implemented",
                });
            };
            if let Some(filter) = field(options, "filter").and_then(Value::as_str)
                && filter != "lanczos"
            {
                return Err(PresetError::UnsupportedNode {
                    index,
                    node_type: node_type.to_string(),
                    detail: "only the lanczos resize filter is implemented",
                });
            }
            let points = if (0.01..=8.0).contains(&percent) {
                percent * 100.0
            } else {
                percent
            };
            if !(10.0..=800.0).contains(&points) {
                return Err(invalid(
                    "percent",
                    "expected a fraction from 0.1 to 8 or a percentage from 10 to 800".to_string(),
                ));
            }
            Ok(PresetNode::ResizePercent {
                percent: points.round() as u32,
            })
        }
        _ => Err(PresetError::UnknownType {
            index,
            node_type: node_type.to_string(),
        }),
    }
}

fn parse_document(text: &str, lenient: bool) -> Result<Preset, PresetError> {
    let root: Value =
        serde_json::from_str(text).map_err(|error| PresetError::Json(error.to_string()))?;
    let (raw_nodes, preprocess) = match &root {
        Value::Array(nodes) => (nodes, Vec::new()),
        Value::Object(object) => {
            let nodes = match object.get("nodes") {
                Some(Value::Array(nodes)) => nodes,
                Some(_) => return Err(PresetError::NotAnArray),
                None => return Err(PresetError::NoNodes),
            };
            let preprocess = object
                .get("preprocess")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            (nodes, preprocess)
        }
        _ => return Err(PresetError::NotAnArray),
    };
    if raw_nodes.is_empty() {
        return Err(PresetError::NoNodes);
    }

    let mut nodes = Vec::new();
    let mut enabled = Vec::new();
    let mut indices = Vec::new();
    let mut unsupported = Vec::new();
    for (index, raw) in raw_nodes.iter().enumerate() {
        let node = raw.as_object().ok_or(PresetError::NodeNotObject(index))?;
        let node_type = match node.get("type") {
            Some(Value::String(node_type)) if !node_type.is_empty() => node_type.clone(),
            _ => {
                return Err(PresetError::MissingField {
                    index,
                    node_type: "?".to_string(),
                    field: "type",
                });
            }
        };
        let node_enabled = match node.get("enabled") {
            None => true,
            Some(Value::Bool(enabled)) => *enabled,
            Some(_) => {
                return Err(PresetError::InvalidField {
                    index,
                    node_type,
                    field: "enabled",
                    detail: "expected a boolean".to_string(),
                });
            }
        };
        let empty = serde_json::Map::new();
        let options = match node.get("options") {
            Some(Value::Object(options)) => options,
            Some(Value::Null) | None => &empty,
            Some(_) => {
                return Err(PresetError::InvalidField {
                    index,
                    node_type,
                    field: "options",
                    detail: "expected an object".to_string(),
                });
            }
        };
        match parse_node(index, &node_type, options) {
            Ok(parsed) => {
                nodes.push(parsed);
                enabled.push(node_enabled);
                indices.push(index);
            }
            Err(error) if lenient && error.is_preservable() => {
                unsupported.push(UnsupportedNode {
                    index,
                    node_type,
                    raw: raw.clone(),
                });
            }
            Err(error) => return Err(error),
        }
    }
    if nodes.is_empty() && unsupported.is_empty() {
        return Err(PresetError::NoNodes);
    }

    Ok(Preset {
        nodes,
        enabled,
        indices,
        unsupported,
        preprocess,
    })
}

/// Strict import used by tests and callers that must fail on any node this
/// build cannot execute.
pub fn parse_preset(text: &str) -> Result<Preset, PresetError> {
    parse_document(text, false)
}

/// Import the runnable subset and keep unknown/unsupported nodes verbatim.
pub fn parse_preset_lenient(text: &str) -> Result<Preset, PresetError> {
    parse_document(text, true)
}

/// Serialize the current stack as a reference-shaped preset. Unknown nodes and
/// preprocess entries from the imported document are appended verbatim.
pub fn export_preset(nodes: &[Node], extras: &ExportExtras) -> String {
    let mut out = Vec::new();
    for node in nodes {
        let value = match &node.options {
            NodeOptions::Source {
                path,
                folder,
                recursive,
                mode,
            } => {
                let path = path
                    .as_ref()
                    .map(|path| path.to_string_lossy().into_owned());
                if *folder {
                    json!({
                        "type": "folder_reader",
                        "options": {
                            "path": path.unwrap_or_default(),
                            "recursive": recursive,
                            "mode": mode,
                        }
                    })
                } else {
                    json!({
                        "type": "file_reader",
                        "options": {"path": path.unwrap_or_default(), "mode": mode}
                    })
                }
            }
            NodeOptions::Resize { percent } => json!({
                "type": "resize",
                "options": {
                    "percent": *percent as f64 / 100.0,
                    "filter": "lanczos",
                }
            }),
            NodeOptions::Upscale { model, tiler, tile } => {
                let mut options = serde_json::Map::new();
                options.insert(
                    "model".to_string(),
                    Value::String(
                        model
                            .as_ref()
                            .map(|path| path.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                    ),
                );
                options.insert(
                    "tiler".to_string(),
                    Value::String(
                        match tiler {
                            super::Tiler::Exact => "exact",
                            super::Tiler::Max => "no_tiling",
                        }
                        .to_string(),
                    ),
                );
                options.insert("dtype".to_string(), Value::String("F32".to_string()));
                if *tiler == super::Tiler::Exact {
                    options.insert("exact_tiler_size".to_string(), json!(tile));
                }
                json!({"type": "upscale", "options": options})
            }
            NodeOptions::Output {
                path,
                format,
                folder,
            } => {
                let path = path
                    .as_ref()
                    .map(|path| path.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if *folder {
                    json!({
                        "type": "folder_writer",
                        "options": {
                            "path": path,
                            "format": match format {
                                OutputFormat::Png => "png",
                                OutputFormat::Jpeg => "jpeg",
                            },
                        }
                    })
                } else {
                    json!({"type": "file_writer", "options": {"path": path}})
                }
            }
        };
        let mut value = value;
        if let Some(object) = value.as_object_mut() {
            object.insert("enabled".to_string(), Value::Bool(node.enabled));
        }
        out.push(value);
    }
    let mut unsupported = extras.unsupported.clone();
    unsupported.sort_by_key(|(index, _)| *index);
    for (index, value) in unsupported {
        out.insert(index.min(out.len()), value);
    }
    let document = if extras.preprocess.is_empty() {
        Value::Array(out)
    } else {
        json!({"preprocess": extras.preprocess, "nodes": out})
    };
    serde_json::to_string_pretty(&document).unwrap_or_else(|_| "[]".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_reference_file_pipeline() {
        let text = include_str!("../../tests/fixtures/preset-file-pipeline.json");
        let preset = parse_preset(text).unwrap();
        assert_eq!(preset.nodes.len(), 3);
        assert_eq!(
            preset.nodes[0],
            PresetNode::FileReader {
                path: PathBuf::from("tests/fixtures/synthetic-manga.png"),
                mode: "rgb".to_string(),
            }
        );
        assert_eq!(
            preset.nodes[1],
            PresetNode::Upscale {
                model: "4xPurePhoto-compact".to_string(),
                tiler: PresetTiler::Exact,
                tile: Some(256),
            }
        );
        assert_eq!(
            preset.nodes[2],
            PresetNode::FileWriter {
                path: PathBuf::from("out/result.png"),
            }
        );
    }

    #[test]
    fn parses_the_object_form_with_preprocess() {
        let text = r#"{
            "preprocess": [{"type": "download", "options": {"name": "m"}}],
            "nodes": [
                {"type": "file_reader", "options": {"path": "a.png"}},
                {"type": "file_writer", "options": {"path": "b.png"}}
            ]
        }"#;
        let preset = parse_preset(text).unwrap();
        assert_eq!(preset.preprocess.len(), 1);
        assert_eq!(preset.nodes.len(), 2);
    }

    #[test]
    fn reports_a_malformed_node_with_its_index_and_field() {
        let text = include_str!("../../tests/fixtures/preset-malformed.json");
        let error = parse_preset(text).unwrap_err();
        assert_eq!(
            error,
            PresetError::MissingField {
                index: 1,
                node_type: "upscale".to_string(),
                field: "model",
            }
        );
    }

    #[test]
    fn parses_folder_presets_and_writer_format() {
        let text = r#"[
            {"type":"folder_reader","options":{"path":"ch","recursive":true,"mode":"gray"}},
            {"type":"folder_writer","options":{"path":"out","format":"jpeg"}}
        ]"#;
        let preset = parse_preset(text).unwrap();
        assert_eq!(
            preset.nodes,
            vec![
                PresetNode::FolderReader {
                    path: PathBuf::from("ch"),
                    recursive: true,
                    mode: "gray".to_string(),
                },
                PresetNode::FolderWriter {
                    path: PathBuf::from("out"),
                    format: OutputFormat::Jpeg,
                },
            ]
        );
    }

    #[test]
    fn rejects_an_unknown_reader_mode() {
        let text = r#"[{"type":"file_reader","options":{"path":"a.png","mode":"sepia"}}]"#;
        let error = parse_preset(text).unwrap_err();
        assert_eq!(
            error,
            PresetError::InvalidField {
                index: 0,
                node_type: "file_reader".to_string(),
                field: "mode",
                detail: "expected rgb, gray or dynamic; got sepia".to_string(),
            }
        );
    }

    #[test]
    fn preserves_unknown_nodes_only_when_asked() {
        let text = r#"[
            {"type":"file_reader","options":{"path":"a.png"}},
            {"type":"level","options":{"black":0}},
            {"type":"file_writer","options":{"path":"b.png"}}
        ]"#;
        assert_eq!(
            parse_preset(text).unwrap_err(),
            PresetError::UnknownType {
                index: 1,
                node_type: "level".to_string(),
            }
        );
        let preset = parse_preset_lenient(text).unwrap();
        assert_eq!(preset.nodes.len(), 2);
        assert_eq!(preset.unsupported.len(), 1);
        assert_eq!(preset.unsupported[0].node_type, "level");
    }

    #[test]
    fn round_trips_the_supported_stack() {
        let text = include_str!("../../tests/fixtures/preset-file-pipeline.json");
        let imported = parse_preset(text).unwrap();
        let original_nodes = imported.nodes.clone();
        let mut nodes = Vec::new();
        for (index, node) in imported.nodes.into_iter().enumerate() {
            let options = match node {
                PresetNode::FileReader { path, mode } => NodeOptions::Source {
                    path: Some(path),
                    folder: false,
                    recursive: false,
                    mode,
                },
                PresetNode::Upscale { model, tiler, tile } => NodeOptions::Upscale {
                    model: Some(PathBuf::from(model)),
                    tiler: match tiler {
                        PresetTiler::Exact => super::super::Tiler::Exact,
                        PresetTiler::Max | PresetTiler::None => super::super::Tiler::Max,
                    },
                    tile: tile.unwrap_or(256),
                },
                PresetNode::FileWriter { path } => NodeOptions::Output {
                    path: Some(path),
                    format: OutputFormat::from_path(PathBuf::from("x.png").as_path()),
                    folder: false,
                },
                other => panic!("unexpected node {other:?}"),
            };
            nodes.push(Node::new(index as u64 + 1, options));
        }
        let exported = export_preset(&nodes, &ExportExtras::default());
        let reopened = parse_preset(&exported).unwrap();
        assert_eq!(reopened.nodes.len(), 3);
        assert_eq!(reopened.nodes[0], original_nodes[0]);
    }

    #[test]
    fn whole_image_exports_reference_no_tiling() {
        let nodes = vec![Node::new(
            1,
            NodeOptions::Upscale {
                model: Some(PathBuf::from("m.onnx")),
                tiler: super::super::Tiler::Max,
                tile: 256,
            },
        )];
        let exported = export_preset(&nodes, &ExportExtras::default());
        let document: Value = serde_json::from_str(&exported).unwrap();
        assert_eq!(
            document[0]["options"]["tiler"],
            Value::String("no_tiling".to_string())
        );
        let reopened = parse_preset(&exported).unwrap();
        assert!(matches!(
            reopened.nodes[0],
            PresetNode::Upscale {
                tiler: PresetTiler::None,
                ..
            }
        ));
    }

    #[test]
    fn rejects_an_exact_tile_too_small_for_the_overlap() {
        let text =
            r#"[{"type":"upscale","options":{"model":"m","tiler":"exact","exact_tiler_size":16}}]"#;
        let error = parse_preset(text).unwrap_err();
        assert!(matches!(
            error,
            PresetError::InvalidField {
                field: "exact_tiler_size",
                ..
            }
        ));
        let whole = r#"[{"type":"upscale","options":{"model":"m","tiler":"no_tiling","exact_tiler_size":16}}]"#;
        assert!(parse_preset(whole).is_ok());
    }

    #[test]
    fn rejects_machine_precision_that_is_not_implemented() {
        let text = r#"[{"type":"upscale","options":{"model":"m","dtype":"F8"}}]"#;
        assert!(matches!(
            parse_preset(text).unwrap_err(),
            PresetError::UnsupportedNode { .. }
        ));
    }

    #[test]
    fn lenient_import_preserves_unsupported_precision_nodes() {
        let text = r#"[
            {"type":"upscale","options":{"model":"m","dtype":"F8"}},
            {"type":"file_writer","options":{"path":"b.png"}}
        ]"#;
        let preset = parse_preset_lenient(text).unwrap();
        assert_eq!(preset.nodes.len(), 1);
        assert_eq!(preset.unsupported.len(), 1);
    }
}
