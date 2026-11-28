//! Preset import: the reference runner's config format, parsed into typed
//! nodes with errors that name the node, the field and the supported subset.

use std::path::PathBuf;

use serde_json::{Map, Value};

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
        mode: Option<String>,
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
}

#[derive(Clone, Debug, PartialEq)]
pub struct Preset {
    pub nodes: Vec<PresetNode>,
    /// `preprocess` entries the single-image editor does not execute.
    pub skipped_preprocess: usize,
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

fn field<'a>(options: &'a Map<String, Value>, name: &'static str) -> Option<&'a Value> {
    options.get(name)
}

pub fn parse_preset(text: &str) -> Result<Preset, PresetError> {
    let root: Value =
        serde_json::from_str(text).map_err(|error| PresetError::Json(error.to_string()))?;
    let (raw_nodes, skipped_preprocess) = match &root {
        Value::Array(nodes) => (nodes, 0),
        Value::Object(object) => {
            let nodes = match object.get("nodes") {
                Some(Value::Array(nodes)) => nodes,
                Some(_) => return Err(PresetError::NotAnArray),
                None => return Err(PresetError::NoNodes),
            };
            let skipped = object
                .get("preprocess")
                .and_then(Value::as_array)
                .map(|entries| entries.len())
                .unwrap_or(0);
            (nodes, skipped)
        }
        _ => return Err(PresetError::NotAnArray),
    };
    if raw_nodes.is_empty() {
        return Err(PresetError::NoNodes);
    }

    let mut nodes = Vec::new();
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
        let empty = Map::new();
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

        let parsed = match node_type.as_str() {
            "file_reader" => {
                let path = match field(options, "path") {
                    Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                    Some(Value::String(_)) => PathBuf::new(),
                    Some(_) | None => {
                        return Err(PresetError::MissingField {
                            index,
                            node_type,
                            field: "path",
                        });
                    }
                };
                let mode = field(options, "mode")
                    .and_then(Value::as_str)
                    .map(str::to_string);
                PresetNode::FileReader { path, mode }
            }
            "file_writer" => {
                let path = match field(options, "path") {
                    Some(Value::String(path)) if !path.is_empty() => PathBuf::from(path),
                    Some(Value::String(_)) => PathBuf::new(),
                    Some(_) | None => {
                        return Err(PresetError::MissingField {
                            index,
                            node_type,
                            field: "path",
                        });
                    }
                };
                PresetNode::FileWriter { path }
            }
            "upscale" => {
                let model = match field(options, "model") {
                    Some(Value::String(model)) if !model.is_empty() => model.clone(),
                    Some(Value::String(_)) => {
                        return Err(PresetError::InvalidField {
                            index,
                            node_type,
                            field: "model",
                            detail: "the model name is empty".to_string(),
                        });
                    }
                    Some(_) | None => {
                        return Err(PresetError::MissingField {
                            index,
                            node_type,
                            field: "model",
                        });
                    }
                };
                let tiler = match field(options, "tiler").and_then(Value::as_str) {
                    None | Some("exact") => PresetTiler::Exact,
                    Some("max") => PresetTiler::Max,
                    Some("no_tiling") => PresetTiler::None,
                    Some(other) => {
                        return Err(PresetError::InvalidField {
                            index,
                            node_type,
                            field: "tiler",
                            detail: format!("unknown tiler “{other}”"),
                        });
                    }
                };
                if let Some(target) = field(options, "target_scale")
                    && !target.is_null()
                {
                    return Err(PresetError::UnsupportedNode {
                        index,
                        node_type,
                        detail: "target_scale is not implemented; the model scale is used",
                    });
                }
                if let Some(dtype) = field(options, "dtype").and_then(Value::as_str)
                    && dtype != "F32"
                {
                    return Err(PresetError::UnsupportedNode {
                        index,
                        node_type,
                        detail: "only F32 precision is implemented",
                    });
                }
                let tile = field(options, "exact_tiler_size")
                    .or_else(|| field(options, "tile"))
                    .map(|value| {
                        value
                            .as_u64()
                            .filter(|size| (16..=8192).contains(size))
                            .map(|size| size as u32)
                            .ok_or_else(|| PresetError::InvalidField {
                                index,
                                node_type: node_type.clone(),
                                field: "exact_tiler_size",
                                detail: "expected a tile size from 16 to 8192".to_string(),
                            })
                    })
                    .transpose()?;
                PresetNode::Upscale { model, tiler, tile }
            }
            "resize" => {
                let kind = field(options, "type").and_then(Value::as_str);
                if kind.is_some() && kind != Some("percent") {
                    return Err(PresetError::UnsupportedNode {
                        index,
                        node_type,
                        detail: "only percentage resize is implemented",
                    });
                }
                let percent = field(options, "percent")
                    .and_then(Value::as_f64)
                    .filter(|percent| (10.0..=800.0).contains(percent))
                    .ok_or_else(|| PresetError::InvalidField {
                        index,
                        node_type: node_type.clone(),
                        field: "percent",
                        detail: "expected a percentage from 10 to 800".to_string(),
                    })?;
                PresetNode::ResizePercent {
                    percent: percent.round() as u32,
                }
            }
            "folder_reader" | "folder_writer" => {
                return Err(PresetError::UnsupportedNode {
                    index,
                    node_type,
                    detail: "folder presets need the batch editor; this build opens one image",
                });
            }
            _ => return Err(PresetError::UnknownType { index, node_type }),
        };
        nodes.push(parsed);
    }

    Ok(Preset {
        nodes,
        skipped_preprocess,
    })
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
                mode: Some("rgb".to_string()),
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
        assert_eq!(preset.skipped_preprocess, 1);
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
    fn rejects_folder_presets_with_an_actionable_error() {
        let text = r#"[{"type":"folder_reader","options":{"path":"ch"}}]"#;
        assert_eq!(
            parse_preset(text).unwrap_err(),
            PresetError::UnsupportedNode {
                index: 0,
                node_type: "folder_reader".to_string(),
                detail: "folder presets need the batch editor; this build opens one image",
            }
        );
    }

    #[test]
    fn rejects_machine_precision_that_is_not_implemented() {
        let text = r#"[{"type":"upscale","options":{"model":"m","dtype":"F16"}}]"#;
        assert!(matches!(
            parse_preset(text).unwrap_err(),
            PresetError::UnsupportedNode { .. }
        ));
    }
}
