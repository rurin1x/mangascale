//! Compatibility boundary: reference manifests, wire frames and the optional
//! worker-plugin host boundary.
//!
//! The manifest reader classifies what a plugin needs. Page plugins still need
//! a browser host; worker plugins can be executed by the optional Node host in
//! `compat-host/`, which the base GPUI package does not embed.

use std::collections::BTreeMap;

pub mod protocol;

use serde_json::Value;

/// Capability names from the reference manifest schema.
pub const CAPABILITIES: &[&str] = &[
    "nodes", "ui", "pipeline", "store", "ws", "i18n", "storage", "run", "config",
];

pub const PLUGIN_API: u32 = 2;
/// Manifest bytes the reference reader accepts.
pub const MAX_MANIFEST_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Sandbox {
    Page,
    Worker,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct PluginManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub api: u32,
    pub description: Option<String>,
    pub descriptions: BTreeMap<String, String>,
    pub entry: String,
    pub integrity: Option<String>,
    pub caps: Vec<String>,
    pub sandbox: Sandbox,
    #[serde(default)]
    pub requires: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ManifestError {
    TooLarge(usize),
    Json(String),
    Missing(&'static str),
    Invalid { field: &'static str, detail: String },
    UnsupportedApi(u32),
    UnsupportedSandbox(String),
}

impl std::fmt::Display for ManifestError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ManifestError::TooLarge(size) => {
                write!(
                    formatter,
                    "manifest is {size} bytes, the limit is {MAX_MANIFEST_BYTES}"
                )
            }
            ManifestError::Json(detail) => {
                write!(formatter, "manifest is not valid JSON: {detail}")
            }
            ManifestError::Missing(field) => {
                write!(formatter, "manifest field “{field}” is missing")
            }
            ManifestError::Invalid { field, detail } => {
                write!(formatter, "manifest field “{field}” is invalid: {detail}")
            }
            ManifestError::UnsupportedApi(api) => {
                write!(
                    formatter,
                    "plugin API {api} is not supported; expected {PLUGIN_API}"
                )
            }
            ManifestError::UnsupportedSandbox(sandbox) => {
                write!(
                    formatter,
                    "unknown sandbox “{sandbox}”; expected page or worker"
                )
            }
        }
    }
}

fn required_string<'a>(object: &'a Value, field: &'static str) -> Result<&'a str, ManifestError> {
    match object.get(field) {
        Some(Value::String(value)) if !value.is_empty() => Ok(value),
        Some(Value::String(_)) => Err(ManifestError::Invalid {
            field,
            detail: "the value is empty".to_string(),
        }),
        Some(_) => Err(ManifestError::Invalid {
            field,
            detail: "expected a string".to_string(),
        }),
        None => Err(ManifestError::Missing(field)),
    }
}

/// `acme.blur` / `acme-blur-2`, lower-case, at least two segments; matches the
/// reference schema `^[a-z][a-z0-9]*(?:[.-][a-z0-9]+)+$`.
fn valid_id(id: &str) -> bool {
    if !(3..=64).contains(&id.len()) {
        return false;
    }
    let mut chars = id.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !first.is_ascii_lowercase() {
        return false;
    }
    let mut segments = 1;
    let mut previous_separator = false;
    for character in chars {
        if character == '.' || character == '-' {
            if previous_separator {
                return false;
            }
            previous_separator = true;
            segments += 1;
        } else if character.is_ascii_lowercase() || character.is_ascii_digit() {
            previous_separator = false;
        } else {
            return false;
        }
    }
    segments >= 2 && !previous_separator
}

fn valid_version(version: &str) -> bool {
    let (core, pre) = match version.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (version, None),
    };
    let parts: Vec<&str> = core.split('.').collect();
    if parts.len() != 3
        || parts
            .iter()
            .any(|part| part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()))
    {
        return false;
    }
    if let Some(pre) = pre {
        !pre.is_empty()
            && pre
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
    } else {
        true
    }
}

fn valid_integrity(integrity: &str) -> bool {
    let Some(digest) = integrity.strip_prefix("sha384-") else {
        return false;
    };
    digest.len() == 64
        && digest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+' || c == '/')
}

pub fn parse_manifest(text: &str) -> Result<PluginManifest, ManifestError> {
    if text.len() > MAX_MANIFEST_BYTES {
        return Err(ManifestError::TooLarge(text.len()));
    }
    let value: Value =
        serde_json::from_str(text).map_err(|error| ManifestError::Json(error.to_string()))?;
    let object = value.as_object().ok_or(ManifestError::Invalid {
        field: "manifest",
        detail: "expected an object".to_string(),
    })?;

    let id = required_string(&value, "id")?.to_string();
    if !valid_id(&id) {
        return Err(ManifestError::Invalid {
            field: "id",
            detail: "use a dotted lower-case id like acme.blur".to_string(),
        });
    }
    let name = required_string(&value, "name")?.to_string();
    if name.encode_utf16().count() > 80 {
        return Err(ManifestError::Invalid {
            field: "name",
            detail: "longer than 80 characters".to_string(),
        });
    }
    let version = required_string(&value, "version")?.to_string();
    if !valid_version(&version) {
        return Err(ManifestError::Invalid {
            field: "version",
            detail: "use semantic versioning like 1.2.0".to_string(),
        });
    }
    let api = match object.get("api").and_then(Value::as_f64) {
        Some(number) if number.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&number) => {
            number as u32
        }
        Some(_) => {
            return Err(ManifestError::Invalid {
                field: "api",
                detail: "expected a whole number generation".to_string(),
            });
        }
        None => return Err(ManifestError::Missing("api")),
    };
    if api != PLUGIN_API {
        return Err(ManifestError::UnsupportedApi(api));
    }

    let entry = required_string(&value, "entry")?.to_string();
    if entry.len() > 500
        || entry.contains("..")
        || entry.starts_with('/')
        || entry.starts_with('\\')
        || entry.contains(':')
    {
        return Err(ManifestError::Invalid {
            field: "entry",
            detail: "expected a relative file name next to the manifest".to_string(),
        });
    }

    let integrity = match object.get("integrity") {
        Some(Value::String(integrity)) => {
            if !valid_integrity(integrity) {
                return Err(ManifestError::Invalid {
                    field: "integrity",
                    detail: "expected sha384-<64 base64 characters>".to_string(),
                });
            }
            Some(integrity.clone())
        }
        None => None,
        Some(_) => {
            return Err(ManifestError::Invalid {
                field: "integrity",
                detail: "expected a string".to_string(),
            });
        }
    };

    let caps_value = object.get("caps").ok_or(ManifestError::Missing("caps"))?;
    let cap_list = caps_value.as_array().ok_or(ManifestError::Invalid {
        field: "caps",
        detail: "expected an array".to_string(),
    })?;
    let mut caps = Vec::new();
    for cap in cap_list {
        let Some(cap) = cap.as_str() else {
            return Err(ManifestError::Invalid {
                field: "caps",
                detail: "every capability must be a string".to_string(),
            });
        };
        if !CAPABILITIES.contains(&cap) {
            return Err(ManifestError::Invalid {
                field: "caps",
                detail: format!("unknown capability “{cap}”"),
            });
        }
        caps.push(cap.to_string());
    }

    let sandbox = match object.get("sandbox") {
        Some(Value::String(sandbox)) if sandbox == "worker" => Sandbox::Worker,
        Some(Value::String(sandbox)) if sandbox == "page" => Sandbox::Page,
        Some(Value::String(sandbox)) => {
            return Err(ManifestError::UnsupportedSandbox(sandbox.clone()));
        }
        None => Sandbox::Page,
        Some(_) => {
            return Err(ManifestError::Invalid {
                field: "sandbox",
                detail: "expected a string".to_string(),
            });
        }
    };
    if sandbox == Sandbox::Worker
        && let Some(cap) = caps.iter().find(|cap| cap.as_str() != "pipeline")
    {
        return Err(ManifestError::Invalid {
            field: "caps",
            detail: format!("a worker plugin may only ask for pipeline, not “{cap}”"),
        });
    }

    let description = match object.get("description") {
        None => None,
        Some(Value::String(text)) if text.encode_utf16().count() <= 400 => Some(text.clone()),
        Some(Value::String(_)) => {
            return Err(ManifestError::Invalid {
                field: "description",
                detail: "longer than 400 characters".to_string(),
            });
        }
        Some(_) => {
            return Err(ManifestError::Invalid {
                field: "description",
                detail: "expected a string".to_string(),
            });
        }
    };
    let mut descriptions = BTreeMap::new();
    if let Some(value) = object.get("descriptions") {
        let map = value.as_object().ok_or(ManifestError::Invalid {
            field: "descriptions",
            detail: "expected an object".to_string(),
        })?;
        for (locale, text) in map {
            let text = match text {
                Value::String(text) if text.encode_utf16().count() <= 400 => text.clone(),
                Value::String(_) => {
                    return Err(ManifestError::Invalid {
                        field: "descriptions",
                        detail: format!("“{locale}” is longer than 400 characters"),
                    });
                }
                _ => {
                    return Err(ManifestError::Invalid {
                        field: "descriptions",
                        detail: format!("“{locale}” is not a string"),
                    });
                }
            };
            descriptions.insert(locale.clone(), text);
        }
    }
    let mut requires = BTreeMap::new();
    if let Some(value) = object.get("requires") {
        let map = value.as_object().ok_or(ManifestError::Invalid {
            field: "requires",
            detail: "expected an object".to_string(),
        })?;
        for (id, version) in map {
            if !valid_id(id) {
                return Err(ManifestError::Invalid {
                    field: "requires",
                    detail: format!("“{id}” is not a plugin id"),
                });
            }
            let version = version.as_str().ok_or(ManifestError::Invalid {
                field: "requires",
                detail: format!("“{id}” has a non-string version"),
            })?;
            if !valid_version(version) {
                return Err(ManifestError::Invalid {
                    field: "requires",
                    detail: format!("“{id}” has an invalid version"),
                });
            }
            requires.insert(id.clone(), version.to_string());
        }
    }

    Ok(PluginManifest {
        id,
        name,
        version,
        api,
        description,
        descriptions,
        entry,
        integrity,
        caps,
        sandbox,
        requires,
    })
}

/// What executing this plugin would require. A `page` plugin is code on the
/// editor page: it needs the browser DOM and the Reze host runtime. A `worker`
/// plugin only transforms the run config and needs a JavaScript sandbox, but no
/// DOM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostRequirement {
    /// Browser page with the editor runtime (DOM, Reze, localStorage).
    BrowserPage,
    /// Isolated JavaScript runtime for `pipeline.beforeRun(config) -> config`.
    JavaScriptSandbox,
}

impl HostRequirement {
    pub fn host_label(self) -> &'static str {
        match self {
            HostRequirement::BrowserPage => "browser page with the Reze editor runtime",
            HostRequirement::JavaScriptSandbox => {
                "isolated JavaScript runtime (config transform only)"
            }
        }
    }
}

pub fn host_requirement(manifest: &PluginManifest) -> HostRequirement {
    match manifest.sandbox {
        Sandbox::Worker => HostRequirement::JavaScriptSandbox,
        Sandbox::Page => HostRequirement::BrowserPage,
    }
}

/// Plugins executed inside the base executable. Worker plugins run in the
/// optional external Node sidecar, so this stays zero.
pub fn executed_plugins() -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_the_unmodified_worker_example() {
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json");
        let manifest = parse_manifest(text).unwrap();
        assert_eq!(manifest.id, "reline.writer-suffix");
        assert_eq!(manifest.sandbox, Sandbox::Worker);
        assert_eq!(manifest.caps, vec!["pipeline".to_string()]);
        assert_eq!(
            host_requirement(&manifest),
            HostRequirement::JavaScriptSandbox
        );
        // The manifest is compatible; the code still cannot run in this build.
        assert_eq!(executed_plugins(), 0);
    }

    #[test]
    fn accepts_the_unmodified_page_example_and_classifies_its_host() {
        let text = include_str!("../../tests/fixtures/plugins/sequence.json");
        let manifest = parse_manifest(text).unwrap();
        assert_eq!(manifest.id, "reline.sequence");
        assert_eq!(manifest.sandbox, Sandbox::Page);
        assert!(manifest.caps.contains(&"ui".to_string()));
        assert_eq!(host_requirement(&manifest), HostRequirement::BrowserPage);
        assert_eq!(manifest.api, PLUGIN_API);
    }

    #[test]
    fn rejects_a_manifest_for_another_api_generation() {
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("\"api\": 2", "\"api\": 1");
        assert_eq!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::UnsupportedApi(1)
        );
    }

    #[test]
    fn accepts_an_integral_float_api_and_refuses_an_out_of_range_one() {
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("\"api\": 2", "\"api\": 2.0");
        assert_eq!(parse_manifest(&text).unwrap().api, PLUGIN_API);
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("\"api\": 2", "\"api\": 4294967298");
        assert!(matches!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::Invalid { field: "api", .. }
        ));
    }

    #[test]
    fn rejects_null_integrity_and_sandbox() {
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json").replace(
            "\"integrity\": \"sha384-KUpShL2J/Vx5S3amhgfQLnZ83urkJwoSFHUVSbwMwUWMnhGcl+PDBZQtNLGpiwKH\"",
            "\"integrity\": null",
        );
        assert!(matches!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::Invalid {
                field: "integrity",
                ..
            }
        ));
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("\"sandbox\": \"worker\"", "\"sandbox\": null");
        assert!(matches!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::Invalid {
                field: "sandbox",
                ..
            }
        ));
    }

    #[test]
    fn rejects_a_worker_that_asks_for_page_capabilities() {
        let text = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("\"pipeline\"", "\"ui\"");
        assert!(matches!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::Invalid { field: "caps", .. }
        ));
    }

    #[test]
    fn rejects_an_unpinned_integrity_and_a_bad_id() {
        let bad_integrity = include_str!("../../tests/fixtures/plugins/writer-suffix.json")
            .replace("sha384-KUpShL2J", "sha256-KUpShL2J");
        assert!(matches!(
            parse_manifest(&bad_integrity).unwrap_err(),
            ManifestError::Invalid {
                field: "integrity",
                ..
            }
        ));
        let bad_id = include_str!("../../tests/fixtures/plugins/sequence.json")
            .replace("reline.sequence", "Reline Sequence");
        assert!(matches!(
            parse_manifest(&bad_id).unwrap_err(),
            ManifestError::Invalid { field: "id", .. }
        ));
    }

    #[test]
    fn rejects_an_invalid_requires_entry() {
        let text = include_str!("../../tests/fixtures/plugins/sequence.json").replace(
            "\"api\": 2",
            "\"api\": 2,\n  \"requires\": { \"Bad Id\": \"1.0.0\" }",
        );
        assert!(matches!(
            parse_manifest(&text).unwrap_err(),
            ManifestError::Invalid {
                field: "requires",
                ..
            }
        ));
    }

    #[test]
    fn version_rules_match_the_reference_schema() {
        assert!(valid_version("1.2.0"));
        assert!(valid_version("1.2.0-beta.1"));
        assert!(!valid_version("1.2"));
        assert!(!valid_version("v1.2.0"));
        assert!(valid_id("acme.border"));
        assert!(valid_id("acme-border-2"));
        assert!(!valid_id("acme"));
        assert!(!valid_id(".acme"));
    }
}
