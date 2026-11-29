//! Interface language: system detection, choice resolution and message
//! tables. Messages stay data here; the rest of the UI asks for strings by
//! field so a switch repaints every surface from one source.

use crate::app::settings::LanguageChoice;
use crate::compat::{HostRequirement, ManifestError};
use crate::inference::{OpenError, RuntimeError};
use crate::pipeline::preset::PresetError;
use crate::pipeline::{Issue, RunError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Locale {
    En,
    Ru,
}

impl Locale {
    /// Match a BCP-47-ish tag by its primary subtag, case-insensitively.
    pub fn from_tag(tag: &str) -> Option<Self> {
        let primary = tag.split(['-', '_']).next()?.to_ascii_lowercase();
        match primary.as_str() {
            "en" => Some(Locale::En),
            "ru" => Some(Locale::Ru),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Locale::En => "en",
            Locale::Ru => "ru",
        }
    }
}

/// Choose the interface locale: an explicit override, otherwise the first
/// supported language in the system's preferred list, otherwise English.
pub fn resolve(choice: LanguageChoice, system_languages: &[String]) -> Locale {
    match choice {
        LanguageChoice::English => Locale::En,
        LanguageChoice::Russian => Locale::Ru,
        LanguageChoice::System => system_languages
            .iter()
            .find_map(|tag| Locale::from_tag(tag))
            .unwrap_or(Locale::En),
    }
}

#[cfg(windows)]
pub fn system_languages() -> Vec<String> {
    use windows_sys::Win32::Globalization::GetUserPreferredUILanguages;

    // MUI_LANGUAGE_NAME: return BCP-47 names ("ru-RU"), not localized names.
    const MUI_LANGUAGE_NAME: u32 = 0x8;
    let mut count = 0u32;
    let mut length = 0u32;
    let ok = unsafe {
        GetUserPreferredUILanguages(
            MUI_LANGUAGE_NAME,
            &mut count,
            std::ptr::null_mut(),
            &mut length,
        )
    };
    if ok == 0 || length == 0 {
        return fallback_languages();
    }
    let mut buffer = vec![0u16; length as usize];
    let ok = unsafe {
        GetUserPreferredUILanguages(
            MUI_LANGUAGE_NAME,
            &mut count,
            buffer.as_mut_ptr(),
            &mut length,
        )
    };
    if ok == 0 {
        return fallback_languages();
    }
    let languages: Vec<String> = buffer
        .split(|unit| *unit == 0)
        .filter(|part| !part.is_empty())
        .map(String::from_utf16_lossy)
        .collect();
    if languages.is_empty() {
        fallback_languages()
    } else {
        languages
    }
}

#[cfg(not(windows))]
pub fn system_languages() -> Vec<String> {
    fallback_languages()
}

fn fallback_languages() -> Vec<String> {
    for key in ["LC_ALL", "LC_MESSAGES", "LANG"] {
        if let Ok(value) = std::env::var(key)
            && !value.is_empty()
        {
            return vec![value];
        }
    }
    Vec::new()
}

pub struct Strings {
    pub app_title: &'static str,
    pub app_kicker: &'static str,
    pub pane_nodes: &'static str,
    pub pane_inspector: &'static str,
    pub tab_node: &'static str,
    pub tab_settings: &'static str,
    pub tab_plugins: &'static str,
    pub more_tabs: &'static str,
    pub plugin_page_note: &'static str,
    pub add_node: &'static str,
    pub add_resize: &'static str,
    pub add_upscale: &'static str,
    pub add_output: &'static str,
    pub node_source: &'static str,
    pub node_resize: &'static str,
    pub node_upscale: &'static str,
    pub node_output: &'static str,
    pub node_disabled: &'static str,
    pub enabled: &'static str,
    pub menu_move_up: &'static str,
    pub menu_move_down: &'static str,
    pub menu_enable: &'static str,
    pub menu_disable: &'static str,
    pub menu_delete: &'static str,
    pub swap_pick: &'static str,
    pub search_node: &'static str,
    pub no_matches: &'static str,
    pub copied: &'static str,
    pub select_node: &'static str,
    pub source_file: &'static str,
    pub source_folder: &'static str,
    pub choose_image: &'static str,
    pub open_folder: &'static str,
    pub no_image: &'static str,
    pub image_size: &'static str,
    pub resize_percent: &'static str,
    pub percent: &'static str,
    pub model: &'static str,
    pub model_catalogue: &'static str,
    pub model_available: &'static str,
    pub model_missing: &'static str,
    pub open_models_folder: &'static str,
    pub install_model: &'static str,
    pub choose_model: &'static str,
    pub browse: &'static str,
    pub models_found: &'static str,
    pub no_models: &'static str,
    pub tiling: &'static str,
    pub tiling_exact: &'static str,
    pub tiling_max: &'static str,
    pub tile_size: &'static str,
    pub model_scale_hint: &'static str,
    pub output_file: &'static str,
    pub output_folder: &'static str,
    pub include_subfolders: &'static str,
    pub choose_output: &'static str,
    pub output_format: &'static str,
    pub format_png: &'static str,
    pub format_jpeg: &'static str,
    pub run: &'static str,
    pub cancel: &'static str,
    pub run_start: &'static str,
    pub run_resume: &'static str,
    pub run_stop: &'static str,
    pub run_journal: &'static str,
    pub run_clear_journal: &'static str,
    pub run_local: &'static str,
    pub run_check: &'static str,
    pub cancelling: &'static str,
    pub save_result: &'static str,
    pub preview_source: &'static str,
    pub preview_result: &'static str,
    pub preview_compare: &'static str,
    pub compare_before: &'static str,
    pub compare_after: &'static str,
    pub fit: &'static str,
    pub preview_empty: &'static str,
    pub preview_before: &'static str,
    pub preview_after: &'static str,
    pub preview_pending: &'static str,
    pub ready: &'static str,
    pub loading_model: &'static str,
    pub reading_image: &'static str,
    pub resizing: &'static str,
    pub upscaling: &'static str,
    pub writing: &'static str,
    pub tiles: &'static str,
    pub done: &'static str,
    pub error_forms: [&'static str; 3],
    pub file_forms: [&'static str; 3],
    pub pending: &'static str,
    pub running: &'static str,
    pub cancelled: &'static str,
    pub settings: &'static str,
    pub refresh: &'static str,
    pub settings_save_failed: &'static str,
    pub preset: &'static str,
    pub import_preset: &'static str,
    pub save_preset: &'static str,
    pub preset_saved: &'static str,
    pub preset_imported: &'static str,
    pub unsaved_changes: &'static str,
    pub preset_error: &'static str,
    pub preset_skipped_nodes: &'static str,
    pub preset_skipped_preprocess: &'static str,
    pub preset_unresolved_model: &'static str,
    pub preset_json: &'static str,
    pub edit_json: &'static str,
    pub apply_json: &'static str,
    pub preset_not_array: &'static str,
    pub preset_no_nodes: &'static str,
    pub preset_node_not_object: &'static str,
    pub preset_missing_field: &'static str,
    pub preset_invalid_field: &'static str,
    pub preset_unknown_type: &'static str,
    pub preset_unsupported: &'static str,
    pub check_plugin: &'static str,
    pub apply_plugin: &'static str,
    pub plugin_applied: &'static str,
    pub plugin_needs: &'static str,
    pub plugin_host_missing: &'static str,
    pub plugin_run_failed: &'static str,
    pub queue: &'static str,
    pub queue_empty: &'static str,
    pub queue_truncated: &'static str,
    pub run_batch: &'static str,
    pub retry_failed: &'static str,
    pub drop_one: &'static str,
    pub stop_first: &'static str,
    pub file_too_large: &'static str,
    pub plugin_manifest_ok: &'static str,
    pub plugin_requires: &'static str,
    pub plugin_manifest_error: &'static str,
    pub host_page: &'static str,
    pub host_worker: &'static str,
    pub manifest_json: &'static str,
    pub manifest_missing: &'static str,
    pub manifest_invalid: &'static str,
    pub manifest_api: &'static str,
    pub manifest_sandbox: &'static str,
    pub manifest_too_large: &'static str,
    pub language: &'static str,
    pub language_system: &'static str,
    pub language_english: &'static str,
    pub language_russian: &'static str,
    pub device: &'static str,
    pub device_auto: &'static str,
    pub device_nvidia: &'static str,
    pub device_cpu: &'static str,
    pub runtime: &'static str,
    pub runtime_ready: &'static str,
    pub runtime_missing: &'static str,
    pub runtime_hint: &'static str,
    pub beta_onnx: &'static str,
    pub beta_onnx_hint: &'static str,
    pub tab_downloads: &'static str,
    pub tab_updates: &'static str,
    pub downloads_intro: &'static str,
    pub runtimes_section: &'static str,
    pub models_section: &'static str,
    pub installed: &'static str,
    pub not_installed: &'static str,
    pub install: &'static str,
    pub installing: &'static str,
    pub cancel_download: &'static str,
    pub retry: &'static str,
    pub download_failed: &'static str,
    pub import_model: &'static str,
    pub check_updates: &'static str,
    pub checking_updates: &'static str,
    pub update_current: &'static str,
    pub update_uptodate: &'static str,
    pub update_available: &'static str,
    pub update_failed: &'static str,
    pub download_install: &'static str,
    pub restart_to_apply: &'static str,
    pub update_notes: &'static str,
    pub beta_badge: &'static str,
    pub onnx_beta_hidden: &'static str,
    pub runtime_required: &'static str,
    pub download_cancelled: &'static str,
    pub setup_title: &'static str,
    pub setup_intro: &'static str,
    pub setup_detected: &'static str,
    pub setup_gpu: &'static str,
    pub setup_os: &'static str,
    pub setup_driver: &'static str,
    pub setup_memory: &'static str,
    pub setup_profile: &'static str,
    pub setup_recommended: &'static str,
    pub setup_unavailable: &'static str,
    pub setup_size: &'static str,
    pub setup_free: &'static str,
    pub setup_installed: &'static str,
    pub setup_install: &'static str,
    pub setup_installing: &'static str,
    pub setup_cancel: &'static str,
    pub setup_retry: &'static str,
    pub setup_failed: &'static str,
    pub setup_models: &'static str,
    pub setup_language: &'static str,
    pub setup_ready: &'static str,
    pub setup_required_run: &'static str,
    pub setup_step_downloading: &'static str,
    pub setup_step_extracting: &'static str,
    pub setup_step_model: &'static str,
    pub setup_step_smoke: &'static str,
    pub setup_cpu_profile: &'static str,
    pub setup_continue: &'static str,
    pub setup_disk_short: &'static str,
    pub setup_unsupported_os: &'static str,
    pub setup_no_nvidia: &'static str,
    pub setup_driver_unknown: &'static str,
    pub setup_driver_old: &'static str,
    pub setup_cpu_unverified: &'static str,
    pub setup_amd_unverified: &'static str,
    pub setup_apple_unverified: &'static str,
    pub megabytes: &'static str,
    pub size_download: &'static str,
    pub size_installed: &'static str,
    pub setup_models_label: &'static str,
    pub cuda_files: &'static str,
    pub cuda_files_missing: &'static str,
    pub issues_title: &'static str,
    pub status_ready: &'static str,
    pub output_saved: &'static str,
    pub pick_image: &'static str,
    pub pick_folder: &'static str,
    pub pick_model: &'static str,
    pub pick_output: &'static str,
    pub pick_result: &'static str,
    pub save_failed: &'static str,
    pub save_done: &'static str,
    pub unknown_model: &'static str,
    pub issue_no_source: &'static str,
    pub issue_no_source_file: &'static str,
    pub issue_source_missing: &'static str,
    pub issue_no_output: &'static str,
    pub issue_no_output_path: &'static str,
    pub issue_missing_model: &'static str,
    pub issue_model_missing: &'static str,
    pub issue_model_not_onnx: &'static str,
    pub issue_invalid_resize: &'static str,
    pub issue_unsupported: &'static str,
    pub tab_instructions: &'static str,
    pub tab_code: &'static str,
    pub tab_presets: &'static str,
    pub tab_run: &'static str,
    pub panel_stack: &'static str,
    pub node_reader: &'static str,
    pub node_sharp: &'static str,
    pub node_screentone: &'static str,
    pub node_level: &'static str,
    pub node_cvt: &'static str,
    pub node_hyst: &'static str,
    pub node_noise: &'static str,
    pub node_writer: &'static str,
    pub field_path: &'static str,
    pub field_model_path: &'static str,
    pub field_mode: &'static str,
    pub field_channel: &'static str,
    pub field_dtype: &'static str,
    pub field_tiler: &'static str,
    pub field_exact_tile: &'static str,
    pub field_target_scale: &'static str,
    pub field_own_model: &'static str,
    pub field_allow_cpu: &'static str,
    pub field_low_input: &'static str,
    pub field_high_input: &'static str,
    pub field_gamma: &'static str,
    pub field_low_output: &'static str,
    pub field_high_output: &'static str,
    pub field_diapason_white: &'static str,
    pub field_diapason_black: &'static str,
    pub field_canny: &'static str,
    pub field_canny_type: &'static str,
    pub field_dot_size: &'static str,
    pub field_angle: &'static str,
    pub field_dot_type: &'static str,
    pub field_ssaa_scale: &'static str,
    pub field_ssaa_filter: &'static str,
    pub field_disable_auto_dot: &'static str,
    pub field_resize_type: &'static str,
    pub field_width: &'static str,
    pub field_height: &'static str,
    pub field_filter: &'static str,
    pub field_spread: &'static str,
    pub field_spread_size: &'static str,
    pub field_cvt_type: &'static str,
    pub field_blur_n: &'static str,
    pub field_window_radius: &'static str,
    pub field_min_prominence: &'static str,
    pub field_min_distance: &'static str,
    pub field_percentage: &'static str,
    pub field_noise_a: &'static str,
    pub field_noise_b: &'static str,
    pub field_noise_alpha: &'static str,
    pub field_noise_mode: &'static str,
    pub field_th_min: &'static str,
    pub field_th_max: &'static str,
    pub field_seed: &'static str,
    pub field_format: &'static str,
    pub field_clean_before: &'static str,
    pub field_psd: &'static str,
    pub field_psd_source: &'static str,
    pub field_psd_delete: &'static str,
    pub field_unarchive: &'static str,
    pub field_recursive: &'static str,
    pub stock_presets: &'static str,
    pub preset_name_placeholder: &'static str,
    pub preset_save: &'static str,
    pub preset_delete: &'static str,
    pub preset_hide: &'static str,
    pub preset_restore: &'static str,
    pub preset_local_note: &'static str,
    pub preset_applied: &'static str,
    pub files_label: &'static str,
    pub succeeded_label: &'static str,
    pub failed_label: &'static str,
    pub run_no_source: &'static str,
    pub run_no_output: &'static str,
    pub run_no_model: &'static str,
    pub run_done: &'static str,
    pub run_failed: &'static str,
    pub stage: &'static str,
    pub add_reader: &'static str,
    pub add_sharp: &'static str,
    pub add_screentone: &'static str,
    pub add_level: &'static str,
    pub add_cvt: &'static str,
    pub add_hyst: &'static str,
    pub add_noise: &'static str,
    pub add_writer: &'static str,
    pub instructions_empty: &'static str,
    pub start_hint: &'static str,
    pub editor_language_hint: &'static str,
    pub issue_source_empty: &'static str,
    pub issue_output_not_folder: &'static str,
    pub error_cancelled: &'static str,
    pub error_decode: &'static str,
    pub error_backend: &'static str,
    pub error_encode: &'static str,
    pub error_io: &'static str,
    pub error_output_exists: &'static str,
    pub error_too_large: &'static str,
    pub error_runtime: &'static str,
    pub error_missing_model_file: &'static str,
    pub error_channels: &'static str,
    pub error_session_nvidia: &'static str,
    pub error_session_auto: &'static str,
    pub error_session_cpu: &'static str,
    pub error_metadata: &'static str,
}

pub const EN: Strings = Strings {
    app_title: "MangaScale",
    app_kicker: "Native image upscaling",
    pane_nodes: "Nodes",
    pane_inspector: "Inspector",
    tab_node: "Node",
    tab_settings: "Settings",
    tab_plugins: "Plugins",
    more_tabs: "More tabs",
    plugin_page_note: "Install a worker plugin by its manifest; page plugins need the optional browser host.",
    add_node: "Add node",
    add_resize: "Resize",
    add_upscale: "Upscale",
    add_output: "Output",
    node_source: "Image",
    node_resize: "Resize",
    node_upscale: "Upscale",
    node_output: "Output",
    node_disabled: "Off",
    enabled: "On",
    menu_move_up: "Move up",
    menu_move_down: "Move down",
    menu_enable: "Enable",
    menu_disable: "Disable",
    menu_delete: "Delete",
    swap_pick: "Replace with…",
    search_node: "Search node…",
    no_matches: "Nothing found",
    copied: "Copied",
    select_node: "Select a node to edit it.",
    source_file: "Image file",
    source_folder: "Image folder",
    choose_image: "Choose image…",
    open_folder: "Open folder…",
    no_image: "No image selected",
    image_size: "Size",
    resize_percent: "Scale",
    percent: "%",
    model: "Model",
    model_catalogue: "Model catalogue",
    model_available: "available",
    model_missing: "missing",
    open_models_folder: "Open models folder",
    install_model: "Install…",
    choose_model: "Choose model…",
    browse: "Browse",
    models_found: "Models",
    no_models: "No models found",
    tiling: "Tiling",
    tiling_exact: "Exact",
    tiling_max: "Whole image",
    tile_size: "Tile size",
    model_scale_hint: "The model sets the upscale factor.",
    output_file: "Save to",
    output_folder: "Save to folder",
    include_subfolders: "Include subfolders",
    choose_output: "Choose output…",
    output_format: "Format",
    format_png: "PNG",
    format_jpeg: "JPEG",
    run: "Run",
    cancel: "Cancel",
    run_start: "Start",
    run_resume: "Resume",
    run_stop: "Stop",
    run_journal: "Run journal",
    run_clear_journal: "Clear the journal",
    run_local: "Local run",
    run_check: "Check runtime",
    cancelling: "Cancelling…",
    save_result: "Save result…",
    preview_source: "Source",
    preview_result: "Result",
    preview_compare: "Compare",
    compare_before: "Before",
    compare_after: "After",
    fit: "Fit",
    preview_empty: "Choose an image to begin.",
    preview_before: "Before",
    preview_after: "After",
    preview_pending: "The result appears here after a run.",
    ready: "Ready",
    loading_model: "Loading model…",
    reading_image: "Reading image…",
    resizing: "Resizing…",
    upscaling: "Upscaling…",
    writing: "Saving…",
    tiles: "Tiles",
    done: "Done",
    error_forms: ["error", "errors", "errors"],
    file_forms: ["file", "files", "files"],
    pending: "Pending",
    running: "Running",
    cancelled: "Cancelled",
    settings: "Settings",
    refresh: "Refresh",
    settings_save_failed: "Could not save settings:",
    preset: "Presets:",
    import_preset: "Import preset…",
    save_preset: "Save preset…",
    preset_saved: "Preset saved:",
    preset_imported: "Preset applied",
    unsaved_changes: "Unsaved changes",
    preset_error: "Preset error",
    preset_skipped_nodes: "skipped nodes",
    preset_skipped_preprocess: "skipped preprocess entries",
    preset_unresolved_model: "model not installed",
    preset_json: "The preset is not valid JSON:",
    edit_json: "Edit JSON",
    apply_json: "Apply",
    preset_not_array: "The preset must be a list of nodes.",
    preset_no_nodes: "The preset has no nodes.",
    preset_node_not_object: "This node is not an object.",
    preset_missing_field: "Required field is missing:",
    preset_invalid_field: "Invalid field:",
    preset_unknown_type: "Node type is not supported:",
    preset_unsupported: "Not supported by this build:",
    check_plugin: "Check plugin…",
    apply_plugin: "Apply plugin…",
    plugin_applied: "Plugin applied:",
    plugin_needs: "This plugin needs:",
    plugin_host_missing: "The optional plugin host was not found.",
    plugin_run_failed: "The plugin host failed:",
    queue: "Queue",
    queue_empty: "No files to process.",
    queue_truncated: "Only the first 2000 files were queued.",
    run_batch: "Run batch",
    retry_failed: "Retry failed",
    drop_one: "Drop one image or one folder.",
    stop_first: "Stop the current run first.",
    file_too_large: "File is larger than the limit:",
    plugin_manifest_ok: "Plugin manifest accepted:",
    plugin_requires: "Requires:",
    plugin_manifest_error: "Plugin manifest error:",
    host_page: "browser page with the editor runtime",
    host_worker: "isolated JavaScript runtime",
    manifest_json: "not valid JSON:",
    manifest_missing: "missing field:",
    manifest_invalid: "invalid field:",
    manifest_api: "unsupported plugin API generation:",
    manifest_sandbox: "unknown sandbox:",
    manifest_too_large: "manifest is too large, bytes:",
    language: "Interface language",
    language_system: "System",
    language_english: "English",
    language_russian: "Русский",
    device: "Device",
    device_auto: "Automatic",
    device_nvidia: "NVIDIA CUDA",
    device_cpu: "CPU",
    runtime: "Runtime",
    runtime_ready: "ready",
    runtime_missing: "not found",
    runtime_hint: "Put onnxruntime.dll in runtime/ next to MangaScale.",
    beta_onnx: "Beta ONNX compatibility",
    beta_onnx_hint: "Experimental. Enables the legacy ONNX engine, models and downloads.",
    tab_downloads: "Downloads",
    tab_updates: "Updates",
    downloads_intro: "Runtimes and model weights are installed separately from the app.",
    runtimes_section: "Runtimes",
    models_section: "Models",
    installed: "Installed",
    not_installed: "Not installed",
    install: "Install",
    installing: "Installing",
    cancel_download: "Cancel",
    retry: "Retry",
    download_failed: "Download failed:",
    import_model: "Import model…",
    check_updates: "Check for updates",
    checking_updates: "Checking…",
    update_current: "Current version:",
    update_uptodate: "MangaScale is up to date.",
    update_available: "Update available:",
    update_failed: "Update check failed:",
    download_install: "Download and install",
    restart_to_apply: "Restart MangaScale to finish the update.",
    update_notes: "What's new",
    beta_badge: "Beta",
    onnx_beta_hidden: "ONNX is hidden because Beta ONNX compatibility is off.",
    runtime_required: "Install the PyTorch runtime in Downloads before running a PyTorch model.",
    download_cancelled: "Download cancelled.",
    setup_title: "Set up MangaScale",
    setup_intro: "MangaScale installs verified Python and PyTorch components into a private runtime.",
    setup_detected: "This computer",
    setup_gpu: "GPU",
    setup_os: "System",
    setup_driver: "Driver",
    setup_memory: "Memory",
    setup_profile: "Runtime profile",
    setup_recommended: "Recommended",
    setup_unavailable: "Unavailable",
    setup_size: "Download size",
    setup_free: "Free disk",
    setup_installed: "Peak on disk",
    setup_install: "Install",
    setup_installing: "Provisioning",
    setup_cancel: "Cancel",
    setup_retry: "Retry",
    setup_failed: "Setup failed:",
    setup_models: "stock model weights",
    setup_language: "Language",
    setup_ready: "Runtime and models are ready.",
    setup_required_run: "Install the runtime and stock models before running.",
    setup_step_downloading: "Downloading",
    setup_step_extracting: "Extracting",
    setup_step_model: "Model",
    setup_step_smoke: "Verifying",
    setup_cpu_profile: "CPU fallback",
    setup_continue: "Continue to editor",
    setup_disk_short: "Not enough free disk space. Free some space and try again.",
    setup_unsupported_os: "This build has no verified CUDA runtime for this operating system or architecture.",
    setup_no_nvidia: "No NVIDIA GPU was detected.",
    setup_driver_unknown: "The NVIDIA driver version could not be read.",
    setup_driver_old: "The NVIDIA driver is older than the supported minimum.",
    setup_cpu_unverified: "The CPU provisioning profile is not verified in this build.",
    setup_amd_unverified: "The AMD ROCm profile is not verified for these stock models.",
    setup_apple_unverified: "MPS operator coverage for the stock models is not verified.",
    megabytes: "MB",
    size_download: "{} MB download",
    size_installed: "{} MB installed",
    setup_models_label: "Stock models",
    cuda_files: "CUDA libraries present",
    cuda_files_missing: "CUDA libraries missing",
    issues_title: "Before running",
    status_ready: "Ready",
    output_saved: "Saved",
    pick_image: "Choose an image",
    pick_folder: "Choose a folder",
    pick_model: "Choose a model",
    pick_output: "Choose where to save",
    pick_result: "Save result as",
    save_failed: "Could not save: ",
    save_done: "Result saved",
    unknown_model: "No model selected",
    issue_no_source: "Add an image node.",
    issue_no_source_file: "Choose an image file.",
    issue_source_missing: "The image file does not exist.",
    issue_no_output: "Add an output node.",
    issue_no_output_path: "Choose where to save the result.",
    issue_missing_model: "Choose a model.",
    issue_model_missing: "The model file does not exist.",
    issue_model_not_onnx: "The model must be an .onnx file.",
    issue_invalid_resize: "The scale must be between 10% and 800%.",
    issue_unsupported: "Unsupported node option:",
    tab_instructions: "Instructions",
    tab_code: "Code",
    tab_presets: "Presets",
    tab_run: "Run",
    panel_stack: "Stack",
    node_reader: "Folder reader",
    node_sharp: "Sharp",
    node_screentone: "Screentone",
    node_level: "Level",
    node_cvt: "Color conversion",
    node_hyst: "Hysteresis normalization",
    node_noise: "Noise",
    node_writer: "Folder writer",
    field_path: "Path to folder",
    field_model_path: "Model path",
    field_mode: "Mode",
    field_channel: "Channel",
    field_dtype: "Precision",
    field_tiler: "Tiling method",
    field_exact_tile: "Tiler size",
    field_target_scale: "Target scale",
    field_own_model: "Own model",
    field_allow_cpu: "Allow CPU upscale",
    field_low_input: "Low input",
    field_high_input: "High input",
    field_gamma: "Gamma",
    field_low_output: "Low output",
    field_high_output: "High output",
    field_diapason_white: "White point",
    field_diapason_black: "Black point",
    field_canny: "Canny",
    field_canny_type: "Canny type",
    field_dot_size: "Dot size",
    field_angle: "Rotation",
    field_dot_type: "Dot type",
    field_ssaa_scale: "SSAA scale",
    field_ssaa_filter: "SSAA filter",
    field_disable_auto_dot: "Disable auto dot",
    field_resize_type: "Resize type",
    field_width: "Width (px)",
    field_height: "Height (px)",
    field_filter: "Filter",
    field_spread: "Spreads",
    field_spread_size: "Spread width",
    field_cvt_type: "Conversion",
    field_blur_n: "Smoothing passes",
    field_window_radius: "Window radius",
    field_min_prominence: "Min peak prominence",
    field_min_distance: "Min peak distance",
    field_percentage: "Neutrality tolerance",
    field_noise_a: "Alpha shape (a)",
    field_noise_b: "Beta shape (b)",
    field_noise_alpha: "Noise strength",
    field_noise_mode: "Noise mode",
    field_th_min: "Black point",
    field_th_max: "White point",
    field_seed: "Seed",
    field_format: "Format",
    field_clean_before: "Clean folder before run",
    field_psd: "PSD",
    field_psd_source: "Backgrounds folder",
    field_psd_delete: "Delete originals after PSD",
    field_unarchive: "Unarchive",
    field_recursive: "Recursive",
    stock_presets: "Stock presets",
    preset_name_placeholder: "Preset name",
    preset_save: "Save",
    preset_delete: "Delete",
    preset_hide: "Hide stock preset",
    preset_restore: "Restore stock",
    preset_local_note: "Presets are kept in MangaScale's config folder.",
    preset_applied: "Preset applied:",
    files_label: "Files",
    succeeded_label: "Succeeded",
    failed_label: "Failed",
    run_no_source: "Choose a source folder first.",
    run_no_output: "Choose an output folder first.",
    run_no_model: "Choose a model first.",
    run_done: "Run finished.",
    run_failed: "Run failed.",
    stage: "Stage",
    add_reader: "Folder reader",
    add_sharp: "Sharp",
    add_screentone: "Screentone",
    add_level: "Level",
    add_cvt: "Color conversion",
    add_hyst: "Hysteresis normalization",
    add_noise: "Noise",
    add_writer: "Folder writer",
    instructions_empty: "Select a node to read its instructions.",
    start_hint: "Choose a folder, check the stack and press Run.",
    editor_language_hint: "The interface changes immediately and is kept on restart.",
    issue_source_empty: "The folder has no PNG or JPEG images.",
    issue_output_not_folder: "The output path is not a folder:",
    error_cancelled: "Cancelled.",
    error_decode: "Could not read the image.",
    error_backend: "The model failed.",
    error_encode: "Could not write the result.",
    error_io: "File error.",
    error_output_exists: "Output already exists; not overwriting:",
    error_too_large: "The result is too large for this build.",
    error_runtime: "ONNX Runtime is unavailable.",
    error_missing_model_file: "The model file is missing.",
    error_channels: "Only 3-channel models are supported.",
    error_session_nvidia: "NVIDIA CUDA could not run this model.",
    error_session_auto: "The model session could not start.",
    error_session_cpu: "The CPU session could not start.",
    error_metadata: "The model metadata could not be read.",
};

pub const RU: Strings = Strings {
    app_title: "MangaScale",
    app_kicker: "Нативное увеличение изображений",
    pane_nodes: "Ноды",
    pane_inspector: "Инспектор",
    tab_node: "Нода",
    tab_settings: "Настройки",
    tab_plugins: "Плагины",
    more_tabs: "Другие вкладки",
    plugin_page_note: "Установите worker-плагин по манифесту; page-плагинам нужен дополнительный браузерный хост.",
    add_node: "Добавить ноду",
    add_resize: "Ресайз",
    add_upscale: "Апскейл",
    add_output: "Запись",
    node_source: "Изображение",
    node_resize: "Ресайз",
    node_upscale: "Апскейл",
    node_output: "Запись",
    node_disabled: "Выкл.",
    enabled: "Вкл.",
    menu_move_up: "Вверх",
    menu_move_down: "Вниз",
    menu_enable: "Включить",
    menu_disable: "Отключить",
    menu_delete: "Удалить",
    swap_pick: "Заменить на…",
    search_node: "Поиск ноды…",
    no_matches: "Ничего не найдено",
    copied: "Скопировано",
    select_node: "Выберите ноду, чтобы её настроить.",
    source_file: "Файл изображения",
    source_folder: "Папка изображений",
    choose_image: "Выбрать изображение…",
    open_folder: "Открыть папку…",
    no_image: "Изображение не выбрано",
    image_size: "Размер",
    resize_percent: "Масштаб",
    percent: "%",
    model: "Модель",
    model_catalogue: "Каталог моделей",
    model_available: "есть",
    model_missing: "нет",
    open_models_folder: "Открыть папку моделей",
    install_model: "Установить…",
    choose_model: "Выбрать модель…",
    browse: "Обзор",
    models_found: "Модели",
    no_models: "Моделей нет",
    tiling: "Тайлинг",
    tiling_exact: "Плитка",
    tiling_max: "Целиком",
    tile_size: "Размер плитки",
    model_scale_hint: "Кратность задаёт модель.",
    output_file: "Сохранить в",
    output_folder: "Сохранить в папку",
    include_subfolders: "Включая подпапки",
    choose_output: "Выбрать путь…",
    output_format: "Формат",
    format_png: "PNG",
    format_jpeg: "JPEG",
    run: "Запуск",
    cancel: "Отмена",
    run_start: "Запустить",
    run_resume: "Продолжить",
    run_stop: "Стоп",
    run_journal: "Журнал запуска",
    run_clear_journal: "Очистить журнал",
    run_local: "Локальный запуск",
    run_check: "Проверить среду",
    cancelling: "Отмена…",
    save_result: "Сохранить результат…",
    preview_source: "Исходник",
    preview_result: "Результат",
    preview_compare: "Сравнить",
    compare_before: "До",
    compare_after: "После",
    fit: "Вписать",
    preview_empty: "Выберите изображение, чтобы начать.",
    preview_before: "До",
    preview_after: "После",
    preview_pending: "Результат появится здесь после запуска.",
    ready: "Готово к запуску",
    loading_model: "Загрузка модели…",
    reading_image: "Чтение изображения…",
    resizing: "Ресайз…",
    upscaling: "Апскейл…",
    writing: "Сохранение…",
    tiles: "Плитки",
    done: "Готово",
    error_forms: ["ошибка", "ошибки", "ошибок"],
    file_forms: ["файл", "файла", "файлов"],
    pending: "В очереди",
    running: "В работе",
    cancelled: "Отменено",
    settings: "Настройки",
    refresh: "Обновить",
    settings_save_failed: "Не удалось сохранить настройки:",
    preset: "Пресеты:",
    import_preset: "Импортировать пресет…",
    save_preset: "Сохранить пресет…",
    preset_saved: "Пресет сохранён:",
    preset_imported: "Пресет применён",
    unsaved_changes: "Несохранённые изменения",
    preset_error: "Ошибка пресета",
    preset_skipped_nodes: "пропущено нод",
    preset_skipped_preprocess: "пропущено шагов предобработки",
    preset_unresolved_model: "модель не установлена",
    preset_json: "Пресет — некорректный JSON:",
    edit_json: "Редактировать JSON",
    apply_json: "Применить",
    preset_not_array: "Пресет должен быть списком нод.",
    preset_no_nodes: "В пресете нет нод.",
    preset_node_not_object: "Эта нода — не объект.",
    preset_missing_field: "Не хватает обязательного поля:",
    preset_invalid_field: "Некорректное поле:",
    preset_unknown_type: "Тип ноды не поддерживается:",
    preset_unsupported: "Эта сборка не поддерживает:",
    check_plugin: "Проверить плагин…",
    apply_plugin: "Применить плагин…",
    plugin_applied: "Плагин применён:",
    plugin_needs: "Плагину нужно:",
    plugin_host_missing: "Дополнительный хост плагинов не найден.",
    plugin_run_failed: "Хост плагинов завершился с ошибкой:",
    queue: "Очередь",
    queue_empty: "Нет файлов для обработки.",
    queue_truncated: "В очередь добавлены только первые 2000 файлов.",
    run_batch: "Запустить пакет",
    retry_failed: "Повторить ошибки",
    drop_one: "Перетащите одно изображение или одну папку.",
    stop_first: "Сначала остановите текущий запуск.",
    file_too_large: "Файл больше допустимого размера:",
    plugin_manifest_ok: "Манифест плагина принят:",
    plugin_requires: "Требуется:",
    plugin_manifest_error: "Ошибка манифеста плагина:",
    host_page: "браузерная страница со средой редактора",
    host_worker: "изолированная среда JavaScript",
    manifest_json: "некорректный JSON:",
    manifest_missing: "нет поля:",
    manifest_invalid: "некорректное поле:",
    manifest_api: "неподдерживаемое поколение API плагинов:",
    manifest_sandbox: "неизвестная песочница:",
    manifest_too_large: "манифест слишком велик, байт:",
    language: "Язык интерфейса",
    language_system: "Система",
    language_english: "English",
    language_russian: "Русский",
    device: "Устройство",
    device_auto: "Авто",
    device_nvidia: "NVIDIA CUDA",
    device_cpu: "CPU",
    runtime: "Среда выполнения",
    runtime_ready: "готов",
    runtime_missing: "не найден",
    runtime_hint: "Положите onnxruntime.dll в runtime/ рядом с MangaScale.",
    beta_onnx: "Бета-совместимость ONNX",
    beta_onnx_hint: "Экспериментально. Включает прежний движок ONNX, модели и загрузки.",
    tab_downloads: "Загрузки",
    tab_updates: "Обновления",
    downloads_intro: "Среды выполнения и веса моделей устанавливаются отдельно от приложения.",
    runtimes_section: "Среды выполнения",
    models_section: "Модели",
    installed: "Установлено",
    not_installed: "Не установлено",
    install: "Установить",
    installing: "Установка",
    cancel_download: "Отмена",
    retry: "Повторить",
    download_failed: "Ошибка загрузки:",
    import_model: "Импортировать модель…",
    check_updates: "Проверить обновления",
    checking_updates: "Проверка…",
    update_current: "Текущая версия:",
    update_uptodate: "Установлена последняя версия MangaScale.",
    update_available: "Доступно обновление:",
    update_failed: "Ошибка проверки обновлений:",
    download_install: "Скачать и установить",
    restart_to_apply: "Перезапустите MangaScale, чтобы завершить обновление.",
    update_notes: "Что нового",
    beta_badge: "Бета",
    onnx_beta_hidden: "ONNX скрыт, потому что бета-совместимость ONNX выключена.",
    runtime_required: "Установите среду PyTorch в «Загрузках» перед запуском модели PyTorch.",
    download_cancelled: "Загрузка отменена.",
    setup_title: "Настройка MangaScale",
    setup_intro: "MangaScale установит проверенные Python и PyTorch в отдельную среду.",
    setup_detected: "Этот компьютер",
    setup_gpu: "Видеокарта",
    setup_os: "Система",
    setup_driver: "Драйвер",
    setup_memory: "Память",
    setup_profile: "Профиль среды",
    setup_recommended: "Рекомендуется",
    setup_unavailable: "Недоступно",
    setup_size: "Размер загрузки",
    setup_free: "Свободно на диске",
    setup_installed: "Пик на диске",
    setup_install: "Установить",
    setup_installing: "Подготовка",
    setup_cancel: "Отмена",
    setup_retry: "Повторить",
    setup_failed: "Ошибка настройки:",
    setup_models: "весов стоковых моделей",
    setup_language: "Язык",
    setup_ready: "Среда и модели готовы.",
    setup_required_run: "Установите среду и стоковые модели перед запуском.",
    setup_step_downloading: "Загрузка",
    setup_step_extracting: "Распаковка",
    setup_step_model: "Модель",
    setup_step_smoke: "Проверка",
    setup_cpu_profile: "Резервный CPU",
    setup_continue: "Перейти в редактор",
    setup_disk_short: "Недостаточно места на диске. Освободите место и повторите.",
    setup_unsupported_os: "В этой сборке нет проверенной среды CUDA для этой ОС или архитектуры.",
    setup_no_nvidia: "Видеокарта NVIDIA не найдена.",
    setup_driver_unknown: "Не удалось определить версию драйвера NVIDIA.",
    setup_driver_old: "Драйвер NVIDIA старше поддерживаемой версии.",
    setup_cpu_unverified: "Профиль установки на CPU не проверен в этой сборке.",
    setup_amd_unverified: "Профиль AMD ROCm не проверен для этих стоковых моделей.",
    setup_apple_unverified: "Работа операторов MPS со стоковыми моделями не проверена.",
    megabytes: "МБ",
    size_download: "{} МБ загрузка",
    size_installed: "{} МБ установлено",
    setup_models_label: "Стоковые модели",
    cuda_files: "Библиотеки CUDA на месте",
    cuda_files_missing: "Библиотек CUDA нет",
    issues_title: "Перед запуском",
    status_ready: "Готово",
    output_saved: "Сохранено",
    pick_image: "Выбор изображения",
    pick_folder: "Выбор папки",
    pick_model: "Выбор модели",
    pick_output: "Куда сохранить",
    pick_result: "Сохранить результат как",
    save_failed: "Не удалось сохранить: ",
    save_done: "Результат сохранён",
    unknown_model: "Модель не выбрана",
    issue_no_source: "Добавьте ноду изображения.",
    issue_no_source_file: "Выберите файл изображения.",
    issue_source_missing: "Файл изображения не существует.",
    issue_no_output: "Добавьте ноду записи.",
    issue_no_output_path: "Выберите, куда сохранить результат.",
    issue_missing_model: "Выберите модель.",
    issue_model_missing: "Файл модели не существует.",
    issue_model_not_onnx: "Модель должна быть файлом .onnx.",
    issue_invalid_resize: "Масштаб должен быть от 10% до 800%.",
    issue_unsupported: "Неподдерживаемый параметр узла:",
    tab_instructions: "Инструкции",
    tab_code: "Код",
    tab_presets: "Пресеты",
    tab_run: "Запуск",
    panel_stack: "Стек",
    node_reader: "Чтение папки",
    node_sharp: "Резкость",
    node_screentone: "Скринтон",
    node_level: "Уровни",
    node_cvt: "Преобразование цвета",
    node_hyst: "Гистерезисная нормализация",
    node_noise: "Шум",
    node_writer: "Запись папки",
    field_path: "Путь к папке",
    field_model_path: "Путь к модели",
    field_mode: "Режим",
    field_channel: "Канал",
    field_dtype: "Точность",
    field_tiler: "Метод тайлинга",
    field_exact_tile: "Размер плитки",
    field_target_scale: "Целевой масштаб",
    field_own_model: "Своя модель",
    field_allow_cpu: "Разрешить апскейл на CPU",
    field_low_input: "Нижний порог входа",
    field_high_input: "Верхний порог входа",
    field_gamma: "Гамма",
    field_low_output: "Нижний порог выхода",
    field_high_output: "Верхний порог выхода",
    field_diapason_white: "Порог белого",
    field_diapason_black: "Порог чёрного",
    field_canny: "Canny",
    field_canny_type: "Тип Canny",
    field_dot_size: "Размер точки",
    field_angle: "Поворот",
    field_dot_type: "Тип точки",
    field_ssaa_scale: "Масштаб SSAA",
    field_ssaa_filter: "Фильтр SSAA",
    field_disable_auto_dot: "Отключить авто-точку",
    field_resize_type: "Тип изменения",
    field_width: "Ширина (px)",
    field_height: "Высота (px)",
    field_filter: "Фильтр",
    field_spread: "Развороты",
    field_spread_size: "Ширина разворота",
    field_cvt_type: "Преобразование",
    field_blur_n: "Проходов сглаживания",
    field_window_radius: "Радиус окна",
    field_min_prominence: "Мин. высота пика",
    field_min_distance: "Мин. дистанция пиков",
    field_percentage: "Допуск нейтральности",
    field_noise_a: "Альфа-форма (a)",
    field_noise_b: "Бета-форма (b)",
    field_noise_alpha: "Сила шума",
    field_noise_mode: "Режим шума",
    field_th_min: "Порог чёрного",
    field_th_max: "Порог белого",
    field_seed: "Сид",
    field_format: "Формат",
    field_clean_before: "Очищать папку перед запуском",
    field_psd: "PSD",
    field_psd_source: "Папка фонов",
    field_psd_delete: "Удалять оригиналы после PSD",
    field_unarchive: "Распаковка архивов",
    field_recursive: "Рекурсивно",
    stock_presets: "Готовые пресеты",
    preset_name_placeholder: "Название пресета",
    preset_save: "Сохранить",
    preset_delete: "Удалить",
    preset_hide: "Скрыть стоковый пресет",
    preset_restore: "Вернуть стоковые",
    preset_local_note: "Пресеты хранятся в папке настроек MangaScale.",
    preset_applied: "Пресет применён:",
    files_label: "Файлы",
    succeeded_label: "Успешно",
    failed_label: "Ошибок",
    run_no_source: "Сначала выберите папку с исходниками.",
    run_no_output: "Сначала выберите папку вывода.",
    run_no_model: "Сначала выберите модель.",
    run_done: "Запуск завершен.",
    run_failed: "Запуск не удался.",
    stage: "Этап",
    add_reader: "Чтение папки",
    add_sharp: "Резкость",
    add_screentone: "Скринтон",
    add_level: "Уровни",
    add_cvt: "Преобразование цвета",
    add_hyst: "Гистерезисная нормализация",
    add_noise: "Шум",
    add_writer: "Запись папки",
    instructions_empty: "Выберите узел, чтобы прочитать инструкцию.",
    start_hint: "Выберите папку, проверьте стек и нажмите «Запуск».",
    editor_language_hint: "Интерфейс меняется сразу и сохраняется после перезапуска.",
    issue_source_empty: "В папке нет изображений PNG или JPEG.",
    issue_output_not_folder: "Путь вывода не является папкой:",
    error_cancelled: "Отменено.",
    error_decode: "Не удалось прочитать изображение.",
    error_backend: "Модель не отработала.",
    error_encode: "Не удалось записать результат.",
    error_io: "Ошибка файла.",
    error_output_exists: "Файл уже существует, перезапись отменена:",
    error_too_large: "Результат слишком велик для этой сборки.",
    error_runtime: "ONNX Runtime недоступен.",
    error_missing_model_file: "Файл модели отсутствует.",
    error_channels: "Поддерживаются только 3-канальные модели.",
    error_session_nvidia: "NVIDIA CUDA не смогла запустить эту модель.",
    error_session_auto: "Сессия модели не запустилась.",
    error_session_cpu: "Сессия на CPU не запустилась.",
    error_metadata: "Не удалось прочитать метаданные модели.",
};

fn plural_index(locale: Locale, count: usize) -> usize {
    if locale == Locale::Ru {
        let last_two = count % 100;
        let last = count % 10;
        if (11..=14).contains(&last_two) {
            2
        } else if last == 1 {
            0
        } else if (2..=4).contains(&last) {
            1
        } else {
            2
        }
    } else if count == 1 {
        0
    } else {
        1
    }
}

fn count_text(locale: Locale, count: usize, forms: [&'static str; 3]) -> String {
    format!("{count} {}", forms[plural_index(locale, count)])
}

pub fn count_files(locale: Locale, count: usize) -> String {
    count_text(locale, count, strings(locale).file_forms)
}

pub fn count_errors(locale: Locale, count: usize) -> String {
    count_text(locale, count, strings(locale).error_forms)
}

pub fn error_label(locale: Locale) -> &'static str {
    strings(locale).error_forms[0]
}

pub fn strings(locale: Locale) -> &'static Strings {
    match locale {
        Locale::En => &EN,
        Locale::Ru => &RU,
    }
}

pub fn issue_text(locale: Locale, issue: &Issue) -> String {
    let text = strings(locale);
    match issue {
        Issue::NoSourceNode => text.issue_no_source.to_string(),
        Issue::NoSourceFile => text.issue_no_source_file.to_string(),
        Issue::SourceNotFound(path) => format!("{} {}", text.issue_source_missing, path.display()),
        Issue::NoOutputNode => text.issue_no_output.to_string(),
        Issue::NoOutputPath => text.issue_no_output_path.to_string(),
        Issue::MissingModel => text.issue_missing_model.to_string(),
        Issue::ModelNotFound(path) => format!("{} {}", text.issue_model_missing, path.display()),
        Issue::ModelNotOnnx(path) => format!("{} {}", text.issue_model_not_onnx, path.display()),
        Issue::InvalidResize(_) => text.issue_invalid_resize.to_string(),
        Issue::SourceEmpty => text.issue_source_empty.to_string(),
        Issue::OutputNotFolder(path) => {
            format!("{} {}", text.issue_output_not_folder, path.display())
        }
        Issue::UnsupportedOption { field, value, .. } => {
            format!("{} {field} = {value}", text.issue_unsupported)
        }
    }
}

pub fn run_error_text(locale: Locale, error: &RunError) -> String {
    let text = strings(locale);
    match error {
        RunError::Cancelled => text.error_cancelled.to_string(),
        RunError::Invalid(issues) => issues
            .iter()
            .map(|issue| issue_text(locale, issue))
            .collect::<Vec<_>>()
            .join(" "),
        RunError::Decode { path, detail } => {
            format!("{} {} — {detail}", text.error_decode, path.display())
        }
        RunError::Backend { detail } => format!("{} {detail}", text.error_backend),
        RunError::Encode { path, detail } => {
            format!("{} {} — {detail}", text.error_encode, path.display())
        }
        RunError::Io { path, detail } => {
            format!("{} {} — {detail}", text.error_io, path.display())
        }
        RunError::OutputExists(path) => {
            format!("{} {}", text.error_output_exists, path.display())
        }
        RunError::OutputTooLarge { width, height } => {
            format!("{} {width}×{height}", text.error_too_large)
        }
    }
}

pub fn open_error_text(locale: Locale, error: &OpenError) -> String {
    let text = strings(locale);
    match error {
        OpenError::Runtime(RuntimeError::MissingDll(path)) => {
            format!(
                "{} {} — {}",
                text.error_runtime,
                path.display(),
                text.runtime_hint
            )
        }
        OpenError::Runtime(RuntimeError::Load(detail)) => {
            format!("{} {detail}", text.error_runtime)
        }
        OpenError::MissingFile(path) => {
            format!("{} {}", text.error_missing_model_file, path.display())
        }
        OpenError::UnsupportedChannels(channels) => {
            format!("{} ({channels})", text.error_channels)
        }
        OpenError::Session { device, detail } => {
            let lead = match device {
                crate::inference::DeviceChoice::Nvidia => text.error_session_nvidia,
                crate::inference::DeviceChoice::Cpu => text.error_session_cpu,
                crate::inference::DeviceChoice::Auto => text.error_session_auto,
            };
            format!("{lead} {detail}")
        }
        OpenError::Metadata(detail) => format!("{} {detail}", text.error_metadata),
    }
}

pub fn preset_error_text(locale: Locale, error: &PresetError) -> String {
    let text = strings(locale);
    match error {
        PresetError::Json(detail) => format!("{} {detail}", text.preset_json),
        PresetError::NotAnArray => text.preset_not_array.to_string(),
        PresetError::NoNodes => text.preset_no_nodes.to_string(),
        PresetError::NodeNotObject(index) => {
            format!(
                "{} {} {index}",
                text.preset_error, text.preset_node_not_object
            )
        }
        PresetError::MissingField {
            index,
            node_type,
            field,
        } => format!(
            "{} {index} ({node_type}): {} {field}",
            text.preset_error, text.preset_missing_field
        ),
        PresetError::InvalidField {
            index,
            node_type,
            field,
            detail,
        } => format!(
            "{} {index} ({node_type}): {} {field} — {detail}",
            text.preset_error, text.preset_invalid_field
        ),
        PresetError::UnknownType { index, node_type } => format!(
            "{} {index}: {} {node_type}",
            text.preset_error, text.preset_unknown_type
        ),
        PresetError::UnsupportedNode {
            index,
            node_type,
            detail,
        } => format!(
            "{} {index} ({node_type}): {} {detail}",
            text.preset_error, text.preset_unsupported
        ),
    }
}

pub fn host_text(locale: Locale, host: HostRequirement) -> &'static str {
    let text = strings(locale);
    match host {
        HostRequirement::BrowserPage => text.host_page,
        HostRequirement::JavaScriptSandbox => text.host_worker,
    }
}

pub fn manifest_error_text(locale: Locale, error: &ManifestError) -> String {
    let text = strings(locale);
    match error {
        ManifestError::TooLarge(size) => format!("{} {size}", text.manifest_too_large),
        ManifestError::Json(detail) => format!("{} {detail}", text.manifest_json),
        ManifestError::Missing(field) => format!("{} {field}", text.manifest_missing),
        ManifestError::Invalid { field, detail } => {
            format!("{} {field} — {detail}", text.manifest_invalid)
        }
        ManifestError::UnsupportedApi(api) => format!("{} {api}", text.manifest_api),
        ManifestError::UnsupportedSandbox(sandbox) => {
            format!("{} {sandbox}", text.manifest_sandbox)
        }
    }
}

/// Findings about the node stack. Kept apart from the chrome table because
/// they are assembled with field names and bounds at the call site.
pub struct DiagnosticStrings {
    pub title: &'static str,
    pub empty: &'static str,
    pub none_enabled: &'static str,
    pub no_reader: &'static str,
    pub no_writer: &'static str,
    pub field: &'static str,
    pub between: &'static str,
    pub invalid: &'static str,
    pub missing_path: &'static str,
    pub missing_model: &'static str,
    pub one_reader: &'static str,
    pub one_writer: &'static str,
    pub same_model: &'static str,
    pub unsupported_precision: &'static str,
    pub unsupported_screentone: &'static str,
    pub psd_unsupported: &'static str,
    pub errors: &'static str,
    pub warnings: &'static str,
}

const DIAG_EN: DiagnosticStrings = DiagnosticStrings {
    title: "Config problems",
    empty: "The stack has no nodes",
    none_enabled: "Every node is switched off — nothing to run",
    no_reader: "No enabled folder reader node",
    no_writer: "No enabled writer node — the result will not be saved",
    field: "Field “{field}”: {detail}",
    between: "must be between {min} and {max}",
    invalid: "invalid value",
    missing_path: "the path is empty",
    missing_model: "model file not found",
    one_reader: "exactly one enabled reader is required",
    one_writer: "exactly one enabled writer is required",
    same_model: "upscale nodes in one run must use the same model",
    unsupported_precision: "this build cannot run this precision",
    unsupported_screentone: "this build implements grayscale screentone only",
    psd_unsupported: "PSD composition is not implemented in this build",
    errors: "Errors",
    warnings: "Warnings",
};

const DIAG_RU: DiagnosticStrings = DiagnosticStrings {
    title: "Проблемы конфига",
    empty: "В стеке нет нод",
    none_enabled: "Все ноды выключены — запускать нечего",
    no_reader: "Нет включённой ноды чтения папки",
    no_writer: "Нет включённой ноды записи — результат никуда не сохранится",
    field: "Поле «{field}»: {detail}",
    between: "допустимо от {min} до {max}",
    invalid: "недопустимое значение",
    missing_path: "путь не указан",
    missing_model: "файл модели не найден",
    one_reader: "нужен ровно один включённый узел чтения",
    one_writer: "нужен ровно один включённый узел записи",
    same_model: "узлы увеличения в одном запуске должны использовать одну модель",
    unsupported_precision: "эта сборка не умеет запускать такую точность",
    unsupported_screentone: "в этой сборке реализован только серый скринтон",
    psd_unsupported: "композиция PSD не реализована в этой сборке",
    errors: "Ошибок",
    warnings: "Предупреждений",
};

pub fn diagnostic_strings(locale: Locale) -> &'static DiagnosticStrings {
    match locale {
        Locale::En => &DIAG_EN,
        Locale::Ru => &DIAG_RU,
    }
}

pub fn diag_field(locale: Locale, field: &str, detail: &str) -> String {
    diagnostic_strings(locale)
        .field
        .replace("{field}", field)
        .replace("{detail}", detail)
}

pub fn diag_between(locale: Locale, field: &str, min: &str, max: &str) -> String {
    let strings = diagnostic_strings(locale);
    diag_field(
        locale,
        field,
        &strings.between.replace("{min}", min).replace("{max}", max),
    )
}

pub struct PluginStrings {
    pub install_title: &'static str,
    pub choose_manifest: &'static str,
    pub check: &'static str,
    pub consent_title: &'static str,
    pub consent_update: &'static str,
    pub source: &'static str,
    pub version: &'static str,
    pub hash: &'static str,
    pub grants: &'static str,
    pub runs_in: &'static str,
    pub in_page: &'static str,
    pub in_worker: &'static str,
    pub warning: &'static str,
    pub install: &'static str,
    pub update: &'static str,
    pub cancel: &'static str,
    pub list_title: &'static str,
    pub list_empty: &'static str,
    pub enable: &'static str,
    pub update_link: &'static str,
    pub remove: &'static str,
    pub log: &'static str,
    pub state_off: &'static str,
    pub state_active: &'static str,
    pub needs_host: &'static str,
    pub manifest_error: &'static str,
    pub installed: &'static str,
    pub removed: &'static str,
    pub applied: &'static str,
    pub run_failed: &'static str,
    pub catalog_title: &'static str,
    pub catalog_unavailable: &'static str,
    pub cached_missing: &'static str,
}

const PLUGIN_EN: PluginStrings = PluginStrings {
    install_title: "Install from a file",
    choose_manifest: "Choose manifest…",
    check: "Check",
    consent_title: "This plugin asks for access",
    consent_update: "Plugin update",
    source: "Source",
    version: "Version",
    hash: "Code hash",
    grants: "What it will be able to do",
    runs_in: "Runs",
    in_page: "in the editor's page — with the page's full access",
    in_worker: "in an isolated worker — sees only the config of a run, not the editor, storage or interface",
    warning: "Install only plugins you trust. A worker plugin can rewrite the config of every run; a page plugin needs the optional browser host.",
    install: "Install",
    update: "Update",
    cancel: "Cancel",
    list_title: "Installed",
    list_empty: "No plugins",
    enable: "Enable",
    update_link: "Update",
    remove: "Remove",
    log: "Log",
    state_off: "off",
    state_active: "active",
    needs_host: "needs the browser host",
    manifest_error: "Invalid manifest: ",
    installed: "Plugin installed: ",
    removed: "Plugin removed: ",
    applied: "Plugin applied: ",
    run_failed: "Plugin host failed: ",
    catalog_title: "Verified plugins",
    catalog_unavailable: "No plugin catalogue is configured in this build.",
    cached_missing: "The cached plugin bundle is missing; install it again.",
};

const PLUGIN_RU: PluginStrings = PluginStrings {
    install_title: "Установить из файла",
    choose_manifest: "Выбрать манифест…",
    check: "Проверить",
    consent_title: "Плагин просит доступ",
    consent_update: "Обновление плагина",
    source: "Источник",
    version: "Версия",
    hash: "Хеш кода",
    grants: "Что он сможет",
    runs_in: "Где работает",
    in_page: "в странице редактора — с полным доступом страницы",
    in_worker: "в изолированном воркере — видит только конфиг запуска, не видит редактор, хранилище и интерфейс",
    warning: "Ставьте только те плагины, которым доверяете. Worker-плагин может переписать конфиг любого запуска; page-плагину нужен дополнительный браузерный хост.",
    install: "Установить",
    update: "Обновить",
    cancel: "Отмена",
    list_title: "Установленные",
    list_empty: "Плагинов нет",
    enable: "Включить",
    update_link: "Обновить",
    remove: "Удалить",
    log: "Журнал",
    state_off: "выключен",
    state_active: "работает",
    needs_host: "нужен браузерный хост",
    manifest_error: "Некорректный манифест: ",
    installed: "Плагин установлен: ",
    removed: "Плагин удалён: ",
    applied: "Плагин применён: ",
    run_failed: "Сбой хоста плагинов: ",
    catalog_title: "Проверенные плагины",
    catalog_unavailable: "В этой сборке каталог плагинов не настроен.",
    cached_missing: "Кэш плагина пропал; установите его заново.",
};

pub fn plugin_strings(locale: Locale) -> &'static PluginStrings {
    match locale {
        Locale::En => &PLUGIN_EN,
        Locale::Ru => &PLUGIN_RU,
    }
}

pub fn plugin_capability(locale: Locale, capability: &str) -> &'static str {
    match (locale, capability) {
        (Locale::En, "nodes") => "Add and change node types",
        (Locale::En, "ui") => "Change the interface: tabs, panels, components, styles",
        (Locale::En, "pipeline") => "Hook config import, validation, export and run",
        (Locale::En, "store") => "Read and change the node stack",
        (Locale::En, "ws") => "Its own runner requests and frame hooks",
        (Locale::En, "i18n") => "Add its own texts",
        (Locale::En, "storage") => "Keep data outside the config",
        (Locale::En, "run") => "Run configs",
        (Locale::En, "config") => "Read and build configs",
        (Locale::Ru, "nodes") => "Добавлять и менять типы нод",
        (Locale::Ru, "ui") => "Менять интерфейс: вкладки, панели, компоненты, стили",
        (Locale::Ru, "pipeline") => "Вмешиваться в импорт, проверку, экспорт и запуск конфига",
        (Locale::Ru, "store") => "Читать и менять стек нод",
        (Locale::Ru, "ws") => "Свои запросы к раннеру и перехват кадров",
        (Locale::Ru, "i18n") => "Добавлять свои тексты",
        (Locale::Ru, "storage") => "Хранить данные вне конфига",
        (Locale::Ru, "run") => "Запускать конфиги",
        (Locale::Ru, "config") => "Читать и собирать конфиги",
        _ => "?",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_primary_language_tags() {
        assert_eq!(Locale::from_tag("ru-RU"), Some(Locale::Ru));
        assert_eq!(Locale::from_tag("EN_us"), Some(Locale::En));
        assert_eq!(Locale::from_tag("de-DE"), None);
        assert_eq!(Locale::from_tag(""), None);
    }

    #[test]
    fn system_choice_uses_first_supported_language() {
        let languages = vec![
            "de-DE".to_string(),
            "ru-RU".to_string(),
            "en-US".to_string(),
        ];
        assert_eq!(resolve(LanguageChoice::System, &languages), Locale::Ru);
        assert_eq!(resolve(LanguageChoice::System, &[]), Locale::En);
        assert_eq!(resolve(LanguageChoice::English, &languages), Locale::En);
        assert_eq!(
            resolve(LanguageChoice::Russian, &["en-US".to_string()]),
            Locale::Ru
        );
    }

    #[test]
    fn russian_counts_use_the_right_plural_form() {
        assert_eq!(count_files(Locale::Ru, 1), "1 файл");
        assert_eq!(count_files(Locale::Ru, 2), "2 файла");
        assert_eq!(count_files(Locale::Ru, 4), "4 файла");
        assert_eq!(count_files(Locale::Ru, 5), "5 файлов");
        assert_eq!(count_files(Locale::Ru, 11), "11 файлов");
        assert_eq!(count_files(Locale::Ru, 21), "21 файл");
        assert_eq!(count_errors(Locale::Ru, 1), "1 ошибка");
        assert_eq!(count_errors(Locale::Ru, 3), "3 ошибки");
        assert_eq!(count_files(Locale::En, 1), "1 file");
        assert_eq!(count_files(Locale::En, 2), "2 files");
    }

    #[test]
    fn both_tables_have_the_same_shape() {
        // A Russian switch must not leave an English sentence behind.
        assert_eq!(RU.app_title, EN.app_title);
        assert!(!RU.run.is_empty() && !EN.run.is_empty());
    }
}
