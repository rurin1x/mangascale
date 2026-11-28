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
    pub choose_model: &'static str,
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
    pub cancelling: &'static str,
    pub save_result: &'static str,
    pub preview_source: &'static str,
    pub preview_result: &'static str,
    pub preview_compare: &'static str,
    pub compare_before: &'static str,
    pub compare_after: &'static str,
    pub fit: &'static str,
    pub preview_empty: &'static str,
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
    pub plugin_not_running: &'static str,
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
    add_node: "Add node",
    add_resize: "Resize",
    add_upscale: "Upscale",
    add_output: "Output",
    node_source: "Image",
    node_resize: "Resize",
    node_upscale: "Upscale",
    node_output: "Output",
    node_disabled: "Off",
    enabled: "Enabled",
    select_node: "Select a node to edit it.",
    source_file: "Image file",
    source_folder: "Image folder",
    choose_image: "Choose image…",
    open_folder: "Open folder…",
    no_image: "No image selected",
    image_size: "Size",
    resize_percent: "Scale",
    percent: "%",
    model: "ONNX model",
    choose_model: "Choose model…",
    models_found: "models found",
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
    cancelling: "Cancelling…",
    save_result: "Save result…",
    preview_source: "Source",
    preview_result: "Result",
    preview_compare: "Compare",
    compare_before: "Before",
    compare_after: "After",
    fit: "Fit",
    preview_empty: "Choose an image to begin.",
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
    preset: "Preset",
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
    plugin_not_running: "Plugins do not run in this build.",
    plugin_manifest_error: "Plugin manifest error:",
    host_page: "browser page with the editor runtime",
    host_worker: "isolated JavaScript runtime",
    manifest_json: "not valid JSON:",
    manifest_missing: "missing field:",
    manifest_invalid: "invalid field:",
    manifest_api: "unsupported plugin API generation:",
    manifest_sandbox: "unknown sandbox:",
    manifest_too_large: "manifest is too large, bytes:",
    language: "Language",
    language_system: "System",
    language_english: "English",
    language_russian: "Русский",
    device: "Device",
    device_auto: "Automatic",
    device_nvidia: "NVIDIA CUDA",
    device_cpu: "CPU",
    runtime: "ONNX Runtime",
    runtime_ready: "ready",
    runtime_missing: "not found",
    runtime_hint: "Put onnxruntime.dll in runtime/ next to MangaScale.",
    cuda_files: "CUDA libraries present",
    cuda_files_missing: "CUDA libraries missing",
    issues_title: "Before running",
    status_ready: "Ready",
    output_saved: "Saved",
    pick_image: "Choose an image",
    pick_folder: "Choose a folder",
    pick_model: "Choose an ONNX model",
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
    issue_missing_model: "Choose an ONNX model.",
    issue_model_missing: "The model file does not exist.",
    issue_model_not_onnx: "The model must be an .onnx file.",
    issue_invalid_resize: "The scale must be between 10% and 800%.",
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
    add_node: "Добавить ноду",
    add_resize: "Ресайз",
    add_upscale: "Апскейл",
    add_output: "Запись",
    node_source: "Изображение",
    node_resize: "Ресайз",
    node_upscale: "Апскейл",
    node_output: "Запись",
    node_disabled: "Выкл.",
    enabled: "Включена",
    select_node: "Выберите ноду, чтобы её настроить.",
    source_file: "Файл изображения",
    source_folder: "Папка изображений",
    choose_image: "Выбрать изображение…",
    open_folder: "Открыть папку…",
    no_image: "Изображение не выбрано",
    image_size: "Размер",
    resize_percent: "Масштаб",
    percent: "%",
    model: "Модель ONNX",
    choose_model: "Выбрать модель…",
    models_found: "моделей найдено",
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
    cancelling: "Отмена…",
    save_result: "Сохранить результат…",
    preview_source: "Исходник",
    preview_result: "Результат",
    preview_compare: "Сравнить",
    compare_before: "До",
    compare_after: "После",
    fit: "Вписать",
    preview_empty: "Выберите изображение, чтобы начать.",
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
    preset: "Пресет",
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
    plugin_not_running: "В этой сборке плагины не выполняются.",
    plugin_manifest_error: "Ошибка манифеста плагина:",
    host_page: "браузерная страница со средой редактора",
    host_worker: "изолированная среда JavaScript",
    manifest_json: "некорректный JSON:",
    manifest_missing: "нет поля:",
    manifest_invalid: "некорректное поле:",
    manifest_api: "неподдерживаемое поколение API плагинов:",
    manifest_sandbox: "неизвестная песочница:",
    manifest_too_large: "манифест слишком велик, байт:",
    language: "Язык",
    language_system: "Система",
    language_english: "English",
    language_russian: "Русский",
    device: "Устройство",
    device_auto: "Авто",
    device_nvidia: "NVIDIA CUDA",
    device_cpu: "CPU",
    runtime: "ONNX Runtime",
    runtime_ready: "готов",
    runtime_missing: "не найден",
    runtime_hint: "Положите onnxruntime.dll в runtime/ рядом с MangaScale.",
    cuda_files: "Библиотеки CUDA на месте",
    cuda_files_missing: "Библиотек CUDA нет",
    issues_title: "Перед запуском",
    status_ready: "Готово",
    output_saved: "Сохранено",
    pick_image: "Выбор изображения",
    pick_folder: "Выбор папки",
    pick_model: "Выбор модели ONNX",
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
    issue_missing_model: "Выберите модель ONNX.",
    issue_model_missing: "Файл модели не существует.",
    issue_model_not_onnx: "Модель должна быть файлом .onnx.",
    issue_invalid_resize: "Масштаб должен быть от 10% до 800%.",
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
