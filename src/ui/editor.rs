//! Native editor shell matching the reference three-column workspace.
//!
//! The stack is the primary surface; the node outline and the tabbed settings
//! panel sit beside it. The implementation keeps the reference node order and
//! option names, and runs through the typed float pipeline.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpui::prelude::*;
use gpui::{
    Animation, AnimationExt, AnyElement, App, Application, Bounds, ClickEvent, ClipboardItem,
    Context, CursorStyle, FocusHandle, FontWeight, HighlightStyle, KeyDownEvent, MouseButton,
    MouseDownEvent, MouseMoveEvent, MouseUpEvent, ObjectFit, Point, Render, ScrollDelta,
    ScrollWheelEvent, SharedString, StyledText, Task, TextStyle, WhiteSpace, Window, WindowBounds,
    WindowOptions, actions, div, img, px, relative, rgb, size, svg,
};
use image::{Frame as ImageFrame, RgbaImage};

use super::i18n::{self, Locale, Strings, strings};
use super::theme;
use crate::app::presets::{self as preset_store, PresetStore};
use crate::app::settings::{self, LanguageChoice, Settings};
use crate::compat;
use crate::inference::{self, DeviceChoice};
use crate::pipeline::parity::{self, EditorNode, EditorPipelineNode, ModelRef, StockPreset};
use crate::pipeline::{
    self, Issue, OutputFormat, Progress, RunError, Stage, Tiler, UpscaleBackend,
};

const MAX_PRESET_BYTES: u64 = 4 * 1024 * 1024;

actions!(
    editor,
    [
        RunNow,
        CancelNow,
        OpenSource,
        OpenOutput,
        ShowInstructions,
        ShowCode,
        ShowPresets,
        ShowRun,
        ShowSettings,
        ToggleSelected,
        SelectPrevious,
        SelectNext,
        ToggleAll,
        ToggleLeft,
        ToggleRight,
        CycleLanguage,
        MoveNodeUp,
        MoveNodeDown
    ]
);

const SIDE_WIDTH: f32 = 260.;
const RIGHT_WIDTH: f32 = 380.;
const PREVIEW_SIDE: u32 = 1400;

/// The Tabler outline paths the reference editor embeds. Assets are in
/// `assets/icons`; paths are kept together so controls cannot silently drift
/// to a different glyph.
#[derive(Clone, Copy)]
enum Icon {
    ArrowDown,
    ArrowUp,
    Check,
    ChevronDown,
    ChevronLeft,
    ChevronRight,
    ChevronUp,
    ChevronsDown,
    ChevronsUp,
    Copy,
    Download,
    Drag,
    LayoutSidebar,
    LayoutSidebarRight,
    Menu,
    Pencil,
    Play,
    Plus,
    Refresh,
    Search,
    Stop,
    Swap,
    Trash,
    Upload,
    X,
}

impl Icon {
    fn path(self) -> &'static str {
        match self {
            Self::ArrowDown => "icons/arrow-down.svg",
            Self::ArrowUp => "icons/arrow-up.svg",
            Self::Check => "icons/check.svg",
            Self::ChevronDown => "icons/chevron-down.svg",
            Self::ChevronLeft => "icons/chevron-left.svg",
            Self::ChevronRight => "icons/chevron-right.svg",
            Self::ChevronUp => "icons/chevron-up.svg",
            Self::ChevronsDown => "icons/chevrons-down.svg",
            Self::ChevronsUp => "icons/chevrons-up.svg",
            Self::Copy => "icons/copy.svg",
            Self::Download => "icons/download.svg",
            Self::Drag => "icons/drag-drop.svg",
            Self::LayoutSidebar => "icons/layout-sidebar.svg",
            Self::LayoutSidebarRight => "icons/layout-sidebar-right.svg",
            Self::Menu => "icons/menu-2.svg",
            Self::Pencil => "icons/pencil.svg",
            Self::Play => "icons/play.svg",
            Self::Plus => "icons/plus.svg",
            Self::Refresh => "icons/refresh.svg",
            Self::Search => "icons/search.svg",
            Self::Stop => "icons/stop.svg",
            Self::Swap => "icons/swap.svg",
            Self::Trash => "icons/trash.svg",
            Self::Upload => "icons/upload.svg",
            Self::X => "icons/x.svg",
        }
    }
}

fn icon(name: Icon, size: f32) -> AnyElement {
    icon_with(name, size, theme::MUTED)
}

fn icon_with(name: Icon, size: f32, color: u32) -> AnyElement {
    svg()
        .path(name.path())
        .flex_shrink_0()
        .w(px(size))
        .h(px(size))
        .text_color(rgb(color))
        .into_any_element()
}

pub fn run() {
    let settings_path = settings::settings_path();
    let (settings, settings_error) = match settings::load_from(&settings_path) {
        Ok(settings) => (settings, None),
        Err(error) => {
            let error = settings_path.exists().then_some(error);
            (Settings::default(), error)
        }
    };
    let system_languages = i18n::system_languages();
    let locale = i18n::resolve(settings.language, &system_languages);
    let initial = std::env::args().nth(1).map(PathBuf::from);
    Application::new()
        .with_assets(crate::ui::Assets)
        .run(move |cx: &mut App| {
            cx.bind_keys([
                gpui::KeyBinding::new("ctrl-r", RunNow, Some("Editor")),
                gpui::KeyBinding::new("f5", RunNow, Some("Editor")),
                gpui::KeyBinding::new("escape", CancelNow, Some("Editor")),
                gpui::KeyBinding::new("ctrl-o", OpenSource, Some("Editor")),
                gpui::KeyBinding::new("ctrl-shift-s", OpenOutput, Some("Editor")),
                gpui::KeyBinding::new("ctrl-1", ShowInstructions, Some("Editor")),
                gpui::KeyBinding::new("ctrl-2", ShowCode, Some("Editor")),
                gpui::KeyBinding::new("ctrl-3", ShowPresets, Some("Editor")),
                gpui::KeyBinding::new("ctrl-4", ShowRun, Some("Editor")),
                gpui::KeyBinding::new("ctrl-5", ShowSettings, Some("Editor")),
                gpui::KeyBinding::new("ctrl-e", ToggleSelected, Some("Editor")),
                gpui::KeyBinding::new("ctrl-shift-e", ToggleAll, Some("Editor")),
                gpui::KeyBinding::new("alt-up", SelectPrevious, Some("Editor")),
                gpui::KeyBinding::new("alt-down", SelectNext, Some("Editor")),
                gpui::KeyBinding::new("ctrl-shift-l", ToggleLeft, Some("Editor")),
                gpui::KeyBinding::new("ctrl-shift-r", ToggleRight, Some("Editor")),
                gpui::KeyBinding::new("ctrl-shift-k", CycleLanguage, Some("Editor")),
                gpui::KeyBinding::new("ctrl-up", MoveNodeUp, Some("Editor")),
                gpui::KeyBinding::new("ctrl-down", MoveNodeDown, Some("Editor")),
            ]);
            let workspace = cx.new(|cx| {
                Workspace::new(
                    cx,
                    settings.clone(),
                    locale,
                    system_languages.clone(),
                    settings_error.clone(),
                    initial.clone(),
                )
            });
            let focus = workspace.read(cx).focus.clone();
            let bounds = Bounds::centered(None, size(px(1280.), px(800.)), cx);
            let window = cx
                .open_window(
                    WindowOptions {
                        window_bounds: Some(WindowBounds::Windowed(bounds)),
                        window_min_size: Some(size(px(940.), px(600.))),
                        ..Default::default()
                    },
                    |_, _| workspace.clone(),
                )
                .expect("open the main window");
            window
                .update(cx, |_, window, _| {
                    window.set_window_title("MangaScale");
                    window.focus(&focus);
                    super::apply_dark_titlebar(window);
                })
                .ok();
            cx.activate(true);
        });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PanelTab {
    Instructions,
    Code,
    Presets,
    Run,
    Settings,
    Plugins,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NumField {
    TileSize,
    TargetScale,
    LowInput,
    HighInput,
    Gamma,
    LowOutput,
    HighOutput,
    DiapasonWhite,
    DiapasonBlack,
    DotSizeAt(u8),
    AngleAt(u8),
    SsaaScale,
    Width,
    Height,
    Percent,
    SpreadSize,
    BlurN,
    WindowRadius,
    MinProminence,
    MinDistance,
    Percentage,
    NoiseA,
    NoiseB,
    NoiseAlpha,
    ThMin,
    ThMax,
    Seed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChoiceField {
    ReaderMode,
    Dtype,
    Tiler,
    CannyType,
    ScreentoneMode,
    DotTypeAt(u8),
    ResizeType,
    ResizeFilter,
    CvtType,
    NoiseMode,
    WriterFormat,
    PsdFit,
}

#[derive(Clone, PartialEq, Eq)]
enum Editing {
    Code,
    PresetName,
    Name(u64),
    Number(u64, NumField),
    Model(u64),
    ReaderPath(u64),
    WriterPath(u64),
    PsdSource(u64),
    AddSearch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagField {
    Recursive,
    Unarchive,
    AllowCpu,
    DisableAutoDot,
    CleanBefore,
    OwnModel,
    PsdDelete,
}

struct Running {
    stage: Stage,
    file: usize,
    total: usize,
    tiles_done: u32,
    tiles_total: u32,
    started: Instant,
    device: Option<String>,
    succeeded: usize,
    failed: usize,
    current: String,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Severity {
    Warning,
    Error,
}

#[derive(Clone, Debug)]
struct Diagnostic {
    node: Option<u64>,
    severity: Severity,
    text: String,
}

struct ResultView {
    path: PathBuf,
    width: u32,
    height: u32,
    elapsed: Duration,
    device: String,
    preview: Arc<gpui::RenderImage>,
}

enum JobEvent {
    Device(String),
    Stage(Stage),
    Tiles {
        done: u32,
        total: u32,
    },
    Start {
        index: usize,
        name: String,
    },
    FileDone {
        index: usize,
        name: String,
        output: PathBuf,
        width: u32,
        height: u32,
        preview: image::RgbImage,
    },
    FileFailed {
        name: String,
        detail: String,
    },
    Finished {
        elapsed: Duration,
        succeeded: usize,
        failed: usize,
    },
    Cancelled,
    Failed(String),
}

struct Job {
    events: Receiver<JobEvent>,
    cancel: Arc<AtomicBool>,
}

#[derive(Clone)]
struct DragCard {
    id: u64,
    label: SharedString,
    position: Point<gpui::Pixels>,
}

impl Render for DragCard {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .pl(self.position.x - px(80.))
            .pt(self.position.y - px(18.))
            .child(
                div()
                    .w(px(160.))
                    .h(px(36.))
                    .flex()
                    .items_center()
                    .px(px(10.))
                    .rounded(px(12.))
                    .bg(rgb(theme::SURFACE_STRONG))
                    .border_1()
                    .border_color(rgb(theme::PRIMARY))
                    .text_xs()
                    .shadow_md()
                    .child(self.label.clone()),
            )
    }
}

struct Workspace {
    settings: Settings,
    locale: Locale,
    system_languages: Vec<String>,
    focus: FocusHandle,
    editing: Option<Editing>,
    edit_buffer: String,
    nodes: Vec<EditorPipelineNode>,
    next_id: u64,
    selected: Option<u64>,
    preset: StockPreset,
    active_preset: String,
    preset_store: PresetStore,
    preset_name: String,
    source: Option<PathBuf>,
    source_file: Option<PathBuf>,
    output: Option<PathBuf>,
    models_dir: PathBuf,
    models: Vec<PathBuf>,
    runtime: inference::RuntimeStatus,
    panel: PanelTab,
    show_left: bool,
    show_right: bool,
    left_width: f32,
    right_width: f32,
    resizing: Option<(bool, f32, f32)>,
    drag_target: Option<u64>,
    swap_menu: Option<u64>,
    swap_filter: String,
    add_menu: bool,
    add_filter: String,
    open_choice: Option<(u64, ChoiceField)>,
    panel_more: bool,
    preset_menu: bool,
    language_menu: bool,
    running: Option<Running>,
    job: Option<Job>,
    poll_task: Option<Task<()>>,
    result: Option<ResultView>,
    source_preview: Option<(Arc<gpui::RenderImage>, u32, u32)>,
    preview_zoom: f32,
    preview_pan: (f32, f32),
    preview_drag: Option<(f32, f32, f32, f32)>,
    preview_before: bool,
    plugin_pending: bool,
    extracting: bool,
    unarchive_done: Option<PathBuf>,
    notice: Option<String>,
    settings_error: Option<String>,
    run_log: VecDeque<String>,
}

impl Workspace {
    fn new(
        cx: &mut Context<Self>,
        settings: Settings,
        locale: Locale,
        system_languages: Vec<String>,
        settings_error: Option<String>,
        initial: Option<PathBuf>,
    ) -> Self {
        let models_dir = crate::app::models_dir();
        let (source, initial_file) = match initial {
            Some(path) if path.is_file() => (path.parent().map(Path::to_path_buf), Some(path)),
            Some(path) if path.is_dir() => (Some(path), None),
            _ => (None, None),
        };
        let source =
            source.or_else(|| std::env::var_os("MANGASCALE_SOURCE_DIR").map(PathBuf::from));
        let output = std::env::var_os("MANGASCALE_OUTPUT_DIR").map(PathBuf::from);
        let (preset_store, preset_error) = match preset_store::load_from(&preset_store::path()) {
            Ok(store) => (store, None),
            Err(error) => (
                PresetStore::default(),
                preset_store::path()
                    .exists()
                    .then_some(format!("presets.json: {error}")),
            ),
        };
        let notice = preset_error;
        let mut nodes = StockPreset::Default.nodes();
        if let Some(path) = initial_file.as_ref() {
            for node in &mut nodes {
                if let EditorNode::Reader {
                    path: target,
                    folder,
                    ..
                } = &mut node.node
                {
                    *target = Some(path.clone());
                    *folder = false;
                }
            }
        }
        let selected = None;
        let mut workspace = Self {
            settings,
            locale,
            system_languages,
            focus: cx.focus_handle(),
            editing: None,
            edit_buffer: String::new(),
            nodes,
            next_id: 20,
            selected,
            preset: StockPreset::Default,
            active_preset: "default".to_string(),
            preset_store,
            preset_name: String::new(),
            source,
            source_file: initial_file,
            output,
            models_dir: models_dir.clone(),
            models: inference::scan_models(&models_dir),
            runtime: inference::runtime_status(),
            panel: PanelTab::Code,
            show_left: false,
            show_right: true,
            left_width: SIDE_WIDTH,
            right_width: RIGHT_WIDTH,
            resizing: None,
            drag_target: None,
            swap_menu: None,
            swap_filter: String::new(),
            add_menu: false,
            add_filter: String::new(),
            open_choice: None,
            panel_more: false,
            preset_menu: false,
            language_menu: false,
            running: None,
            job: None,
            poll_task: None,
            result: None,
            source_preview: None,
            preview_zoom: 1.0,
            preview_pan: (0.0, 0.0),
            preview_drag: None,
            preview_before: false,
            plugin_pending: false,
            extracting: false,
            unarchive_done: None,
            notice,
            run_log: VecDeque::new(),
            settings_error,
        };
        workspace.sync_paths();
        if let Some(file) = workspace.source_file.clone().or_else(|| {
            workspace.source.as_deref().and_then(|source| {
                collect_files(source, false)
                    .ok()
                    .and_then(|files| files.first().cloned())
            })
        }) {
            workspace.load_source_preview(&file);
        }
        workspace
    }

    fn strings(&self) -> &'static Strings {
        strings(self.locale)
    }

    fn t(&self) -> &'static Strings {
        self.strings()
    }

    fn sync_paths(&mut self) {
        let source = self.source_file.clone().or_else(|| self.source.clone());
        let output = self.output.clone();
        for node in &mut self.nodes {
            match &mut node.node {
                EditorNode::Reader { path, folder, .. } => {
                    *path = source.clone();
                    *folder = self.source_file.is_none();
                }
                EditorNode::Writer { path, folder, .. } => {
                    *path = output.clone();
                    *folder = true;
                }
                _ => {}
            }
        }
    }

    fn edit_value(
        &mut self,
        editing: Editing,
        value: String,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.editing = Some(editing);
        self.edit_buffer = value;
        window.focus(&self.focus);
        cx.notify();
    }

    fn begin_edit(&mut self, editing: Editing, window: &mut Window, cx: &mut Context<Self>) {
        if self.editing.as_ref() == Some(&editing) {
            window.focus(&self.focus);
            cx.notify();
            return;
        }
        self.finish_inline_edit(cx);
        if let Some(value) = self.value_for(&editing) {
            self.edit_value(editing, value, window, cx);
        }
    }

    fn value_for(&self, editing: &Editing) -> Option<String> {
        if matches!(editing, Editing::Code) {
            return Some(parity::config_json(&self.nodes));
        }
        let node = self.nodes.iter().find(|node| match editing {
            Editing::Name(id)
            | Editing::Number(id, _)
            | Editing::Model(id)
            | Editing::ReaderPath(id)
            | Editing::WriterPath(id)
            | Editing::PsdSource(id) => node.id == *id,
            Editing::Code | Editing::PresetName | Editing::AddSearch => false,
        })?;
        Some(match editing {
            Editing::Name(_) => node.name.clone().unwrap_or_default(),
            Editing::Number(_, field) => value_for_number(&node.node, *field)?,
            Editing::Model(_) => match &node.node {
                EditorNode::Upscale { model, .. } => model_name(model),
                _ => return None,
            },
            Editing::ReaderPath(_) => match &node.node {
                EditorNode::Reader { path, .. } => path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                _ => return None,
            },
            Editing::WriterPath(_) => match &node.node {
                EditorNode::Writer { path, .. } => path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                _ => return None,
            },
            Editing::PsdSource(_) => match &node.node {
                EditorNode::Writer { psd: Some(psd), .. } => psd.source_path.clone(),
                _ => return None,
            },
            Editing::Code | Editing::PresetName | Editing::AddSearch => return None,
        })
    }

    fn key_input(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        if self.editing.is_none() {
            return;
        }
        let code = matches!(self.editing.as_ref(), Some(Editing::Code));
        let add_search = matches!(self.editing.as_ref(), Some(Editing::AddSearch));
        match event.keystroke.key.as_str() {
            "v" if event.keystroke.modifiers.control => {
                if let Some(item) = cx.read_from_clipboard()
                    && let Some(text) = item.text()
                {
                    if matches!(self.editing.as_ref(), Some(Editing::Number(..))) {
                        if text
                            .chars()
                            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+'))
                        {
                            self.edit_buffer.push_str(&text);
                        }
                    } else {
                        self.edit_buffer.push_str(&text);
                    }
                    cx.notify();
                }
            }
            "enter" if add_search => self.add_first_match(cx),
            "enter" if !code => self.commit_edit(cx),
            "escape" => {
                self.editing = None;
                self.edit_buffer.clear();
                cx.notify();
            }
            "backspace" => {
                self.edit_buffer.pop();
                cx.notify();
            }
            "enter" if code => {
                self.edit_buffer.push('\n');
                cx.notify();
            }
            key => {
                if !event.keystroke.modifiers.control
                    && !event.keystroke.modifiers.alt
                    && let Some(text) = event
                        .keystroke
                        .key_char
                        .as_ref()
                        .or((key.len() == 1).then_some(&event.keystroke.key.to_string()))
                {
                    if matches!(self.editing.as_ref(), Some(Editing::Number(..))) {
                        if text
                            .chars()
                            .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+'))
                        {
                            self.edit_buffer.push_str(text);
                        }
                    } else {
                        self.edit_buffer.push_str(text);
                    }
                    cx.notify();
                }
            }
        }
    }

    fn finish_inline_edit(&mut self, cx: &mut Context<Self>) {
        if matches!(self.editing, Some(Editing::AddSearch) | None) {
            return;
        }
        self.commit_edit(cx);
    }

    fn commit_edit(&mut self, cx: &mut Context<Self>) {
        let Some(editing) = self.editing.take() else {
            return;
        };
        let text = std::mem::take(&mut self.edit_buffer);
        match editing {
            Editing::AddSearch => {
                self.add_filter = text;
                self.editing = None;
            }
            Editing::PresetName => {
                self.preset_name = text.trim().to_string();
            }
            Editing::Code => match parity::nodes_from_json(&text) {
                Ok(nodes) => {
                    self.nodes = nodes;
                    self.next_id = self.nodes.iter().map(|node| node.id).max().unwrap_or(0) + 1;
                    self.selected = None;
                    self.active_preset.clear();
                    self.adopt_imported_paths();
                    self.notice = Some(self.t().preset_imported.to_string());
                }
                Err(error) => {
                    self.notice = Some(format!("{}: {error}", self.t().preset_error));
                    self.editing = Some(Editing::Code);
                    self.edit_buffer = text;
                }
            },
            Editing::Name(id) => {
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
                    let trimmed = text.trim();
                    node.name = (!trimmed.is_empty()).then(|| trimmed.to_string());
                }
            }
            Editing::Number(id, field) => {
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
                    set_number(&mut node.node, field, &text);
                }
            }
            Editing::Model(id) => {
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Upscale { model, .. } = &mut node.node
                {
                    *model = ModelRef::Path(PathBuf::from(text.trim()));
                }
            }
            Editing::ReaderPath(id) => {
                let path = PathBuf::from(text.trim());
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Reader {
                        path: target,
                        folder,
                        ..
                    } = &mut node.node
                {
                    *target = Some(path.clone());
                    *folder = path.is_dir();
                }
                self.unarchive_done = None;
                if path.is_file() {
                    self.source = path.parent().map(Path::to_path_buf);
                    self.source_file = Some(path.clone());
                    self.load_source_preview(&path);
                } else if path.is_dir() {
                    self.source = Some(path.clone());
                    self.source_file = None;
                    if let Ok(files) = collect_files(&path, false)
                        && let Some(first) = files.first()
                    {
                        let first = first.clone();
                        self.load_source_preview(&first);
                    }
                }
            }
            Editing::WriterPath(id) => {
                let path = PathBuf::from(text.trim());
                let mut folder = true;
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Writer {
                        path: target,
                        folder: is_folder,
                        ..
                    } = &mut node.node
                {
                    *target = Some(path.clone());
                    folder = *is_folder;
                }
                self.output = if folder || path.is_dir() {
                    Some(path)
                } else {
                    path.parent().map(Path::to_path_buf)
                };
            }
            Editing::PsdSource(id) => {
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Writer { psd: Some(psd), .. } = &mut node.node
                {
                    psd.source_path = text.trim().to_string();
                }
            }
        }
        cx.notify();
    }

    fn selected_node(&self) -> Option<&EditorPipelineNode> {
        let selected = self.selected?;
        self.nodes.iter().find(|node| node.id == selected)
    }

    fn select(&mut self, id: u64, cx: &mut Context<Self>) {
        self.finish_inline_edit(cx);
        self.selected = Some(id);
        cx.notify();
    }

    fn load_preset(&mut self, preset: StockPreset, cx: &mut Context<Self>) {
        if self.running.is_some() {
            self.notice = Some(match self.locale {
                Locale::En => "Stop the current run first.".to_string(),
                Locale::Ru => "Сначала остановите текущий запуск.".to_string(),
            });
            cx.notify();
            return;
        }
        self.preset = preset;
        self.active_preset = preset.id().to_string();
        self.nodes = preset.nodes();
        for node in &mut self.nodes {
            node.collapsed = true;
        }
        self.next_id = 20;
        self.selected = None;
        self.sync_paths();
        self.add_menu = false;
        self.result = None;
        self.notice = None;
        cx.notify();
    }

    fn add_first_match(&mut self, cx: &mut Context<Self>) {
        let query = self.edit_buffer.trim().to_lowercase();
        let entries = [
            (self.t().add_reader, reader_node()),
            (self.t().add_upscale, upscale_node()),
            (self.t().add_sharp, sharp_node()),
            (self.t().add_screentone, screentone_node()),
            (self.t().add_resize, default_resize_node()),
            (self.t().add_level, level_node()),
            (self.t().add_cvt, cvt_node()),
            (self.t().add_hyst, hyst_node()),
            (self.t().add_noise, noise_node()),
            (self.t().add_writer, writer_node()),
        ];
        if let Some((_, node)) = entries
            .into_iter()
            .find(|(label, _)| query.is_empty() || label.to_lowercase().contains(&query))
        {
            self.editing = None;
            self.add_filter.clear();
            self.add_node(node, cx);
        } else {
            self.editing = None;
            self.add_filter = query;
            cx.notify();
        }
    }

    fn add_node(&mut self, node: EditorNode, cx: &mut Context<Self>) {
        let id = self.next_id;
        self.next_id += 1;
        let mut item = EditorPipelineNode::new(id, node);
        item.collapsed = true;
        let position = self
            .nodes
            .iter()
            .position(|node| matches!(node.node, EditorNode::Writer { .. }))
            .unwrap_or(self.nodes.len());
        self.nodes.insert(position, item);
        self.selected = Some(id);
        self.add_menu = false;
        cx.notify();
    }

    fn move_node(&mut self, id: u64, delta: isize, cx: &mut Context<Self>) {
        let Some(index) = self.nodes.iter().position(|node| node.id == id) else {
            return;
        };
        let target = (index as isize + delta).clamp(0, self.nodes.len() as isize - 1) as usize;
        if target == index {
            return;
        }
        let item = self.nodes.remove(index);
        self.nodes.insert(target, item);
        cx.notify();
    }

    fn drop_card(&mut self, id: u64, target_index: usize, cx: &mut Context<Self>) {
        let Some(from) = self.nodes.iter().position(|node| node.id == id) else {
            return;
        };
        if self
            .nodes
            .get(target_index)
            .is_some_and(|node| node.id == id)
        {
            self.drag_target = None;
            cx.notify();
            return;
        }
        let item = self.nodes.remove(from);
        let target = if from < target_index {
            target_index.saturating_sub(1)
        } else {
            target_index
        }
        .min(self.nodes.len());
        self.nodes.insert(target, item);
        self.selected = Some(id);
        self.drag_target = None;
        cx.notify();
    }

    fn swap_node(&mut self, id: u64, kind: &str, cx: &mut Context<Self>) {
        let fresh = match kind {
            "folder_reader" => reader_node(),
            "upscale" => upscale_node(),
            "sharp" => sharp_node(),
            "screentone" => screentone_node(),
            "resize" => default_resize_node(),
            "level" => level_node(),
            "cvt_color" => cvt_node(),
            "hyst_norm" => hyst_node(),
            "noise" => noise_node(),
            "folder_writer" => writer_node(),
            _ => return,
        };
        if let Some(item) = self.nodes.iter_mut().find(|item| item.id == id) {
            item.node = fresh;
        }
        self.swap_menu = None;
        cx.notify();
    }

    fn remove_node(&mut self, id: u64, cx: &mut Context<Self>) {
        if self.nodes.len() <= 1 {
            return;
        }
        if let Some(index) = self.nodes.iter().position(|node| node.id == id) {
            self.nodes.remove(index);
            self.selected = self.nodes.get(index.saturating_sub(1)).map(|node| node.id);
        }
        cx.notify();
    }

    fn toggle_flag(&mut self, id: u64, flag: FlagField, cx: &mut Context<Self>) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            match (&mut node.node, flag) {
                (EditorNode::Reader { recursive, .. }, FlagField::Recursive) => {
                    *recursive = !*recursive
                }
                (EditorNode::Reader { unarchive, .. }, FlagField::Unarchive) => {
                    *unarchive = !*unarchive
                }
                (
                    EditorNode::Upscale {
                        allow_cpu_upscale, ..
                    },
                    FlagField::AllowCpu,
                ) => *allow_cpu_upscale = !*allow_cpu_upscale,
                (
                    EditorNode::Screentone {
                        disable_auto_dot, ..
                    },
                    FlagField::DisableAutoDot,
                ) => *disable_auto_dot = !*disable_auto_dot,
                (EditorNode::Writer { clean_before, .. }, FlagField::CleanBefore) => {
                    *clean_before = !*clean_before
                }
                (EditorNode::Upscale { model, .. }, FlagField::OwnModel) => {
                    *model = match model {
                        ModelRef::Named(name) => ModelRef::Path(PathBuf::from(name.clone())),
                        ModelRef::Path(path) => {
                            let name = path
                                .file_stem()
                                .map(|stem| stem.to_string_lossy().into_owned())
                                .unwrap_or_default();
                            ModelRef::Named(name)
                        }
                    };
                }
                (EditorNode::Writer { psd: Some(psd), .. }, FlagField::PsdDelete) => {
                    psd.delete_originals = !psd.delete_originals;
                }
                _ => {}
            }
        }
        cx.notify();
    }

    fn cycle_choice(&mut self, id: u64, field: ChoiceField, cx: &mut Context<Self>) {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            match (&mut node.node, field) {
                (EditorNode::Reader { mode, .. }, ChoiceField::ReaderMode) => {
                    *mode = cycle(mode, &["gray", "rgb", "dynamic"]).to_string()
                }
                (EditorNode::Upscale { dtype, .. }, ChoiceField::Dtype) => {
                    *dtype = cycle(dtype, &["F32"]).to_string()
                }
                (EditorNode::Upscale { tiler, .. }, ChoiceField::Tiler) => {
                    *tiler = if *tiler == Tiler::Exact {
                        Tiler::Max
                    } else {
                        Tiler::Exact
                    }
                }
                (EditorNode::Sharp { canny_type, .. }, ChoiceField::CannyType) => {
                    *canny_type = cycle(canny_type, &["normal", "invert", "unsharp"]).to_string()
                }
                (
                    EditorNode::Screentone {
                        mode,
                        dot_size,
                        angle,
                        dot_type,
                        ..
                    },
                    ChoiceField::ScreentoneMode,
                ) => {
                    *mode = cycle(mode, &["gray", "rgb", "hsv", "cmyk"]).to_string();
                    resize_screentone_channels(dot_size, angle, dot_type, mode);
                }
                (EditorNode::Screentone { dot_type, .. }, ChoiceField::DotTypeAt(index)) => {
                    let index = index as usize;
                    if dot_type.len() <= index {
                        dot_type.resize(index + 1, "circle".to_string());
                    }
                    let current = dot_type.get(index).map(String::as_str).unwrap_or("circle");
                    dot_type[index] =
                        cycle(current, &["circle", "cross", "ellipse", "line", "invline"])
                            .to_string();
                }
                (
                    EditorNode::Resize {
                        resize_type,
                        width,
                        height,
                        percent,
                        ..
                    },
                    ChoiceField::ResizeType,
                ) => {
                    let next =
                        cycle(resize_type, &["width", "height", "percent", "absolute"]).to_string();
                    *resize_type = next.clone();
                    match next.as_str() {
                        "width" => {
                            if width.is_none() {
                                *width = Some(2000);
                            }
                            *height = None;
                            *percent = None;
                        }
                        "height" => {
                            if height.is_none() {
                                *height = Some(2000);
                            }
                            *width = None;
                            *percent = None;
                        }
                        "percent" => {
                            if percent.is_none() {
                                *percent = Some(1.0);
                            }
                            *width = None;
                            *height = None;
                        }
                        _ => {
                            if width.is_none() {
                                *width = Some(2000);
                            }
                            if height.is_none() {
                                *height = Some(2000);
                            }
                            *percent = None;
                        }
                    }
                }
                (EditorNode::Resize { filter, .. }, ChoiceField::ResizeFilter) => {
                    *filter = cycle_filter(*filter)
                }
                (EditorNode::CvtColor { cvt_type }, ChoiceField::CvtType) => {
                    *cvt_type = cycle_cvt(*cvt_type)
                }
                (EditorNode::Noise { mode, .. }, ChoiceField::NoiseMode) => {
                    *mode = cycle(mode, &["rgb", "gray", "chrome"]).to_string()
                }
                (EditorNode::Writer { format, .. }, ChoiceField::WriterFormat) => {
                    *format = if *format == OutputFormat::Png {
                        OutputFormat::Jpeg
                    } else {
                        OutputFormat::Png
                    }
                }
                (EditorNode::Writer { psd, .. }, ChoiceField::PsdFit) => {
                    let psd = psd.get_or_insert_with(Default::default);
                    psd.fit = match psd.fit {
                        parity::PsdFit::Original => parity::PsdFit::Fit,
                        parity::PsdFit::Fit => parity::PsdFit::Cover,
                        parity::PsdFit::Cover => parity::PsdFit::Stretch,
                        parity::PsdFit::Stretch => parity::PsdFit::Original,
                    };
                }
                _ => {}
            }
        }
        cx.notify();
    }

    fn adjust_number(&mut self, id: u64, field: NumField, delta: i32, cx: &mut Context<Self>) {
        self.finish_inline_edit(cx);
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            let step = |v: &mut f32, amount: f32| {
                *v = (*v + amount).max(0.0);
            };
            match (&mut node.node, field) {
                (
                    EditorNode::Upscale {
                        exact_tiler_size, ..
                    },
                    NumField::TileSize,
                ) => {
                    *exact_tiler_size =
                        (*exact_tiler_size as i32 + delta * 128).clamp(0, 8192) as u32
                }
                (EditorNode::Upscale { target_scale, .. }, NumField::TargetScale) => {
                    let current = target_scale.unwrap_or(0.0);
                    *target_scale = Some((current + delta as f32 * 0.5).clamp(0.0, 8.0));
                }
                (EditorNode::Sharp { low_input, .. }, NumField::LowInput) => {
                    step(low_input, delta as f32)
                }
                (EditorNode::Sharp { high_input, .. }, NumField::HighInput) => {
                    step(high_input, delta as f32)
                }
                (EditorNode::Sharp { gamma, .. }, NumField::Gamma) => {
                    step(gamma, delta as f32 * 0.1)
                }
                (EditorNode::Sharp { diapason_white, .. }, NumField::DiapasonWhite) => {
                    step(diapason_white, delta as f32)
                }
                (EditorNode::Sharp { diapason_black, .. }, NumField::DiapasonBlack) => {
                    *diapason_black = (*diapason_black + delta as f32).max(-1.0)
                }
                (EditorNode::Screentone { dot_size, .. }, NumField::DotSizeAt(index)) => {
                    let index = index as usize;
                    if dot_size.len() <= index {
                        dot_size.resize(index + 1, 8);
                    }
                    dot_size[index] = (dot_size[index] as i32 + delta).clamp(1, 128) as u32;
                }
                (EditorNode::Screentone { angle, .. }, NumField::AngleAt(index)) => {
                    let index = index as usize;
                    if angle.len() <= index {
                        angle.resize(index + 1, 45.0);
                    }
                    angle[index] = (angle[index] + delta as f32).clamp(0.0, 180.0);
                }
                (EditorNode::Screentone { ssaa_scale, .. }, NumField::SsaaScale) => {
                    *ssaa_scale = Some((ssaa_scale.unwrap_or(1.0) + delta as f32).clamp(1.0, 16.0));
                }
                (EditorNode::Resize { width, .. }, NumField::Width) => {
                    let v = width.unwrap_or(1000) as i32 + delta * 128;
                    *width = Some(v.clamp(0, 8192) as u32);
                }
                (EditorNode::Resize { height, .. }, NumField::Height) => {
                    let v = height.unwrap_or(1000) as i32 + delta * 128;
                    *height = Some(v.clamp(0, 8192) as u32);
                }
                (EditorNode::Resize { percent, .. }, NumField::Percent) => {
                    let v = percent.unwrap_or(1.0) + delta as f32;
                    *percent = Some(v.clamp(0.0, 100.0));
                }
                (EditorNode::Resize { spread_size, .. }, NumField::SpreadSize) => {
                    *spread_size = (*spread_size as i32 + delta).clamp(0, 8192) as u32
                }
                (EditorNode::Level { low_input, .. }, NumField::LowInput) => {
                    *low_input = (*low_input + delta as f32).clamp(0.0, 255.0)
                }
                (EditorNode::Level { high_input, .. }, NumField::HighInput) => {
                    *high_input = (*high_input + delta as f32).clamp(0.0, 255.0)
                }
                (EditorNode::Level { low_output, .. }, NumField::LowOutput) => {
                    *low_output = (*low_output + delta as f32).clamp(0.0, 255.0)
                }
                (EditorNode::Level { high_output, .. }, NumField::HighOutput) => {
                    *high_output = (*high_output + delta as f32).clamp(0.0, 255.0)
                }
                (EditorNode::Level { gamma, .. }, NumField::Gamma) => {
                    *gamma = (*gamma + delta as f32 * 0.1).clamp(0.1, 10.0)
                }
                (EditorNode::HystNorm { blur_n, .. }, NumField::BlurN) => {
                    *blur_n = (*blur_n as i32 + delta).clamp(1, 32) as u32
                }
                (EditorNode::HystNorm { window_radius, .. }, NumField::WindowRadius) => {
                    *window_radius = (*window_radius as i32 + delta).clamp(1, 64) as u32
                }
                (EditorNode::HystNorm { min_prominence, .. }, NumField::MinProminence) => {
                    *min_prominence = (*min_prominence + delta as f32 * 0.1).clamp(0.0, 10.0)
                }
                (EditorNode::HystNorm { min_distance, .. }, NumField::MinDistance) => {
                    *min_distance = (*min_distance as i32 + delta).clamp(1, 64) as u32
                }
                (EditorNode::HystNorm { percentage, .. }, NumField::Percentage) => {
                    *percentage = (*percentage + delta as f32 * 0.01).clamp(0.01, 1.0)
                }
                (EditorNode::Noise { a, .. }, NumField::NoiseA) => {
                    *a = (*a + delta as f32 * 0.01).clamp(0.01, 10.0)
                }
                (EditorNode::Noise { b, .. }, NumField::NoiseB) => {
                    *b = (*b + delta as f32 * 0.01).clamp(0.01, 10.0)
                }
                (EditorNode::Noise { alpha, .. }, NumField::NoiseAlpha) => {
                    *alpha = (*alpha + delta as f32 * 0.01).clamp(0.0, 1.0)
                }
                (EditorNode::Noise { th_min, .. }, NumField::ThMin) => {
                    *th_min = (*th_min as i32 + delta).clamp(0, 255) as u8
                }
                (EditorNode::Noise { th_max, .. }, NumField::ThMax) => {
                    *th_max = (*th_max as i32 + delta).clamp(0, 255) as u8
                }
                (EditorNode::Noise { seed, .. }, NumField::Seed) => {
                    *seed = Some(seed.unwrap_or(0).wrapping_add_signed(delta as i64));
                }
                _ => {}
            }
        }
        cx.notify();
    }

    fn choose_source(&mut self, cx: &mut Context<Self>) {
        if let Some(path) = super::pick_folder_dialog(self.t().pick_folder) {
            self.unarchive_done = None;
            self.source = Some(path);
            self.source_file = None;
            self.unarchive_done = None;
            self.sync_paths();
            self.result = None;
            self.source_preview = None;
            if let Ok(files) =
                collect_files(self.source.as_deref().unwrap_or(Path::new(".")), false)
                && let Some(first) = files.first()
            {
                self.load_source_preview(first);
            }
            cx.notify();
        }
    }

    fn load_source_preview(&mut self, path: &Path) {
        if let Ok(image) = image::open(path) {
            let image = image.to_rgb8();
            let preview = crate::app::downscale(&image, PREVIEW_SIDE);
            self.source_preview = Some((render_image(&preview), image.width(), image.height()));
        }
    }

    fn choose_model(&mut self, id: u64, cx: &mut Context<Self>) {
        if let Some(path) = super::pick_model_file(self.t().pick_model) {
            if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                && let EditorNode::Upscale { model, .. } = &mut node.node
            {
                *model = ModelRef::Path(path);
            }
            cx.notify();
        }
    }

    fn choose_psd_source(&mut self, id: u64, cx: &mut Context<Self>) {
        if let Some(path) = super::pick_folder_dialog(self.t().field_psd_source) {
            if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                && let EditorNode::Writer { psd: Some(psd), .. } = &mut node.node
            {
                psd.source_path = path.display().to_string();
            }
            cx.notify();
        }
    }

    fn choose_output(&mut self, cx: &mut Context<Self>) {
        if let Some(path) = super::pick_folder_dialog(self.t().pick_output) {
            self.output = Some(path);
            self.sync_paths();
            cx.notify();
        }
    }

    fn adopt_imported_paths(&mut self) {
        if let Some(path) = self
            .nodes
            .iter()
            .filter(|node| node.enabled)
            .find_map(|node| match &node.node {
                EditorNode::Reader { path, .. } => path.clone(),
                _ => None,
            })
            .or_else(|| {
                self.nodes.iter().find_map(|node| match &node.node {
                    EditorNode::Reader { path, .. } => path.clone(),
                    _ => None,
                })
            })
        {
            if path.is_file() {
                self.source = path.parent().map(Path::to_path_buf);
                self.source_file = Some(path);
            } else {
                self.source = Some(path);
                self.source_file = None;
            }
        }
        if let Some((path, folder)) = self
            .nodes
            .iter()
            .filter(|node| node.enabled)
            .find_map(|node| match &node.node {
                EditorNode::Writer { path, folder, .. } => path.clone().map(|path| (path, *folder)),
                _ => None,
            })
            .or_else(|| {
                self.nodes.iter().find_map(|node| match &node.node {
                    EditorNode::Writer { path, folder, .. } => {
                        path.clone().map(|path| (path, *folder))
                    }
                    _ => None,
                })
            })
        {
            self.output = if folder || path.is_dir() {
                Some(path)
            } else {
                path.parent().map(Path::to_path_buf)
            };
        }
    }

    fn diagnostics(&self) -> Vec<Diagnostic> {
        let strings = i18n::diagnostic_strings(self.locale);
        let mut found = Vec::new();
        if self.nodes.is_empty() {
            found.push(Diagnostic {
                node: None,
                severity: Severity::Error,
                text: strings.empty.to_string(),
            });
            return found;
        }
        let active: Vec<_> = self.nodes.iter().filter(|node| node.enabled).collect();
        if active.is_empty() {
            found.push(Diagnostic {
                node: None,
                severity: Severity::Error,
                text: strings.none_enabled.to_string(),
            });
            return found;
        }
        if !active
            .iter()
            .any(|node| matches!(node.node, EditorNode::Reader { .. }))
        {
            found.push(Diagnostic {
                node: None,
                severity: Severity::Warning,
                text: strings.no_reader.to_string(),
            });
        }
        if !active
            .iter()
            .any(|node| matches!(node.node, EditorNode::Writer { .. }))
        {
            found.push(Diagnostic {
                node: None,
                severity: Severity::Warning,
                text: strings.no_writer.to_string(),
            });
        }
        let readers = active
            .iter()
            .filter(|node| matches!(node.node, EditorNode::Reader { .. }))
            .count();
        if readers > 1 {
            for node in active
                .iter()
                .filter(|node| matches!(node.node, EditorNode::Reader { .. }))
                .skip(1)
            {
                found.push(Diagnostic {
                    node: Some(node.id),
                    severity: Severity::Error,
                    text: strings.one_reader.to_string(),
                });
            }
        }
        let writers = active
            .iter()
            .filter(|node| matches!(node.node, EditorNode::Writer { .. }))
            .count();
        if writers > 1 {
            for node in active
                .iter()
                .filter(|node| matches!(node.node, EditorNode::Writer { .. }))
                .skip(1)
            {
                found.push(Diagnostic {
                    node: Some(node.id),
                    severity: Severity::Error,
                    text: strings.one_writer.to_string(),
                });
            }
        }
        let mut first_model: Option<&ModelRef> = None;
        for node in &self.nodes {
            let id = node.id;
            let mut push = |severity: Severity, text: String| {
                found.push(Diagnostic {
                    node: Some(id),
                    severity,
                    text,
                });
            };
            match &node.node {
                EditorNode::Reader {
                    path, mode, folder, ..
                } => {
                    if path.is_none() && self.source.is_some() {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "path", strings.missing_path),
                        );
                    }
                    if *folder && !matches!(mode.as_str(), "gray" | "rgb" | "dynamic") {
                        push(
                            Severity::Error,
                            i18n::diag_field(
                                self.locale,
                                "mode",
                                &i18n::diag_between(self.locale, "mode", "gray", "dynamic"),
                            ),
                        );
                    }
                }
                EditorNode::Upscale {
                    model,
                    dtype,
                    tiler,
                    exact_tiler_size,
                    target_scale,
                    ..
                } => {
                    let name = model_name(model);
                    if name.trim().is_empty() {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "model", strings.missing_path),
                        );
                    } else if resolve_model(model, &self.models_dir).is_none() {
                        push(
                            Severity::Error,
                            i18n::diag_field(
                                self.locale,
                                "model",
                                &format!("{}: {name}", strings.missing_model),
                            ),
                        );
                    }
                    if node.enabled
                        && let Some(first) = first_model
                        && first != model
                    {
                        push(Severity::Error, strings.same_model.to_string());
                    }
                    if node.enabled && first_model.is_none() {
                        first_model = Some(model);
                    }
                    if !matches!(dtype.as_str(), "F32" | "F16" | "BF16") {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "dtype", strings.unsupported_precision),
                        );
                    } else if dtype != "F32" {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "dtype", strings.unsupported_precision),
                        );
                    }
                    if *tiler == Tiler::Exact && *exact_tiler_size == 0 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "exact_tiler_size", "1", "∞"),
                        );
                    }
                    if target_scale.is_some_and(|scale| scale <= 0.0) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "target_scale", "0", "∞"),
                        );
                    }
                }
                EditorNode::Sharp {
                    low_input,
                    high_input,
                    gamma,
                    diapason_white,
                    diapason_black,
                    canny_type,
                    ..
                } => {
                    for (field, value, min, max) in [
                        ("low_input", *low_input, 0.0, 255.0),
                        ("high_input", *high_input, 0.0, 255.0),
                        ("gamma", *gamma, 0.0, 10.0),
                        ("diapason_white", *diapason_white, -1.0, 255.0),
                        ("diapason_black", *diapason_black, -1.0, 255.0),
                    ] {
                        if !(min..=max).contains(&value) {
                            push(
                                Severity::Error,
                                i18n::diag_between(
                                    self.locale,
                                    field,
                                    &min.to_string(),
                                    &max.to_string(),
                                ),
                            );
                        }
                    }
                    if !matches!(
                        canny_type.as_str(),
                        "unsharp" | "canny" | "none" | "disabled"
                    ) {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "canny_type", strings.invalid),
                        );
                    }
                }
                EditorNode::Screentone {
                    mode,
                    dot_size,
                    angle,
                    dot_type,
                    ssaa_scale,
                    ..
                } => {
                    if mode != "gray" {
                        push(
                            Severity::Error,
                            i18n::diag_field(
                                self.locale,
                                "halftone_mode",
                                strings.unsupported_screentone,
                            ),
                        );
                    }
                    if dot_size.is_empty() || dot_size.iter().any(|size| *size == 0) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "dot_size", "1", "∞"),
                        );
                    }
                    if dot_size.len() != angle.len() || dot_size.len() != dot_type.len() {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "dot_type", strings.invalid),
                        );
                    }
                    if dot_type.iter().any(|kind| {
                        !matches!(kind.as_str(), "circle" | "square" | "diamond" | "cross")
                    }) {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "dot_type", strings.invalid),
                        );
                    }
                    if ssaa_scale.is_some_and(|scale| scale <= 0.0) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "ssaa_scale", "0", "∞"),
                        );
                    }
                }
                EditorNode::Resize {
                    resize_type,
                    width,
                    height,
                    percent,
                    spread_size,
                    ..
                } => {
                    let valid = match resize_type.as_str() {
                        "width" => width.is_some_and(|value| value > 0),
                        "height" => height.is_some_and(|value| value > 0),
                        "percent" => percent.is_some_and(|value| value > 0.0),
                        "absolute" => {
                            width.is_some_and(|value| value > 0)
                                && height.is_some_and(|value| value > 0)
                        }
                        _ => false,
                    };
                    if !valid {
                        let field = match resize_type.as_str() {
                            "height" => "height",
                            "percent" => "percent",
                            "absolute" => "width, height",
                            _ => "width",
                        };
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, field, strings.invalid),
                        );
                    }
                    if *spread_size == 0 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "spread_size", "1", "∞"),
                        );
                    }
                }
                EditorNode::Level {
                    low_input,
                    high_input,
                    low_output,
                    high_output,
                    gamma,
                } => {
                    for (field, value) in [
                        ("low_input", *low_input),
                        ("high_input", *high_input),
                        ("low_output", *low_output),
                        ("high_output", *high_output),
                    ] {
                        if !(0.0..=255.0).contains(&value) {
                            push(
                                Severity::Error,
                                i18n::diag_between(self.locale, field, "0", "255"),
                            );
                        }
                    }
                    if !(0.0..=10.0).contains(gamma) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "gamma", "0", "10"),
                        );
                    }
                }
                EditorNode::HystNorm {
                    blur_n,
                    window_radius,
                    min_prominence,
                    min_distance,
                    percentage,
                } => {
                    if *blur_n > 1024 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "blur_n", "0", "1024"),
                        );
                    }
                    if !(1..=255).contains(window_radius) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "window_radius", "1", "255"),
                        );
                    }
                    if *min_prominence < 0.0 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "min_prominence", "0", "∞"),
                        );
                    }
                    if !(1..=255).contains(min_distance) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "min_distance", "1", "255"),
                        );
                    }
                    if *percentage < 0.0 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "percentage", "0", "∞"),
                        );
                    }
                }
                EditorNode::Noise {
                    a,
                    b,
                    alpha,
                    mode,
                    th_min,
                    th_max,
                    ..
                } => {
                    if *a < 0.01 || *b < 0.01 {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "a, b", "0.01", "∞"),
                        );
                    }
                    if !(0.0..=1.0).contains(alpha) {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "alpha", "0", "1"),
                        );
                    }
                    if !matches!(mode.as_str(), "gray" | "rgb" | "chrome") {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "noise_mode", strings.invalid),
                        );
                    }
                    if th_min > th_max {
                        push(
                            Severity::Error,
                            i18n::diag_between(self.locale, "th_min", "0", &th_max.to_string()),
                        );
                    }
                }
                EditorNode::Writer { path, psd, .. } => {
                    if path.is_none() && self.output.is_some() {
                        push(
                            Severity::Error,
                            i18n::diag_field(self.locale, "path", strings.missing_path),
                        );
                    }
                    if psd.as_ref().is_some_and(|psd| psd.enabled) {
                        push(
                            Severity::Error,
                            i18n::diag_field(
                                self.locale,
                                "postprocess.psd",
                                strings.psd_unsupported,
                            ),
                        );
                    }
                }
                EditorNode::CvtColor { .. } => {}
            }
        }
        found.sort_by_key(|diagnostic| (diagnostic.severity, diagnostic.node));
        found
    }

    fn preflight(&self) -> Option<String> {
        if self.source.is_none() {
            return Some(self.t().run_no_source.to_string());
        }
        if self.output.is_none() {
            return Some(self.t().run_no_output.to_string());
        }
        if let (Some(source), Some(output)) = (&self.source, &self.output) {
            let same = source == output
                || std::fs::canonicalize(source)
                    .ok()
                    .zip(std::fs::canonicalize(output).ok())
                    .is_some_and(|(source, output)| source == output);
            if same {
                return Some(match self.locale {
                    Locale::En => "Source and output folders must differ.".to_string(),
                    Locale::Ru => "Папки источников и вывода должны различаться.".to_string(),
                });
            }
            let source_abs = std::fs::canonicalize(source)
                .unwrap_or_else(|_| std::path::absolute(source).unwrap_or_else(|_| source.clone()));
            let output_abs = std::fs::canonicalize(output)
                .unwrap_or_else(|_| std::path::absolute(output).unwrap_or_else(|_| output.clone()));
            if output_abs.starts_with(&source_abs) {
                return Some(match self.locale {
                    Locale::En => {
                        "The output folder must not be inside the source folder.".to_string()
                    }
                    Locale::Ru => {
                        "Папка вывода не должна находиться внутри папки источника.".to_string()
                    }
                });
            }
        }
        let model = self
            .nodes
            .iter()
            .filter(|node| node.enabled)
            .find_map(|node| match &node.node {
                EditorNode::Upscale { model, .. } => Some(model.clone()),
                _ => None,
            });
        if let Some(model) = model
            && resolve_model(&model, &self.models_dir).is_none()
        {
            return Some(format!("{}: {}", self.t().run_no_model, model_name(&model)));
        }
        let enabled: Vec<&EditorPipelineNode> =
            self.nodes.iter().filter(|node| node.enabled).collect();
        if enabled
            .iter()
            .filter(|node| matches!(node.node, EditorNode::Reader { .. }))
            .count()
            != 1
        {
            return Some(match self.locale {
                Locale::En => "Exactly one enabled reader is required.".to_string(),
                Locale::Ru => "Нужен ровно один включенный узел чтения.".to_string(),
            });
        }
        if enabled
            .iter()
            .filter(|node| matches!(node.node, EditorNode::Writer { .. }))
            .count()
            != 1
        {
            return Some(match self.locale {
                Locale::En => "Exactly one enabled writer is required.".to_string(),
                Locale::Ru => "Нужен ровно один включенный узел записи.".to_string(),
            });
        }
        let upscales: Vec<&EditorPipelineNode> = enabled
            .iter()
            .copied()
            .filter(|node| matches!(node.node, EditorNode::Upscale { .. }))
            .collect();
        if let Some(first) = upscales.first()
            && let EditorNode::Upscale { model, .. } = &first.node
            && upscales.iter().any(|node| {
                matches!(&node.node, EditorNode::Upscale { model: other, .. } if other != model)
            })
        {
            return Some(match self.locale {
                Locale::En => "Upscale nodes in one run must use the same model.".to_string(),
                Locale::Ru => "Узлы увеличения в одном запуске должны использовать одну модель."
                    .to_string(),
            });
        }
        for node in &enabled {
            match &node.node {
                EditorNode::Reader {
                    unarchive: true, ..
                } => {
                    let archive = archive_path(self.source.as_deref().unwrap_or(Path::new(".")));
                    if !archive.is_file() {
                        return Some(match self.locale {
                            Locale::En => {
                                format!("The reader expects an archive at {}.", archive.display())
                            }
                            Locale::Ru => {
                                format!("Узел чтения ожидает архив {}.", archive.display())
                            }
                        });
                    }
                }
                EditorNode::Upscale { dtype, .. } if dtype != "F32" => {
                    return Some(format!(
                        "{}: {dtype}",
                        match self.locale {
                            Locale::En => "Unsupported precision",
                            Locale::Ru => "Неподдерживаемая точность",
                        }
                    ));
                }
                EditorNode::Screentone { mode, .. } if mode != "gray" => {
                    return Some(match self.locale {
                        Locale::En => {
                            "Only grayscale screentone is implemented in this build.".to_string()
                        }
                        Locale::Ru => "В этой сборке реализован только серый скринтон.".to_string(),
                    });
                }
                EditorNode::Writer { psd: Some(psd), .. } if psd.enabled => {
                    return Some(match self.locale {
                        Locale::En => {
                            "PSD composition is not implemented in this build.".to_string()
                        }
                        Locale::Ru => "Композиция PSD не реализована в этой сборке.".to_string(),
                    });
                }
                _ => {}
            }
        }
        None
    }

    fn start_run(&mut self, cx: &mut Context<Self>) {
        if self.running.is_some() || self.plugin_pending || self.extracting {
            return;
        }
        let Some(source) = self.source.clone() else {
            self.notice = Some(self.t().run_no_source.to_string());
            cx.notify();
            return;
        };
        let Some(output) = self.output.clone() else {
            self.notice = Some(self.t().run_no_output.to_string());
            cx.notify();
            return;
        };
        if let Some(issue) = self.preflight() {
            self.notice = Some(issue);
            self.panel = PanelTab::Run;
            cx.notify();
            return;
        }
        let diagnostics = self.diagnostics();
        let errors = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.severity == Severity::Error)
            .count();
        if errors > 0 {
            self.notice = Some(match self.locale {
                Locale::En => format!("The run was refused: {errors} config errors."),
                Locale::Ru => format!("Запуск отклонён: ошибок в конфиге — {errors}."),
            });
            self.panel = PanelTab::Run;
            cx.notify();
            return;
        }
        let Some(model) =
            self.nodes
                .iter()
                .filter(|node| node.enabled)
                .find_map(|node| match &node.node {
                    EditorNode::Upscale { model, .. } => Some(model.clone()),
                    _ => None,
                })
        else {
            self.notice = Some(self.t().run_no_model.to_string());
            cx.notify();
            return;
        };
        let recursive = self
            .nodes
            .iter()
            .filter(|node| node.enabled)
            .find_map(|node| match &node.node {
                EditorNode::Reader { recursive, .. } => Some(*recursive),
                _ => None,
            })
            .unwrap_or(false);
        self.run_log.clear();
        self.preview_zoom = 1.0;
        self.preview_pan = (0.0, 0.0);
        self.preview_before = false;
        let unarchive = self.nodes.iter().any(|node| {
            node.enabled
                && matches!(
                    &node.node,
                    EditorNode::Reader {
                        unarchive: true,
                        ..
                    }
                )
        });
        if unarchive && self.unarchive_done.as_deref() != Some(source.as_path()) {
            self.run_log.clear();
            self.push_log(format!("unarchive: {}", archive_path(&source).display()));
            self.extracting = true;
            self.notice = Some(match self.locale {
                Locale::En => "Extracting the source archive…".to_string(),
                Locale::Ru => "Распаковка архива источника…".to_string(),
            });
            cx.notify();
            let path = source.clone();
            let task = cx.background_spawn(async move { unarchive_zip(&path) });
            cx.spawn(async move |this, cx| {
                let result = task.await;
                this.update(cx, |workspace, cx| {
                    workspace.extracting = false;
                    match result {
                        Ok(count) => {
                            workspace.unarchive_done = Some(source);
                            workspace.push_log(format!("unarchive: {count} files"));
                            workspace.notice = None;
                            workspace.start_run(cx);
                        }
                        Err(error) => {
                            workspace.notice = Some(match workspace.locale {
                                Locale::En => {
                                    format!("Archive extraction failed: {error}")
                                }
                                Locale::Ru => {
                                    format!("Не удалось распаковать архив: {error}")
                                }
                            });
                        }
                    }
                    cx.notify();
                })
                .ok();
            })
            .detach();
            return;
        }
        let files = match self
            .source_file
            .clone()
            .filter(|path| path.is_file())
            .map(|path| vec![path])
            .map(Ok)
            .unwrap_or_else(|| collect_files(&source, recursive))
        {
            Ok(files) if !files.is_empty() => files,
            Ok(_) => {
                self.notice = Some(match self.locale {
                    Locale::En => "The source folder has no images.".to_string(),
                    Locale::Ru => "В папке нет изображений.".to_string(),
                });
                cx.notify();
                return;
            }
            Err(error) => {
                self.notice = Some(error);
                cx.notify();
                return;
            }
        };
        if self.source_preview.is_none()
            && let Some(first) = files.first()
        {
            let first = first.clone();
            self.load_source_preview(&first);
        }
        self.runtime = inference::runtime_status();
        let model_path = match resolve_model(&model, &self.models_dir) {
            Some(path) => path,
            None => {
                self.notice = Some(format!("{}: {}", self.t().run_no_model, model_name(&model)));
                cx.notify();
                return;
            }
        };
        let nodes = self.nodes.clone();
        let mode = nodes
            .iter()
            .filter(|node| node.enabled)
            .find_map(|node| match &node.node {
                EditorNode::Reader { mode, .. } => Some(mode.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "gray".to_string());
        let device = self.settings.device;
        let locale = self.locale;
        let cancel = Arc::new(AtomicBool::new(false));
        let (sender, events) = mpsc::channel();
        let worker_cancel = Arc::clone(&cancel);
        let total = files.len();
        std::thread::Builder::new()
            .name("mangascale-editor-run".to_string())
            .spawn(move || {
                run_files(
                    sender,
                    nodes,
                    files,
                    source,
                    output,
                    mode,
                    model_path,
                    device,
                    locale,
                    worker_cancel,
                )
            })
            .expect("run thread");
        self.job = Some(Job {
            events,
            cancel: Arc::clone(&cancel),
        });
        self.running = Some(Running {
            stage: Stage::Decode,
            file: 0,
            total,
            tiles_done: 0,
            tiles_total: 0,
            started: Instant::now(),
            device: None,
            succeeded: 0,
            failed: 0,
            current: String::new(),
            cancel,
        });
        self.result = None;
        self.notice = None;
        self.panel = PanelTab::Run;
        self.spawn_poll(cx);
        cx.notify();
    }

    fn cancel(&mut self, cx: &mut Context<Self>) {
        if let Some(job) = &self.job {
            job.cancel.store(true, Ordering::Relaxed);
        }
        if let Some(running) = &mut self.running {
            running.cancel.store(true, Ordering::Relaxed);
        }
        cx.notify();
    }

    fn push_log(&mut self, line: String) {
        const LIMIT: usize = 200;
        if self.run_log.len() >= LIMIT {
            self.run_log.pop_front();
        }
        self.run_log.push_back(line);
    }

    fn spawn_poll(&mut self, cx: &mut Context<Self>) {
        let task = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(50))
                    .await;
                let Ok(done) = this.update(cx, |workspace, cx| {
                    workspace.drain_events();
                    cx.notify();
                    workspace.job.is_none()
                }) else {
                    break;
                };
                if done {
                    break;
                }
            }
        });
        self.poll_task = Some(task);
    }

    fn drain_events(&mut self) {
        let mut events = Vec::new();
        let mut disconnected = false;
        if let Some(job) = &self.job {
            loop {
                match job.events.try_recv() {
                    Ok(event) => events.push(event),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }
        for event in events {
            match event {
                JobEvent::Device(device) => {
                    self.push_log(format!("device: {device}"));
                    if let Some(running) = &mut self.running {
                        running.device = Some(device);
                    }
                }
                JobEvent::Stage(stage) => {
                    if let Some(running) = &mut self.running {
                        running.stage = stage;
                    }
                }
                JobEvent::Tiles { done, total } => {
                    if let Some(running) = &mut self.running {
                        running.tiles_done = done;
                        running.tiles_total = total;
                    }
                }
                JobEvent::Start { index, name } => {
                    self.push_log(format!("{index}: {name}"));
                    if let Some(running) = &mut self.running {
                        running.file = index;
                        running.current = name;
                        running.stage = Stage::Decode;
                        running.tiles_done = 0;
                        running.tiles_total = 0;
                    }
                }
                JobEvent::FileDone {
                    index,
                    name,
                    output,
                    width,
                    height,
                    preview,
                } => {
                    self.push_log(format!(
                        "ok: {} -> {} ({}×{})",
                        name,
                        output.display(),
                        width,
                        height
                    ));
                    if let Some(running) = &mut self.running {
                        running.file = index;
                        running.succeeded += 1;
                        running.current = name;
                    }
                    let image = render_image(&preview);
                    self.result = Some(ResultView {
                        path: output,
                        width,
                        height,
                        elapsed: self
                            .running
                            .as_ref()
                            .map(|r| r.started.elapsed())
                            .unwrap_or_default(),
                        device: self
                            .running
                            .as_ref()
                            .and_then(|r| r.device.clone())
                            .unwrap_or_else(|| "CPU".to_string()),
                        preview: image,
                    });
                }
                JobEvent::FileFailed { name, detail, .. } => {
                    self.push_log(format!("error: {name}: {detail}"));
                    if let Some(running) = &mut self.running {
                        running.failed += 1;
                        running.current = name;
                    }
                    self.notice = Some(detail);
                }
                JobEvent::Finished {
                    elapsed,
                    succeeded,
                    failed,
                } => {
                    if let Some(running) = &mut self.running {
                        running.stage = Stage::Write;
                        running.succeeded = succeeded;
                        running.failed = failed;
                        running.current.clear();
                        let _ = elapsed;
                    }
                    self.notice = Some(match self.locale {
                        Locale::En => {
                            format!("{}: {} ok, {} failed", self.t().run_done, succeeded, failed)
                        }
                        Locale::Ru => format!(
                            "{}: {} успешно, {} ошибок",
                            self.t().run_done,
                            succeeded,
                            failed
                        ),
                    });
                }
                JobEvent::Cancelled => {
                    self.notice = Some(self.t().cancelled.to_string());
                }
                JobEvent::Failed(detail) => {
                    self.notice = Some(detail);
                }
            }
        }
        if disconnected
            || self.running.as_ref().is_some_and(|r| {
                // The worker finishes after the Finished event; the event itself
                // is the authoritative completion marker.
                matches!(r.stage, Stage::Write)
                    && r.current.is_empty()
                    && r.started.elapsed() > Duration::from_millis(200)
            })
        {
            self.job = None;
            self.running = None;
        }
    }

    fn begin_resize(&mut self, left: bool, start_x: f32, cx: &mut Context<Self>) {
        let width = if left {
            self.left_width
        } else {
            self.right_width
        };
        self.resizing = Some((left, start_x, width));
        cx.notify();
    }

    fn resize_move(&mut self, event: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some((left, start_x, start_width)) = self.resizing else {
            return;
        };
        if !event.dragging() {
            return;
        }
        let delta = f32::from(event.position.x) - start_x;
        let window_width = f32::from(window.bounds().size.width);
        if left {
            let max = (window_width - self.right_width - 360.0).max(190.0);
            self.left_width = (start_width + delta).clamp(190.0, max);
        } else {
            let max = (window_width - self.left_width - 360.0).max(280.0);
            self.right_width = (start_width - delta).clamp(280.0, max);
        }
        cx.notify();
    }

    fn end_resize(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        let changed = self.resizing.take().is_some();
        if changed {
            cx.notify();
        }
    }

    fn splitter(&mut self, left: bool, cx: &mut Context<Self>) -> AnyElement {
        div()
            .w(px(10.))
            .h_full()
            .flex_shrink_0()
            .flex()
            .justify_center()
            .cursor(CursorStyle::ResizeLeftRight)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                    this.begin_resize(left, f32::from(event.position.x), cx);
                }),
            )
            .child(
                div()
                    .w(px(2.))
                    .h(px(48.))
                    .rounded_full()
                    .bg(rgb(theme::BORDER_STRONG)),
            )
            .into_any_element()
    }

    fn left_column(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let mut rows = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let id = node.id;
            let selected = self.selected == Some(id);
            let label = node_label(node, self.locale);
            rows.push(
                div()
                    .id(SharedString::from(format!("outline-{id}")))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(10.))
                    .py(px(7.))
                    .rounded(px(12.))
                    .cursor_pointer()
                    .bg(rgb(if selected {
                        theme::SURFACE_STRONG
                    } else {
                        theme::SURFACE
                    }))
                    .border_1()
                    .border_color(rgb(if selected {
                        theme::PRIMARY
                    } else {
                        theme::BORDER
                    }))
                    .opacity(if node.enabled { 1.0 } else { 0.5 })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| this.select(id, cx)))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(format!("{:02}", index + 1)),
                    )
                    .child(div().text_sm().flex_1().child(label))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(if node.enabled {
                                theme::SUCCESS
                            } else {
                                theme::MUTED
                            }))
                            .child(if node.enabled { "●" } else { "○" }),
                    )
                    .into_any_element(),
            );
        }
        let mut add_items = Vec::new();
        for (label, node) in [
            (t.add_reader, reader_node()),
            (t.add_upscale, upscale_node()),
            (t.add_sharp, sharp_node()),
            (t.add_screentone, screentone_node()),
            (t.add_resize, default_resize_node()),
            (t.add_level, level_node()),
            (t.add_cvt, cvt_node()),
            (t.add_hyst, hyst_node()),
            (t.add_noise, noise_node()),
            (t.add_writer, writer_node()),
        ] {
            add_items.push(self.add_button(label, node, cx));
        }
        div()
            .flex()
            .flex_col()
            .w(px(self.left_width))
            .flex_shrink_0()
            .gap(px(8.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded(px(16.))
            .p(px(12.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t.pane_nodes),
                    )
                    .child(div().flex_1())
                    .child(self.text_button(t.add_node, false, true, cx, |this, cx| {
                        this.add_menu = !this.add_menu;
                        cx.notify();
                    })),
            )
            .when(self.add_menu, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .p(px(4.))
                        .bg(rgb(theme::SUNKEN))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .children(add_items),
                )
            })
            .child(
                div()
                    .id("outline-scroll")
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .children(rows),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.start_hint),
            )
            .into_any_element()
    }

    fn center_column(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let enabled = self.nodes.iter().filter(|node| node.enabled).count();
        let diagnostics = self.diagnostics();
        let mut cards = Vec::new();
        for index in 0..self.nodes.len() {
            cards.push(self.node_card(index, &diagnostics, cx));
        }
        let mut add_items = Vec::new();
        if self.add_menu {
            let query = if matches!(self.editing, Some(Editing::AddSearch)) {
                self.edit_buffer.to_lowercase()
            } else {
                self.add_filter.to_lowercase()
            };
            for (label, node) in [
                (t.add_reader, reader_node()),
                (t.add_upscale, upscale_node()),
                (t.add_sharp, sharp_node()),
                (t.add_screentone, screentone_node()),
                (t.add_resize, default_resize_node()),
                (t.add_level, level_node()),
                (t.add_cvt, cvt_node()),
                (t.add_hyst, hyst_node()),
                (t.add_noise, noise_node()),
                (t.add_writer, writer_node()),
            ] {
                if query.is_empty() || label.to_lowercase().contains(&query) {
                    add_items.push(self.add_button(label, node, cx));
                }
            }
        }
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .gap(px(8.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded(px(16.))
            .p(px(12.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .pb(px(8.))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER))
                    .child(self.tool_button(
                        Icon::LayoutSidebar,
                        self.show_left,
                        true,
                        cx,
                        |this, cx| {
                            this.show_left = !this.show_left;
                            cx.notify();
                        },
                    ))
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .overflow_hidden()
                            .text_size(px(13.))
                            .text_color(rgb(theme::MUTED))
                            .child(if self.locale == Locale::Ru {
                                format!("Нод: {} · включено: {}", self.nodes.len(), enabled)
                            } else {
                                format!("{} nodes · {} enabled", self.nodes.len(), enabled)
                            }),
                    )
                    .child(self.tool_button(
                        if self.nodes.iter().any(|node| !node.collapsed) {
                            Icon::ChevronsUp
                        } else {
                            Icon::ChevronsDown
                        },
                        false,
                        !self.nodes.is_empty(),
                        cx,
                        |this, cx| {
                            let collapse = this.nodes.iter().any(|node| !node.collapsed);
                            for node in &mut this.nodes {
                                node.collapsed = collapse;
                            }
                            cx.notify();
                        },
                    ))
                    .child(
                        self.tool_button(Icon::Plus, self.add_menu, true, cx, |this, cx| {
                            this.add_menu = !this.add_menu;
                            cx.notify();
                        }),
                    )
                    .child(self.tool_button(
                        Icon::LayoutSidebarRight,
                        self.show_right,
                        true,
                        cx,
                        |this, cx| {
                            this.show_right = !this.show_right;
                            cx.notify();
                        },
                    )),
            )
            .when(self.add_menu, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .p(px(4.))
                        .rounded(px(12.))
                        .bg(rgb(theme::SUNKEN))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .child(
                            div()
                                .id("add-search")
                                .h(px(30.))
                                .flex()
                                .items_center()
                                .px(px(8.))
                                .rounded(px(8.))
                                .bg(rgb(theme::FIELD))
                                .text_sm()
                                .cursor_pointer()
                                .text_color(rgb(
                                    if self.add_filter.is_empty()
                                        && !matches!(self.editing, Some(Editing::AddSearch))
                                    {
                                        theme::MUTED
                                    } else {
                                        theme::TEXT
                                    },
                                ))
                                .child(if matches!(self.editing, Some(Editing::AddSearch)) {
                                    format!("{}│", self.edit_buffer)
                                } else if self.add_filter.is_empty() {
                                    t.search_node.to_string()
                                } else {
                                    self.add_filter.clone()
                                })
                                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                                    this.edit_value(
                                        Editing::AddSearch,
                                        this.add_filter.clone(),
                                        window,
                                        cx,
                                    );
                                })),
                        )
                        .child(div().flex().flex_wrap().gap(px(2.)).children(add_items)),
                )
            })
            .child(
                div()
                    .id("stack-scroll")
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .flex_1()
                    .min_h(px(0.))
                    .mx(px(10.))
                    .overflow_y_scroll()
                    .children(cards),
            )
            .when_some(self.notice.clone(), |this, notice| {
                this.child(
                    div()
                        .px(px(10.))
                        .py(px(6.))
                        .rounded(px(12.))
                        .bg(rgb(theme::SUNKEN))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(notice),
                )
            })
            .into_any_element()
    }

    fn right_column(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let mut tabs = Vec::new();
        for (tab, label) in [
            (PanelTab::Instructions, t.tab_instructions),
            (PanelTab::Code, t.tab_code),
            (PanelTab::Presets, t.tab_presets),
            (PanelTab::Run, t.tab_run),
        ] {
            let active = self.panel == tab;
            tabs.push(
                div()
                    .id(SharedString::from(format!("panel-{label}")))
                    .px(px(10.))
                    .py(px(4.))
                    .rounded(px(8.))
                    .cursor_pointer()
                    .text_size(px(13.))
                    .bg(rgb(if active {
                        theme::SURFACE
                    } else {
                        theme::SURFACE_STRONG
                    }))
                    .border_1()
                    .border_color(rgb(if active { theme::BORDER } else { 0x00000000 }))
                    .text_color(rgb(theme::TEXT))
                    .when(!active, |this| {
                        this.hover(|style| {
                            style
                                .border_color(rgb(theme::BORDER))
                                .bg(rgb(theme::SURFACE_RAISED))
                        })
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.finish_inline_edit(cx);
                        this.panel = tab;
                        this.panel_more = false;
                        cx.notify();
                    }))
                    .child(label)
                    .into_any_element(),
            );
        }
        tabs.push(
            div()
                .id("panel-more")
                .w(px(32.))
                .h(px(29.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(8.))
                .cursor_pointer()
                .text_color(rgb(
                    if matches!(self.panel, PanelTab::Settings | PanelTab::Plugins) {
                        theme::TEXT
                    } else {
                        theme::MUTED
                    },
                ))
                .bg(rgb(theme::SURFACE_STRONG))
                .border_1()
                .border_color(rgb(if self.panel_more {
                    theme::BORDER
                } else {
                    0x00000000
                }))
                .child(icon(Icon::Menu, 16.))
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.panel_more = !this.panel_more;
                    cx.notify();
                }))
                .into_any_element(),
        );
        let mut overflow = Vec::new();
        for (tab, label) in [
            (PanelTab::Settings, t.tab_settings),
            (PanelTab::Plugins, t.tab_plugins),
        ] {
            overflow.push(
                div()
                    .id(SharedString::from(format!("more-{label}")))
                    .px(px(10.))
                    .py(px(6.))
                    .rounded(px(8.))
                    .cursor_pointer()
                    .text_sm()
                    .text_color(rgb(if self.panel == tab {
                        theme::TEXT
                    } else {
                        theme::MUTED
                    }))
                    .hover(|style| style.bg(rgb(theme::FIELD)))
                    .child(label)
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.panel = tab;
                        this.panel_more = false;
                        cx.notify();
                    }))
                    .into_any_element(),
            );
        }
        let body = match self.panel {
            PanelTab::Instructions => self.instructions_panel(),
            PanelTab::Code => self.code_panel(cx),
            PanelTab::Presets => self.presets_panel(cx),
            PanelTab::Run => self.run_panel(cx),
            PanelTab::Settings => self.settings_panel(cx),
            PanelTab::Plugins => self.plugins_panel(cx),
        };
        div()
            .flex()
            .flex_col()
            .w(px(self.right_width))
            .flex_shrink_0()
            .gap(px(8.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded(px(16.))
            .p(px(12.))
            .overflow_hidden()
            .child(div().flex().items_start().gap(px(4.)).children(tabs))
            .when(self.panel_more, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .p(px(4.))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SURFACE_STRONG))
                        .children(overflow),
                )
            })
            .child(
                div()
                    .id("right-scroll")
                    .flex()
                    .flex_col()
                    .gap(px(8.))
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .child(body)
                    .with_animation(
                        SharedString::from(format!("panel-body-{}", self.panel as u8)),
                        Animation::new(Duration::from_millis(140)),
                        |element, delta| element.opacity(0.4 + 0.6 * delta),
                    ),
            )
            .into_any_element()
    }

    fn diagnostic_list(&self, items: &[Diagnostic], names: bool) -> AnyElement {
        let mut rows = Vec::new();
        for item in items {
            let color = match item.severity {
                Severity::Error => theme::DANGER,
                Severity::Warning => theme::WARNING,
            };
            let name = item.node.and_then(|id| {
                self.nodes.iter().find(|node| node.id == id).map(|node| {
                    node.name
                        .clone()
                        .unwrap_or_else(|| node_label(node, self.locale))
                })
            });
            let text = if names {
                match name {
                    Some(name) => format!("{name}: {}", item.text),
                    None => item.text.clone(),
                }
            } else {
                item.text.clone()
            };
            rows.push(
                div()
                    .flex()
                    .items_start()
                    .gap(px(8.))
                    .text_size(px(13.))
                    .line_height(px(17.55))
                    .text_color(rgb(color))
                    .child(
                        div()
                            .w(px(10.))
                            .flex_shrink_0()
                            .text_center()
                            .font_weight(FontWeight::BOLD)
                            .child(match item.severity {
                                Severity::Error => "✕",
                                Severity::Warning => "!",
                            }),
                    )
                    .child(div().flex_1().min_w(px(0.)).child(text))
                    .into_any_element(),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .min_w(px(0.))
            .children(rows)
            .into_any_element()
    }

    fn node_card(
        &mut self,
        index: usize,
        diagnostics: &[Diagnostic],
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = self.t();
        let node = self.nodes[index].clone();
        let id = node.id;
        let selected = self.selected == Some(id);
        let label = node_label(&node, self.locale);
        let type_hint = if node.name.is_some() {
            node_type_label_for(&node, self.locale)
        } else {
            ""
        };
        let findings: Vec<Diagnostic> = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.node == Some(id))
            .cloned()
            .collect();
        let severity = findings.iter().map(|diagnostic| diagnostic.severity).max();
        let body = if node.collapsed {
            None
        } else {
            Some(self.node_form(&node, cx))
        };
        let toggle = self.switch_control(
            node.enabled,
            SharedString::from(format!("switch-{id}")),
            cx,
            move |this, cx| {
                if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id) {
                    item.enabled = !item.enabled;
                }
                cx.notify();
            },
        );
        let drag_label: SharedString = label.clone().into();
        div()
            .id(SharedString::from(format!("card-{id}")))
            .relative()
            .flex()
            .flex_col()
            .rounded(px(12.))
            .bg(rgb(theme::SURFACE_STRONG))
            .border_1()
            .border_color(rgb(if self.drag_target == Some(id) || selected {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .when(!selected && self.drag_target != Some(id), |this| {
                this.hover(|style| style.border_color(rgb(theme::SUCCESS)))
            })
            .opacity(if node.enabled { 1.0 } else { 0.55 })
            .when_some(severity, |this, severity| {
                this.child(
                    div()
                        .absolute()
                        .left(px(0.))
                        .top(px(0.))
                        .bottom(px(0.))
                        .w(px(3.))
                        .rounded(px(12.))
                        .bg(rgb(match severity {
                            Severity::Error => theme::DANGER,
                            Severity::Warning => theme::WARNING,
                        })),
                )
            })
            .on_drag_move::<DragCard>(cx.listener(
                move |this, _: &gpui::DragMoveEvent<DragCard>, _, cx| {
                    if this.drag_target != Some(id) {
                        this.drag_target = Some(id);
                        cx.notify();
                    }
                },
            ))
            .on_drop(cx.listener(move |this, drag: &DragCard, _, cx| {
                this.drop_card(drag.id, index, cx);
            }))
            .child(
                div()
                    .id(SharedString::from(format!("header-{id}")))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .h(px(38.))
                    .px(px(12.))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        if matches!(this.editing, Some(Editing::Name(active)) if active == id) {
                            return;
                        }
                        this.select(id, cx);
                        if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id) {
                            item.collapsed = !item.collapsed;
                        }
                        cx.notify();
                    }))
                    .child(
                        div()
                            .id(SharedString::from(format!("drag-{id}")))
                            .px(px(2.))
                            .cursor(CursorStyle::OpenHand)
                            .text_color(rgb(theme::MUTED))
                            .child(icon(Icon::Drag, 18.))
                            .on_click(cx.listener(|_, _: &ClickEvent, _, cx| {
                                cx.stop_propagation();
                            }))
                            .on_drag(
                                DragCard {
                                    id,
                                    label: drag_label.clone(),
                                    position: Point::default(),
                                },
                                |info: &DragCard, position, _, cx| {
                                    cx.new(|_| DragCard {
                                        position,
                                        ..info.clone()
                                    })
                                },
                            ),
                    )
                    .child(toggle)
                    .child(
                        div()
                            .id(SharedString::from(format!("rename-{id}")))
                            .px(px(2.))
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_color(rgb(theme::MUTED))
                            .hover(|style| style.text_color(rgb(theme::TEXT)))
                            .child(icon(Icon::Pencil, 13.))
                            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                cx.stop_propagation();
                                let value = this
                                    .nodes
                                    .iter()
                                    .find(|node| node.id == id)
                                    .and_then(|node| node.name.clone())
                                    .unwrap_or_default();
                                this.edit_value(Editing::Name(id), value, window, cx);
                            })),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("title-{id}")))
                            .flex()
                            .items_baseline()
                            .gap(px(7.))
                            .flex_1()
                            .child(div().text_size(px(15.)).line_height(px(22.)).child(
                                if self.editing == Some(Editing::Name(id)) {
                                    format!("{}│", self.edit_buffer)
                                } else {
                                    label
                                },
                            ))
                            .when(!type_hint.is_empty(), |this| {
                                this.child(
                                    div()
                                        .text_size(px(12.))
                                        .text_color(rgb(theme::MUTED))
                                        .child(type_hint),
                                )
                            }),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("swap-{id}")))
                            .px(px(2.))
                            .flex()
                            .items_center()
                            .cursor_pointer()
                            .text_color(rgb(theme::MUTED))
                            .hover(|style| style.text_color(rgb(theme::TEXT)))
                            .child(icon(Icon::Swap, 14.))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                cx.stop_propagation();
                                this.swap_menu = (this.swap_menu != Some(id)).then_some(id);
                                this.swap_filter.clear();
                                cx.notify();
                            })),
                    )
                    .child(self.small_button(Icon::Trash, true, cx, move |this, cx| {
                        this.remove_node(id, cx)
                    }))
                    .child(
                        div()
                            .id(SharedString::from(format!("chevron-{id}")))
                            .flex()
                            .items_center()
                            .text_color(rgb(theme::MUTED))
                            .px(px(2.))
                            .cursor_pointer()
                            .hover(|style| style.text_color(rgb(theme::TEXT)))
                            .child(icon(
                                if node.collapsed {
                                    Icon::ChevronRight
                                } else {
                                    Icon::ChevronDown
                                },
                                14.,
                            ))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                cx.stop_propagation();
                                if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id)
                                {
                                    item.collapsed = !item.collapsed;
                                }
                                cx.notify();
                            })),
                    ),
            )
            .when(self.swap_menu == Some(id), |this| {
                let current = node.node.kind();
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .mx(px(10.))
                        .mb(px(6.))
                        .p(px(4.))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SURFACE))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .px(px(6.))
                                .child(t.swap_pick),
                        )
                        .children(
                            [
                                ("folder_reader", t.add_reader),
                                ("upscale", t.add_upscale),
                                ("sharp", t.add_sharp),
                                ("screentone", t.add_screentone),
                                ("resize", t.add_resize),
                                ("level", t.add_level),
                                ("cvt_color", t.add_cvt),
                                ("hyst_norm", t.add_hyst),
                                ("noise", t.add_noise),
                                ("folder_writer", t.add_writer),
                            ]
                            .into_iter()
                            .filter(|(kind, _)| *kind != current)
                            .map(|(kind, label)| {
                                div()
                                    .id(SharedString::from(format!("swap-{id}-{kind}")))
                                    .px(px(8.))
                                    .py(px(5.))
                                    .rounded(px(8.))
                                    .cursor_pointer()
                                    .text_sm()
                                    .hover(|style| style.bg(rgb(theme::FIELD)))
                                    .child(label)
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.swap_node(id, kind, cx);
                                    }))
                                    .into_any_element()
                            }),
                        ),
                )
            })
            .when_some(body, |this, body| {
                this.child(
                    div()
                        .h(px(2.))
                        .mx(px(12.))
                        .rounded_full()
                        .bg(rgb(theme::BORDER_STRONG)),
                )
                .when(!findings.is_empty(), |this| {
                    this.child(
                        div()
                            .px(px(12.))
                            .pt(px(8.))
                            .child(self.diagnostic_list(&findings, false)),
                    )
                })
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .px(px(12.))
                        .py(px(12.))
                        .child(body),
                )
            })
            .into_any_element()
    }

    fn tool_button(
        &self,
        icon_name: Icon,
        active: bool,
        enabled: bool,
        cx: &mut Context<Self>,
        action: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        static TOOL_SEQUENCE: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let id = TOOL_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let action = Arc::new(action);
        let mut element = div()
            .id(SharedString::from(format!("tool-{id}")))
            .size(px(32.))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if active {
                theme::BORDER_STRONG
            } else {
                0x00000000
            }))
            .bg(rgb(if active {
                theme::SURFACE_STRONG
            } else {
                theme::SURFACE
            }))
            .text_sm()
            .text_color(rgb(if enabled { theme::MUTED } else { theme::BORDER }))
            .opacity(if enabled { 1.0 } else { 0.4 });
        if enabled {
            element = element.cursor_pointer().hover(|style| {
                style
                    .bg(rgb(theme::SURFACE_RAISED))
                    .text_color(rgb(theme::TEXT))
            });
            element =
                element.on_click(cx.listener(move |this, _: &ClickEvent, _, cx| action(this, cx)));
        }
        element
            .child(icon_with(
                icon_name,
                16.,
                if active { theme::TEXT } else { theme::MUTED },
            ))
            .into_any_element()
    }

    fn switch_control(
        &self,
        on: bool,
        id: SharedString,
        cx: &mut Context<Self>,
        action: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        let action = Arc::new(action);
        let knob =
            div()
                .size(px(13.))
                .rounded_full()
                .bg(rgb(if on { 0x0c130d } else { theme::MUTED }));
        let track = div().flex().items_center();
        let track = if on {
            track.child(div().flex_1())
        } else {
            track
        };
        track
            .id(id)
            .w(px(34.))
            .h(px(19.))
            .p(px(2.))
            .rounded_full()
            .cursor_pointer()
            .bg(rgb(if on { theme::PRIMARY } else { theme::SUNKEN }))
            .border_1()
            .border_color(rgb(if on {
                theme::PRIMARY
            } else {
                theme::BORDER_STRONG
            }))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                cx.stop_propagation();
                action(this, cx);
            }))
            .child(knob)
            .into_any_element()
    }

    fn node_form(&mut self, node: &EditorPipelineNode, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let id = node.id;
        let mut rows = Vec::new();
        match &node.node {
            EditorNode::Reader {
                path,
                mode,
                recursive,
                unarchive,
                folder: _,
            } => {
                let source = path
                    .as_ref()
                    .or(self.source.as_ref())
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "—".into());
                rows.push(
                    div()
                        .flex()
                        .items_end()
                        .gap(px(4.))
                        .child(div().flex_1().min_w(px(0.)).child(self.editable_row(
                            t.source_folder,
                            source,
                            Editing::ReaderPath(id),
                            cx,
                        )))
                        .child(div().w(px(76.)).child(self.text_button(
                            t.open_folder,
                            false,
                            true,
                            cx,
                            |this, cx| this.choose_source(cx),
                        )))
                        .into_any_element(),
                );
                rows.push(self.choice_row(t.field_mode, mode, id, ChoiceField::ReaderMode, cx));
                rows.push(self.flag_row(
                    t.field_recursive,
                    *recursive,
                    id,
                    FlagField::Recursive,
                    cx,
                ));
                rows.push(self.flag_row(
                    t.field_unarchive,
                    *unarchive,
                    id,
                    FlagField::Unarchive,
                    cx,
                ));
            }
            EditorNode::Upscale {
                model,
                dtype,
                tiler,
                exact_tiler_size,
                target_scale,
                allow_cpu_upscale,
            } => {
                rows.push(
                    div()
                        .flex()
                        .items_end()
                        .gap(px(4.))
                        .child(div().flex_1().min_w(px(0.)).child(self.editable_row(
                            t.model,
                            model_name(model),
                            Editing::Model(id),
                            cx,
                        )))
                        .child(div().w(px(64.)).h(px(50.)).child(self.text_button(
                            t.browse,
                            false,
                            true,
                            cx,
                            move |this, cx| this.choose_model(id, cx),
                        )))
                        .into_any_element(),
                );
                rows.push(self.flag_row(
                    t.field_own_model,
                    matches!(model, ModelRef::Path(_)),
                    id,
                    FlagField::OwnModel,
                    cx,
                ));
                rows.push(self.grid_row(vec![
                    self.choice_row(t.field_dtype, dtype, id, ChoiceField::Dtype, cx),
                    self.choice_row(
                        t.field_tiler,
                        if *tiler == Tiler::Exact {
                            t.tiling_exact
                        } else {
                            t.tiling_max
                        },
                        id,
                        ChoiceField::Tiler,
                        cx,
                    ),
                ]));
                if *tiler == Tiler::Exact {
                    rows.push(self.num_row(
                        t.field_exact_tile,
                        exact_tiler_size.to_string(),
                        id,
                        NumField::TileSize,
                        cx,
                    ));
                }
                rows.push(self.flag_row(
                    t.field_allow_cpu,
                    *allow_cpu_upscale,
                    id,
                    FlagField::AllowCpu,
                    cx,
                ));
                let scale_switch = self.switch_control(
                    target_scale.is_some(),
                    SharedString::from(format!("target-scale-{id}")),
                    cx,
                    move |this, cx| {
                        if let Some(node) = this.nodes.iter_mut().find(|node| node.id == id)
                            && let EditorNode::Upscale { target_scale, .. } = &mut node.node
                        {
                            *target_scale = if target_scale.is_some() {
                                None
                            } else {
                                Some(1.0)
                            };
                        }
                        cx.notify();
                    },
                );
                rows.push(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(self.field_label(t.field_target_scale))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(scale_switch)
                                .child(
                                    div().flex_1().min_w(px(0.)).child(
                                        self.number_field_with(
                                            target_scale
                                                .map(|value| format!("{value:.2}"))
                                                .unwrap_or_else(|| "1".into()),
                                            id,
                                            NumField::TargetScale,
                                            target_scale.is_some(),
                                            cx,
                                        ),
                                    ),
                                ),
                        )
                        .into_any_element(),
                );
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
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_low_input,
                        fmt_f32(*low_input),
                        id,
                        NumField::LowInput,
                        0.0,
                        255.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_high_input,
                        fmt_f32(*high_input),
                        id,
                        NumField::HighInput,
                        0.0,
                        255.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_gamma,
                        fmt_f32(*gamma),
                        id,
                        NumField::Gamma,
                        0.1,
                        10.0,
                        cx,
                    ),
                ]));
                rows.push(self.grid_row(vec![
                    self.num_row(
                        t.field_diapason_white,
                        fmt_f32(*diapason_white),
                        id,
                        NumField::DiapasonWhite,
                        cx,
                    ),
                    self.num_row(
                        t.field_diapason_black,
                        fmt_f32(*diapason_black),
                        id,
                        NumField::DiapasonBlack,
                        cx,
                    ),
                ]));
                let canny_switch = self.switch_control(
                    *canny,
                    SharedString::from(format!("canny-{id}")),
                    cx,
                    move |this, cx| {
                        if let Some(node) = this.nodes.iter_mut().find(|node| node.id == id)
                            && let EditorNode::Sharp { canny, .. } = &mut node.node
                        {
                            *canny = !*canny;
                        }
                        cx.notify();
                    },
                );
                rows.push(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(self.field_label(t.field_canny))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(canny_switch)
                                .child(div().flex_1().min_w(px(0.)).child(self.choice_control(
                                    canny_type,
                                    id,
                                    ChoiceField::CannyType,
                                    *canny,
                                    cx,
                                ))),
                        )
                        .into_any_element(),
                );
            }
            EditorNode::Screentone {
                mode,
                dot_size: _,
                angle: _,
                dot_type: _,
                ssaa_scale,
                ssaa_filter: _,
                disable_auto_dot,
            } => {
                rows.push(self.choice_row(t.field_mode, mode, id, ChoiceField::ScreentoneMode, cx));
                let channels: Vec<&str> = match mode.as_str() {
                    "rgb" => vec!["R", "G", "B"],
                    "cmyk" => vec!["C", "M", "Y", "K"],
                    _ => vec![t.field_channel],
                };
                let multi = channels.len() > 1;
                let mut groups = Vec::new();
                for (index, channel) in channels.iter().enumerate() {
                    let index = index as u8;
                    let (dot, angle, shape) = match &node.node {
                        EditorNode::Screentone {
                            dot_size,
                            angle,
                            dot_type,
                            ..
                        } => (
                            dot_size
                                .get(index as usize)
                                .copied()
                                .or_else(|| dot_size.last().copied())
                                .unwrap_or(8),
                            angle
                                .get(index as usize)
                                .copied()
                                .or_else(|| angle.last().copied())
                                .unwrap_or(45.0),
                            dot_type
                                .get(index as usize)
                                .or_else(|| dot_type.last())
                                .map(String::as_str)
                                .unwrap_or("circle"),
                        ),
                        _ => unreachable!(),
                    };
                    let shape = shape.to_string();
                    let mut group = div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .p(px(8.))
                        .rounded(px(8.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SURFACE_RAISED));
                    if multi {
                        group = group.child(
                            div()
                                .text_xs()
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(theme::MUTED))
                                .child((*channel).to_string()),
                        );
                    }
                    group = group
                        .child(self.slider_row(
                            t.field_dot_size,
                            dot.to_string(),
                            id,
                            NumField::DotSizeAt(index),
                            1.0,
                            128.0,
                            cx,
                        ))
                        .child(self.slider_row(
                            t.field_angle,
                            fmt_f32(angle),
                            id,
                            NumField::AngleAt(index),
                            0.0,
                            180.0,
                            cx,
                        ))
                        .child(self.choice_row(
                            t.field_dot_type,
                            &shape,
                            id,
                            ChoiceField::DotTypeAt(index),
                            cx,
                        ));
                    groups.push(
                        div()
                            .flex_1()
                            .min_w(px(210.))
                            .child(group)
                            .into_any_element(),
                    );
                }
                rows.push(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(8.))
                        .children(groups)
                        .into_any_element(),
                );
                rows.push(self.num_row(
                    t.field_ssaa_scale,
                    ssaa_scale.map(fmt_f32).unwrap_or_else(|| "—".into()),
                    id,
                    NumField::SsaaScale,
                    cx,
                ));
                rows.push(self.flag_row(
                    t.field_disable_auto_dot,
                    *disable_auto_dot,
                    id,
                    FlagField::DisableAutoDot,
                    cx,
                ));
            }
            EditorNode::Resize {
                resize_type,
                width,
                height,
                percent,
                filter,
                spread: _,
                spread_size,
            } => {
                rows.push(self.choice_row(
                    t.field_resize_type,
                    resize_type,
                    id,
                    ChoiceField::ResizeType,
                    cx,
                ));
                match resize_type.as_str() {
                    "width" => {
                        rows.push(self.num_row(
                            t.field_width,
                            width.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                            id,
                            NumField::Width,
                            cx,
                        ));
                    }
                    "height" => {
                        rows.push(self.num_row(
                            t.field_height,
                            height.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                            id,
                            NumField::Height,
                            cx,
                        ));
                    }
                    "percent" => {
                        rows.push(self.slider_row(
                            t.percent,
                            percent.map(fmt_f32).unwrap_or_else(|| "—".into()),
                            id,
                            NumField::Percent,
                            0.0,
                            100.0,
                            cx,
                        ));
                    }
                    _ => {
                        rows.push(self.grid_row(vec![
                            self.num_row(
                                t.field_width,
                                width.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                                id,
                                NumField::Width,
                                cx,
                            ),
                            self.num_row(
                                t.field_height,
                                height.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                                id,
                                NumField::Height,
                                cx,
                            ),
                        ]));
                    }
                }
                rows.push(self.choice_row(
                    t.field_filter,
                    filter.wire(),
                    id,
                    ChoiceField::ResizeFilter,
                    cx,
                ));
                if resize_type == "width" {
                    rows.push(self.num_row(
                        t.field_spread_size,
                        spread_size.to_string(),
                        id,
                        NumField::SpreadSize,
                        cx,
                    ));
                }
            }
            EditorNode::Level {
                low_input,
                high_input,
                low_output,
                high_output,
                gamma,
            } => {
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_low_input,
                        fmt_f32(*low_input),
                        id,
                        NumField::LowInput,
                        0.0,
                        255.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_high_input,
                        fmt_f32(*high_input),
                        id,
                        NumField::HighInput,
                        0.0,
                        255.0,
                        cx,
                    ),
                ]));
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_low_output,
                        fmt_f32(*low_output),
                        id,
                        NumField::LowOutput,
                        0.0,
                        255.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_high_output,
                        fmt_f32(*high_output),
                        id,
                        NumField::HighOutput,
                        0.0,
                        255.0,
                        cx,
                    ),
                ]));
                rows.push(self.slider_row(
                    t.field_gamma,
                    fmt_f32(*gamma),
                    id,
                    NumField::Gamma,
                    0.0,
                    10.0,
                    cx,
                ));
            }
            EditorNode::CvtColor { cvt_type } => {
                rows.push(self.choice_row(
                    t.field_cvt_type,
                    cvt_type.wire(),
                    id,
                    ChoiceField::CvtType,
                    cx,
                ));
            }
            EditorNode::HystNorm {
                blur_n,
                window_radius,
                min_prominence,
                min_distance,
                percentage,
            } => {
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_blur_n,
                        blur_n.to_string(),
                        id,
                        NumField::BlurN,
                        0.0,
                        32.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_window_radius,
                        window_radius.to_string(),
                        id,
                        NumField::WindowRadius,
                        1.0,
                        64.0,
                        cx,
                    ),
                ]));
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_min_prominence,
                        fmt_f32(*min_prominence),
                        id,
                        NumField::MinProminence,
                        0.0,
                        10.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_min_distance,
                        min_distance.to_string(),
                        id,
                        NumField::MinDistance,
                        1.0,
                        64.0,
                        cx,
                    ),
                ]));
                rows.push(self.slider_row(
                    t.field_percentage,
                    fmt_f32(*percentage),
                    id,
                    NumField::Percentage,
                    0.0,
                    1.0,
                    cx,
                ));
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
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_noise_a,
                        fmt_f32(*a),
                        id,
                        NumField::NoiseA,
                        0.01,
                        10.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_noise_b,
                        fmt_f32(*b),
                        id,
                        NumField::NoiseB,
                        0.01,
                        10.0,
                        cx,
                    ),
                ]));
                rows.push(self.slider_row(
                    t.field_noise_alpha,
                    fmt_f32(*alpha),
                    id,
                    NumField::NoiseAlpha,
                    0.0,
                    1.0,
                    cx,
                ));
                rows.push(self.grid_row(vec![
                    self.slider_row(
                        t.field_th_min,
                        th_min.to_string(),
                        id,
                        NumField::ThMin,
                        0.0,
                        255.0,
                        cx,
                    ),
                    self.slider_row(
                        t.field_th_max,
                        th_max.to_string(),
                        id,
                        NumField::ThMax,
                        0.0,
                        255.0,
                        cx,
                    ),
                ]));
                rows.push(self.choice_row(
                    t.field_noise_mode,
                    mode,
                    id,
                    ChoiceField::NoiseMode,
                    cx,
                ));
                let seed_switch = self.switch_control(
                    seed.is_some(),
                    SharedString::from(format!("seed-{id}")),
                    cx,
                    move |this, cx| {
                        if let Some(node) = this.nodes.iter_mut().find(|node| node.id == id)
                            && let EditorNode::Noise { seed, .. } = &mut node.node
                        {
                            *seed = if seed.is_some() { None } else { Some(0) };
                        }
                        cx.notify();
                    },
                );
                rows.push(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(self.field_label(t.field_seed))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(seed_switch)
                                .child(div().flex_1().min_w(px(0.)).child(self.number_field_with(
                                    seed.unwrap_or(0).to_string(),
                                    id,
                                    NumField::Seed,
                                    seed.is_some(),
                                    cx,
                                ))),
                        )
                        .into_any_element(),
                );
            }
            EditorNode::Writer {
                path,
                format,
                folder,
                clean_before,
                psd,
            } => {
                let shown = path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "—".into());
                rows.push(
                    div()
                        .flex()
                        .items_end()
                        .gap(px(4.))
                        .child(div().flex_1().min_w(px(0.)).child(self.editable_row(
                            t.output_folder,
                            shown,
                            Editing::WriterPath(id),
                            cx,
                        )))
                        .child(div().w(px(64.)).h(px(50.)).child(self.text_button(
                            t.browse,
                            false,
                            true,
                            cx,
                            |this, cx| this.choose_output(cx),
                        )))
                        .into_any_element(),
                );
                rows.push(self.choice_row(
                    t.field_format,
                    match format {
                        OutputFormat::Png => "png",
                        OutputFormat::Jpeg => "jpeg",
                    },
                    id,
                    ChoiceField::WriterFormat,
                    cx,
                ));
                let psd_switch = self.switch_control(
                    psd.as_ref().is_some_and(|psd| psd.enabled),
                    SharedString::from(format!("psd-{id}")),
                    cx,
                    move |this, cx| {
                        if let Some(node) = this.nodes.iter_mut().find(|node| node.id == id)
                            && let EditorNode::Writer { psd, .. } = &mut node.node
                        {
                            let psd = psd.get_or_insert_with(Default::default);
                            psd.enabled = !psd.enabled;
                        }
                        cx.notify();
                    },
                );
                let psd_fit = psd
                    .as_ref()
                    .map(|psd| psd.fit)
                    .unwrap_or(parity::PsdFit::Original);
                rows.push(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .child(self.field_label(t.field_psd))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(psd_switch)
                                .child(div().flex_1().min_w(px(0.)).child(self.choice_control(
                                    psd_fit.wire(),
                                    id,
                                    ChoiceField::PsdFit,
                                    psd.is_some(),
                                    cx,
                                ))),
                        )
                        .into_any_element(),
                );
                if let Some(psd) = psd {
                    rows.push(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(4.))
                            .child(self.field_label(t.field_psd_source))
                            .child(
                                div()
                                    .flex()
                                    .items_end()
                                    .gap(px(4.))
                                    .child(div().flex_1().min_w(px(0.)).child(self.editable_row(
                                        t.source_folder,
                                        psd.source_path.clone(),
                                        Editing::PsdSource(id),
                                        cx,
                                    )))
                                    .child(div().w(px(64.)).h(px(50.)).child(self.text_button(
                                        t.browse,
                                        false,
                                        true,
                                        cx,
                                        move |this, cx| this.choose_psd_source(id, cx),
                                    ))),
                            )
                            .into_any_element(),
                    );
                    if psd.enabled {
                        rows.push(self.flag_row(
                            t.field_psd_delete,
                            psd.delete_originals,
                            id,
                            FlagField::PsdDelete,
                            cx,
                        ));
                    }
                }
                rows.push(self.flag_row(
                    t.field_clean_before,
                    *clean_before,
                    id,
                    FlagField::CleanBefore,
                    cx,
                ));
                let _ = folder;
            }
        }
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .children(rows)
            .into_any_element()
    }

    fn field_label(&self, label: &'static str) -> AnyElement {
        div()
            .text_xs()
            .text_color(rgb(theme::MUTED))
            .child(label.to_uppercase())
            .into_any_element()
    }

    fn info_row(&self, label: &'static str, value: String) -> AnyElement {
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(
                div()
                    .h(px(30.))
                    .w_full()
                    .flex()
                    .items_center()
                    .px(px(9.))
                    .rounded(px(12.))
                    .bg(rgb(theme::FIELD))
                    .text_sm()
                    .text_color(rgb(theme::TEXT))
                    .child(value),
            )
            .into_any_element()
    }

    fn editable_row(
        &self,
        label: &'static str,
        value: String,
        editing: Editing,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(
                div()
                    .w_full()
                    .h(px(30.))
                    .id(SharedString::from(format!("editable-{label}")))
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(9.))
                    .rounded(px(12.))
                    .bg(rgb(theme::FIELD))
                    .text_sm()
                    .cursor_pointer()
                    .child(
                        div()
                            .flex_1()
                            .child(if self.editing == Some(editing.clone()) {
                                format!("{}│", self.edit_buffer)
                            } else {
                                value
                            }),
                    )
                    .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                        this.begin_edit(editing.clone(), window, cx)
                    })),
            )
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn number_field_with(
        &self,
        value: String,
        id: u64,
        field: NumField,
        enabled: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let active = self.editing == Some(Editing::Number(id, field));
        let mut field_element = div()
            .flex()
            .h(px(32.))
            .min_w(px(0.))
            .flex_1()
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if active {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .bg(rgb(theme::FIELD))
            .opacity(if enabled { 1.0 } else { 0.45 })
            .overflow_hidden();
        if enabled {
            field_element = field_element
                .child(
                    div()
                        .id(SharedString::from(format!("num-{id}-{:?}", field)))
                        .flex()
                        .items_center()
                        .flex_1()
                        .min_w(px(0.))
                        .px(px(8.))
                        .text_sm()
                        .cursor_text()
                        .child(if active {
                            format!("{}│", self.edit_buffer)
                        } else {
                            value
                        })
                        .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                            this.begin_edit(Editing::Number(id, field), window, cx);
                        })),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .w(px(24.))
                        .flex_shrink_0()
                        .border_l_1()
                        .border_color(rgb(theme::BORDER))
                        .child(
                            div()
                                .id(SharedString::from(format!("step-up-{id}-{:?}", field)))
                                .flex_1()
                                .flex()
                                .items_center()
                                .justify_center()
                                .cursor_pointer()
                                .text_color(rgb(theme::MUTED))
                                .hover(|style| style.bg(rgb(theme::SURFACE_RAISED)))
                                .child(icon(Icon::ChevronUp, 10.))
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.adjust_number(id, field, 1, cx)
                                })),
                        )
                        .child(
                            div()
                                .id(SharedString::from(format!("step-down-{id}-{:?}", field)))
                                .flex_1()
                                .flex()
                                .items_center()
                                .justify_center()
                                .border_t_1()
                                .border_color(rgb(theme::BORDER))
                                .cursor_pointer()
                                .text_color(rgb(theme::MUTED))
                                .hover(|style| style.bg(rgb(theme::SURFACE_RAISED)))
                                .child(icon(Icon::ChevronDown, 10.))
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.adjust_number(id, field, -1, cx)
                                })),
                        ),
                );
        } else {
            field_element = field_element.child(
                div()
                    .flex()
                    .items_center()
                    .flex_1()
                    .min_w(px(0.))
                    .px(px(8.))
                    .text_sm()
                    .text_color(rgb(theme::MUTED))
                    .child(value),
            );
        }
        field_element.into_any_element()
    }

    fn number_field(
        &self,
        value: String,
        id: u64,
        field: NumField,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        self.number_field_with(value, id, field, true, cx)
    }

    fn num_row(
        &self,
        label: &'static str,
        value: String,
        id: u64,
        field: NumField,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(self.number_field(value, id, field, cx))
            .into_any_element()
    }

    #[allow(clippy::too_many_arguments)]
    fn slider_row(
        &self,
        label: &'static str,
        value: String,
        id: u64,
        field: NumField,
        minimum: f32,
        maximum: f32,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        const SEGMENTS: usize = 24;
        let current = value.parse::<f32>().unwrap_or(minimum);
        let fraction = ((current - minimum) / (maximum - minimum)).clamp(0.0, 1.0);
        let filled = (fraction * SEGMENTS as f32).round() as usize;
        let mut segments = Vec::new();
        for index in 0..SEGMENTS {
            let next = minimum + (maximum - minimum) * (index as f32 + 0.5) / SEGMENTS as f32;
            let text = fmt_f32(next);
            segments.push(
                div()
                    .id(SharedString::from(format!("slide-{id}-{field:?}-{index}")))
                    .flex_1()
                    .h(px(6.))
                    .rounded_full()
                    .cursor_pointer()
                    .bg(rgb(if index < filled {
                        theme::PRIMARY
                    } else {
                        theme::SUNKEN
                    }))
                    .hover(|style| style.bg(rgb(theme::BORDER_STRONG)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.finish_inline_edit(cx);
                        if let Some(node) = this.nodes.iter_mut().find(|node| node.id == id) {
                            set_number(&mut node.node, field, &text);
                        }
                        cx.notify();
                    }))
                    .into_any_element(),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.))
                            .flex_1()
                            .min_w(px(0.))
                            .children(segments),
                    )
                    .child(
                        div()
                            .w(px(76.))
                            .flex_shrink_0()
                            .child(self.number_field(value, id, field, cx)),
                    ),
            )
            .into_any_element()
    }

    fn flag_row(
        &self,
        label: &'static str,
        value: bool,
        id: u64,
        field: FlagField,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let switch = self.switch_control(
            value,
            SharedString::from(format!("form-switch-{id}-{label}")),
            cx,
            move |this, cx| this.toggle_flag(id, field, cx),
        );
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(switch)
            .into_any_element()
    }

    fn choice_row(
        &self,
        label: &'static str,
        value: &str,
        id: u64,
        field: ChoiceField,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(self.field_label(label))
            .child(self.choice_control(value, id, field, true, cx))
            .into_any_element()
    }

    fn choice_control(
        &self,
        value: &str,
        id: u64,
        field: ChoiceField,
        enabled: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let open = enabled && self.open_choice == Some((id, field));
        let options = self.choice_options(field);
        let current = value.to_string();
        let option_rows = options.iter().enumerate().map(|(index, option)| {
            let option = option.clone();
            let current = current.clone();
            let options = options.clone();
            div()
                .id(SharedString::from(format!("choice-{id}-{field:?}-{index}")))
                .px(px(9.))
                .py(px(6.))
                .text_sm()
                .cursor_pointer()
                .bg(rgb(if *option == current {
                    theme::PRIMARY
                } else {
                    theme::FIELD
                }))
                .hover(|style| style.bg(rgb(theme::SURFACE_RAISED)))
                .child(option.clone())
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    let start = options
                        .iter()
                        .position(|candidate| candidate == &current)
                        .unwrap_or(0);
                    let steps = (index + options.len() - start) % options.len();
                    for _ in 0..steps {
                        this.cycle_choice(id, field, cx);
                    }
                    this.open_choice = None;
                    cx.notify();
                }))
                .into_any_element()
        });
        let mut control = div()
            .id(SharedString::from(format!("choice-{id}-{field:?}")))
            .h(px(32.))
            .w_full()
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(9.))
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if open { theme::PRIMARY } else { theme::BORDER }))
            .bg(rgb(theme::FIELD))
            .text_sm()
            .overflow_hidden()
            .when(enabled, |this| this.cursor_pointer())
            .opacity(if enabled { 1.0 } else { 0.45 })
            .child(value.to_string())
            .child(div().flex_1())
            .child(div().text_color(rgb(theme::MUTED)).child(icon(
                if open {
                    Icon::ChevronUp
                } else {
                    Icon::ChevronDown
                },
                12.,
            )));
        if enabled {
            control = control.on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.finish_inline_edit(cx);
                this.open_choice = if this.open_choice == Some((id, field)) {
                    None
                } else {
                    Some((id, field))
                };
                cx.notify();
            }));
        }
        div()
            .flex()
            .flex_col()
            .gap(px(4.))
            .child(control)
            .when(open, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .rounded(px(8.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::FIELD))
                        .overflow_hidden()
                        .children(option_rows),
                )
            })
            .into_any_element()
    }

    fn grid_row(&self, rows: Vec<AnyElement>) -> AnyElement {
        div()
            .flex()
            .gap(px(8.))
            .children(rows.into_iter().map(|row| {
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .flex()
                    .flex_col()
                    .child(row)
                    .into_any_element()
            }))
            .into_any_element()
    }

    fn choice_options(&self, field: ChoiceField) -> Vec<String> {
        let t = self.t();
        let values: Vec<&str> = match field {
            ChoiceField::ReaderMode => vec!["gray", "rgb", "dynamic"],
            ChoiceField::Dtype => vec!["F32"],
            ChoiceField::Tiler => vec![t.tiling_max, t.tiling_exact],
            ChoiceField::CannyType => vec!["normal", "invert", "unsharp"],
            ChoiceField::ScreentoneMode => vec!["gray", "rgb", "hsv", "cmyk"],
            ChoiceField::DotTypeAt(_) => vec!["circle", "cross", "ellipse", "line", "invline"],
            ChoiceField::ResizeType => vec!["width", "height", "percent", "absolute"],
            ChoiceField::ResizeFilter => vec![
                "nearest",
                "box",
                "sbox4",
                "sbox8",
                "ibox",
                "linear",
                "slinear4",
                "slinear8",
                "ilinear",
                "hamming",
                "shamming4",
                "shamming8",
                "ihamming",
                "catmullrom",
                "scatmullrom4",
                "scatmullrom8",
                "icatmullrom",
                "mitchell",
                "smitchell4",
                "smitchell8",
                "imitchell",
                "lanczos",
                "slanczos4",
                "slanczos8",
                "ilanczos",
                "gauss",
                "sgauss4",
                "sgauss8",
                "igauss",
                "dpid_0.25",
                "dpid_0.5",
                "dpid_0.75",
                "dpid_1",
            ],
            ChoiceField::NoiseMode => vec!["rgb", "gray", "chrome"],
            ChoiceField::WriterFormat => vec!["png", "jpeg"],
            ChoiceField::PsdFit => vec!["original", "fit", "cover", "stretch"],
            ChoiceField::CvtType => vec!["rgb2gray2020", "rgb2gray709", "rgb2gray", "gray2rgb"],
        };
        values.into_iter().map(str::to_string).collect()
    }

    fn add_button(
        &self,
        label: &'static str,
        node: EditorNode,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        div()
            .id(SharedString::from(format!("add-{label}")))
            .px(px(8.))
            .py(px(4.))
            .text_xs()
            .rounded(px(8.))
            .cursor_pointer()
            .hover(|s| s.bg(rgb(theme::FIELD)))
            .child(label)
            .on_click(
                cx.listener(move |this, _: &ClickEvent, _, cx| this.add_node(node.clone(), cx)),
            )
            .into_any_element()
    }

    fn text_button(
        &self,
        label: &'static str,
        primary: bool,
        enabled: bool,
        cx: &mut Context<Self>,
        action: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        static BUTTON_SEQUENCE: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let button_id = BUTTON_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut element = div()
            .id(SharedString::from(format!("button-{button_id}")))
            .px(px(10.))
            .py(px(5.))
            .rounded(px(12.))
            .text_xs()
            .bg(rgb(if primary {
                theme::PRIMARY
            } else {
                theme::FIELD
            }))
            .border_1()
            .border_color(rgb(if primary {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .text_color(rgb(if enabled { theme::TEXT } else { theme::MUTED }))
            .opacity(if enabled { 1.0 } else { 0.45 });
        if enabled {
            let action = std::sync::Arc::new(action);
            element = element.cursor_pointer().on_click(cx.listener(
                move |this, _: &ClickEvent, _, cx| {
                    this.finish_inline_edit(cx);
                    action(this, cx);
                },
            ));
        }
        element.child(label).into_any_element()
    }

    fn small_button(
        &self,
        button_icon: Icon,
        enabled: bool,
        cx: &mut Context<Self>,
        action: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        static SMALL_SEQUENCE: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let button_id = SMALL_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut element = div()
            .id(SharedString::from(format!("small-{button_id}")))
            .px(px(5.))
            .py(px(1.))
            .text_xs()
            .rounded(px(8.))
            .text_color(rgb(if enabled { theme::MUTED } else { theme::BORDER }))
            .opacity(if enabled { 1.0 } else { 0.35 });
        if enabled {
            let action = std::sync::Arc::new(action);
            element = element
                .cursor_pointer()
                .hover(|s| s.bg(rgb(theme::FIELD)))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                    cx.stop_propagation();
                    action(this, cx);
                }));
        }
        element.child(icon(button_icon, 13.)).into_any_element()
    }

    fn instructions_panel(&self) -> AnyElement {
        let t = self.t();
        let Some(node) = self.selected_node() else {
            return div()
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(t.instructions_empty)
                .into_any_element();
        };
        let title = node_label(node, self.locale);
        let kind = node.node.kind();
        let mut body = div().flex().flex_col().gap(px(8.)).child(
            div().flex().items_center().gap(px(8.)).child(
                div()
                    .flex_1()
                    .min_w(px(0.))
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(title),
            ),
        );
        if let EditorNode::Noise { a, b, .. } = &node.node {
            body = body.child(super::markdown::beta_chart(*a, *b));
        }
        body.child(super::markdown::render(super::markdown::guide(
            kind,
            self.locale,
        )))
        .into_any_element()
    }

    fn code_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let editing = matches!(self.editing, Some(Editing::Code));
        let text = if editing {
            format!("{}│", self.edit_buffer)
        } else {
            parity::config_json(&self.nodes)
        };
        let mut choices: Vec<(String, String)> = StockPreset::all()
            .into_iter()
            .filter(|preset| {
                !self
                    .preset_store
                    .hidden_stock
                    .iter()
                    .any(|hidden| hidden == preset.id())
            })
            .map(|preset| {
                (
                    preset.id().to_string(),
                    preset_labels(preset, self.locale).0.to_string(),
                )
            })
            .collect();
        choices.extend(
            self.preset_store
                .user
                .iter()
                .map(|preset| (preset.id.clone(), preset.name.clone())),
        );
        let active_name = choices
            .iter()
            .find(|(id, _)| *id == self.active_preset)
            .map(|(_, name)| name.clone())
            .unwrap_or_else(|| match self.locale {
                Locale::En => "Custom".to_string(),
                Locale::Ru => "Свой".to_string(),
            });
        let action = |button_icon: Icon, id: String| {
            div()
                .id(SharedString::from(id))
                .size(px(32.))
                .flex()
                .items_center()
                .justify_center()
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(theme::BORDER))
                .bg(rgb(theme::SURFACE_STRONG))
                .text_color(rgb(theme::TEXT))
                .cursor_pointer()
                .hover(|style| style.border_color(rgb(theme::MUTED)))
                .child(icon_with(button_icon, 16., theme::TEXT))
        };
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_h(px(0.))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(12.))
                    .mb(px(12.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(div().text_sm().text_color(rgb(theme::TEXT)).child(t.preset))
                            .child(
                                div()
                                    .id("code-preset")
                                    .h(px(32.))
                                    .w(px(180.))
                                    .flex_shrink_0()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .py(px(5.))
                                    .px(px(10.))
                                    .rounded(px(8.))
                                    .bg(rgb(theme::FIELD))
                                    .border_1()
                                    .border_color(rgb(if self.preset_menu {
                                        theme::PRIMARY
                                    } else {
                                        theme::BORDER
                                    }))
                                    .text_sm()
                                    .cursor_pointer()
                                    .child(active_name.clone())
                                    .child(
                                        div()
                                            .text_color(rgb(theme::MUTED))
                                            .child(icon(Icon::ChevronDown, 12.)),
                                    )
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.preset_menu = !this.preset_menu;
                                        cx.notify();
                                    })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(8.))
                            .child(if editing {
                                action(Icon::Check, "code-apply".into()).on_click(
                                    cx.listener(|this, _: &ClickEvent, _, cx| this.commit_edit(cx)),
                                )
                            } else {
                                action(Icon::Pencil, "code-edit".into()).on_click(cx.listener(
                                    |this, _: &ClickEvent, window, cx| {
                                        this.edit_value(
                                            Editing::Code,
                                            parity::config_json(&this.nodes),
                                            window,
                                            cx,
                                        )
                                    },
                                ))
                            })
                            .when(editing, |this| {
                                this.child(action(Icon::X, "code-cancel".into()).on_click(
                                    cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.editing = None;
                                        this.edit_buffer.clear();
                                        cx.notify();
                                    }),
                                ))
                            })
                            .child(action(Icon::Upload, "code-import".into()).on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| this.import_config(cx)),
                            ))
                            .child(action(Icon::Copy, "code-copy".into()).on_click(cx.listener(
                                |this, _: &ClickEvent, _, cx| {
                                    cx.write_to_clipboard(ClipboardItem::new_string(
                                        parity::config_json(&this.nodes),
                                    ));
                                    this.notice = Some(this.t().copied.to_string());
                                    cx.notify();
                                },
                            )))
                            .child(action(Icon::Download, "code-download".into()).on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| this.download_config(cx)),
                            )),
                    ),
            )
            .when(self.preset_menu, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .p(px(4.))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SURFACE_STRONG))
                        .children(choices.into_iter().map(|(id, name)| {
                            let active = self.active_preset == id;
                            let apply_id = id.clone();
                            div()
                                .id(SharedString::from(format!("code-preset-{id}")))
                                .px(px(12.))
                                .py(px(8.))
                                .rounded(px(8.))
                                .cursor_pointer()
                                .text_sm()
                                .text_color(rgb(if active { theme::PRIMARY } else { theme::TEXT }))
                                .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                                .child(name)
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.preset_menu = false;
                                    this.load_preset_id(&apply_id, cx);
                                }))
                                .into_any_element()
                        })),
                )
            })
            .child(
                div()
                    .id("code-body")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h(px(0.))
                    .w_full()
                    .min_w(px(0.))
                    .overflow_y_scroll()
                    .rounded(px(12.))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .bg(rgb(theme::SUNKEN))
                    .p(px(16.))
                    .text_size(px(13.))
                    .line_height(px(19.5))
                    .font_family("monospace")
                    .text_color(rgb(theme::TEXT))
                    .cursor_pointer()
                    .child(highlighted_code(&text))
                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                        if !matches!(this.editing, Some(Editing::Code)) {
                            this.edit_value(
                                Editing::Code,
                                parity::config_json(&this.nodes),
                                window,
                                cx,
                            );
                        }
                    })),
            )
            .into_any_element()
    }

    fn import_config(&mut self, cx: &mut Context<Self>) {
        let Some(path) = pick_json_open(self.t().import_preset) else {
            return;
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => match parity::nodes_from_json(&text) {
                Ok(nodes) => {
                    self.nodes = nodes;
                    self.next_id = self.nodes.iter().map(|node| node.id).max().unwrap_or(0) + 1;
                    self.selected = None;
                    self.adopt_imported_paths();
                    self.notice = Some(format!("{} {}", self.t().preset_imported, path.display()));
                }
                Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
            },
            Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
        }
        cx.notify();
    }

    fn download_config(&mut self, cx: &mut Context<Self>) {
        let Some(path) =
            pick_json_save(self.t().save_preset, "config.json", self.output.as_deref())
        else {
            return;
        };
        match std::fs::write(&path, parity::config_json(&self.nodes)) {
            Ok(()) => self.notice = Some(format!("{} {}", self.t().preset_saved, path.display())),
            Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
        }
        cx.notify();
    }

    fn presets_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let mut rows = Vec::new();
        for preset in StockPreset::all() {
            if self
                .preset_store
                .hidden_stock
                .iter()
                .any(|hidden| hidden == preset.id())
            {
                continue;
            }
            let labels = preset_labels(preset, self.locale);
            rows.push(self.preset_row(
                preset.id().to_string(),
                labels.0.to_string(),
                labels.1.to_string(),
                self.active_preset == preset.id(),
                cx,
            ));
        }
        let user_presets = self.preset_store.user.clone();
        for preset in user_presets {
            rows.push(
                self.preset_row(
                    preset.id.clone(),
                    preset.name.clone(),
                    match self.locale {
                        Locale::En => "User preset",
                        Locale::Ru => "Пользовательский пресет",
                    }
                    .to_string(),
                    self.active_preset == preset.id,
                    cx,
                ),
            );
        }
        let editing_name = matches!(self.editing, Some(Editing::PresetName));
        let name_text = if editing_name {
            format!("{}│", self.edit_buffer)
        } else if self.preset_name.is_empty() {
            t.preset_name_placeholder.to_string()
        } else {
            self.preset_name.clone()
        };
        let mut name_field = div()
            .id("preset-name")
            .flex_1()
            .h(px(30.))
            .flex()
            .items_center()
            .px(px(10.))
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if editing_name {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .bg(rgb(theme::FIELD))
            .text_sm()
            .cursor_text()
            .text_color(rgb(if self.preset_name.is_empty() && !editing_name {
                theme::MUTED
            } else {
                theme::TEXT
            }))
            .child(name_text);
        name_field = name_field.on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
            this.edit_value(Editing::PresetName, this.preset_name.clone(), window, cx);
        }));
        let can_save = !self.preset_name.trim().is_empty();
        let mut save = div()
            .id("preset-save")
            .h(px(30.))
            .px(px(12.))
            .flex()
            .items_center()
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if can_save {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .bg(rgb(theme::SURFACE_RAISED))
            .text_sm()
            .text_color(rgb(if can_save { theme::TEXT } else { theme::MUTED }))
            .opacity(if can_save { 1.0 } else { 0.5 });
        if can_save {
            save = save
                .cursor_pointer()
                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                    this.finish_inline_edit(cx);
                    this.save_user_preset(cx);
                }));
        }
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(name_field)
                    .child(save.child(t.preset_save)),
            )
            .children(rows)
            .when(!self.preset_store.hidden_stock.is_empty(), |this| {
                this.child(
                    div().flex().child(
                        div()
                            .id("preset-restore")
                            .px(px(12.))
                            .py(px(4.))
                            .rounded(px(8.))
                            .border_1()
                            .border_dashed()
                            .border_color(rgb(theme::BORDER))
                            .text_size(px(13.))
                            .text_color(rgb(theme::MUTED))
                            .cursor_pointer()
                            .hover(|style| {
                                style
                                    .border_color(rgb(theme::PRIMARY))
                                    .text_color(rgb(theme::TEXT))
                            })
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.restore_stock_presets(cx)
                            }))
                            .child(match self.locale {
                                Locale::En => format!(
                                    "{} ({})",
                                    t.preset_restore,
                                    self.preset_store.hidden_stock.len()
                                ),
                                Locale::Ru => format!(
                                    "{} ({})",
                                    t.preset_restore,
                                    self.preset_store.hidden_stock.len()
                                ),
                            }),
                    ),
                )
            })
            .child(
                div()
                    .text_size(px(13.))
                    .text_color(rgb(theme::MUTED))
                    .child(t.preset_local_note),
            )
            .into_any_element()
    }

    fn preset_row(
        &mut self,
        id: String,
        name: String,
        description: String,
        active: bool,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let apply_id = id.clone();
        let delete_id = id.clone();
        let delete_active = active;
        div()
            .id(SharedString::from(format!("preset-{id}")))
            .flex()
            .overflow_hidden()
            .rounded(px(12.))
            .border_1()
            .border_color(rgb(if active {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .bg(rgb(theme::SURFACE_STRONG))
            .child(
                div()
                    .id(SharedString::from(format!("preset-apply-{id}")))
                    .flex()
                    .flex_col()
                    .items_start()
                    .gap(px(4.))
                    .flex_1()
                    .min_w(px(0.))
                    .px(px(12.))
                    .py(px(8.))
                    .cursor_pointer()
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.load_preset_id(&apply_id, cx);
                    }))
                    .child(div().text_sm().text_color(rgb(theme::TEXT)).child(name))
                    .child(
                        div()
                            .text_size(px(13.))
                            .line_height(px(17.55))
                            .text_color(rgb(theme::MUTED))
                            .child(description),
                    ),
            )
            .child(
                div()
                    .id(SharedString::from(format!("preset-delete-{id}")))
                    .w(px(28.))
                    .flex()
                    .flex_shrink_0()
                    .items_center()
                    .justify_center()
                    .border_l_1()
                    .border_color(rgb(theme::BORDER))
                    .text_color(rgb(theme::MUTED))
                    .cursor_pointer()
                    .hover(|style| {
                        style
                            .bg(rgb(theme::SURFACE_RAISED))
                            .text_color(rgb(theme::TEXT))
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        cx.stop_propagation();
                        this.delete_preset(&delete_id, delete_active, cx);
                    }))
                    .child(icon(Icon::X, 13.)),
            )
            .into_any_element()
    }

    fn load_preset_id(&mut self, id: &str, cx: &mut Context<Self>) {
        self.finish_inline_edit(cx);
        if let Some(preset) = StockPreset::all()
            .into_iter()
            .find(|preset| preset.id() == id)
        {
            self.load_preset(preset, cx);
            return;
        }
        self.load_user_preset(id, cx);
    }

    fn load_user_preset(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(preset) = self.preset_store.user(id).cloned() else {
            return;
        };
        let text = serde_json::json!({"nodes": preset.nodes}).to_string();
        match parity::nodes_from_json(&text) {
            Ok(nodes) => {
                self.nodes = nodes;
                self.next_id = self.nodes.iter().map(|node| node.id).max().unwrap_or(0) + 1;
                self.selected = None;
                self.active_preset = id.to_string();
                self.result = None;
                self.adopt_imported_paths();
                self.notice = Some(format!("{} {}", self.t().preset_applied, preset.name));
            }
            Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
        }
        cx.notify();
    }

    fn save_user_preset(&mut self, cx: &mut Context<Self>) {
        let name = self.preset_name.trim().to_string();
        if name.is_empty() {
            return;
        }
        let nodes = serde_json::from_str::<serde_json::Value>(&parity::nodes_json(&self.nodes))
            .ok()
            .and_then(|value| {
                value
                    .get("nodes")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
            })
            .unwrap_or_default();
        let preset = self.preset_store.save_user(&name, nodes);
        self.active_preset = preset.id.clone();
        self.preset_name.clear();
        self.editing = None;
        self.persist_presets();
        self.notice = Some(format!("{} {}", self.t().preset_saved, preset.name));
        cx.notify();
    }

    fn delete_preset(&mut self, id: &str, active: bool, cx: &mut Context<Self>) {
        self.preset_store.delete(id);
        if active {
            self.active_preset.clear();
        }
        self.persist_presets();
        cx.notify();
    }

    fn restore_stock_presets(&mut self, cx: &mut Context<Self>) {
        self.preset_store.restore_stock();
        self.persist_presets();
        cx.notify();
    }

    fn persist_presets(&mut self) {
        if let Err(error) = preset_store::save_to(&preset_store::path(), &self.preset_store) {
            self.notice = Some(format!("{}: {error}", self.t().preset_error));
        }
    }

    fn preview_compare_controls(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let before = self.preview_before;
        let button = |label: &'static str, active: bool, id: &'static str| {
            div()
                .id(id)
                .px(px(7.))
                .py(px(3.))
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(if active {
                    theme::PRIMARY
                } else {
                    theme::BORDER
                }))
                .bg(rgb(if active {
                    theme::SURFACE_STRONG
                } else {
                    theme::SURFACE
                }))
                .text_xs()
                .cursor_pointer()
                .child(label)
        };
        div()
            .flex()
            .items_center()
            .gap(px(4.))
            .child(
                button(t.preview_before, before, "compare-before").on_click(cx.listener(
                    |this, _: &ClickEvent, _, cx| {
                        this.preview_before = true;
                        cx.notify();
                    },
                )),
            )
            .child(
                button(t.preview_after, !before, "compare-after").on_click(cx.listener(
                    |this, _: &ClickEvent, _, cx| {
                        this.preview_before = false;
                        cx.notify();
                    },
                )),
            )
            .into_any_element()
    }

    fn preview_zoom_controls(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let zoom = self.preview_zoom;
        let button = |label: String, id: &'static str| {
            div()
                .id(id)
                .px(px(7.))
                .py(px(3.))
                .rounded(px(8.))
                .border_1()
                .border_color(rgb(theme::BORDER))
                .bg(rgb(theme::SURFACE_STRONG))
                .text_xs()
                .cursor_pointer()
                .hover(|style| style.bg(rgb(theme::FIELD)))
                .child(label)
        };
        div()
            .flex()
            .items_center()
            .gap(px(4.))
            .child(button("−".to_string(), "zoom-out").on_click(cx.listener(
                |this, _: &ClickEvent, _, cx| {
                    this.preview_zoom = (this.preview_zoom / 1.25).clamp(0.25, 8.0);
                    if this.preview_zoom <= 1.0 {
                        this.preview_pan = (0.0, 0.0);
                    }
                    cx.notify();
                },
            )))
            .child(
                button(format!("{:.0}%", zoom * 100.0), "zoom-value").on_click(cx.listener(
                    |this, _: &ClickEvent, _, cx| {
                        this.preview_zoom = 1.0;
                        this.preview_pan = (0.0, 0.0);
                        cx.notify();
                    },
                )),
            )
            .child(button("+".to_string(), "zoom-in").on_click(cx.listener(
                |this, _: &ClickEvent, _, cx| {
                    this.preview_zoom = (this.preview_zoom * 1.25).clamp(0.25, 8.0);
                    if this.preview_zoom <= 1.0 {
                        this.preview_pan = (0.0, 0.0);
                    }
                    cx.notify();
                },
            )))
            .into_any_element()
    }

    fn run_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let diagnostics = self.diagnostics();
        let errors = diagnostics
            .iter()
            .filter(|diagnostic| diagnostic.severity == Severity::Error)
            .count();
        let warnings = diagnostics.len() - errors;
        let diag_strings = i18n::diagnostic_strings(self.locale);
        let mut diag_title = diag_strings.title.to_string();
        if errors > 0 {
            diag_title.push_str(&format!(" · {}: {errors}", diag_strings.errors));
        }
        if warnings > 0 {
            diag_title.push_str(&format!(" · {}: {warnings}", diag_strings.warnings));
        }
        let preflight = self.preflight();
        let busy = self.running.is_some() || self.plugin_pending || self.extracting;
        let selected_device = match self.settings.device {
            DeviceChoice::Auto if self.runtime.cuda_libraries => t.device_nvidia,
            DeviceChoice::Auto => t.device_cpu,
            DeviceChoice::Nvidia => t.device_nvidia,
            DeviceChoice::Cpu => t.device_cpu,
        };
        let (status_text, status_color) = if !self.runtime.loaded {
            (
                format!(
                    "{}: {}",
                    t.runtime_missing,
                    self.runtime.error.as_deref().unwrap_or(t.runtime)
                ),
                theme::DANGER,
            )
        } else if self.settings.device == DeviceChoice::Nvidia && !self.runtime.cuda_libraries {
            (
                format!("{} · {}", selected_device, t.model_missing),
                theme::WARNING,
            )
        } else {
            (
                format!("{} · {selected_device}", t.run_local),
                theme::SUCCESS,
            )
        };
        let source = self
            .source
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| t.no_image.to_string());
        let output = self
            .output
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "—".into());
        let model = self
            .nodes
            .iter()
            .find_map(|node| match &node.node {
                EditorNode::Upscale { model, .. } => Some(model_name(model)),
                _ => None,
            })
            .unwrap_or_else(|| t.run_no_model.to_string());
        let mut progress_children = Vec::new();
        if let Some(running) = &self.running {
            let fraction = if running.total == 0 {
                0.0
            } else {
                let within = if running.tiles_total == 0 {
                    0.0
                } else {
                    running.tiles_done as f32 / running.tiles_total as f32
                };
                ((running.file.saturating_sub(1) as f32 + within) / running.total as f32)
                    .clamp(0.0, 1.0)
            };
            let mut chips = vec![
                format!("{} / {}", running.file.max(1), running.total.max(1)),
                stage_label(running.stage, self.locale).to_string(),
            ];
            if running.tiles_total > 0 {
                chips.push(format!("{} / {}", running.tiles_done, running.tiles_total));
            }
            if let Some(device) = &running.device {
                chips.push(device.clone());
            }
            if !running.current.is_empty() {
                chips.push(running.current.clone());
            }
            chips.push(format!("{:.1}s", running.started.elapsed().as_secs_f32()));
            progress_children.push(
                div()
                    .h(px(6.))
                    .w_full()
                    .overflow_hidden()
                    .rounded_full()
                    .bg(rgb(theme::SUNKEN))
                    .child(
                        div()
                            .h_full()
                            .w(relative(fraction))
                            .rounded_full()
                            .bg(rgb(theme::PRIMARY)),
                    )
                    .into_any_element(),
            );
            progress_children.push(
                div()
                    .text_size(px(13.))
                    .text_color(rgb(theme::MUTED))
                    .child(stage_label(running.stage, self.locale))
                    .into_any_element(),
            );
            progress_children.push(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.))
                    .children(chips.into_iter().map(|chip| {
                        div()
                            .px(px(8.))
                            .py(px(1.))
                            .rounded(px(8.))
                            .bg(rgb(theme::SURFACE_RAISED))
                            .text_size(px(12.))
                            .text_color(rgb(theme::MUTED))
                            .child(chip)
                            .into_any_element()
                    }))
                    .into_any_element(),
            );
            if let Some(error) = &self.notice {
                progress_children.push(
                    div()
                        .text_size(px(13.))
                        .text_color(rgb(theme::DANGER))
                        .child(error.clone())
                        .into_any_element(),
                );
            }
            let _ = running;
        }
        let mut device_buttons = Vec::new();
        for (choice, label) in [
            (DeviceChoice::Auto, t.device_auto),
            (DeviceChoice::Nvidia, t.device_nvidia),
            (DeviceChoice::Cpu, t.device_cpu),
        ] {
            let active = self.settings.device == choice;
            device_buttons.push(
                div()
                    .id(SharedString::from(format!("run-device-{choice:?}")))
                    .px(px(8.))
                    .py(px(3.))
                    .rounded(px(8.))
                    .cursor_pointer()
                    .text_size(px(12.))
                    .bg(rgb(if active {
                        theme::SURFACE_RAISED
                    } else {
                        theme::SURFACE
                    }))
                    .border_1()
                    .border_color(rgb(if active {
                        theme::BORDER_STRONG
                    } else {
                        theme::BORDER
                    }))
                    .text_color(rgb(if active { theme::TEXT } else { theme::MUTED }))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.set_device(choice, cx)),
                    )
                    .child(label)
                    .into_any_element(),
            );
        }

        let result_controls = self.preview_zoom_controls(cx);
        let source_controls = self.preview_zoom_controls(cx);
        let compare_controls = self.preview_compare_controls(cx);
        let before_preview = if self.preview_before {
            self.source_preview.clone()
        } else {
            None
        };
        let preview = match &self.result {
            Some(result) => {
                let (shown, width, height) = match &before_preview {
                    Some((image, width, height)) => (image.clone(), *width, *height),
                    None => (result.preview.clone(), result.width, result.height),
                };
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(compare_controls)
                            .child(div().flex_1())
                            .child(result_controls),
                    )
                    .child(
                        div()
                            .id("result-preview")
                            .relative()
                            .flex()
                            .items_center()
                            .justify_center()
                            .w_full()
                            .h(px(260.))
                            .overflow_hidden()
                            .rounded(px(12.))
                            .bg(rgb(theme::SUNKEN))
                            .cursor(if self.preview_zoom > 1.0 {
                                CursorStyle::OpenHand
                            } else {
                                CursorStyle::Arrow
                            })
                            .on_scroll_wheel(cx.listener(
                                |this, event: &ScrollWheelEvent, _, cx| {
                                    let delta = match event.delta {
                                        ScrollDelta::Pixels(delta) => f32::from(delta.y),
                                        ScrollDelta::Lines(delta) => delta.y * 24.0,
                                    };
                                    let next = (this.preview_zoom * (1.0 + delta * 0.0025))
                                        .clamp(0.25, 8.0);
                                    if (next - this.preview_zoom).abs() > 0.001 {
                                        this.preview_zoom = next;
                                        if next <= 1.000_1 {
                                            this.preview_pan = (0.0, 0.0);
                                        }
                                        cx.notify();
                                    }
                                },
                            ))
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|this, event: &MouseDownEvent, _, _| {
                                    if this.preview_zoom > 1.0 {
                                        this.preview_drag = Some((
                                            f32::from(event.position.x),
                                            f32::from(event.position.y),
                                            this.preview_pan.0,
                                            this.preview_pan.1,
                                        ));
                                    }
                                }),
                            )
                            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                                if let Some((start_x, start_y, pan_x, pan_y)) = this.preview_drag
                                    && event.dragging()
                                {
                                    this.preview_pan = (
                                        pan_x + f32::from(event.position.x) - start_x,
                                        pan_y + f32::from(event.position.y) - start_y,
                                    );
                                    cx.notify();
                                }
                            }))
                            .on_mouse_up(
                                MouseButton::Left,
                                cx.listener(|this, _, _, _| this.preview_drag = None),
                            )
                            .child(
                                img(shown)
                                    .object_fit(ObjectFit::Contain)
                                    .flex_shrink_0()
                                    .w(px(self.right_width * self.preview_zoom))
                                    .h(px(260. * self.preview_zoom))
                                    .relative()
                                    .left(px(self.preview_pan.0))
                                    .top(px(self.preview_pan.1)),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(rgb(theme::MUTED))
                            .child(format!(
                                "{}×{} · {} · {} · {:.1}s",
                                width,
                                height,
                                result.device,
                                result.path.display(),
                                result.elapsed.as_secs_f32()
                            )),
                    )
                    .into_any_element()
            }
            None => match &self.source_preview {
                Some((preview, width, height)) => div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(source_controls)
                    .child(
                        div()
                            .w_full()
                            .h(px(220.))
                            .overflow_hidden()
                            .rounded(px(12.))
                            .bg(rgb(theme::SUNKEN))
                            .child(
                                img(preview.clone())
                                    .object_fit(ObjectFit::Contain)
                                    .w(px(self.right_width * self.preview_zoom))
                                    .h(px(220. * self.preview_zoom)),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(12.))
                            .text_color(rgb(theme::MUTED))
                            .child(format!("{width}×{height}")),
                    )
                    .into_any_element(),
                None => div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .h(px(160.))
                    .rounded(px(12.))
                    .bg(rgb(theme::SUNKEN))
                    .text_size(px(12.))
                    .text_color(rgb(theme::MUTED))
                    .child(t.preview_empty)
                    .into_any_element(),
            },
        };
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .text_size(px(13.))
                    .text_color(rgb(theme::MUTED))
                    .child(t.run_local),
            )
            .child(
                div()
                    .h(px(32.))
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(10.))
                    .rounded(px(8.))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .bg(rgb(theme::FIELD))
                    .child(
                        div()
                            .size(px(7.))
                            .flex_shrink_0()
                            .rounded_full()
                            .bg(rgb(status_color)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w(px(0.))
                            .overflow_hidden()
                            .text_size(px(13.))
                            .child(status_text),
                    )
                    .child(
                        div()
                            .id("run-runtime-refresh")
                            .flex_shrink_0()
                            .cursor_pointer()
                            .text_color(rgb(theme::MUTED))
                            .hover(|style| style.text_color(rgb(theme::TEXT)))
                            .child(icon(Icon::Refresh, 14.))
                            .on_click(
                                cx.listener(|this, _: &ClickEvent, _, cx| this.refresh_runtime(cx)),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(8.))
                    .child(self.run_action_button(
                        Some(Icon::Play),
                        t.run_start,
                        true,
                        !busy && !self.extracting,
                        cx,
                        |this, cx| this.start_run(cx),
                    ))
                    .child(self.run_action_button(
                        Some(Icon::Refresh),
                        t.run_resume,
                        false,
                        false,
                        cx,
                        |_, _| {},
                    ))
                    .child(self.run_action_button(
                        Some(Icon::Stop),
                        t.run_stop,
                        false,
                        self.running.is_some(),
                        cx,
                        |this, cx| this.cancel(cx),
                    )),
            )
            .when(!diagnostics.is_empty(), |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(8.))
                        .child(
                            div()
                                .text_size(px(13.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_color(rgb(theme::MUTED))
                                .child(diag_title),
                        )
                        .child(self.diagnostic_list(&diagnostics, true)),
                )
            })
            .when_some(preflight, |this, issue| {
                this.child(
                    div()
                        .text_size(px(13.))
                        .text_color(rgb(theme::DANGER))
                        .child(issue),
                )
            })
            .children(progress_children)
            .when(!self.run_log.is_empty(), |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SUNKEN))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.))
                                .px(px(10.))
                                .pt(px(6.))
                                .child(
                                    div()
                                        .flex_1()
                                        .text_size(px(13.))
                                        .text_color(rgb(theme::MUTED))
                                        .child(t.run_journal),
                                )
                                .child(
                                    div()
                                        .id("run-journal-clear")
                                        .cursor_pointer()
                                        .text_color(rgb(theme::MUTED))
                                        .hover(|style| style.text_color(rgb(theme::TEXT)))
                                        .child(icon(Icon::X, 13.))
                                        .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                            this.run_log.clear();
                                            cx.notify();
                                        })),
                                ),
                        )
                        .child(
                            div()
                                .id("run-log")
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .max_h(px(150.))
                                .overflow_y_scroll()
                                .px(px(10.))
                                .pb(px(8.))
                                .text_size(px(12.))
                                .text_color(rgb(theme::MUTED))
                                .children(
                                    self.run_log
                                        .iter()
                                        .map(|line| div().child(line.clone()).into_any_element()),
                                ),
                        ),
                )
            })
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .pt(px(4.))
                    .border_t_1()
                    .border_color(rgb(theme::BORDER))
                    .child(self.info_row(t.source_folder, source))
                    .child(self.info_row(t.output_folder, output))
                    .child(self.info_row(t.model, model))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.))
                            .child(
                                div()
                                    .text_size(px(12.))
                                    .text_color(rgb(theme::MUTED))
                                    .child(t.device),
                            )
                            .children(device_buttons),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.))
                                    .overflow_hidden()
                                    .text_size(px(12.))
                                    .text_color(rgb(theme::MUTED))
                                    .child(format!(
                                        "{} · {} {}",
                                        self.models_dir.display(),
                                        self.models.len(),
                                        match self.locale {
                                            Locale::En => "models",
                                            Locale::Ru => "моделей",
                                        }
                                    )),
                            )
                            .child(self.text_button(
                                t.open_models_folder,
                                false,
                                true,
                                cx,
                                |this, cx| this.reveal_models(cx),
                            )),
                    ),
            )
            .child(preview)
            .into_any_element()
    }

    fn run_action_button(
        &self,
        button_icon: Option<Icon>,
        label: &'static str,
        primary: bool,
        enabled: bool,
        cx: &mut Context<Self>,
        action: impl Fn(&mut Self, &mut Context<Self>) + 'static,
    ) -> AnyElement {
        static RUN_BUTTON_SEQUENCE: std::sync::atomic::AtomicUsize =
            std::sync::atomic::AtomicUsize::new(0);
        let id = RUN_BUTTON_SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut element = div()
            .id(SharedString::from(format!("run-button-{id}")))
            .flex()
            .items_center()
            .justify_center()
            .gap(px(6.))
            .h(px(32.))
            .px(px(12.))
            .rounded(px(8.))
            .border_1()
            .border_color(rgb(if primary {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .bg(rgb(if primary {
                theme::PRIMARY
            } else {
                theme::SURFACE_RAISED
            }))
            .text_sm()
            .text_color(rgb(if enabled { theme::TEXT } else { theme::MUTED }))
            .opacity(if enabled { 1.0 } else { 0.45 });
        if let Some(icon_name) = button_icon {
            element = element.child(icon_with(
                icon_name,
                14.,
                if enabled { theme::TEXT } else { theme::MUTED },
            ));
        }
        if enabled {
            let action = std::sync::Arc::new(action);
            element = element.cursor_pointer().on_click(cx.listener(
                move |this, _: &ClickEvent, _, cx| {
                    this.finish_inline_edit(cx);
                    action(this, cx);
                },
            ));
        }
        element.child(label).into_any_element()
    }

    fn plugins_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(t.tab_plugins),
            )
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(theme::MUTED))
                    .child(t.plugin_page_note),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.text_button(t.check_plugin, false, true, cx, |this, cx| {
                            this.check_plugin(cx)
                        }),
                    )
                    .child(self.text_button(
                        t.apply_plugin,
                        true,
                        !self.plugin_pending,
                        cx,
                        |this, cx| this.apply_plugin(cx),
                    )),
            )
            .when(self.plugin_pending, |this| {
                this.child(
                    div()
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(t.plugin_applied),
                )
            })
            .into_any_element()
    }

    fn check_plugin(&mut self, cx: &mut Context<Self>) {
        let Some(path) = pick_plugin_manifest(self.t().check_plugin) else {
            return;
        };
        let size = std::fs::metadata(&path).map(|data| data.len()).unwrap_or(0);
        if size > compat::MAX_MANIFEST_BYTES as u64 {
            self.notice = Some(format!(
                "{} {}",
                self.t().plugin_manifest_error,
                compat::ManifestError::TooLarge(size as usize)
            ));
            cx.notify();
            return;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                self.notice = Some(format!("{}: {error}", self.t().plugin_manifest_error));
                cx.notify();
                return;
            }
        };
        self.notice = Some(match compat::parse_manifest(&text) {
            Ok(manifest) => format!(
                "{} {} · {} {}",
                self.t().plugin_manifest_ok,
                manifest.name,
                self.t().plugin_requires,
                i18n::host_text(self.locale, compat::host_requirement(&manifest))
            ),
            Err(error) => format!("{} {error}", self.t().plugin_manifest_error),
        });
        cx.notify();
    }

    fn apply_plugin(&mut self, cx: &mut Context<Self>) {
        if self.running.is_some() || self.plugin_pending {
            self.notice = Some(self.t().stop_first.to_string());
            cx.notify();
            return;
        }
        let Some(manifest_path) = pick_plugin_manifest(self.t().apply_plugin) else {
            return;
        };
        let manifest_path = absolute_path(&manifest_path);
        let size = std::fs::metadata(&manifest_path)
            .map(|data| data.len())
            .unwrap_or(0);
        if size > compat::MAX_MANIFEST_BYTES as u64 {
            self.notice = Some(format!(
                "{} {}",
                self.t().plugin_manifest_error,
                compat::ManifestError::TooLarge(size as usize)
            ));
            cx.notify();
            return;
        }
        let text = match std::fs::read_to_string(&manifest_path) {
            Ok(text) => text,
            Err(error) => {
                self.notice = Some(format!("{}: {error}", self.t().plugin_run_failed));
                cx.notify();
                return;
            }
        };
        let manifest = match compat::parse_manifest(&text) {
            Ok(manifest) => manifest,
            Err(error) => {
                self.notice = Some(format!("{} {error}", self.t().plugin_manifest_error));
                cx.notify();
                return;
            }
        };
        if manifest.sandbox != compat::Sandbox::Worker
            || !manifest.caps.iter().any(|cap| cap == "pipeline")
        {
            self.notice = Some(format!(
                "{} {}",
                self.t().plugin_needs,
                i18n::host_text(self.locale, compat::host_requirement(&manifest))
            ));
            cx.notify();
            return;
        }
        let Some(host) = plugin_host_path() else {
            self.notice = Some(self.t().plugin_host_missing.to_string());
            cx.notify();
            return;
        };
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        let temp =
            std::env::temp_dir().join(format!("mangascale-plugin-{}-{stamp}", std::process::id()));
        if let Err(error) = std::fs::create_dir_all(&temp) {
            self.notice = Some(format!("{} {error}", self.t().plugin_run_failed));
            cx.notify();
            return;
        }
        let config_path = temp.join("config-in.json");
        let output_path = temp.join("config-out.json");
        if let Err(error) = std::fs::write(&config_path, parity::config_json(&self.nodes)) {
            let _ = std::fs::remove_dir_all(&temp);
            self.notice = Some(format!("{} {error}", self.t().plugin_run_failed));
            cx.notify();
            return;
        }
        let plugin_dir = manifest_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_default();
        let host_dir = host.parent().map(Path::to_path_buf).unwrap_or_default();
        if [&plugin_dir, &host_dir, &temp]
            .iter()
            .any(|path| path.to_string_lossy().chars().any(|c| c == ',' || c == '*'))
        {
            let _ = std::fs::remove_dir_all(&temp);
            self.notice = Some(format!(
                "{} path contains ',' or '*'",
                self.t().plugin_run_failed
            ));
            cx.notify();
            return;
        }
        let node = std::env::var("MANGASCALE_NODE").unwrap_or_else(|_| "node".to_string());
        let name = manifest.name.clone();
        let args = vec![
            "--experimental-permission".to_string(),
            "--allow-worker".to_string(),
            format!("--allow-fs-read={}", plugin_dir.display()),
            format!("--allow-fs-read={}", host_dir.display()),
            format!("--allow-fs-read={}", temp.display()),
            format!("--allow-fs-write={}", temp.display()),
            host.to_string_lossy().into_owned(),
            manifest_path.to_string_lossy().into_owned(),
            config_path.to_string_lossy().into_owned(),
            output_path.to_string_lossy().into_owned(),
        ];
        self.plugin_pending = true;
        self.notice = None;
        self.push_log(format!("plugin: {name}"));
        cx.notify();
        let task = cx.background_spawn(async move {
            let output = std::process::Command::new(node).args(&args).output();
            let result = match output {
                Ok(output) if output.status.success() => {
                    let size = std::fs::metadata(&output_path)
                        .map(|data| data.len())
                        .unwrap_or(0);
                    if size > MAX_PRESET_BYTES {
                        Err(format!(
                            "plugin config is {size} bytes; the limit is {MAX_PRESET_BYTES}"
                        ))
                    } else {
                        std::fs::read_to_string(&output_path).map_err(|error| error.to_string())
                    }
                }
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    let lines: Vec<&str> = stderr
                        .lines()
                        .filter(|line| {
                            !line.contains("SecurityWarning")
                                && !line.starts_with("(Use ")
                                && !line.starts_with("(node:")
                        })
                        .collect();
                    Err(lines
                        .iter()
                        .find_map(|line| line.strip_prefix("plugin host: "))
                        .or_else(|| lines.first().copied())
                        .unwrap_or("plugin host failed")
                        .to_string())
                }
                Err(error) => Err(error.to_string()),
            };
            let _ = std::fs::remove_dir_all(&temp);
            result
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            this.update(cx, |workspace, cx| {
                workspace.plugin_pending = false;
                match result {
                    Ok(text) => match parity::nodes_from_json(&text) {
                        Ok(nodes) => {
                            workspace.nodes = nodes;
                            workspace.next_id = workspace
                                .nodes
                                .iter()
                                .map(|node| node.id)
                                .max()
                                .unwrap_or(0)
                                + 1;
                            workspace.selected = None;
                            workspace.adopt_imported_paths();
                            workspace.notice =
                                Some(format!("{} {name}", workspace.t().plugin_applied));
                            workspace.push_log(format!("plugin ok: {name}"));
                        }
                        Err(error) => {
                            workspace.notice =
                                Some(format!("{} {error}", workspace.t().plugin_run_failed));
                        }
                    },
                    Err(detail) => {
                        workspace.notice =
                            Some(format!("{} {detail}", workspace.t().plugin_run_failed));
                        workspace.push_log(format!("plugin error: {detail}"));
                    }
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn settings_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let label = match self.settings.language {
            LanguageChoice::System => t.language_system,
            LanguageChoice::English => t.language_english,
            LanguageChoice::Russian => t.language_russian,
        };
        let mut items = Vec::new();
        for (choice, text) in [
            (LanguageChoice::System, t.language_system),
            (LanguageChoice::English, t.language_english),
            (LanguageChoice::Russian, t.language_russian),
        ] {
            let active = self.settings.language == choice;
            items.push(
                div()
                    .id(SharedString::from(format!("language-{choice:?}")))
                    .px(px(12.))
                    .py(px(8.))
                    .rounded(px(8.))
                    .cursor_pointer()
                    .text_sm()
                    .text_color(rgb(if active { theme::PRIMARY } else { theme::TEXT }))
                    .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                    .child(text)
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.language_menu = false;
                        this.set_language(choice, cx);
                    }))
                    .into_any_element(),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .text_sm()
                    .text_color(rgb(theme::TEXT))
                    .child(t.language),
            )
            .child(
                div()
                    .id("language-select")
                    .h(px(30.))
                    .w_full()
                    .flex()
                    .items_center()
                    .justify_between()
                    .px(px(10.))
                    .rounded(px(8.))
                    .border_1()
                    .border_color(rgb(if self.language_menu {
                        theme::PRIMARY
                    } else {
                        theme::BORDER
                    }))
                    .bg(rgb(theme::FIELD))
                    .text_sm()
                    .cursor_pointer()
                    .child(label)
                    .child(
                        div()
                            .text_color(rgb(theme::MUTED))
                            .child(icon(Icon::ChevronDown, 12.)),
                    )
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.language_menu = !this.language_menu;
                        cx.notify();
                    })),
            )
            .when(self.language_menu, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.))
                        .p(px(4.))
                        .rounded(px(12.))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .bg(rgb(theme::SURFACE_STRONG))
                        .children(items),
                )
            })
            .into_any_element()
    }

    fn select_step(&mut self, delta: isize, cx: &mut Context<Self>) {
        if self.nodes.is_empty() {
            return;
        }
        let current = self
            .selected
            .and_then(|id| self.nodes.iter().position(|node| node.id == id))
            .unwrap_or(0);
        let next = (current as isize + delta).clamp(0, self.nodes.len() as isize - 1) as usize;
        self.selected = Some(self.nodes[next].id);
        self.panel = PanelTab::Instructions;
        cx.notify();
    }

    fn toggle_selected(&mut self, cx: &mut Context<Self>) {
        if self.selected.is_none() {
            self.selected = self.nodes.first().map(|node| node.id);
        }
        if let Some(selected) = self.selected
            && let Some(node) = self.nodes.iter_mut().find(|node| node.id == selected)
        {
            node.collapsed = !node.collapsed;
        }
        cx.notify();
    }

    fn toggle_all(&mut self, cx: &mut Context<Self>) {
        let collapse = self.nodes.iter().any(|node| !node.collapsed);
        for node in &mut self.nodes {
            node.collapsed = collapse;
        }
        cx.notify();
    }

    fn cycle_language(&mut self, cx: &mut Context<Self>) {
        let choice = match self.settings.language {
            LanguageChoice::System => LanguageChoice::English,
            LanguageChoice::English => LanguageChoice::Russian,
            LanguageChoice::Russian => LanguageChoice::System,
        };
        self.set_language(choice, cx);
    }

    fn set_language(&mut self, choice: LanguageChoice, cx: &mut Context<Self>) {
        self.settings.language = choice;
        self.locale = i18n::resolve(choice, &self.system_languages);
        self.save_settings();
        cx.notify();
    }

    fn refresh_runtime(&mut self, cx: &mut Context<Self>) {
        self.runtime = inference::runtime_status();
        self.models = inference::scan_models(&self.models_dir);
        self.notice = None;
        cx.notify();
    }

    fn set_device(&mut self, device: DeviceChoice, cx: &mut Context<Self>) {
        self.settings.device = device;
        self.save_settings();
        cx.notify();
    }

    fn reveal_models(&mut self, cx: &mut Context<Self>) {
        if self.models_dir.exists() {
            #[cfg(windows)]
            {
                let _ = std::process::Command::new("explorer")
                    .arg(&self.models_dir)
                    .spawn();
            }
            self.notice = Some(self.models_dir.display().to_string());
        }
        self.models = inference::scan_models(&self.models_dir);
        cx.notify();
    }

    fn save_settings(&mut self) {
        if let Err(error) = settings::save_to(&settings::settings_path(), &self.settings) {
            self.settings_error = Some(error);
        }
    }
}

impl gpui::Focusable for Workspace {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl Render for Workspace {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(theme::BG))
            .text_color(rgb(theme::TEXT))
            .key_context("Editor")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(|this, event: &KeyDownEvent, _, cx| this.key_input(event, cx)))
            .on_action(cx.listener(|this, _: &RunNow, _, cx| this.start_run(cx)))
            .on_action(cx.listener(|this, _: &CancelNow, _, cx| this.cancel(cx)))
            .on_action(cx.listener(|this, _: &OpenSource, _, cx| this.choose_source(cx)))
            .on_action(cx.listener(|this, _: &OpenOutput, _, cx| this.choose_output(cx)))
            .on_action(cx.listener(|this, _: &ShowInstructions, _, cx| {
                this.panel = PanelTab::Instructions;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ShowCode, _, cx| {
                this.panel = PanelTab::Code;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ShowPresets, _, cx| {
                this.panel = PanelTab::Presets;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ShowRun, _, cx| {
                this.panel = PanelTab::Run;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ShowSettings, _, cx| {
                this.panel = PanelTab::Settings;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleSelected, _, cx| this.toggle_selected(cx)))
            .on_action(cx.listener(|this, _: &ToggleAll, _, cx| this.toggle_all(cx)))
            .on_action(cx.listener(|this, _: &SelectPrevious, _, cx| this.select_step(-1, cx)))
            .on_action(cx.listener(|this, _: &SelectNext, _, cx| this.select_step(1, cx)))
            .on_action(cx.listener(|this, _: &ToggleLeft, _, cx| {
                this.show_left = !this.show_left;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &ToggleRight, _, cx| {
                this.show_right = !this.show_right;
                cx.notify();
            }))
            .on_action(cx.listener(|this, _: &CycleLanguage, _, cx| this.cycle_language(cx)))
            .on_action(cx.listener(|this, _: &MoveNodeUp, _, cx| {
                if let Some(id) = this.selected {
                    this.move_node(id, -1, cx);
                }
            }))
            .on_action(cx.listener(|this, _: &MoveNodeDown, _, cx| {
                if let Some(id) = this.selected {
                    this.move_node(id, 1, cx);
                }
            }))
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                this.resize_move(event, window, cx)
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, event: &MouseUpEvent, window, cx| {
                    this.preview_drag = None;
                    this.end_resize(event, window, cx)
                }),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(0.))
                    .p(px(8.))
                    .when(self.show_left, |this| {
                        this.child(self.left_column(cx))
                            .child(self.splitter(true, cx))
                    })
                    .child(self.center_column(cx))
                    .when(self.show_right, |this| {
                        this.child(self.splitter(false, cx))
                            .child(self.right_column(cx))
                    }),
            )
            .when_some(self.settings_error.clone(), |this, error| {
                this.child(
                    div()
                        .px(px(12.))
                        .py(px(4.))
                        .text_xs()
                        .text_color(rgb(theme::DANGER))
                        .child(error),
                )
            })
    }
}

fn value_for_number(node: &EditorNode, field: NumField) -> Option<String> {
    Some(match (node, field) {
        (
            EditorNode::Upscale {
                exact_tiler_size, ..
            },
            NumField::TileSize,
        ) => exact_tiler_size.to_string(),
        (EditorNode::Upscale { target_scale, .. }, NumField::TargetScale) => {
            target_scale.map(fmt_f32).unwrap_or_else(|| "auto".into())
        }
        (EditorNode::Sharp { low_input, .. }, NumField::LowInput) => fmt_f32(*low_input),
        (EditorNode::Sharp { high_input, .. }, NumField::HighInput) => fmt_f32(*high_input),
        (EditorNode::Sharp { gamma, .. }, NumField::Gamma) => fmt_f32(*gamma),
        (EditorNode::Sharp { diapason_white, .. }, NumField::DiapasonWhite) => {
            fmt_f32(*diapason_white)
        }
        (EditorNode::Sharp { diapason_black, .. }, NumField::DiapasonBlack) => {
            fmt_f32(*diapason_black)
        }
        (EditorNode::Screentone { dot_size, .. }, NumField::DotSizeAt(index)) => dot_size
            .get(index as usize)
            .copied()
            .or_else(|| dot_size.last().copied())
            .unwrap_or(8)
            .to_string(),
        (EditorNode::Screentone { angle, .. }, NumField::AngleAt(index)) => angle
            .get(index as usize)
            .copied()
            .or_else(|| angle.last().copied())
            .map(fmt_f32)
            .unwrap_or_else(|| "45".into()),
        (EditorNode::Screentone { ssaa_scale, .. }, NumField::SsaaScale) => {
            ssaa_scale.map(fmt_f32).unwrap_or_else(|| "off".into())
        }
        (EditorNode::Resize { width, .. }, NumField::Width) => {
            width.map(|v| v.to_string()).unwrap_or_else(|| "—".into())
        }
        (EditorNode::Resize { height, .. }, NumField::Height) => {
            height.map(|v| v.to_string()).unwrap_or_else(|| "—".into())
        }
        (EditorNode::Resize { percent, .. }, NumField::Percent) => {
            percent.map(fmt_f32).unwrap_or_else(|| "—".into())
        }
        (EditorNode::Resize { spread_size, .. }, NumField::SpreadSize) => spread_size.to_string(),
        (EditorNode::Level { low_input, .. }, NumField::LowInput) => fmt_f32(*low_input),
        (EditorNode::Level { high_input, .. }, NumField::HighInput) => fmt_f32(*high_input),
        (EditorNode::Level { low_output, .. }, NumField::LowOutput) => fmt_f32(*low_output),
        (EditorNode::Level { high_output, .. }, NumField::HighOutput) => fmt_f32(*high_output),
        (EditorNode::Level { gamma, .. }, NumField::Gamma) => fmt_f32(*gamma),
        (EditorNode::HystNorm { blur_n, .. }, NumField::BlurN) => blur_n.to_string(),
        (EditorNode::HystNorm { window_radius, .. }, NumField::WindowRadius) => {
            window_radius.to_string()
        }
        (EditorNode::HystNorm { min_prominence, .. }, NumField::MinProminence) => {
            fmt_f32(*min_prominence)
        }
        (EditorNode::HystNorm { min_distance, .. }, NumField::MinDistance) => {
            min_distance.to_string()
        }
        (EditorNode::HystNorm { percentage, .. }, NumField::Percentage) => fmt_f32(*percentage),
        (EditorNode::Noise { a, .. }, NumField::NoiseA) => fmt_f32(*a),
        (EditorNode::Noise { b, .. }, NumField::NoiseB) => fmt_f32(*b),
        (EditorNode::Noise { alpha, .. }, NumField::NoiseAlpha) => fmt_f32(*alpha),
        (EditorNode::Noise { th_min, .. }, NumField::ThMin) => th_min.to_string(),
        (EditorNode::Noise { th_max, .. }, NumField::ThMax) => th_max.to_string(),
        (EditorNode::Noise { seed, .. }, NumField::Seed) => seed
            .map(|v| v.to_string())
            .unwrap_or_else(|| "random".into()),
        _ => return None,
    })
}

fn set_number(node: &mut EditorNode, field: NumField, text: &str) {
    let value: f32 = match text.trim().parse() {
        Ok(value) => value,
        Err(_) => return,
    };
    match (node, field) {
        (
            EditorNode::Upscale {
                exact_tiler_size, ..
            },
            NumField::TileSize,
        ) => *exact_tiler_size = value.clamp(0.0, 8192.0) as u32,
        (EditorNode::Upscale { target_scale, .. }, NumField::TargetScale) => {
            *target_scale = (value > 0.0).then_some(value.clamp(1.0, 8.0))
        }
        (EditorNode::Sharp { low_input, .. }, NumField::LowInput) => {
            *low_input = value.clamp(0.0, 255.0)
        }
        (EditorNode::Sharp { high_input, .. }, NumField::HighInput) => {
            *high_input = value.clamp(0.0, 255.0)
        }
        (EditorNode::Sharp { gamma, .. }, NumField::Gamma) => *gamma = value.clamp(0.1, 10.0),
        (EditorNode::Sharp { diapason_white, .. }, NumField::DiapasonWhite) => {
            *diapason_white = value.clamp(-1.0, 255.0)
        }
        (EditorNode::Sharp { diapason_black, .. }, NumField::DiapasonBlack) => {
            *diapason_black = value.clamp(-1.0, 255.0)
        }
        (EditorNode::Screentone { dot_size, .. }, NumField::DotSizeAt(index)) => {
            let index = index as usize;
            if dot_size.len() <= index {
                dot_size.resize(index + 1, 8);
            }
            dot_size[index] = value.clamp(1.0, 128.0) as u32;
        }
        (EditorNode::Screentone { angle, .. }, NumField::AngleAt(index)) => {
            let index = index as usize;
            if angle.len() <= index {
                angle.resize(index + 1, 45.0);
            }
            angle[index] = value.clamp(0.0, 180.0);
        }
        (EditorNode::Screentone { ssaa_scale, .. }, NumField::SsaaScale) => {
            *ssaa_scale = (value >= 1.0).then_some(value.clamp(1.0, 16.0))
        }
        (EditorNode::Resize { width, .. }, NumField::Width) => {
            *width = Some(value.clamp(0.0, 8192.0) as u32)
        }
        (EditorNode::Resize { height, .. }, NumField::Height) => {
            *height = Some(value.clamp(0.0, 8192.0) as u32)
        }
        (EditorNode::Resize { percent, .. }, NumField::Percent) => {
            *percent = Some(value.clamp(0.0, 100.0))
        }
        (EditorNode::Resize { spread_size, .. }, NumField::SpreadSize) => {
            *spread_size = value.clamp(0.0, 8192.0) as u32
        }
        (EditorNode::Level { low_input, .. }, NumField::LowInput) => {
            *low_input = value.clamp(0.0, 255.0)
        }
        (EditorNode::Level { high_input, .. }, NumField::HighInput) => {
            *high_input = value.clamp(0.0, 255.0)
        }
        (EditorNode::Level { low_output, .. }, NumField::LowOutput) => {
            *low_output = value.clamp(0.0, 255.0)
        }
        (EditorNode::Level { high_output, .. }, NumField::HighOutput) => {
            *high_output = value.clamp(0.0, 255.0)
        }
        (EditorNode::Level { gamma, .. }, NumField::Gamma) => *gamma = value.clamp(0.1, 10.0),
        (EditorNode::HystNorm { blur_n, .. }, NumField::BlurN) => {
            *blur_n = value.clamp(1.0, 32.0) as u32
        }
        (EditorNode::HystNorm { window_radius, .. }, NumField::WindowRadius) => {
            *window_radius = value.clamp(1.0, 64.0) as u32
        }
        (EditorNode::HystNorm { min_prominence, .. }, NumField::MinProminence) => {
            *min_prominence = value.clamp(0.0, 10.0)
        }
        (EditorNode::HystNorm { min_distance, .. }, NumField::MinDistance) => {
            *min_distance = value.clamp(1.0, 64.0) as u32
        }
        (EditorNode::HystNorm { percentage, .. }, NumField::Percentage) => {
            *percentage = value.clamp(0.01, 1.0)
        }
        (EditorNode::Noise { a, .. }, NumField::NoiseA) => *a = value.clamp(0.01, 10.0),
        (EditorNode::Noise { b, .. }, NumField::NoiseB) => *b = value.clamp(0.01, 10.0),
        (EditorNode::Noise { alpha, .. }, NumField::NoiseAlpha) => *alpha = value.clamp(0.0, 1.0),
        (EditorNode::Noise { th_min, .. }, NumField::ThMin) => {
            *th_min = value.clamp(0.0, 255.0) as u8
        }
        (EditorNode::Noise { th_max, .. }, NumField::ThMax) => {
            *th_max = value.clamp(0.0, 255.0) as u8
        }
        (EditorNode::Noise { seed, .. }, NumField::Seed) => *seed = Some(value as u64),
        _ => {}
    }
}

fn archive_path(source: &Path) -> PathBuf {
    let text = source.to_string_lossy();
    PathBuf::from(format!("{}.zip", text.trim_end_matches(['/', '\\'])))
}

/// Extract `${source}.zip` next to a folder reader. Entries land in a fresh
/// staging folder first; the reader folder is touched only after the complete
/// archive passed the name and size checks.
fn unarchive_zip(source: &Path) -> Result<usize, String> {
    const MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024;
    let archive = archive_path(source);
    let file =
        std::fs::File::open(&archive).map_err(|error| format!("{}: {error}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(file).map_err(|error| error.to_string())?;
    let root = if source.is_file() {
        source.parent().unwrap_or(Path::new(".")).to_path_buf()
    } else {
        source.to_path_buf()
    };
    if zip.len() > 100_000 {
        return Err("archive has more than 100000 entries".to_string());
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or_default();
    let name = root
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "archive".to_string());
    let staging = root.with_file_name(format!(".{name}.part-{}-{stamp}", std::process::id()));
    if let Err(error) = std::fs::create_dir(&staging) {
        return Err(format!("{}: {error}", staging.display()));
    }
    let mut total = 0u64;
    let mut count = 0usize;
    let result = (|| -> Result<(), String> {
        for index in 0..zip.len() {
            let mut entry = zip.by_index(index).map_err(|error| error.to_string())?;
            let entry_name = entry
                .name()
                .map(|name| name.into_owned())
                .unwrap_or_default();
            let Some(relative) = entry.enclosed_name() else {
                return Err(format!("unsafe archive entry: {entry_name}"));
            };
            total = total.saturating_add(entry.size());
            if total > MAX_BYTES {
                return Err("archive expands beyond 8 GiB".to_string());
            }
            let target = staging.join(relative);
            if entry.is_dir() {
                std::fs::create_dir_all(&target).map_err(|error| error.to_string())?;
                continue;
            }
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
            }
            let mut output = std::fs::File::create(&target)
                .map_err(|error| format!("{}: {error}", target.display()))?;
            std::io::copy(&mut entry, &mut output).map_err(|error| error.to_string())?;
            count += 1;
        }
        std::fs::create_dir_all(&root).map_err(|error| error.to_string())?;
        let root_canonical = std::fs::canonicalize(&root).map_err(|error| error.to_string())?;
        merge_extracted(&staging, &root, &root_canonical)?;
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&staging);
    result.map(|()| count)
}

fn merge_extracted(source: &Path, target: &Path, root: &Path) -> Result<(), String> {
    for entry in std::fs::read_dir(source).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let from = entry.path();
        let to = target.join(entry.file_name());
        if to.exists() {
            let resolved = std::fs::canonicalize(&to).map_err(|error| error.to_string())?;
            if !resolved.starts_with(root) {
                return Err(format!(
                    "refusing a link outside the reader folder: {}",
                    to.display()
                ));
            }
        }
        if from.is_dir() {
            std::fs::create_dir_all(&to).map_err(|error| error.to_string())?;
            merge_extracted(&from, &to, root)?;
        } else {
            if to.exists() {
                std::fs::remove_file(&to).map_err(|error| format!("{}: {error}", to.display()))?;
            }
            std::fs::rename(&from, &to).map_err(|error| format!("{}: {error}", to.display()))?;
        }
    }
    Ok(())
}

fn absolute_path(path: &Path) -> PathBuf {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    #[cfg(windows)]
    {
        let text = path.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            if let Some(unc) = rest.strip_prefix("UNC\\") {
                return PathBuf::from(format!(r"\\{unc}"));
            }
            return PathBuf::from(rest);
        }
    }
    path
}

fn plugin_host_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("MANGASCALE_PLUGIN_HOST") {
        let path = absolute_path(&PathBuf::from(path));
        if path.is_file() {
            return Some(path);
        }
    }
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|path| path.parent().map(Path::to_path_buf));
    let cwd = std::env::current_dir().ok();
    for root in exe_dir.into_iter().chain(cwd) {
        for name in ["plugin-host", "compat-host"] {
            let candidate = absolute_path(&root.join(name).join("run.mjs"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

#[cfg(windows)]
fn pick_plugin_manifest(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Plugin manifest", &["json"])
        .pick_file()
}

#[cfg(not(windows))]
fn pick_plugin_manifest(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_json_open(title: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        rfd::FileDialog::new()
            .set_title(title)
            .add_filter("JSON presets", &["json"])
            .pick_file()
    }
    #[cfg(not(windows))]
    {
        let _ = title;
        None
    }
}

fn pick_json_save(title: &str, suggested: &str, start: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(suggested)
        .add_filter("JSON presets", &["json"]);
    if let Some(start) = start {
        dialog = dialog.set_directory(start);
    }
    dialog.save_file()
}

#[cfg(not(windows))]
fn pick_json_save(_title: &str, _suggested: &str, _start: Option<&Path>) -> Option<PathBuf> {
    None
}

fn node_label(node: &EditorPipelineNode, locale: Locale) -> String {
    node.name
        .clone()
        .unwrap_or_else(|| node_type_label_for(node, locale).to_string())
}

fn node_type_label_for(node: &EditorPipelineNode, locale: Locale) -> &'static str {
    let t = strings(locale);
    match node.node {
        EditorNode::Reader { .. } => t.node_reader,
        EditorNode::Upscale { .. } => t.node_upscale,
        EditorNode::Sharp { .. } => t.node_sharp,
        EditorNode::Screentone { .. } => t.node_screentone,
        EditorNode::Resize { .. } => t.node_resize,
        EditorNode::Level { .. } => t.node_level,
        EditorNode::CvtColor { .. } => t.node_cvt,
        EditorNode::HystNorm { .. } => t.node_hyst,
        EditorNode::Noise { .. } => t.node_noise,
        EditorNode::Writer { .. } => t.node_writer,
    }
}

fn preset_labels(preset: StockPreset, locale: Locale) -> (&'static str, &'static str) {
    match (preset, locale) {
        (StockPreset::Default, Locale::En) => ("Default", "The standard pipeline with every step"),
        (StockPreset::Default, Locale::Ru) => ("Default", "Стандартный конвейер со всеми шагами"),
        (StockPreset::Mangascale, Locale::En) => (
            "Mangascale",
            "Config for mangascale models: the MangaJanai family and wtp_MangaScale_GfisrV2",
        ),
        (StockPreset::Mangascale, Locale::Ru) => (
            "Mangascale",
            "Конфиг для mangascale-моделей: семейство MangaJanai и wtp_MangaScale_GfisrV2",
        ),
        (StockPreset::ColorMosrl, Locale::En) => (
            "Default color",
            "Colour preset with the umzi_digital_art_mosr_l model",
        ),
        (StockPreset::ColorMosrl, Locale::Ru) => (
            "Default color",
            "Цветной пресет с моделью umzi_digital_art_mosr_l",
        ),
        (StockPreset::ColorHeavy, Locale::En) => (
            "Heavy color",
            "Colour preset with the IllustrationJanaiV3 model",
        ),
        (StockPreset::ColorHeavy, Locale::Ru) => (
            "Heavy color",
            "Цветной пресет с моделью IllustrationJanaiV3",
        ),
    }
}

fn cycle(current: &str, values: &[&str]) -> &'static str {
    let index = values
        .iter()
        .position(|value| *value == current)
        .unwrap_or(0);
    let next = values[(index + 1) % values.len()];
    // Values are compile-time literals from the callers.
    unsafe { std::mem::transmute::<&str, &'static str>(next) }
}

fn cycle_filter(filter: parity::ResizeFilter) -> parity::ResizeFilter {
    let filters = [
        parity::ResizeFilter::Nearest,
        parity::ResizeFilter::Box,
        parity::ResizeFilter::Sbox4,
        parity::ResizeFilter::Sbox8,
        parity::ResizeFilter::Ibox,
        parity::ResizeFilter::Linear,
        parity::ResizeFilter::Slinear4,
        parity::ResizeFilter::Slinear8,
        parity::ResizeFilter::Ilinear,
        parity::ResizeFilter::Hamming,
        parity::ResizeFilter::Shamming4,
        parity::ResizeFilter::Shamming8,
        parity::ResizeFilter::Ihamming,
        parity::ResizeFilter::CatmullRom,
        parity::ResizeFilter::Scatmullrom4,
        parity::ResizeFilter::Scatmullrom8,
        parity::ResizeFilter::Icatmullrom,
        parity::ResizeFilter::Mitchell,
        parity::ResizeFilter::Smitchell4,
        parity::ResizeFilter::Smitchell8,
        parity::ResizeFilter::Imitchell,
        parity::ResizeFilter::Lanczos,
        parity::ResizeFilter::Slanczos4,
        parity::ResizeFilter::Slanczos8,
        parity::ResizeFilter::Ilanczos,
        parity::ResizeFilter::Gauss,
        parity::ResizeFilter::Sgauss4,
        parity::ResizeFilter::Sgauss8,
        parity::ResizeFilter::Igauss,
        parity::ResizeFilter::Dpid025,
        parity::ResizeFilter::Dpid05,
        parity::ResizeFilter::Dpid075,
        parity::ResizeFilter::Dpid1,
    ];
    let index = filters
        .iter()
        .position(|candidate| *candidate == filter)
        .unwrap_or(0);
    filters[(index + 1) % filters.len()]
}

fn cycle_cvt(value: parity::CvtColorType) -> parity::CvtColorType {
    use parity::CvtColorType::*;
    match value {
        Rgb2Gray2020 => Rgb2Gray709,
        Rgb2Gray709 => Rgb2Gray,
        Rgb2Gray => Gray2Rgb,
        Gray2Rgb => Rgb2Gray2020,
    }
}

fn resize_screentone_channels(
    dot_size: &mut Vec<u32>,
    angle: &mut Vec<f32>,
    dot_type: &mut Vec<String>,
    mode: &str,
) {
    let count = match mode {
        "rgb" => 3,
        "cmyk" => 4,
        _ => 1,
    };
    let size = dot_size.last().copied().unwrap_or(8);
    let rotation = angle.last().copied().unwrap_or(45.0);
    let shape = dot_type
        .last()
        .cloned()
        .unwrap_or_else(|| "circle".to_string());
    dot_size.resize(count, size);
    angle.resize(count, rotation);
    dot_type.resize(count, shape);
    dot_size.truncate(count);
    angle.truncate(count);
    dot_type.truncate(count);
}

fn fmt_f32(value: f32) -> String {
    if value.fract().abs() < f32::EPSILON {
        format!("{value:.0}")
    } else {
        format!("{value:.2}")
    }
}

fn stage_label(stage: Stage, locale: Locale) -> &'static str {
    let t = strings(locale);
    match stage {
        Stage::Decode => t.reading_image,
        Stage::Resize => t.resizing,
        Stage::Upscale => t.upscaling,
        Stage::Write => t.writing,
    }
}

fn reader_node() -> EditorNode {
    EditorNode::Reader {
        path: None,
        mode: "gray".into(),
        recursive: false,
        unarchive: false,
        folder: true,
    }
}
fn upscale_node() -> EditorNode {
    EditorNode::Upscale {
        model: ModelRef::Named("4x_wtp_MangaScale_GfisrV2".into()),
        dtype: "F32".into(),
        tiler: Tiler::Exact,
        exact_tiler_size: 896,
        target_scale: None,
        allow_cpu_upscale: false,
    }
}
fn sharp_node() -> EditorNode {
    EditorNode::Sharp {
        low_input: 2.0,
        high_input: 253.0,
        gamma: 1.0,
        diapason_white: 2.0,
        diapason_black: -1.0,
        canny: true,
        canny_type: "unsharp".into(),
    }
}
fn screentone_node() -> EditorNode {
    EditorNode::Screentone {
        mode: "gray".into(),
        dot_size: vec![7],
        angle: vec![0.0],
        dot_type: vec!["circle".into()],
        ssaa_scale: Some(2.0),
        ssaa_filter: parity::ResizeFilter::Shamming4,
        disable_auto_dot: false,
    }
}
fn default_resize_node() -> EditorNode {
    EditorNode::Resize {
        resize_type: "width".into(),
        width: Some(2000),
        height: None,
        percent: None,
        filter: parity::ResizeFilter::Slinear4,
        spread: true,
        spread_size: 2800,
    }
}
fn level_node() -> EditorNode {
    EditorNode::Level {
        low_input: 0.0,
        high_input: 253.0,
        low_output: 0.0,
        high_output: 255.0,
        gamma: 1.0,
    }
}
fn cvt_node() -> EditorNode {
    EditorNode::CvtColor {
        cvt_type: parity::CvtColorType::Rgb2Gray2020,
    }
}
fn hyst_node() -> EditorNode {
    EditorNode::HystNorm {
        blur_n: 3,
        window_radius: 3,
        min_prominence: 0.5,
        min_distance: 10,
        percentage: 0.22,
    }
}
fn noise_node() -> EditorNode {
    EditorNode::Noise {
        a: 1.0,
        b: 1.0,
        alpha: 0.1,
        mode: "rgb".into(),
        th_min: 1,
        th_max: 254,
        seed: None,
    }
}
fn writer_node() -> EditorNode {
    EditorNode::Writer {
        path: None,
        format: OutputFormat::Png,
        folder: true,
        clean_before: false,
        psd: None,
    }
}

fn stock_model_names() -> [&'static str; 7] {
    [
        "2x_MangaScaleV3",
        "2x_enhancr_da_smosr_v1",
        "4x_MangaScale_v1_mosr",
        "4x_dwtp_ds_moesr_v2",
        "4x_wtp_MangaScale_GfisrV2",
        "4x_IllustrationJaNai_V3detail_DAT2_28k_bf16",
        "4xPurePhoto-compact",
    ]
}

fn model_name(model: &ModelRef) -> String {
    match model {
        ModelRef::Named(name) => name.clone(),
        ModelRef::Path(path) => path.display().to_string(),
    }
}

fn resolve_model(model: &ModelRef, models_dir: &Path) -> Option<PathBuf> {
    match model {
        ModelRef::Named(name) => {
            let path = models_dir.join(format!("{name}.onnx"));
            path.is_file().then_some(path)
        }
        ModelRef::Path(path) => path.is_file().then(|| path.clone()),
    }
}

fn collect_files(root: &Path, recursive: bool) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).map_err(|error| error.to_string())?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                if recursive {
                    stack.push(path);
                }
            } else if is_image(&path) {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

fn clean_output_images(root: &Path) -> Result<(), String> {
    if !root.exists() {
        return Ok(());
    }
    for entry in std::fs::read_dir(root).map_err(|error| error.to_string())? {
        let path = entry.map_err(|error| error.to_string())?.path();
        if path.is_file() && is_image(&path) {
            std::fs::remove_file(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        }
    }
    Ok(())
}

fn is_image(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|value| value.to_str())
            .map(|value| value.to_ascii_lowercase())
            .as_deref(),
        Some("png" | "jpg" | "jpeg" | "webp" | "bmp" | "tif" | "tiff")
    )
}

#[allow(clippy::too_many_arguments)]
fn run_files(
    sender: mpsc::Sender<JobEvent>,
    nodes: Vec<EditorPipelineNode>,
    files: Vec<PathBuf>,
    source: PathBuf,
    output: PathBuf,
    mode: String,
    model: PathBuf,
    device: DeviceChoice,
    locale: Locale,
    cancel: Arc<AtomicBool>,
) {
    let started = Instant::now();
    let mut backend = match inference::Upscaler::open(&model, device) {
        Ok(backend) => backend,
        Err(error) => {
            let _ = sender.send(JobEvent::Failed(i18n::open_error_text(locale, &error)));
            return;
        }
    };
    let _ = sender.send(JobEvent::Device(backend.device_label().to_string()));
    let clean_before = nodes.iter().any(|node| {
        node.enabled
            && matches!(
                &node.node,
                EditorNode::Writer {
                    clean_before: true,
                    ..
                }
            )
    });
    if clean_before && let Err(error) = clean_output_images(&output) {
        let _ = sender.send(JobEvent::Failed(error));
        return;
    }
    let writer_format = nodes
        .iter()
        .filter(|node| node.enabled)
        .find_map(|node| match &node.node {
            EditorNode::Writer { format, .. } => Some(*format),
            _ => None,
        })
        .unwrap_or(OutputFormat::Png);
    let total = files.len();
    let mut succeeded = 0;
    let mut failed = 0;
    for (index, input) in files.into_iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            let _ = sender.send(JobEvent::Cancelled);
            return;
        }
        let name = input
            .file_name()
            .map(|v| v.to_string_lossy().into_owned())
            .unwrap_or_else(|| input.display().to_string());
        let _ = sender.send(JobEvent::Start {
            index: index + 1,
            name: name.clone(),
        });
        let image = match image::open(&input) {
            Ok(image) => image,
            Err(error) => {
                failed += 1;
                let _ = sender.send(JobEvent::FileFailed {
                    name,
                    detail: format!("{}: {error}", input.display()),
                });
                continue;
            }
        };
        let frame = pipeline::frame::Frame::from_dynamic(&image, &mode);
        let relative = input.strip_prefix(&source).unwrap_or(&input);
        if relative.is_absolute()
            || relative.components().any(|component| {
                !matches!(
                    component,
                    std::path::Component::Normal(_) | std::path::Component::CurDir
                )
            })
        {
            failed += 1;
            let _ = sender.send(JobEvent::FileFailed {
                name,
                detail: format!("{}: path escapes the output folder", input.display()),
            });
            continue;
        }
        let mut target = output.join(relative);
        target.set_extension(match writer_format {
            OutputFormat::Png => "png",
            OutputFormat::Jpeg => "jpeg",
        });
        if let Some(parent) = target.parent()
            && let Err(error) = std::fs::create_dir_all(parent)
        {
            failed += 1;
            let _ = sender.send(JobEvent::FileFailed {
                name,
                detail: error.to_string(),
            });
            continue;
        }
        let mut local = nodes.clone();
        for node in &mut local {
            if let EditorNode::Writer { path, .. } = &mut node.node {
                *path = Some(target.clone());
            }
        }
        let progress_sender = sender.clone();
        let mut progress = move |event: Progress| match event {
            Progress::Stage(stage) => {
                let _ = progress_sender.send(JobEvent::Stage(stage));
            }
            Progress::Tiles { done, total } => {
                let _ = progress_sender.send(JobEvent::Tiles { done, total });
            }
        };
        match parity::run(&local, &frame, &mut backend, &mut progress, &cancel, true) {
            Ok(outcome) => {
                succeeded += 1;
                let preview = image::open(&outcome.output)
                    .map(|image| crate::app::downscale(&image.to_rgb8(), PREVIEW_SIDE))
                    .unwrap_or_else(|_| image::RgbImage::new(1, 1));
                let _ = sender.send(JobEvent::FileDone {
                    index: index + 1,
                    name,
                    output: outcome.output,
                    width: outcome.width,
                    height: outcome.height,
                    preview,
                });
            }
            Err(RunError::Cancelled) => {
                let _ = sender.send(JobEvent::Cancelled);
                return;
            }
            Err(error) => {
                failed += 1;
                let _ = sender.send(JobEvent::FileFailed {
                    name,
                    detail: i18n::run_error_text(locale, &error),
                });
            }
        }
        let _ = total;
    }
    let _ = sender.send(JobEvent::Finished {
        elapsed: started.elapsed(),
        succeeded,
        failed,
    });
}

fn render_image(image: &image::RgbImage) -> Arc<gpui::RenderImage> {
    let (width, height) = image.dimensions();
    let mut bgra = Vec::with_capacity(width as usize * height as usize * 4);
    for pixel in image.pixels() {
        bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]);
    }
    let buffer = RgbaImage::from_raw(width, height, bgra).expect("preview buffer");
    Arc::new(gpui::RenderImage::new(vec![ImageFrame::new(buffer)]))
}

fn _keep_imports(_: Issue, _: &Path) {}

#[cfg(test)]
mod archive_tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    fn temp_root(label: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        std::env::temp_dir().join(format!("mangascale-{label}-{}-{stamp}", std::process::id()))
    }

    #[test]
    fn unzips_images_below_the_reader_folder() {
        let root = temp_root("unzip");
        let source = root.join("raw");
        std::fs::create_dir_all(&source).unwrap();
        let archive = archive_path(&source);
        let file = std::fs::File::create(&archive).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        writer
            .start_file("nested/page.png", SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"not a real png").unwrap();
        writer.finish().unwrap();
        assert_eq!(unarchive_zip(&source).unwrap(), 1);
        assert_eq!(
            std::fs::read(source.join("nested/page.png")).unwrap(),
            b"not a real png"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_a_parent_relative_archive_entry() {
        let root = temp_root("zip-slip");
        let source = root.join("raw");
        std::fs::create_dir_all(&source).unwrap();
        let archive = archive_path(&source);
        let file = std::fs::File::create(&archive).unwrap();
        let mut writer = zip::ZipWriter::new(file);
        writer
            .start_file("../escape.png", SimpleFileOptions::default())
            .unwrap();
        writer.write_all(b"escape").unwrap();
        writer.finish().unwrap();
        assert!(unarchive_zip(&source).is_err());
        assert!(!root.join("escape.png").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}

/// Painted token colours from the reference JSON view.
const JSON_PROPERTY: u32 = 0xa3be8c;
const JSON_STRING: u32 = 0xbf616a;
const JSON_CLASS: u32 = 0xd08770;
const JSON_KEYWORD: u32 = 0xebcb8b;
const JSON_SIGN: u32 = 0xa3a7b0;

fn json_token_color(text: &str, after: &str) -> Option<u32> {
    if text.starts_with('"') {
        if after.trim_start().starts_with(':') {
            Some(JSON_PROPERTY)
        } else {
            Some(JSON_STRING)
        }
    } else if matches!(text, "true" | "false" | "null") {
        Some(JSON_KEYWORD)
    } else if text.starts_with(|c: char| c == '-' || c.is_ascii_digit()) {
        Some(JSON_CLASS)
    } else if matches!(text, "{" | "}" | "[" | "]" | "," | ":") {
        Some(JSON_SIGN)
    } else {
        None
    }
}

/// Split one line into the same painted runs the reference highlighter uses.
/// Whitespace and punctuation stay in the text stream so copying the visible
/// code still reproduces the JSON.
fn json_line(line: &str) -> Vec<(&str, Option<u32>)> {
    let mut runs = Vec::new();
    let mut at = 0;
    while at < line.len() {
        let rest = &line[at..];
        let bytes = rest.as_bytes();
        let mut end = if bytes[0] == b'"' {
            let mut escaped = false;
            let mut end = 1;
            while end < bytes.len() {
                if escaped {
                    escaped = false;
                } else if bytes[end] == b'\\' {
                    escaped = true;
                } else if bytes[end] == b'"' {
                    end += 1;
                    break;
                }
                end += 1;
            }
            end
        } else if bytes[0] == b'-' || bytes[0].is_ascii_digit() {
            let mut end = 1;
            while end < bytes.len()
                && (bytes[end].is_ascii_digit()
                    || matches!(bytes[end], b'.' | b'e' | b'E' | b'+' | b'-'))
            {
                end += 1;
            }
            end
        } else if bytes[0].is_ascii_alphabetic() {
            let mut end = 1;
            while end < bytes.len() && bytes[end].is_ascii_alphabetic() {
                end += 1;
            }
            end
        } else if matches!(bytes[0], b'{' | b'}' | b'[' | b']' | b',' | b':') {
            1
        } else {
            let mut end = rest.len();
            for (index, ch) in rest.char_indices().skip(1) {
                if ch == '"'
                    || ch == '-'
                    || ch.is_ascii_digit()
                    || ch.is_ascii_alphabetic()
                    || matches!(ch, '{' | '}' | '[' | ']' | ',' | ':')
                {
                    end = index;
                    break;
                }
            }
            end
        };
        if end == 0 {
            end = 1;
        }
        let token = &rest[..end];
        let after = &rest[end..];
        runs.push((token, json_token_color(token, after)));
        at += end;
    }
    runs
}

fn highlighted_code(text: &str) -> AnyElement {
    let mut highlights = Vec::new();
    let mut offset = 0;
    for (line_index, line) in text.split('\n').enumerate() {
        if line_index > 0 {
            offset += 1;
        }
        let mut cursor = 0;
        for (token, color) in json_line(line) {
            let start = offset + cursor;
            cursor += token.len();
            if let Some(color) = color {
                highlights.push((
                    start..offset + cursor,
                    HighlightStyle {
                        color: Some(rgb(color).into()),
                        ..Default::default()
                    },
                ));
            }
        }
        offset += line.len();
    }
    let style = TextStyle {
        color: rgb(theme::TEXT).into(),
        font_family: "monospace".into(),
        font_size: px(13.).into(),
        line_height: px(19.5).into(),
        white_space: WhiteSpace::Normal,
        ..Default::default()
    };
    StyledText::new(text.to_string())
        .with_default_highlights(&style, highlights)
        .into_any_element()
}
