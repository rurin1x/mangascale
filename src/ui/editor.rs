//! Native editor shell matching the reference three-column workspace.
//!
//! The stack is the primary surface; the node outline and the tabbed settings
//! panel sit beside it. The implementation keeps the reference node order and
//! option names, and runs through the typed float pipeline.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use gpui::prelude::*;
use gpui::{
    Animation, AnimationExt, AnyElement, App, Application, Bounds, ClickEvent, Context,
    CursorStyle, FocusHandle, FontWeight, KeyDownEvent, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ObjectFit, Point, Render, SharedString, Task, Window,
    WindowBounds, WindowOptions, actions, div, img, px, rgb, size,
};
use image::{Frame as ImageFrame, RgbaImage};

use super::i18n::{self, Locale, Strings, strings};
use super::theme;
use crate::app::settings::{self, LanguageChoice, Settings};
use crate::inference::{self, DeviceChoice};
use crate::pipeline::parity::{self, EditorNode, EditorPipelineNode, ModelRef, StockPreset};
use crate::pipeline::{
    self, Issue, OutputFormat, Progress, RunError, Stage, Tiler, UpscaleBackend,
};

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

const SIDE_WIDTH: f32 = 236.;
const RIGHT_WIDTH: f32 = 384.;
const PREVIEW_SIDE: u32 = 1400;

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
    Application::new().run(move |cx: &mut App| {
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
}

#[derive(Clone, Copy, PartialEq, Eq)]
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
    DotSize,
    Angle,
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChoiceField {
    ReaderMode,
    Dtype,
    Tiler,
    CannyType,
    ScreentoneMode,
    DotType,
    SsaaFilter,
    ResizeType,
    ResizeFilter,
    CvtType,
    NoiseMode,
    WriterFormat,
}

#[derive(Clone, PartialEq, Eq)]
enum Editing {
    Code,
    Name(u64),
    Number(u64, NumField),
    Model(u64),
    ReaderPath(u64),
    WriterPath(u64),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagField {
    Recursive,
    Unarchive,
    AllowCpu,
    Canny,
    DisableAutoDot,
    Spread,
    CleanBefore,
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
                    .rounded_md()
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
    source: Option<PathBuf>,
    source_file: Option<PathBuf>,
    output: Option<PathBuf>,
    models_dir: PathBuf,
    models: Vec<PathBuf>,
    runtime: inference::RuntimeStatus,
    panel: PanelTab,
    add_menu: bool,
    show_left: bool,
    show_right: bool,
    left_width: f32,
    right_width: f32,
    resizing: Option<(bool, f32, f32)>,
    resizing_code: Option<(f32, f32)>,
    code_width: f32,
    drag_target: Option<u64>,
    card_menu: Option<u64>,
    running: Option<Running>,
    job: Option<Job>,
    poll_task: Option<Task<()>>,
    result: Option<ResultView>,
    source_preview: Option<(Arc<gpui::RenderImage>, u32, u32)>,
    notice: Option<String>,
    settings_error: Option<String>,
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
            source,
            source_file: initial_file,
            output,
            models_dir: models_dir.clone(),
            models: inference::scan_models(&models_dir),
            runtime: inference::runtime_status(),
            panel: PanelTab::Instructions,
            add_menu: false,
            show_left: false,
            show_right: true,
            left_width: SIDE_WIDTH,
            right_width: RIGHT_WIDTH,
            resizing: None,
            resizing_code: None,
            code_width: 270.,
            drag_target: None,
            card_menu: None,
            running: None,
            job: None,
            poll_task: None,
            result: None,
            source_preview: None,
            notice: None,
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
        if let Some(value) = self.value_for(&editing) {
            self.edit_value(editing, value, window, cx);
        }
    }

    fn value_for(&self, editing: &Editing) -> Option<String> {
        if matches!(editing, Editing::Code) {
            return Some(parity::nodes_json(&self.nodes));
        }
        let node = self.nodes.iter().find(|node| match editing {
            Editing::Name(id)
            | Editing::Number(id, _)
            | Editing::Model(id)
            | Editing::ReaderPath(id)
            | Editing::WriterPath(id) => node.id == *id,
            Editing::Code => false,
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
            Editing::Code => return None,
        })
    }

    fn key_input(&mut self, event: &KeyDownEvent, cx: &mut Context<Self>) {
        if self.editing.is_none() {
            return;
        }
        let code = matches!(self.editing.as_ref(), Some(Editing::Code));
        match event.keystroke.key.as_str() {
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

    fn commit_edit(&mut self, cx: &mut Context<Self>) {
        let Some(editing) = self.editing.take() else {
            return;
        };
        let text = std::mem::take(&mut self.edit_buffer);
        match editing {
            Editing::Code => match parity::nodes_from_json(&text) {
                Ok(nodes) => {
                    self.nodes = nodes;
                    self.next_id = self.nodes.iter().map(|node| node.id).max().unwrap_or(0) + 1;
                    self.selected = None;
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
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Reader { path, folder, .. } = &mut node.node
                {
                    *path = Some(PathBuf::from(text.trim()));
                    *folder = path.as_ref().is_some_and(|path| path.is_dir());
                }
            }
            Editing::WriterPath(id) => {
                if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id)
                    && let EditorNode::Writer { path, .. } = &mut node.node
                {
                    *path = Some(PathBuf::from(text.trim()));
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
        self.selected = Some(id);
        cx.notify();
    }

    fn save_preset(&mut self, cx: &mut Context<Self>) {
        let suggested = format!("{}.json", self.preset.id());
        let Some(path) = pick_json_save(self.t().save_preset, &suggested, self.output.as_deref())
        else {
            return;
        };
        let text = parity::nodes_json(&self.nodes);
        match std::fs::write(&path, text) {
            Ok(()) => self.notice = Some(format!("{} {}", self.t().preset_saved, path.display())),
            Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
        }
        cx.notify();
    }

    fn load_preset_file(&mut self, cx: &mut Context<Self>) {
        let Some(path) = super::pick_preset_file(self.t().import_preset) else {
            return;
        };
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                self.notice = Some(format!("{}: {error}", self.t().preset_error));
                cx.notify();
                return;
            }
        };
        match parity::nodes_from_json(&text) {
            Ok(nodes) => {
                self.nodes = nodes;
                self.next_id = self.nodes.iter().map(|node| node.id).max().unwrap_or(0) + 1;
                self.selected = None;
                self.result = None;
                self.adopt_imported_paths();
                self.panel = PanelTab::Presets;
                self.notice = Some(self.t().preset_imported.to_string());
            }
            Err(error) => self.notice = Some(format!("{}: {error}", self.t().preset_error)),
        }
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
                (EditorNode::Sharp { canny, .. }, FlagField::Canny) => *canny = !*canny,
                (
                    EditorNode::Screentone {
                        disable_auto_dot, ..
                    },
                    FlagField::DisableAutoDot,
                ) => *disable_auto_dot = !*disable_auto_dot,
                (EditorNode::Resize { spread, .. }, FlagField::Spread) => *spread = !*spread,
                (EditorNode::Writer { clean_before, .. }, FlagField::CleanBefore) => {
                    *clean_before = !*clean_before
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
                (EditorNode::Screentone { mode, .. }, ChoiceField::ScreentoneMode) => {
                    *mode = cycle(mode, &["gray", "rgb", "hsv", "cmyk"]).to_string()
                }
                (EditorNode::Screentone { dot_type, .. }, ChoiceField::DotType) => {
                    let current = dot_type.first().map(String::as_str).unwrap_or("circle");
                    *dot_type = vec![
                        cycle(current, &["circle", "cross", "ellipse", "line", "invline"])
                            .to_string(),
                    ];
                }
                (EditorNode::Screentone { ssaa_filter, .. }, ChoiceField::SsaaFilter) => {
                    *ssaa_filter = cycle_filter(*ssaa_filter)
                }
                (EditorNode::Resize { resize_type, .. }, ChoiceField::ResizeType) => {
                    *resize_type =
                        cycle(resize_type, &["width", "height", "percent", "absolute"]).to_string()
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
                _ => {}
            }
        }
        cx.notify();
    }

    fn adjust_number(&mut self, id: u64, field: NumField, delta: i32, cx: &mut Context<Self>) {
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
                        (*exact_tiler_size as i32 + delta * 32).clamp(64, 4096) as u32
                }
                (EditorNode::Upscale { target_scale, .. }, NumField::TargetScale) => {
                    let current = target_scale.unwrap_or(0.0);
                    *target_scale = Some((current + delta as f32 * 0.25).clamp(0.25, 8.0));
                }
                (EditorNode::Sharp { low_input, .. }, NumField::LowInput) => {
                    step(low_input, delta as f32)
                }
                (EditorNode::Sharp { high_input, .. }, NumField::HighInput) => {
                    step(high_input, delta as f32)
                }
                (EditorNode::Sharp { gamma, .. }, NumField::Gamma) => {
                    step(gamma, delta as f32 * 0.05)
                }
                (EditorNode::Sharp { diapason_white, .. }, NumField::DiapasonWhite) => {
                    step(diapason_white, delta as f32)
                }
                (EditorNode::Sharp { diapason_black, .. }, NumField::DiapasonBlack) => {
                    *diapason_black = (*diapason_black + delta as f32).max(-1.0)
                }
                (EditorNode::Screentone { dot_size, .. }, NumField::DotSize) => {
                    if let Some(value) = dot_size.first_mut() {
                        *value = (*value as i32 + delta).clamp(1, 64) as u32;
                    }
                }
                (EditorNode::Screentone { angle, .. }, NumField::Angle) => {
                    if let Some(value) = angle.first_mut() {
                        *value = (*value + delta as f32).rem_euclid(360.0);
                    }
                }
                (EditorNode::Screentone { ssaa_scale, .. }, NumField::SsaaScale) => {
                    *ssaa_scale =
                        Some((ssaa_scale.unwrap_or(1.0) + delta as f32 * 0.25).clamp(1.0, 4.0));
                }
                (EditorNode::Resize { width, .. }, NumField::Width) => {
                    let v = width.unwrap_or(1000) as i32 + delta * 50;
                    *width = Some(v.clamp(16, 8192) as u32);
                }
                (EditorNode::Resize { height, .. }, NumField::Height) => {
                    let v = height.unwrap_or(1000) as i32 + delta * 50;
                    *height = Some(v.clamp(16, 8192) as u32);
                }
                (EditorNode::Resize { percent, .. }, NumField::Percent) => {
                    let v = percent.unwrap_or(100.0) + delta as f32 * 5.0;
                    *percent = Some(v.clamp(1.0, 800.0));
                }
                (EditorNode::Resize { spread_size, .. }, NumField::SpreadSize) => {
                    *spread_size = (*spread_size as i32 + delta * 50).clamp(16, 8192) as u32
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
                    *gamma = (*gamma + delta as f32 * 0.05).clamp(0.1, 5.0)
                }
                (EditorNode::HystNorm { blur_n, .. }, NumField::BlurN) => {
                    *blur_n = (*blur_n as i32 + delta).clamp(1, 64) as u32
                }
                (EditorNode::HystNorm { window_radius, .. }, NumField::WindowRadius) => {
                    *window_radius = (*window_radius as i32 + delta).clamp(1, 64) as u32
                }
                (EditorNode::HystNorm { min_prominence, .. }, NumField::MinProminence) => {
                    *min_prominence = (*min_prominence + delta as f32 * 0.05).clamp(0.0, 1.0)
                }
                (EditorNode::HystNorm { min_distance, .. }, NumField::MinDistance) => {
                    *min_distance = (*min_distance as i32 + delta).clamp(1, 1024) as u32
                }
                (EditorNode::HystNorm { percentage, .. }, NumField::Percentage) => {
                    *percentage = (*percentage + delta as f32 * 0.01).clamp(0.01, 1.0)
                }
                (EditorNode::Noise { a, .. }, NumField::NoiseA) => {
                    *a = (*a + delta as f32 * 0.1).clamp(0.01, 10.0)
                }
                (EditorNode::Noise { b, .. }, NumField::NoiseB) => {
                    *b = (*b + delta as f32 * 0.1).clamp(0.01, 10.0)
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
            self.source = Some(path);
            self.source_file = None;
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

    fn choose_output(&mut self, cx: &mut Context<Self>) {
        if let Some(path) = super::pick_folder_dialog(self.t().pick_output) {
            self.output = Some(path);
            self.sync_paths();
            cx.notify();
        }
    }

    fn adopt_imported_paths(&mut self) {
        if let Some(path) = self.nodes.iter().find_map(|node| match &node.node {
            EditorNode::Reader { path, .. } => path.clone(),
            _ => None,
        }) {
            if path.is_file() {
                self.source = path.parent().map(Path::to_path_buf);
                self.source_file = Some(path);
            } else {
                self.source = Some(path);
                self.source_file = None;
            }
        }
        if let Some(path) = self.nodes.iter().find_map(|node| match &node.node {
            EditorNode::Writer { path, .. } => path.clone(),
            _ => None,
        }) {
            self.output = if path.is_dir() {
                Some(path)
            } else {
                path.parent().map(Path::to_path_buf)
            };
        }
    }

    fn preflight(&self) -> Option<String> {
        if self.source.is_none() {
            return Some(self.t().run_no_source.to_string());
        }
        if self.output.is_none() {
            return Some(self.t().run_no_output.to_string());
        }
        if let (Some(source), Some(output)) = (&self.source, &self.output) {
            let same = std::fs::canonicalize(source)
                .ok()
                .zip(std::fs::canonicalize(output).ok())
                .is_some_and(|(source, output)| source == output);
            if same {
                return Some(match self.locale {
                    Locale::En => "Source and output folders must differ.".to_string(),
                    Locale::Ru => "Папки источников и вывода должны различаться.".to_string(),
                });
            }
        }
        let model = self.nodes.iter().find_map(|node| match &node.node {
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
        if enabled
            .iter()
            .filter(|node| matches!(node.node, EditorNode::Upscale { .. }))
            .count()
            > 1
        {
            return Some(match self.locale {
                Locale::En => "Only one upscale node is supported per run.".to_string(),
                Locale::Ru => "Один запуск поддерживает только один узел увеличения.".to_string(),
            });
        }
        for node in &enabled {
            match &node.node {
                EditorNode::Reader {
                    unarchive: true, ..
                } => {
                    return Some(match self.locale {
                        Locale::En => {
                            "Archive extraction is not implemented in this build.".to_string()
                        }
                        Locale::Ru => {
                            "Распаковка архивов не реализована в этой сборке.".to_string()
                        }
                    });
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
                EditorNode::Upscale {
                    target_scale: Some(_),
                    ..
                } => {
                    return Some(match self.locale {
                        Locale::En => "Target scale is not implemented in this build.".to_string(),
                        Locale::Ru => "Целевой масштаб не реализован в этой сборке.".to_string(),
                    });
                }
                EditorNode::HystNorm { .. } => {
                    return Some(match self.locale {
                        Locale::En => {
                            "Hysteresis normalization is not implemented in this build.".to_string()
                        }
                        Locale::Ru => {
                            "Гистерезисная нормализация не реализована в этой сборке.".to_string()
                        }
                    });
                }
                EditorNode::Noise { .. } => {
                    return Some(match self.locale {
                        Locale::En => "Noise is not implemented in this build.".to_string(),
                        Locale::Ru => "Шум не реализован в этой сборке.".to_string(),
                    });
                }
                _ => {}
            }
        }
        None
    }

    fn start_run(&mut self, cx: &mut Context<Self>) {
        if self.running.is_some() {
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
        let Some(model) = self.nodes.iter().find_map(|node| match &node.node {
            EditorNode::Upscale { model, .. } => Some(model.clone()),
            _ => None,
        }) else {
            self.notice = Some(self.t().run_no_model.to_string());
            cx.notify();
            return;
        };
        let recursive = self
            .nodes
            .iter()
            .find_map(|node| match &node.node {
                EditorNode::Reader { recursive, .. } => Some(*recursive),
                _ => None,
            })
            .unwrap_or(false);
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
        if let Some((start_x, start_width)) = self.resizing_code {
            if event.dragging() {
                let delta = f32::from(event.position.x) - start_x;
                self.code_width = (start_width - delta).clamp(220., 520.);
                cx.notify();
            }
            return;
        }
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
        let changed = self.resizing.take().is_some() | self.resizing_code.take().is_some();
        if changed {
            cx.notify();
        }
    }

    fn code_splitter(&mut self, cx: &mut Context<Self>) -> AnyElement {
        div()
            .w(px(6.))
            .h_full()
            .flex_shrink_0()
            .cursor(CursorStyle::ResizeLeftRight)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, event: &MouseDownEvent, _, cx| {
                    this.resizing_code = Some((f32::from(event.position.x), this.code_width));
                    cx.notify();
                }),
            )
            .into_any_element()
    }

    fn splitter(&mut self, left: bool, cx: &mut Context<Self>) -> AnyElement {
        div()
            .w(px(6.))
            .h_full()
            .flex_shrink_0()
            .cursor(CursorStyle::ResizeLeftRight)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                    this.begin_resize(left, f32::from(event.position.x), cx);
                }),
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
                    .rounded_md()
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
            .gap(px(10.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .p(px(10.))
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
                        .rounded_md()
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
        let mut cards = Vec::new();
        for index in 0..self.nodes.len() {
            cards.push(self.node_card(index, cx));
        }
        let mut add_items = Vec::new();
        if self.add_menu {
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
        }
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .gap(px(10.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .p(px(10.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(4.))
                    .child(self.text_button("▣", false, true, cx, |this, cx| {
                        this.show_left = !this.show_left;
                        cx.notify();
                    }))
                    .child(div().text_sm().child(if self.locale == Locale::Ru {
                        format!("Нод: {} · включено: {}", self.nodes.len(), enabled)
                    } else {
                        format!("{} nodes · {} on", self.nodes.len(), enabled)
                    }))
                    .child(div().flex_1())
                    .child(self.text_button(
                        if self.nodes.iter().any(|node| !node.collapsed) {
                            "⌃"
                        } else {
                            "⌄"
                        },
                        false,
                        true,
                        cx,
                        |this, cx| {
                            let collapse = this.nodes.iter().any(|node| !node.collapsed);
                            for node in &mut this.nodes {
                                node.collapsed = collapse;
                            }
                            cx.notify();
                        },
                    ))
                    .child(self.text_button("+", false, true, cx, |this, cx| {
                        this.add_menu = !this.add_menu;
                        cx.notify();
                    }))
                    .child(self.text_button("▢", false, true, cx, |this, cx| {
                        this.show_right = !this.show_right;
                        cx.notify();
                    })),
            )
            .when(self.add_menu, |this| {
                this.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(2.))
                        .p(px(4.))
                        .rounded_md()
                        .bg(rgb(theme::SUNKEN))
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .children(add_items),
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
                    .overflow_y_scroll()
                    .children(cards),
            )
            .when_some(self.notice.clone(), |this, notice| {
                this.child(
                    div()
                        .px(px(10.))
                        .py(px(6.))
                        .rounded_md()
                        .bg(rgb(theme::SUNKEN))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(notice),
                )
            })
            .into_any_element()
    }

    fn code_column(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let preset = preset_labels(self.preset, self.locale).0;
        div()
            .flex()
            .flex_col()
            .w(px(self.code_width))
            .flex_shrink_0()
            .gap(px(8.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .p(px(10.))
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t.tab_code),
                    )
                    .child(div().flex_1())
                    .child(div().text_xs().text_color(rgb(theme::MUTED)).child(preset)),
            )
            .child(
                div()
                    .id("code-column-scroll")
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .child(self.code_panel(cx)),
            )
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
            (PanelTab::Settings, t.tab_settings),
        ] {
            let active = self.panel == tab;
            tabs.push(
                div()
                    .id(SharedString::from(format!("panel-{label}")))
                    .px(px(8.))
                    .py(px(5.))
                    .rounded_md()
                    .cursor_pointer()
                    .text_xs()
                    .bg(rgb(if active {
                        theme::SURFACE_STRONG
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
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.panel = tab;
                        cx.notify();
                    }))
                    .child(label)
                    .into_any_element(),
            );
        }
        let body = match self.panel {
            PanelTab::Instructions => self.instructions_panel(),
            PanelTab::Code => self.code_panel(cx),
            PanelTab::Presets => self.presets_panel(cx),
            PanelTab::Run => self.run_panel(cx),
            PanelTab::Settings => self.settings_panel(cx),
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
            .rounded_lg()
            .p(px(10.))
            .overflow_hidden()
            .child(div().flex().flex_wrap().gap(px(4.)).children(tabs))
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

    fn node_card(&mut self, index: usize, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let can_delete = self.nodes.len() > 1;
        let node = self.nodes[index].clone();
        let id = node.id;
        let selected = self.selected == Some(id);
        let label = node_label(&node, self.locale);
        let type_hint = if node.name.is_some() {
            node_type_label_for(&node, self.locale)
        } else {
            ""
        };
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
            .flex()
            .flex_col()
            .rounded_md()
            .bg(rgb(theme::SURFACE_STRONG))
            .border_1()
            .border_color(rgb(if self.drag_target == Some(id) || selected {
                theme::PRIMARY
            } else {
                theme::BORDER
            }))
            .opacity(if node.enabled { 1.0 } else { 0.55 })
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
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                this.selected = Some(id);
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(9.))
                    .h(px(44.))
                    .px(px(12.))
                    .child(
                        div()
                            .id(SharedString::from(format!("drag-{id}")))
                            .px(px(2.))
                            .cursor(CursorStyle::OpenHand)
                            .text_sm()
                            .text_color(rgb(theme::MUTED))
                            .child("⠿")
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
                            .id(SharedString::from(format!("title-{id}")))
                            .flex()
                            .items_baseline()
                            .gap(px(7.))
                            .flex_1()
                            .cursor_pointer()
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.selected = Some(id);
                                if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id)
                                {
                                    item.collapsed = !item.collapsed;
                                }
                                cx.notify();
                            }))
                            .child(div().text_sm().font_weight(FontWeight::MEDIUM).child(label))
                            .when(!type_hint.is_empty(), |this| {
                                this.child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::MUTED))
                                        .child(type_hint),
                                )
                            }),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("rename-{id}")))
                            .px(px(5.))
                            .py(px(1.))
                            .text_xs()
                            .cursor_pointer()
                            .text_color(rgb(theme::MUTED))
                            .child("✎")
                            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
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
                        self.small_button("⇄", true, cx, move |this, cx| {
                            this.move_node(id, 1, cx)
                        }),
                    )
                    .child(
                        self.small_button("🗑", true, cx, move |this, cx| {
                            this.remove_node(id, cx)
                        }),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("menu-{id}")))
                            .px(px(6.))
                            .py(px(2.))
                            .rounded_sm()
                            .cursor_pointer()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .hover(|style| style.bg(rgb(theme::FIELD)))
                            .child("⋯")
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                this.card_menu = (this.card_menu != Some(id)).then_some(id);
                                cx.notify();
                            })),
                    )
                    .child(
                        div()
                            .id(SharedString::from(format!("chevron-{id}")))
                            .text_sm()
                            .text_color(rgb(theme::MUTED))
                            .px(px(3.))
                            .cursor_pointer()
                            .child(if node.collapsed { "›" } else { "⌄" })
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id)
                                {
                                    item.collapsed = !item.collapsed;
                                }
                                cx.notify();
                            })),
                    ),
            )
            .when(self.card_menu == Some(id), |this| {
                let enabled = node.enabled;
                this.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .gap(px(2.))
                        .px(px(10.))
                        .pb(px(6.))
                        .child(self.text_button(
                            if enabled {
                                t.menu_disable
                            } else {
                                t.menu_enable
                            },
                            false,
                            true,
                            cx,
                            move |this, cx| {
                                if let Some(item) = this.nodes.iter_mut().find(|item| item.id == id)
                                {
                                    item.enabled = !item.enabled;
                                }
                                this.card_menu = None;
                                cx.notify();
                            },
                        ))
                        .child(self.text_button(
                            t.menu_move_up,
                            false,
                            true,
                            cx,
                            move |this, cx| {
                                this.card_menu = None;
                                this.move_node(id, -1, cx);
                            },
                        ))
                        .child(self.text_button(
                            t.menu_move_down,
                            false,
                            true,
                            cx,
                            move |this, cx| {
                                this.card_menu = None;
                                this.move_node(id, 1, cx);
                            },
                        ))
                        .child(self.text_button(
                            t.menu_delete,
                            false,
                            can_delete,
                            cx,
                            move |this, cx| {
                                this.card_menu = None;
                                this.remove_node(id, cx);
                            },
                        )),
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
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(10.))
                        .px(px(12.))
                        .py(px(10.))
                        .child(body),
                )
            })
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
        let knob = div().size(px(13.)).rounded_full().bg(rgb(theme::TEXT));
        let track = div().flex().items_center();
        let track = if on {
            track.child(div().flex_1())
        } else {
            track
        };
        track
            .id(id)
            .w(px(31.))
            .h(px(18.))
            .p(px(2.))
            .rounded_full()
            .cursor_pointer()
            .bg(rgb(if on { theme::PRIMARY } else { theme::FIELD }))
            .border_1()
            .border_color(rgb(if on { theme::PRIMARY } else { theme::BORDER }))
            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| action(this, cx)))
            .child(knob)
            .into_any_element()
    }

    fn node_form(&mut self, node: &EditorPipelineNode, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let id = node.id;
        let mut rows = Vec::new();
        match &node.node {
            EditorNode::Reader {
                mode,
                recursive,
                unarchive,
                ..
            } => {
                let source = self
                    .source
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "—".into());
                rows.push(self.editable_row(t.source_folder, source, Editing::ReaderPath(id), cx));
                rows.push(
                    self.text_button(t.open_folder, false, true, cx, |this, cx| {
                        this.choose_source(cx)
                    }),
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
                rows.push(self.editable_row(t.model, model_name(model), Editing::Model(id), cx));
                rows.push(
                    self.text_button(t.choose_model, false, true, cx, move |this, cx| {
                        this.choose_model(id, cx)
                    }),
                );
                rows.push(self.choice_row(t.field_dtype, dtype, id, ChoiceField::Dtype, cx));
                rows.push(self.choice_row(
                    t.field_tiler,
                    if *tiler == Tiler::Exact {
                        t.tiling_exact
                    } else {
                        t.tiling_max
                    },
                    id,
                    ChoiceField::Tiler,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_exact_tile,
                    exact_tiler_size.to_string(),
                    id,
                    NumField::TileSize,
                    cx,
                ));
                rows.push(
                    self.num_row(
                        t.field_target_scale,
                        target_scale
                            .map(|v| format!("{v:.2}"))
                            .unwrap_or_else(|| "auto".into()),
                        id,
                        NumField::TargetScale,
                        cx,
                    ),
                );
                rows.push(self.flag_row(
                    t.field_allow_cpu,
                    *allow_cpu_upscale,
                    id,
                    FlagField::AllowCpu,
                    cx,
                ));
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
                rows.push(self.num_row(
                    t.field_low_input,
                    fmt_f32(*low_input),
                    id,
                    NumField::LowInput,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_high_input,
                    fmt_f32(*high_input),
                    id,
                    NumField::HighInput,
                    cx,
                ));
                rows.push(self.num_row(t.field_gamma, fmt_f32(*gamma), id, NumField::Gamma, cx));
                rows.push(self.num_row(
                    t.field_diapason_white,
                    fmt_f32(*diapason_white),
                    id,
                    NumField::DiapasonWhite,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_diapason_black,
                    fmt_f32(*diapason_black),
                    id,
                    NumField::DiapasonBlack,
                    cx,
                ));
                rows.push(self.flag_row(t.field_canny, *canny, id, FlagField::Canny, cx));
                rows.push(self.choice_row(
                    t.field_canny_type,
                    canny_type,
                    id,
                    ChoiceField::CannyType,
                    cx,
                ));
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
                rows.push(self.choice_row(t.field_mode, mode, id, ChoiceField::ScreentoneMode, cx));
                rows.push(self.num_row(
                    t.field_dot_size,
                    dot_size.first().copied().unwrap_or(7).to_string(),
                    id,
                    NumField::DotSize,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_angle,
                    angle.first().copied().unwrap_or(0.0).to_string(),
                    id,
                    NumField::Angle,
                    cx,
                ));
                rows.push(self.choice_row(
                    t.field_dot_type,
                    dot_type.first().map(String::as_str).unwrap_or("circle"),
                    id,
                    ChoiceField::DotType,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_ssaa_scale,
                    ssaa_scale.map(fmt_f32).unwrap_or_else(|| "off".into()),
                    id,
                    NumField::SsaaScale,
                    cx,
                ));
                rows.push(self.choice_row(
                    t.field_ssaa_filter,
                    ssaa_filter.wire(),
                    id,
                    ChoiceField::SsaaFilter,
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
                spread,
                spread_size,
            } => {
                rows.push(self.choice_row(
                    t.field_resize_type,
                    resize_type,
                    id,
                    ChoiceField::ResizeType,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_width,
                    width.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                    id,
                    NumField::Width,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_height,
                    height.map(|v| v.to_string()).unwrap_or_else(|| "—".into()),
                    id,
                    NumField::Height,
                    cx,
                ));
                rows.push(self.num_row(
                    t.percent,
                    percent.map(fmt_f32).unwrap_or_else(|| "—".into()),
                    id,
                    NumField::Percent,
                    cx,
                ));
                rows.push(self.choice_row(
                    t.field_filter,
                    filter.wire(),
                    id,
                    ChoiceField::ResizeFilter,
                    cx,
                ));
                rows.push(self.flag_row(t.field_spread, *spread, id, FlagField::Spread, cx));
                rows.push(self.num_row(
                    t.field_spread_size,
                    spread_size.to_string(),
                    id,
                    NumField::SpreadSize,
                    cx,
                ));
            }
            EditorNode::Level {
                low_input,
                high_input,
                low_output,
                high_output,
                gamma,
            } => {
                rows.push(self.num_row(
                    t.field_low_input,
                    fmt_f32(*low_input),
                    id,
                    NumField::LowInput,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_high_input,
                    fmt_f32(*high_input),
                    id,
                    NumField::HighInput,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_low_output,
                    fmt_f32(*low_output),
                    id,
                    NumField::LowOutput,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_high_output,
                    fmt_f32(*high_output),
                    id,
                    NumField::HighOutput,
                    cx,
                ));
                rows.push(self.num_row(t.field_gamma, fmt_f32(*gamma), id, NumField::Gamma, cx));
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
                rows.push(self.num_row(
                    t.field_blur_n,
                    blur_n.to_string(),
                    id,
                    NumField::BlurN,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_window_radius,
                    window_radius.to_string(),
                    id,
                    NumField::WindowRadius,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_min_prominence,
                    fmt_f32(*min_prominence),
                    id,
                    NumField::MinProminence,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_min_distance,
                    min_distance.to_string(),
                    id,
                    NumField::MinDistance,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_percentage,
                    fmt_f32(*percentage),
                    id,
                    NumField::Percentage,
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
                rows.push(self.num_row(t.field_noise_a, fmt_f32(*a), id, NumField::NoiseA, cx));
                rows.push(self.num_row(t.field_noise_b, fmt_f32(*b), id, NumField::NoiseB, cx));
                rows.push(self.num_row(
                    t.field_noise_alpha,
                    fmt_f32(*alpha),
                    id,
                    NumField::NoiseAlpha,
                    cx,
                ));
                rows.push(self.choice_row(
                    t.field_noise_mode,
                    mode,
                    id,
                    ChoiceField::NoiseMode,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_th_min,
                    th_min.to_string(),
                    id,
                    NumField::ThMin,
                    cx,
                ));
                rows.push(self.num_row(
                    t.field_th_max,
                    th_max.to_string(),
                    id,
                    NumField::ThMax,
                    cx,
                ));
                rows.push(
                    self.num_row(
                        t.field_seed,
                        seed.map(|v| v.to_string())
                            .unwrap_or_else(|| "random".into()),
                        id,
                        NumField::Seed,
                        cx,
                    ),
                );
            }
            EditorNode::Writer {
                path,
                format,
                folder,
                clean_before,
            } => {
                let shown = path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "—".into());
                rows.push(self.editable_row(t.output_folder, shown, Editing::WriterPath(id), cx));
                rows.push(
                    self.text_button(t.choose_output, false, true, cx, |this, cx| {
                        this.choose_output(cx)
                    }),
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
                    .rounded_md()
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
                    .rounded_md()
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
            .child(
                div()
                    .h(px(30.))
                    .w_full()
                    .flex()
                    .items_center()
                    .px(px(9.))
                    .rounded_md()
                    .bg(rgb(theme::FIELD))
                    .child(
                        div()
                            .id(SharedString::from(format!("num-{id}-{label}")))
                            .text_sm()
                            .flex_1()
                            .cursor_pointer()
                            .child(if self.editing == Some(Editing::Number(id, field)) {
                                format!("{}│", self.edit_buffer)
                            } else {
                                value
                            })
                            .on_click(cx.listener(move |this, _: &ClickEvent, window, cx| {
                                this.begin_edit(Editing::Number(id, field), window, cx);
                            })),
                    )
                    .child(self.small_button("−", true, cx, move |this, cx| {
                        this.adjust_number(id, field, -1, cx)
                    }))
                    .child(self.small_button("+", true, cx, move |this, cx| {
                        this.adjust_number(id, field, 1, cx)
                    })),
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
            .child(
                div()
                    .id(SharedString::from(format!("choice-{id}-{label}")))
                    .h(px(30.))
                    .w_full()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(9.))
                    .rounded_md()
                    .bg(rgb(theme::FIELD))
                    .cursor_pointer()
                    .text_sm()
                    .child(value.to_string())
                    .child(div().flex_1())
                    .child(div().text_xs().text_color(rgb(theme::MUTED)).child("⌄"))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.cycle_choice(id, field, cx)
                    })),
            )
            .into_any_element()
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
            .rounded_sm()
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
            .rounded_md()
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
                    action(this, cx);
                },
            ));
        }
        element.child(label).into_any_element()
    }

    fn small_button(
        &self,
        label: &'static str,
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
            .rounded_sm()
            .text_color(rgb(if enabled { theme::MUTED } else { theme::BORDER }))
            .opacity(if enabled { 1.0 } else { 0.35 });
        if enabled {
            let action = std::sync::Arc::new(action);
            element = element
                .cursor_pointer()
                .hover(|s| s.bg(rgb(theme::FIELD)))
                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| action(this, cx)));
        }
        element.child(label).into_any_element()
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
        let body = match (self.locale, &node.node) {
            (Locale::En, EditorNode::Reader { .. }) => {
                "Reads an image folder. Folder paths are resolved when a run starts. Use gray mode for manga, rgb for color pages and dynamic to keep alpha."
            }
            (Locale::Ru, EditorNode::Reader { .. }) => {
                "Читает папку с изображениями. Путь проверяется при запуске. Серый режим подходит для манги, RGB для цветных страниц, dynamic сохраняет альфа-канал."
            }
            (Locale::En, EditorNode::Upscale { .. }) => {
                "Runs a pinned ONNX model. The exact tiler keeps the reference tile size and avoids partial borders; CPU is available when CUDA cannot be used."
            }
            (Locale::Ru, EditorNode::Upscale { .. }) => {
                "Запускает закрепленную модель ONNX. Точный тайлер сохраняет эталонный размер тайла и избегает неполных краев; при недоступности CUDA можно использовать CPU."
            }
            (Locale::En, EditorNode::Sharp { .. }) => {
                "Runs the reference sharpening stack: levels, white diapason and Canny unsharp on strong edges."
            }
            (Locale::Ru, EditorNode::Sharp { .. }) => {
                "Выполняет эталонную цепочку резкости: уровни, белый диапазон и Canny unsharp на сильных краях."
            }
            (Locale::En, EditorNode::Screentone { .. }) => {
                "Converts the page to a regular halftone dot screen. Values match the reference node; SSAA smooths the rotated dots."
            }
            (Locale::Ru, EditorNode::Screentone { .. }) => {
                "Преобразует страницу в регулярный точечный растр. Значения совпадают с эталонным узлом; SSAA сглаживает повернутые точки."
            }
            (Locale::En, EditorNode::Resize { .. }) => {
                "Resizes with the selected fast_image_resize filter. Width mode keeps the aspect ratio and can spread landscape pages."
            }
            (Locale::Ru, EditorNode::Resize { .. }) => {
                "Масштабирует выбранным фильтром fast_image_resize. Режим ширины сохраняет пропорции и может раздвигать горизонтальные страницы."
            }
            (Locale::En, EditorNode::Level { .. }) => {
                "Linear input/output levels with optional gamma, applied to every channel in float."
            }
            (Locale::Ru, EditorNode::Level { .. }) => {
                "Линейные входные и выходные уровни с необязательной гаммой, применяются ко всем каналам во float."
            }
            (Locale::En, EditorNode::CvtColor { .. }) => {
                "Converts RGB to grayscale with the selected luminance coefficients, or expands gray to RGB."
            }
            (Locale::Ru, EditorNode::CvtColor { .. }) => {
                "Преобразует RGB в серый с выбранными коэффициентами яркости или разворачивает серый в RGB."
            }
            (Locale::En, EditorNode::HystNorm { .. }) => {
                "Hysteresis monochrome normalization is not implemented in this build."
            }
            (Locale::Ru, EditorNode::HystNorm { .. }) => {
                "Гистерезисная нормализация не реализована в этой сборке."
            }
            (Locale::En, EditorNode::Noise { .. }) => "Noise is not implemented in this build.",
            (Locale::Ru, EditorNode::Noise { .. }) => "Шум не реализован в этой сборке.",
            (Locale::En, EditorNode::Writer { .. }) => {
                "Writes each result into the output folder. The folder is created when the run starts."
            }
            (Locale::Ru, EditorNode::Writer { .. }) => {
                "Записывает каждый результат в папку вывода. Папка создается при запуске."
            }
        };
        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(title),
            )
            .child(div().text_xs().text_color(rgb(theme::MUTED)).child(body))
            .into_any_element()
    }

    fn code_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let editing = matches!(self.editing, Some(Editing::Code));
        let text = if editing {
            format!("{}│", self.edit_buffer)
        } else {
            parity::nodes_json(&self.nodes)
        };
        div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                div()
                    .id("code-edit")
                    .px(px(8.))
                    .py(px(3.))
                    .rounded_sm()
                    .cursor_pointer()
                    .bg(rgb(if editing {
                        theme::PRIMARY
                    } else {
                        theme::FIELD
                    }))
                    .text_xs()
                    .child(if editing {
                        self.t().apply_json
                    } else {
                        self.t().edit_json
                    })
                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                        if matches!(this.editing, Some(Editing::Code)) {
                            this.commit_edit(cx);
                        } else {
                            this.edit_value(
                                Editing::Code,
                                parity::nodes_json(&this.nodes),
                                window,
                                cx,
                            );
                        }
                    })),
            )
            .child(
                div()
                    .id("code-body")
                    .bg(rgb(theme::SUNKEN))
                    .rounded_md()
                    .p(px(8.))
                    .text_xs()
                    .font_family("monospace")
                    .text_color(rgb(theme::TEXT))
                    .cursor_pointer()
                    .child(text)
                    .on_click(cx.listener(|this, _: &ClickEvent, window, cx| {
                        if !matches!(this.editing, Some(Editing::Code)) {
                            this.edit_value(
                                Editing::Code,
                                parity::nodes_json(&this.nodes),
                                window,
                                cx,
                            );
                        }
                    })),
            )
            .into_any_element()
    }

    fn presets_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let mut buttons = Vec::new();
        for preset in StockPreset::all() {
            let active = preset == self.preset;
            let labels = preset_labels(preset, self.locale);
            buttons.push(
                div()
                    .id(SharedString::from(format!("preset-{}", preset.id())))
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(8.))
                    .py(px(6.))
                    .rounded_md()
                    .cursor_pointer()
                    .bg(rgb(if active {
                        theme::SURFACE_STRONG
                    } else {
                        theme::SURFACE
                    }))
                    .border_1()
                    .border_color(rgb(if active {
                        theme::PRIMARY
                    } else {
                        theme::BORDER
                    }))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.load_preset(preset, cx)
                        }),
                    )
                    .child(div().text_sm().child(labels.0))
                    .child(div().flex_1())
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(labels.1),
                    )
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
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(t.stock_presets),
            )
            .children(buttons)
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.text_button(t.save_preset, false, true, cx, |this, cx| {
                            this.save_preset(cx)
                        }),
                    )
                    .child(
                        self.text_button(t.import_preset, false, true, cx, |this, cx| {
                            this.load_preset_file(cx)
                        }),
                    ),
            )
            .into_any_element()
    }

    fn run_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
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
        let mut progress = Vec::new();
        if let Some(running) = &self.running {
            let file = format!("{} / {}", running.file.max(1), running.total);
            progress.push(self.info_row(t.files_label, file));
            progress
                .push(self.info_row(t.stage, stage_label(running.stage, self.locale).to_string()));
            progress.push(self.info_row(t.succeeded_label, running.succeeded.to_string()));
            progress.push(self.info_row(t.failed_label, running.failed.to_string()));
            if let Some(device) = &running.device {
                progress.push(self.info_row(t.device, device.clone()));
            }
            if running.tiles_total > 0 {
                progress.push(self.info_row(
                    t.tiles,
                    format!("{} / {}", running.tiles_done, running.tiles_total),
                ));
            }
            if !running.current.is_empty() {
                progress.push(self.info_row(t.source_file, running.current.clone()));
            }
        }
        let model = self
            .nodes
            .iter()
            .find_map(|node| match &node.node {
                EditorNode::Upscale { model, .. } => Some(model_name(model)),
                _ => None,
            })
            .unwrap_or_else(|| t.run_no_model.to_string());
        let preflight = self.preflight();
        let preview = match &self.result {
            Some(result) => div()
                .flex()
                .flex_col()
                .gap(px(4.))
                .child(
                    img(result.preview.clone())
                        .object_fit(ObjectFit::Contain)
                        .w_full()
                        .h(px(260.))
                        .rounded_md()
                        .bg(rgb(theme::SUNKEN)),
                )
                .child(div().text_xs().text_color(rgb(theme::MUTED)).child(format!(
                    "{}×{} · {} · {} · {:.1}s",
                    result.width,
                    result.height,
                    result.device,
                    result.path.display(),
                    result.elapsed.as_secs_f32()
                )))
                .into_any_element(),
            None => match &self.source_preview {
                Some((preview, width, height)) => div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .child(
                        img(preview.clone())
                            .object_fit(ObjectFit::Contain)
                            .w_full()
                            .h(px(220.))
                            .rounded_md()
                            .bg(rgb(theme::SUNKEN)),
                    )
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(format!("{width}×{height}")),
                    )
                    .into_any_element(),
                None => div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .h(px(180.))
                    .rounded_md()
                    .bg(rgb(theme::SUNKEN))
                    .text_xs()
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
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(t.run),
            )
            .child(self.info_row(t.source_folder, source))
            .child(self.info_row(t.output_folder, output))
            .child(self.info_row(t.model, model))
            .when_some(preflight, |this, issue| {
                this.child(
                    div()
                        .px(px(8.))
                        .py(px(5.))
                        .rounded_md()
                        .bg(rgb(theme::SUNKEN))
                        .text_xs()
                        .text_color(rgb(theme::DANGER))
                        .child(issue),
                )
            })
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.text_button(t.open_folder, false, true, cx, |this, cx| {
                            this.choose_source(cx)
                        }),
                    )
                    .child(
                        self.text_button(t.choose_output, false, true, cx, |this, cx| {
                            this.choose_output(cx)
                        }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.text_button(t.run, true, self.running.is_none(), cx, |this, cx| {
                            this.start_run(cx)
                        }),
                    )
                    .child(self.text_button(
                        t.cancel,
                        false,
                        self.running.is_some(),
                        cx,
                        |this, cx| this.cancel(cx),
                    )),
            )
            .children(progress)
            .child(preview)
            .into_any_element()
    }

    fn settings_panel(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.t();
        let mut languages = Vec::new();
        for (choice, label) in [
            (LanguageChoice::System, t.language_system),
            (LanguageChoice::English, t.language_english),
            (LanguageChoice::Russian, t.language_russian),
        ] {
            let active = self.settings.language == choice;
            languages.push(
                div()
                    .id(SharedString::from(label))
                    .px(px(8.))
                    .py(px(4.))
                    .rounded_sm()
                    .cursor_pointer()
                    .text_xs()
                    .bg(rgb(if active { theme::PRIMARY } else { theme::FIELD }))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.set_language(choice, cx)
                        }),
                    )
                    .child(label)
                    .into_any_element(),
            );
        }
        let mut devices = Vec::new();
        for (choice, label) in [
            (DeviceChoice::Auto, t.device_auto),
            (DeviceChoice::Nvidia, t.device_nvidia),
            (DeviceChoice::Cpu, t.device_cpu),
        ] {
            let active = self.settings.device == choice;
            devices.push(
                div()
                    .id(SharedString::from(label))
                    .px(px(8.))
                    .py(px(4.))
                    .rounded_sm()
                    .cursor_pointer()
                    .text_xs()
                    .bg(rgb(if active { theme::PRIMARY } else { theme::FIELD }))
                    .on_click(
                        cx.listener(move |this, _: &ClickEvent, _, cx| this.set_device(choice, cx)),
                    )
                    .child(label)
                    .into_any_element(),
            );
        }
        div()
            .flex()
            .flex_col()
            .gap(px(10.))
            .child(
                div()
                    .text_sm()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(t.settings),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.language),
            )
            .child(div().flex().gap(px(4.)).children(languages))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.device),
            )
            .child(div().flex().gap(px(4.)).children(devices))
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.runtime),
            )
            .child(self.info_row(
                t.runtime,
                if self.runtime.loaded {
                    t.runtime_ready.to_string()
                } else {
                    t.runtime_missing.to_string()
                },
            ))
            .child(self.info_row(t.model, self.models_dir.display().to_string()))
            .child(
                self.text_button(t.open_models_folder, false, true, cx, |this, cx| {
                    this.reveal_models(cx);
                }),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.model_catalogue),
            )
            .children(
                stock_model_names()
                    .iter()
                    .map(|name| {
                        let path = self.models_dir.join(format!("{name}.onnx"));
                        let found = path.is_file();
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_xs()
                            .child(div().flex_1().child(*name))
                            .child(
                                div()
                                    .text_color(rgb(if found {
                                        theme::SUCCESS
                                    } else {
                                        theme::MUTED
                                    }))
                                    .child(if found {
                                        t.model_available
                                    } else {
                                        t.model_missing
                                    }),
                            )
                            .into_any_element()
                    })
                    .collect::<Vec<_>>(),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(t.editor_language_hint),
            )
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
                    this.end_resize(event, window, cx)
                }),
            )
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(0.))
                    .gap(px(10.))
                    .p(px(10.))
                    .when(self.show_left, |this| {
                        this.child(self.left_column(cx))
                            .child(self.splitter(true, cx))
                    })
                    .child(self.center_column(cx))
                    .child(self.code_splitter(cx))
                    .child(self.code_column(cx))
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
        (EditorNode::Screentone { dot_size, .. }, NumField::DotSize) => {
            dot_size.first().copied().unwrap_or(7).to_string()
        }
        (EditorNode::Screentone { angle, .. }, NumField::Angle) => angle
            .first()
            .copied()
            .map(fmt_f32)
            .unwrap_or_else(|| "0".into()),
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
        ) => *exact_tiler_size = value.clamp(64.0, 4096.0) as u32,
        (EditorNode::Upscale { target_scale, .. }, NumField::TargetScale) => {
            *target_scale = (value > 0.0).then_some(value.clamp(0.25, 8.0))
        }
        (EditorNode::Sharp { low_input, .. }, NumField::LowInput) => *low_input = value,
        (EditorNode::Sharp { high_input, .. }, NumField::HighInput) => *high_input = value,
        (EditorNode::Sharp { gamma, .. }, NumField::Gamma) => *gamma = value.max(0.01),
        (EditorNode::Sharp { diapason_white, .. }, NumField::DiapasonWhite) => {
            *diapason_white = value
        }
        (EditorNode::Sharp { diapason_black, .. }, NumField::DiapasonBlack) => {
            *diapason_black = value
        }
        (EditorNode::Screentone { dot_size, .. }, NumField::DotSize) => {
            if let Some(slot) = dot_size.first_mut() {
                *slot = value.max(1.0) as u32
            }
        }
        (EditorNode::Screentone { angle, .. }, NumField::Angle) => {
            if let Some(slot) = angle.first_mut() {
                *slot = value
            }
        }
        (EditorNode::Screentone { ssaa_scale, .. }, NumField::SsaaScale) => {
            *ssaa_scale = (value >= 1.0).then_some(value)
        }
        (EditorNode::Resize { width, .. }, NumField::Width) => *width = Some(value.max(1.0) as u32),
        (EditorNode::Resize { height, .. }, NumField::Height) => {
            *height = Some(value.max(1.0) as u32)
        }
        (EditorNode::Resize { percent, .. }, NumField::Percent) => *percent = Some(value.max(0.01)),
        (EditorNode::Resize { spread_size, .. }, NumField::SpreadSize) => {
            *spread_size = value.max(1.0) as u32
        }
        (EditorNode::Level { low_input, .. }, NumField::LowInput) => *low_input = value,
        (EditorNode::Level { high_input, .. }, NumField::HighInput) => *high_input = value,
        (EditorNode::Level { low_output, .. }, NumField::LowOutput) => *low_output = value,
        (EditorNode::Level { high_output, .. }, NumField::HighOutput) => *high_output = value,
        (EditorNode::Level { gamma, .. }, NumField::Gamma) => *gamma = value.max(0.01),
        (EditorNode::HystNorm { blur_n, .. }, NumField::BlurN) => *blur_n = value.max(1.0) as u32,
        (EditorNode::HystNorm { window_radius, .. }, NumField::WindowRadius) => {
            *window_radius = value.max(1.0) as u32
        }
        (EditorNode::HystNorm { min_prominence, .. }, NumField::MinProminence) => {
            *min_prominence = value
        }
        (EditorNode::HystNorm { min_distance, .. }, NumField::MinDistance) => {
            *min_distance = value.max(1.0) as u32
        }
        (EditorNode::HystNorm { percentage, .. }, NumField::Percentage) => *percentage = value,
        (EditorNode::Noise { a, .. }, NumField::NoiseA) => *a = value,
        (EditorNode::Noise { b, .. }, NumField::NoiseB) => *b = value,
        (EditorNode::Noise { alpha, .. }, NumField::NoiseAlpha) => *alpha = value,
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

#[cfg(windows)]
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
        (StockPreset::Default, Locale::En) => ("Default", "DAT · sharp · screentone"),
        (StockPreset::Default, Locale::Ru) => ("Базовый", "DAT · резкость · скринтон"),
        (StockPreset::Mangascale, Locale::En) => ("Mangascale", "GFISR · levels · gray"),
        (StockPreset::Mangascale, Locale::Ru) => ("Mangascale", "GFISR · уровни · серый"),
        (StockPreset::ColorMosrl, Locale::En) => ("Default color", "MOSR · color"),
        (StockPreset::ColorMosrl, Locale::Ru) => ("Цветной", "MOSR · цвет"),
        (StockPreset::ColorHeavy, Locale::En) => ("Heavy color", "DAT F32 · 64 px export"),
        (StockPreset::ColorHeavy, Locale::Ru) => ("Тяжелый цвет", "DAT F32 · экспорт 64 px"),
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
        parity::ResizeFilter::Linear,
        parity::ResizeFilter::Slinear4,
        parity::ResizeFilter::Slinear8,
        parity::ResizeFilter::Hamming,
        parity::ResizeFilter::Shamming4,
        parity::ResizeFilter::Shamming8,
        parity::ResizeFilter::CatmullRom,
        parity::ResizeFilter::Scatmullrom4,
        parity::ResizeFilter::Scatmullrom8,
        parity::ResizeFilter::Mitchell,
        parity::ResizeFilter::Smitchell4,
        parity::ResizeFilter::Smitchell8,
        parity::ResizeFilter::Lanczos,
        parity::ResizeFilter::Slanczos4,
        parity::ResizeFilter::Slanczos8,
        parity::ResizeFilter::Gauss,
        parity::ResizeFilter::Sgauss4,
        parity::ResizeFilter::Sgauss8,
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
        matches!(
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
