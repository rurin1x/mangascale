//! The native MangaScale editor: three panes over one dark surface — the node
//! list, the preview with run controls, and the live inspector.

mod editor;
pub mod i18n;
pub mod markdown;
mod theme;
pub use editor::run as run_editor;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::TryRecvError;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use gpui::prelude::*;
use gpui::{
    AnyElement, App, Application, Bounds, ClickEvent, Context, CursorStyle, ExternalPaths,
    FocusHandle, FontWeight, KeyBinding, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ObjectFit, Render, ScrollDelta, ScrollWheelEvent, SharedString, Task, Window, WindowBounds,
    WindowOptions, actions, div, img, px, relative, rgb, size,
};
use image::{Frame, RgbImage, RgbaImage};

use crate::app::settings::{self, LanguageChoice, Settings};
use crate::app::{self, AppState, Failure};
use crate::compat::{self, HostRequirement, ManifestError};
use crate::inference::{self, DeviceChoice, RuntimeStatus};
use crate::pipeline::{self, Node, NodeKind, NodeOptions, OutputFormat, Stage, Tiler};
use i18n::{Locale, Strings, strings};

actions!(
    mangascale,
    [
        OpenImage,
        OpenFolder,
        RunPipeline,
        CancelRun,
        SaveResult,
        SavePreset,
        ResetPreview,
        SelectPrevious,
        SelectNext,
        FocusNext,
        FocusPrev,
        ActivateFocus
    ]
);

const MAX_PRESET_BYTES: u64 = 4 * 1024 * 1024;
const TILE_SIZES: &[u32] = &[96, 128, 160, 192, 224, 256, 320, 384, 512, 768];
const RESIZE_STEPS: &[u32] = &[25, 50, 75, 100, 125, 150, 200, 300, 400];

pub fn run() {
    let settings_path = settings::settings_path();
    let (settings, settings_error) = match settings::load_from(&settings_path) {
        Ok(settings) => (settings, None),
        Err(error) => {
            // A first start has no file; only a real read/parse failure is
            // worth reporting.
            let error = if settings_path.exists() {
                Some(error)
            } else {
                None
            };
            (Settings::default(), error)
        }
    };
    let system_languages = i18n::system_languages();
    let locale = i18n::resolve(settings.language, &system_languages);
    let initial_image = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .filter(|path| path.is_file());

    Application::new().run(move |cx: &mut App| {
        cx.bind_keys([
            KeyBinding::new("ctrl-o", OpenImage, Some("Workspace")),
            KeyBinding::new("ctrl-shift-o", OpenFolder, Some("Workspace")),
            KeyBinding::new("ctrl-shift-s", SavePreset, Some("Workspace")),
            KeyBinding::new("ctrl-0", ResetPreview, Some("Workspace")),
            KeyBinding::new("ctrl-r", RunPipeline, Some("Workspace")),
            KeyBinding::new("f5", RunPipeline, Some("Workspace")),
            KeyBinding::new("escape", CancelRun, Some("Workspace")),
            KeyBinding::new("ctrl-s", SaveResult, Some("Workspace")),
            KeyBinding::new("up", SelectPrevious, Some("Workspace")),
            KeyBinding::new("down", SelectNext, Some("Workspace")),
            KeyBinding::new("tab", FocusNext, None),
            KeyBinding::new("shift-tab", FocusPrev, None),
            KeyBinding::new("enter", ActivateFocus, None),
            KeyBinding::new("space", ActivateFocus, None),
        ]);
        let workspace = cx.new(|cx| {
            Workspace::new(
                cx,
                settings.clone(),
                locale,
                system_languages.clone(),
                settings_error.clone(),
                initial_image.clone(),
            )
        });
        let focus = workspace.read(cx).focus.clone();
        let bounds = Bounds::centered(None, size(px(1280.), px(820.)), cx);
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
                apply_dark_titlebar(window);
            })
            .ok();
        cx.activate(true);
    });
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewTab {
    Source,
    Result,
    Compare,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    Node,
    Settings,
    Queue,
}

enum Notice {
    Settings(String),
    Saved(PathBuf),
    SaveFailed(pipeline::RunError),
    Imported(app::ImportReport),
    PresetFailed(crate::pipeline::preset::PresetError),
    Plugin { name: String, host: HostRequirement },
    PluginApplied(String),
    PluginCannotRun(HostRequirement),
    PluginHostMissing,
    PluginRunFailed(String),
    PluginFailed(ManifestError),
    FileTooLarge(PathBuf),
    QueueEmpty,
    PresetSaved(PathBuf),
    QueueTruncated,
    DropOne,
    Busy,
}

struct Workspace {
    state: AppState,
    locale: Locale,
    system_languages: Vec<String>,
    focus: FocusHandle,
    focus_open_image: FocusHandle,
    focus_open_folder: FocusHandle,
    focus_preview_source: FocusHandle,
    focus_preview_result: FocusHandle,
    focus_preview_compare: FocusHandle,
    focus_inspector_node: FocusHandle,
    focus_inspector_settings: FocusHandle,
    focus_inspector_queue: FocusHandle,
    focus_run: FocusHandle,
    focus_cancel: FocusHandle,
    focus_save: FocusHandle,
    source_preview: Option<Arc<gpui::RenderImage>>,
    result_preview: Option<Arc<gpui::RenderImage>>,
    preview_tab: PreviewTab,
    inspector_tab: InspectorTab,
    add_menu_open: bool,
    model_menu_open: bool,
    loading_image: bool,
    load_generation: u64,
    notice: Option<Notice>,
    runtime: RuntimeStatus,
    poll_task: Option<Task<()>>,
    left_width: f32,
    right_width: f32,
    resizing: Option<Resize>,
    zoom: f32,
    pan: (f32, f32),
    source_dims: Option<(u32, u32)>,
    result_dims: Option<(u32, u32)>,
    preview_drag: Option<(f32, f32, f32, f32)>,
    queue_selected: Option<usize>,
    batch_poll_task: Option<Task<()>>,
    plugin_pending: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResizePane {
    Left,
    Right,
}

struct Resize {
    pane: ResizePane,
    start_x: f32,
    start_width: f32,
}

impl Workspace {
    fn new(
        cx: &mut Context<Self>,
        settings: Settings,
        locale: Locale,
        system_languages: Vec<String>,
        settings_error: Option<String>,
        initial_image: Option<PathBuf>,
    ) -> Self {
        let state = AppState::new(settings);
        let runtime = inference::runtime_status();
        let mut workspace = Self {
            state,
            locale,
            system_languages,
            focus: cx.focus_handle(),
            focus_open_image: cx.focus_handle().tab_index(1).tab_stop(true),
            focus_open_folder: cx.focus_handle().tab_index(2).tab_stop(true),
            focus_preview_source: cx.focus_handle().tab_index(3).tab_stop(true),
            focus_preview_result: cx.focus_handle().tab_index(4).tab_stop(true),
            focus_preview_compare: cx.focus_handle().tab_index(5).tab_stop(true),
            focus_inspector_node: cx.focus_handle().tab_index(6).tab_stop(true),
            focus_inspector_settings: cx.focus_handle().tab_index(7).tab_stop(true),
            focus_inspector_queue: cx.focus_handle().tab_index(8).tab_stop(true),
            focus_run: cx.focus_handle().tab_index(9).tab_stop(true),
            focus_cancel: cx.focus_handle().tab_index(10).tab_stop(true),
            focus_save: cx.focus_handle().tab_index(11).tab_stop(true),
            source_preview: None,
            result_preview: None,
            preview_tab: PreviewTab::Source,
            inspector_tab: InspectorTab::Node,
            add_menu_open: false,
            model_menu_open: false,
            loading_image: false,
            load_generation: 0,
            notice: settings_error.map(Notice::Settings),
            runtime,
            poll_task: None,
            left_width: 252.0,
            right_width: 330.0,
            resizing: None,
            zoom: 1.0,
            pan: (0., 0.),
            source_dims: None,
            result_dims: None,
            preview_drag: None,
            queue_selected: None,
            batch_poll_task: None,
            plugin_pending: false,
        };
        if let Some(path) = initial_image {
            workspace.load_source(path, cx, true);
        }
        workspace
    }

    fn strings(&self) -> &'static Strings {
        strings(self.locale)
    }

    // --- image loading -------------------------------------------------

    fn load_source(&mut self, path: PathBuf, cx: &mut Context<Self>, marks_baseline: bool) {
        if self.state.running.is_some() || self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        self.result_preview = None;
        self.result_dims = None;
        self.source_dims = None;
        self.queue_selected = None;
        self.zoom = 1.0;
        self.pan = (0., 0.);
        self.loading_image = true;
        self.load_generation += 1;
        let generation = self.load_generation;
        self.state.source_error = None;
        cx.notify();
        let decode_path = path.clone();
        let task = cx.background_spawn(async move {
            let image = app::decode_image(&decode_path)?;
            let preview = app::preview(&image);
            Ok::<_, app::ImageError>((image, preview))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            this.update(cx, |workspace, cx| {
                // A later pick supersedes this decode; dropping the stale
                // result keeps the visible image and the run source in sync.
                if workspace.load_generation != generation {
                    return;
                }
                if workspace.state.batch_job.is_some()
                    || workspace.state.running.is_some()
                    || workspace.plugin_pending
                {
                    workspace.loading_image = false;
                    cx.notify();
                    return;
                }
                workspace.loading_image = false;
                match result {
                    Ok((image, preview)) => {
                        workspace.source_dims = Some(image.dimensions());
                        workspace.state.set_source(path, image);
                        if marks_baseline {
                            workspace.state.mark_preset_saved();
                        }
                        workspace.source_preview = Some(render_image(&preview));
                        workspace.result_dims = None;
                        workspace.preview_tab = PreviewTab::Source;
                    }
                    Err(error) => workspace.state.source_error = Some(error),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn load_folder(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.state.running.is_some() || self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        let mode = self
            .state
            .nodes
            .iter()
            .find_map(|node| match &node.options {
                NodeOptions::Source { mode, .. } => Some(mode.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "rgb".to_string());
        let truncated = self.state.set_folder_source(path, false, mode);
        if truncated {
            self.notice = Some(Notice::QueueTruncated);
        }
        self.inspector_tab = InspectorTab::Queue;
        self.source_preview = None;
        self.result_preview = None;
        self.source_dims = None;
        self.result_dims = None;
        self.zoom = 1.0;
        self.pan = (0., 0.);
        self.preview_tab = PreviewTab::Source;
        self.queue_selected = if self.state.queue.is_empty() {
            None
        } else {
            Some(0)
        };
        if let Some(item) = self.state.queue.first() {
            self.load_queue_preview(item.input.clone(), cx);
        } else {
            self.loading_image = false;
            cx.notify();
        }
    }

    fn load_queue_preview(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        self.loading_image = true;
        self.load_generation += 1;
        let generation = self.load_generation;
        self.state.source_error = None;
        cx.notify();
        let decode_path = path.clone();
        let task = cx.background_spawn(async move { app::decode_image(&decode_path) });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            this.update(cx, |workspace, cx| {
                if workspace.load_generation != generation {
                    return;
                }
                if workspace.state.batch_job.is_some()
                    || workspace.state.running.is_some()
                    || workspace.plugin_pending
                {
                    workspace.loading_image = false;
                    cx.notify();
                    return;
                }
                workspace.loading_image = false;
                match result {
                    Ok(image) => {
                        workspace.source_dims = Some(image.dimensions());
                        workspace.source_preview = Some(render_image(&app::preview(&image)));
                    }
                    Err(error) => workspace.state.source_error = Some(error),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn pick_folder(&mut self, cx: &mut Context<Self>) {
        if self.queue_edit_locked(cx) {
            return;
        }
        let title = self.strings().pick_folder;
        if let Some(path) = pick_folder_dialog(title) {
            self.load_folder(path, cx);
        }
    }

    fn reset_preview(&mut self) {
        self.zoom = 1.0;
        self.pan = (0., 0.);
    }

    fn refresh_result_preview(&mut self) {
        self.result_dims = self
            .state
            .result
            .as_ref()
            .map(|result| (result.summary.width, result.summary.height));
        self.result_preview = self
            .state
            .result
            .as_ref()
            .map(|result| render_image(&result.preview));
    }

    fn pick_source(&mut self, cx: &mut Context<Self>) {
        if self.queue_edit_locked(cx) {
            return;
        }
        let title = self.strings().pick_image;
        if let Some(path) = pick_image_file(title) {
            self.load_source(path, cx, false);
        }
    }

    fn pick_model(&mut self, node_id: u64, cx: &mut Context<Self>) {
        let title = self.strings().pick_model;
        if let Some(path) = pick_model_file(title) {
            self.state.set_model(node_id, path);
            self.model_menu_open = false;
            cx.notify();
        }
    }

    fn pick_output(&mut self, node_id: u64, current: Option<&PathBuf>, cx: &mut Context<Self>) {
        if self.queue_edit_locked(cx) {
            return;
        }
        let folder = self
            .state
            .nodes
            .iter()
            .find(|node| node.id == node_id)
            .is_some_and(|node| matches!(node.options, NodeOptions::Output { folder: true, .. }));
        if folder {
            if let Some(path) = pick_folder_dialog(self.strings().pick_output) {
                self.state.set_output_path(node_id, path);
                cx.notify();
            }
            return;
        }
        let title = self.strings().pick_output;
        let suggested = current
            .and_then(|path| path.file_name())
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "result.png".to_string());
        let start_dir = current.and_then(|path| path.parent().map(|parent| parent.to_path_buf()));
        if let Some(path) = pick_save_file(title, &suggested, start_dir.as_deref()) {
            self.state.set_output_format(OutputFormat::from_path(&path));
            self.state.set_output_path(node_id, path);
            cx.notify();
        }
    }

    // --- run control ---------------------------------------------------

    fn queue_edit_locked(&mut self, cx: &mut Context<Self>) -> bool {
        if self.state.running.is_some() || self.state.batch_job.is_some() {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return true;
        }
        false
    }

    fn can_run(&self) -> bool {
        if !self.state.issues.is_empty() || self.state.batch_job.is_some() || self.plugin_pending {
            return false;
        }
        if self.state.is_folder_source() {
            self.state
                .queue
                .iter()
                .any(|item| !matches!(item.status, app::batch::QueueStatus::Done { .. }))
        } else {
            self.state.running.is_none() && self.state.source.is_some()
        }
    }

    fn start_run(&mut self, cx: &mut Context<Self>) {
        if self.state.is_folder_source() {
            self.start_batch_run(None, cx);
            return;
        }
        if self.state.running.is_some() || self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        // The DLL may have appeared after startup; a run retries the lookup.
        self.runtime = inference::runtime_status();
        match self.state.job_request() {
            Ok(request) => {
                let job = app::start_job(request);
                self.state.failure = None;
                self.state.cancelled = false;
                self.state.running = Some(app::Running {
                    stage: Stage::Decode,
                    model_loading: true,
                    device: None,
                    tiles_done: 0,
                    tiles_total: 0,
                    started: Instant::now(),
                    cancel: Arc::clone(&job.cancel),
                });
                self.state.job = Some(job);
                self.preview_tab = PreviewTab::Result;
                self.notice = None;
                self.spawn_poll(cx);
                cx.notify();
            }
            Err(issues) => {
                self.state.issues = issues;
                cx.notify();
            }
        }
    }

    fn start_batch_run(&mut self, indices: Option<Vec<usize>>, cx: &mut Context<Self>) {
        if self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        self.runtime = inference::runtime_status();
        match self.state.batch_request(indices) {
            Ok(request) if !request.items.is_empty() => {
                for (index, _, _) in &request.items {
                    if let Some(item) = self.state.queue.get_mut(*index) {
                        item.status = app::batch::QueueStatus::Pending;
                    }
                }
                let job = app::batch::start_batch(request);
                let cancel = Arc::clone(&job.cancel);
                self.state.batch = Some(app::BatchView {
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
                    cancel,
                });
                self.state.batch_job = Some(job);
                self.state.batch_preview = None;
                self.state.failure = None;
                self.state.cancelled = false;
                self.result_preview = None;
                self.preview_tab = PreviewTab::Source;
                self.zoom = 1.0;
                self.pan = (0., 0.);
                self.notice = None;
                self.spawn_batch_poll(cx);
                cx.notify();
            }
            Ok(_) => {
                self.notice = Some(Notice::QueueEmpty);
                cx.notify();
            }
            Err(issues) => {
                self.state.issues = issues;
                cx.notify();
            }
        }
    }

    fn retry_failed(&mut self, cx: &mut Context<Self>) {
        let indices: Vec<usize> = self
            .state
            .queue
            .iter()
            .enumerate()
            .filter(|(_, item)| matches!(item.status, app::batch::QueueStatus::Failed(_)))
            .map(|(index, _)| index)
            .collect();
        if indices.is_empty() {
            return;
        }
        self.start_batch_run(Some(indices), cx);
    }

    fn spawn_batch_poll(&mut self, cx: &mut Context<Self>) {
        let task = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(40))
                    .await;
                let Ok(done) = this.update(cx, |workspace, cx| {
                    workspace.drain_batch_events();
                    cx.notify();
                    workspace.state.batch_job.is_none()
                }) else {
                    break;
                };
                if done {
                    break;
                }
            }
        });
        self.batch_poll_task = Some(task);
    }

    fn drain_batch_events(&mut self) {
        let mut finished = false;
        let mut disconnected = false;
        let mut events = Vec::new();
        if let Some(job) = self.state.batch_job.as_ref() {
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
            if let app::batch::BatchEvent::FileDone { index, preview, .. } = &event {
                if let app::batch::BatchEvent::FileDone { width, height, .. } = &event {
                    self.result_dims = Some((*width, *height));
                }
                self.result_preview = Some(render_image(preview));
                self.preview_tab = PreviewTab::Result;
                self.queue_selected = Some(*index);
            }
            finished |= self.state.apply_batch_event(event);
        }
        if disconnected {
            self.state.fail_batch_thread();
            finished = true;
        }
        if finished {
            self.state.batch_job = None;
        }
    }

    fn spawn_poll(&mut self, cx: &mut Context<Self>) {
        let task = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_millis(40))
                    .await;
                let Ok(done) = this.update(cx, |workspace, cx| {
                    workspace.drain_job_events();
                    cx.notify();
                    workspace.state.job.is_none()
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

    fn drain_job_events(&mut self) {
        let mut finished = false;
        let mut disconnected = false;
        let mut events = Vec::new();
        if let Some(job) = self.state.job.as_ref() {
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
            finished |= self.state.apply_event(event);
        }
        if disconnected {
            self.state.fail_run_thread();
            finished = true;
        }
        if finished {
            self.state.job = None;
            if self.state.result.is_some() {
                self.refresh_result_preview();
                self.preview_tab = PreviewTab::Result;
            }
        }
    }

    fn cancel_run(&mut self, cx: &mut Context<Self>) {
        if let Some(job) = &self.state.batch_job {
            job.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(running) = &self.state.running {
            running.cancel();
        }
        cx.notify();
    }

    fn save_result(&mut self, cx: &mut Context<Self>) {
        let Some(result) = self.state.result.clone() else {
            return;
        };
        let title = self.strings().pick_result;
        let suggested = result
            .summary
            .output
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_else(|| "result.png".to_string());
        let Some(path) = pick_save_file(title, &suggested, result.summary.output.parent()) else {
            return;
        };
        let format = OutputFormat::from_path(&path);
        let image = Arc::clone(&result.image);
        let save_path = path.clone();
        let task =
            cx.background_spawn(
                async move { pipeline::save_image(image.as_ref(), &save_path, format) },
            );
        cx.spawn(async move |this, cx| {
            let outcome = task.await;
            this.update(cx, |workspace, cx| {
                workspace.notice = Some(match outcome {
                    Ok(()) => Notice::Saved(path),
                    Err(error) => Notice::SaveFailed(error),
                });
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn select_relative(&mut self, delta: i32) {
        if self.state.nodes.is_empty() {
            return;
        }
        let current = self
            .state
            .selected
            .and_then(|id| self.state.nodes.iter().position(|node| node.id == id))
            .unwrap_or(0) as i32;
        let next = (current + delta).clamp(0, self.state.nodes.len() as i32 - 1) as usize;
        self.state.selected = Some(self.state.nodes[next].id);
    }

    // --- language and device -------------------------------------------

    fn set_language(&mut self, choice: LanguageChoice) {
        self.state.settings.language = choice;
        self.locale = i18n::resolve(choice, &self.system_languages);
        if let Err(error) = settings::save_to(&settings::settings_path(), &self.state.settings) {
            self.notice = Some(Notice::Settings(error));
        }
    }

    fn save_preset(&mut self, cx: &mut Context<Self>) {
        let title = self.strings().save_preset;
        let start = self
            .state
            .source_path
            .as_ref()
            .and_then(|path| path.parent().map(Path::to_path_buf));
        let Some(path) = pick_save_file(title, "preset.json", start.as_deref()) else {
            return;
        };
        let text = self.state.export_preset_text();
        if text.len() as u64 > MAX_PRESET_BYTES {
            self.notice = Some(Notice::FileTooLarge(path));
            cx.notify();
            return;
        }
        let temp = crate::fsutil::temp_path(&path);
        let write =
            std::fs::write(&temp, text).and_then(|_| crate::fsutil::replace_file(&temp, &path));
        if write.is_ok() {
            self.state.mark_preset_saved();
        } else {
            let _ = std::fs::remove_file(&temp);
        }
        self.notice = Some(match write {
            Ok(()) => Notice::PresetSaved(path),
            Err(error) => Notice::Settings(error.to_string()),
        });
        cx.notify();
    }

    fn import_preset(&mut self, cx: &mut Context<Self>) {
        if self.state.running.is_some() || self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        let title = self.strings().import_preset;
        let Some(path) = pick_preset_file(title) else {
            return;
        };
        if std::fs::metadata(&path).map(|data| data.len()).unwrap_or(0) > MAX_PRESET_BYTES {
            self.notice = Some(Notice::FileTooLarge(path));
            cx.notify();
            return;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                self.notice = Some(Notice::Settings(error.to_string()));
                cx.notify();
                return;
            }
        };
        match self.state.import_preset(&text) {
            Ok(report) => self.apply_imported(report, cx),
            Err(error) => self.notice = Some(Notice::PresetFailed(error)),
        }
        cx.notify();
    }

    fn apply_imported(&mut self, report: app::ImportReport, cx: &mut Context<Self>) {
        self.notice = Some(Notice::Imported(report));
        self.source_preview = None;
        self.result_preview = None;
        self.source_dims = None;
        self.result_dims = None;
        self.zoom = 1.0;
        self.pan = (0., 0.);
        self.preview_tab = PreviewTab::Source;
        if self.state.is_folder_source() {
            self.inspector_tab = InspectorTab::Queue;
            self.queue_selected = if self.state.queue.is_empty() {
                None
            } else {
                Some(0)
            };
            if let Some(item) = self.state.queue.first() {
                self.load_queue_preview(item.input.clone(), cx);
            }
        } else {
            let source = self
                .state
                .nodes
                .iter()
                .find_map(|node| match &node.options {
                    NodeOptions::Source { path, .. } => path.clone(),
                    _ => None,
                });
            match source {
                Some(source)
                    if self.state.source_path.as_ref() != Some(&source) && source.is_file() =>
                {
                    self.load_source(source, cx, true);
                }
                _ => {}
            }
        }
        cx.notify();
    }

    fn apply_plugin(&mut self, cx: &mut Context<Self>) {
        if self.state.running.is_some() || self.state.batch_job.is_some() || self.plugin_pending {
            self.notice = Some(Notice::Busy);
            cx.notify();
            return;
        }
        let Some(manifest_path) = pick_plugin_manifest(self.strings().apply_plugin) else {
            return;
        };
        let manifest_path = absolute_path(&manifest_path);
        let manifest_size = std::fs::metadata(&manifest_path)
            .map(|data| data.len())
            .unwrap_or(0);
        if manifest_size > compat::MAX_MANIFEST_BYTES as u64 {
            self.notice = Some(Notice::PluginFailed(ManifestError::TooLarge(
                manifest_size as usize,
            )));
            cx.notify();
            return;
        }
        let bytes = match std::fs::read(&manifest_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.notice = Some(Notice::PluginRunFailed(error.to_string()));
                cx.notify();
                return;
            }
        };
        if bytes.len() > compat::MAX_MANIFEST_BYTES {
            self.notice = Some(Notice::PluginFailed(ManifestError::TooLarge(bytes.len())));
            cx.notify();
            return;
        }
        let text = String::from_utf8_lossy(&bytes);
        let manifest = match compat::parse_manifest(&text) {
            Ok(manifest) => manifest,
            Err(error) => {
                self.notice = Some(Notice::PluginFailed(error));
                cx.notify();
                return;
            }
        };
        if manifest.sandbox != compat::Sandbox::Worker
            || !manifest.caps.iter().any(|cap| cap == "pipeline")
        {
            self.notice = Some(Notice::PluginCannotRun(compat::host_requirement(&manifest)));
            cx.notify();
            return;
        }
        let Some(host) = plugin_host_path() else {
            self.notice = Some(Notice::PluginHostMissing);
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
            self.notice = Some(Notice::PluginRunFailed(error.to_string()));
            cx.notify();
            return;
        }
        let config_path = temp.join("config-in.json");
        let output_path = temp.join("config-out.json");
        if let Err(error) = std::fs::write(&config_path, self.state.export_preset_text()) {
            let _ = std::fs::remove_dir_all(&temp);
            self.notice = Some(Notice::PluginRunFailed(error.to_string()));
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
            self.notice = Some(Notice::PluginRunFailed(
                "plugin, host or temporary path contains ',' or '*', which Node's permission list cannot encode".to_string(),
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
                    let detail = lines
                        .iter()
                        .find_map(|line| line.strip_prefix("plugin host: "))
                        .or_else(|| lines.first().copied())
                        .unwrap_or("plugin host failed")
                        .to_string();
                    Err(detail)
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
                if workspace.state.running.is_some() || workspace.state.batch_job.is_some() {
                    workspace.notice = Some(Notice::Busy);
                    cx.notify();
                    return;
                }
                match result {
                    Ok(text) => match workspace.state.import_preset(&text) {
                        Ok(report) => {
                            workspace.apply_imported(report, cx);
                            workspace.notice = Some(Notice::PluginApplied(name));
                        }
                        Err(error) => {
                            workspace.notice = Some(Notice::PresetFailed(error));
                        }
                    },
                    Err(detail) => workspace.notice = Some(Notice::PluginRunFailed(detail)),
                }
                cx.notify();
            })
            .ok();
        })
        .detach();
    }

    fn check_plugin(&mut self, cx: &mut Context<Self>) {
        let title = self.strings().check_plugin;
        let Some(path) = pick_plugin_manifest(title) else {
            return;
        };
        let size = std::fs::metadata(&path).map(|data| data.len()).unwrap_or(0);
        if size > compat::MAX_MANIFEST_BYTES as u64 {
            self.notice = Some(Notice::PluginFailed(ManifestError::TooLarge(size as usize)));
            cx.notify();
            return;
        }
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(error) => {
                self.notice = Some(Notice::Settings(error.to_string()));
                cx.notify();
                return;
            }
        };
        self.notice = Some(match compat::parse_manifest(&text) {
            Ok(manifest) => {
                let host = compat::host_requirement(&manifest);
                Notice::Plugin {
                    name: manifest.name,
                    host,
                }
            }
            Err(error) => Notice::PluginFailed(error),
        });
        cx.notify();
    }

    fn set_device(&mut self, device: DeviceChoice) {
        self.state.settings.device = device;
        if let Err(error) = settings::save_to(&settings::settings_path(), &self.state.settings) {
            self.notice = Some(Notice::Settings(error));
        }
    }

    // --- actions -------------------------------------------------------

    fn open_image(&mut self, _: &OpenImage, _: &mut Window, cx: &mut Context<Self>) {
        self.pick_source(cx);
    }

    fn open_folder_action(&mut self, _: &OpenFolder, _: &mut Window, cx: &mut Context<Self>) {
        self.pick_folder(cx);
    }

    fn save_preset_action(&mut self, _: &SavePreset, _: &mut Window, cx: &mut Context<Self>) {
        self.save_preset(cx);
    }

    fn reset_preview_action(&mut self, _: &ResetPreview, _: &mut Window, cx: &mut Context<Self>) {
        self.reset_preview();
        cx.notify();
    }

    fn run_pipeline(&mut self, _: &RunPipeline, _: &mut Window, cx: &mut Context<Self>) {
        self.start_run(cx);
    }

    fn cancel_action(&mut self, _: &CancelRun, _: &mut Window, cx: &mut Context<Self>) {
        self.cancel_run(cx);
    }

    fn save_action(&mut self, _: &SaveResult, _: &mut Window, cx: &mut Context<Self>) {
        self.save_result(cx);
    }

    fn select_previous(&mut self, _: &SelectPrevious, _: &mut Window, cx: &mut Context<Self>) {
        self.select_relative(-1);
        cx.notify();
    }

    fn select_next(&mut self, _: &SelectNext, _: &mut Window, cx: &mut Context<Self>) {
        self.select_relative(1);
        cx.notify();
    }

    fn focus_next(&mut self, _: &FocusNext, window: &mut Window, _: &mut Context<Self>) {
        window.focus_next();
    }

    fn focus_prev(&mut self, _: &FocusPrev, window: &mut Window, _: &mut Context<Self>) {
        window.focus_prev();
    }

    fn activate_focused(&mut self, _: &ActivateFocus, window: &mut Window, cx: &mut Context<Self>) {
        if self.focus_open_image.is_focused(window) {
            self.pick_source(cx);
        } else if self.focus_open_folder.is_focused(window) {
            self.pick_folder(cx);
        } else if self.focus_preview_source.is_focused(window) {
            self.preview_tab = PreviewTab::Source;
            cx.notify();
        } else if self.focus_preview_result.is_focused(window) {
            self.preview_tab = PreviewTab::Result;
            cx.notify();
        } else if self.focus_preview_compare.is_focused(window) {
            self.preview_tab = PreviewTab::Compare;
            cx.notify();
        } else if self.focus_inspector_node.is_focused(window) {
            self.inspector_tab = InspectorTab::Node;
            cx.notify();
        } else if self.focus_inspector_settings.is_focused(window) {
            self.inspector_tab = InspectorTab::Settings;
            cx.notify();
        } else if self.focus_inspector_queue.is_focused(window) {
            self.inspector_tab = InspectorTab::Queue;
            cx.notify();
        } else if self.focus_run.is_focused(window) {
            self.start_run(cx);
        } else if self.focus_cancel.is_focused(window) {
            self.cancel_run(cx);
        } else if self.focus_save.is_focused(window) {
            self.save_result(cx);
        }
    }

    // --- pane resizing -------------------------------------------------

    fn begin_resize(&mut self, pane: ResizePane, x: f32) {
        let start_width = match pane {
            ResizePane::Left => self.left_width,
            ResizePane::Right => self.right_width,
        };
        self.resizing = Some(Resize {
            pane,
            start_x: x,
            start_width,
        });
    }

    fn resize_move(&mut self, event: &MouseMoveEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(resize) = self.resizing.as_ref() else {
            return;
        };
        if !event.dragging() {
            return;
        }
        let delta = f32::from(event.position.x) - resize.start_x;
        let window_width = f32::from(window.bounds().size.width);
        match resize.pane {
            ResizePane::Left => {
                let max = (window_width - self.right_width - 320.0).max(190.0);
                self.left_width = (resize.start_width + delta).clamp(190.0, max);
            }
            ResizePane::Right => {
                let max = (window_width - self.left_width - 320.0).max(260.0);
                self.right_width = (resize.start_width - delta).clamp(260.0, max);
            }
        }
        cx.notify();
    }

    fn end_resize(&mut self, _: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.resizing.take().is_some() {
            cx.notify();
        }
    }

    fn splitter(&mut self, pane: ResizePane, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .w(px(5.))
            .h_full()
            .flex_shrink_0()
            .cursor(CursorStyle::ResizeLeftRight)
            .hover(|style| style.bg(rgb(theme::BORDER_STRONG)))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, event: &MouseDownEvent, _, cx| {
                    this.begin_resize(pane, f32::from(event.position.x));
                    cx.notify();
                }),
            )
    }

    // --- rendering -----------------------------------------------------

    fn header(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.strings();
        let focus_open_image = self.focus_open_image.clone();
        let focus_open_folder = self.focus_open_folder.clone();
        let device = self.state.settings.device;
        let device_label = match device {
            DeviceChoice::Auto => t.device_auto,
            DeviceChoice::Nvidia => t.device_nvidia,
            DeviceChoice::Cpu => t.device_cpu,
        };
        div()
            .flex()
            .items_center()
            .gap(px(12.))
            .px(px(16.))
            .py(px(10.))
            .border_b_1()
            .border_color(rgb(theme::BORDER))
            .bg(rgb(theme::BG))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(div().size(px(10.)).rounded_full().bg(rgb(theme::PRIMARY)))
                    .child(
                        div()
                            .text_lg()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t.app_title),
                    ),
            )
            .child(
                button(t.choose_image, false, true)
                    .id("header-open-image")
                    .track_focus(&focus_open_image)
                    .focus(|style| style.border_color(rgb(theme::TEXT)))
                    .hover(|style| style.border_color(rgb(theme::BORDER_STRONG)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.pick_source(cx);
                    })),
            )
            .child(
                button(t.open_folder, false, true)
                    .id("header-open-folder")
                    .track_focus(&focus_open_folder)
                    .focus(|style| style.border_color(rgb(theme::TEXT)))
                    .hover(|style| style.border_color(rgb(theme::BORDER_STRONG)))
                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                        this.pick_folder(cx);
                    })),
            )
            .child(div().flex_1())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(10.))
                    .py(px(4.))
                    .rounded_full()
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(format!("{}: {device_label}", t.device)),
            )
    }

    fn node_label(&self, kind: NodeKind) -> &'static str {
        let t = self.strings();
        match kind {
            NodeKind::Source => t.node_source,
            NodeKind::Resize => t.node_resize,
            NodeKind::Upscale => t.node_upscale,
            NodeKind::Output => t.node_output,
        }
    }

    fn node_detail(&self, node: &Node) -> String {
        let t = self.strings();
        match &node.options {
            NodeOptions::Source { path, .. } => path
                .as_ref()
                .and_then(|path| path.file_name())
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_else(|| t.no_image.to_string()),
            NodeOptions::Resize { percent } => format!("{percent}{}", t.percent),
            NodeOptions::Upscale { model, tile, tiler } => {
                let model = model
                    .as_ref()
                    .and_then(|path| path.file_stem())
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| t.unknown_model.to_string());
                match tiler {
                    Tiler::Exact => format!("{model} · {tile}px"),
                    Tiler::Max => format!("{model} · {}", t.tiling_max),
                }
            }
            NodeOptions::Output { path, format, .. } => {
                let extension = match format {
                    OutputFormat::Png => t.format_png,
                    OutputFormat::Jpeg => t.format_jpeg,
                };
                match path.as_ref().and_then(|path| path.file_name()) {
                    Some(name) => format!("{} · {extension}", name.to_string_lossy()),
                    None => extension.to_string(),
                }
            }
        }
    }

    fn node_row(&mut self, node: &Node, cx: &mut Context<Self>) -> AnyElement {
        let selected = self.state.selected == Some(node.id);
        let enabled = node.enabled;
        let id = node.id;
        let label = self.node_label(node.kind());
        let detail = self.node_detail(node);
        div()
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(8.))
            .py(px(7.))
            .rounded_md()
            .bg(if selected {
                rgb(theme::SURFACE_RAISED)
            } else {
                rgb(theme::SURFACE)
            })
            .border_1()
            .border_color(if selected {
                rgb(theme::BORDER_STRONG)
            } else {
                rgb(theme::SURFACE)
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .flex_1()
                    .min_w(px(0.))
                    .id(("node-row", id))
                    .cursor_pointer()
                    .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.state.select(id);
                        cx.notify();
                    }))
                    .child(div().w(px(6.)).h(px(22.)).rounded_full().bg(if enabled {
                        rgb(theme::PRIMARY)
                    } else {
                        rgb(theme::BORDER)
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .flex_1()
                            .min_w(px(0.))
                            .child(div().text_sm().child(label))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .truncate()
                                    .child(detail),
                            ),
                    ),
            )
            .child(
                div()
                    .id(("node-toggle", id))
                    .cursor_pointer()
                    .w(px(26.))
                    .h(px(15.))
                    .rounded_full()
                    .p(px(2.))
                    .bg(if enabled {
                        rgb(theme::SUCCESS)
                    } else {
                        rgb(theme::BORDER)
                    })
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.state.toggle_enabled(id);
                        cx.notify();
                    }))
                    .child(
                        div()
                            .size(px(11.))
                            .rounded_full()
                            .bg(rgb(theme::BG))
                            .ml(if enabled { px(11.) } else { px(0.) }),
                    ),
            )
            .into_any_element()
    }

    fn left_pane(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.strings();
        let rows: Vec<AnyElement> = self
            .state
            .nodes
            .clone()
            .iter()
            .map(|node| self.node_row(node, cx))
            .collect();
        let add_entries: Vec<AnyElement> = if self.add_menu_open {
            [
                (NodeKind::Resize, t.add_resize),
                (NodeKind::Upscale, t.add_upscale),
                (NodeKind::Output, t.add_output),
            ]
            .into_iter()
            .enumerate()
            .map(|(index, (kind, label))| {
                div()
                    .id(("add-kind", index as u64))
                    .cursor_pointer()
                    .px(px(8.))
                    .py(px(6.))
                    .rounded_md()
                    .text_sm()
                    .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.state.add_node(kind);
                        this.add_menu_open = false;
                        cx.notify();
                    }))
                    .child(label)
                    .into_any_element()
            })
            .collect()
        } else {
            Vec::new()
        };

        div()
            .flex()
            .flex_col()
            .w(px(self.left_width))
            .flex_shrink_0()
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .px(px(12.))
                    .py(px(10.))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER))
                    .child(
                        div()
                            .text_sm()
                            .font_weight(FontWeight::SEMIBOLD)
                            .child(t.pane_nodes),
                    )
                    .child(
                        div()
                            .px(px(6.))
                            .rounded_full()
                            .bg(rgb(theme::SURFACE_RAISED))
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(self.state.nodes.len().to_string()),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .id("add-node")
                            .cursor_pointer()
                            .px(px(8.))
                            .py(px(3.))
                            .rounded_md()
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.add_menu_open = !this.add_menu_open;
                                cx.notify();
                            }))
                            .child(format!("+ {}", t.add_node)),
                    ),
            )
            .child(
                div()
                    .id("node-list")
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .px(px(8.))
                    .py(px(8.))
                    .flex_1()
                    .min_h(px(0.))
                    .bg(rgb(theme::SURFACE))
                    .text_color(rgb(theme::TEXT))
                    .overflow_y_scroll()
                    .when(self.add_menu_open, |this| {
                        this.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .p(px(4.))
                                .mb(px(4.))
                                .rounded_md()
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .bg(rgb(theme::SUNKEN))
                                .children(add_entries),
                        )
                    })
                    .children(rows),
            )
            .child(
                div()
                    .px(px(12.))
                    .py(px(8.))
                    .border_t_1()
                    .border_color(rgb(theme::BORDER))
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child("Tab/Enter · F5 · ↑↓"),
            )
    }

    fn preview_pane(&mut self, window: &Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.strings();
        let focus_source = self.focus_preview_source.clone();
        let focus_result = self.focus_preview_result.clone();
        let focus_compare = self.focus_preview_compare.clone();
        let source_active = self.preview_tab == PreviewTab::Source;
        let compare = self.preview_tab == PreviewTab::Compare;
        let has_result = self.result_preview.is_some();
        let preview = match self.preview_tab {
            PreviewTab::Source => self.source_preview.clone(),
            PreviewTab::Result | PreviewTab::Compare => self.result_preview.clone(),
        };
        let badge = match self.preview_tab {
            PreviewTab::Source => self.source_dims,
            PreviewTab::Result | PreviewTab::Compare => self.result_dims,
        }
        .map(|(width, height)| format!("{width}×{height}"));
        let loading = self.loading_image;
        let source_error = if source_active {
            self.state.source_error.clone()
        } else {
            None
        };

        let body: AnyElement = if source_error.as_ref().is_some_and(|_| source_active) {
            let error = source_error.unwrap();
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .p(px(24.))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.))
                        .w_full()
                        .max_w(px(520.))
                        .min_w(px(0.))
                        .child(
                            div()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .text_color(rgb(theme::DANGER))
                                .child(t.error_decode),
                        )
                        .child(
                            div()
                                .text_sm()
                                .text_color(rgb(theme::TEXT))
                                .truncate()
                                .child(
                                    error
                                        .path
                                        .file_name()
                                        .map(|name| name.to_string_lossy().into_owned())
                                        .unwrap_or_else(|| error.path.display().to_string()),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .whitespace_normal()
                                .child(error.detail.clone()),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .truncate()
                                .child(error.path.display().to_string()),
                        ),
                )
                .into_any_element()
        } else if compare {
            let before = self.source_preview.clone();
            let after = self.result_preview.clone();
            div()
                .size_full()
                .flex()
                .gap(px(6.))
                .p(px(8.))
                .child(self.compare_panel(t.compare_before, before))
                .child(self.compare_panel(t.compare_after, after))
                .into_any_element()
        } else if let Some(image) = preview {
            let size = image.size(0);
            let width = size.width.0 as f32;
            let height = size.height.0 as f32;
            let viewport = window.viewport_size();
            let available_width =
                (f32::from(viewport.width) - self.left_width - self.right_width - 54.0).max(120.0);
            let available_height = (f32::from(viewport.height) - 215.0).max(120.0);
            let fit = (available_width / width).min(available_height / height);
            let scale = fit * self.zoom;
            let shown_width = (width * scale).max(1.0);
            let shown_height = (height * scale).max(1.0);
            div()
                .id("preview-body")
                .relative()
                .flex()
                .size_full()
                .items_center()
                .justify_center()
                .overflow_hidden()
                .cursor(if self.zoom > 1.0 {
                    CursorStyle::OpenHand
                } else {
                    CursorStyle::Arrow
                })
                .on_scroll_wheel(cx.listener(|this, event: &ScrollWheelEvent, _, cx| {
                    let delta = match event.delta {
                        ScrollDelta::Pixels(delta) => f32::from(delta.y),
                        ScrollDelta::Lines(delta) => delta.y * 24.0,
                    };
                    let next = (this.zoom * (1.0 + delta * 0.0025)).clamp(1.0, 8.0);
                    if (next - this.zoom).abs() > 0.001 {
                        this.zoom = next;
                        if this.zoom == 1.0 {
                            this.pan = (0.0, 0.0);
                        }
                        cx.notify();
                    }
                }))
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, event: &MouseDownEvent, _, _| {
                        if this.zoom > 1.0 {
                            this.preview_drag = Some((
                                f32::from(event.position.x),
                                f32::from(event.position.y),
                                this.pan.0,
                                this.pan.1,
                            ));
                        }
                    }),
                )
                .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, _, cx| {
                    if let Some((start_x, start_y, pan_x, pan_y)) = this.preview_drag
                        && event.dragging()
                    {
                        this.pan = (
                            pan_x + f32::from(event.position.x) - start_x,
                            pan_y + f32::from(event.position.y) - start_y,
                        );
                        cx.notify();
                    }
                }))
                .on_mouse_up(
                    MouseButton::Left,
                    cx.listener(|this, _, _, _| {
                        this.preview_drag = None;
                    }),
                )
                .child(
                    img(image)
                        .w(px(shown_width))
                        .h(px(shown_height))
                        .object_fit(ObjectFit::Contain)
                        .flex_shrink_0()
                        .relative()
                        .left(px(self.pan.0))
                        .top(px(self.pan.1)),
                )
                .into_any_element()
        } else if loading {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(t.reading_image)
                .into_any_element()
        } else {
            div()
                .size_full()
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(8.))
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(if self.state.is_folder_source() {
                    t.queue_empty
                } else if source_active {
                    t.preview_empty
                } else {
                    t.preview_pending
                })
                .child(
                    div()
                        .flex()
                        .gap(px(6.))
                        .child(
                            button(t.choose_image, false, true)
                                .id("empty-open-image")
                                .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.pick_source(cx);
                                })),
                        )
                        .child(
                            button(t.open_folder, false, true)
                                .id("empty-open-folder")
                                .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.pick_folder(cx);
                                })),
                        ),
                )
                .into_any_element()
        };

        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(10.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER))
                    .child(
                        self.segment(t.preview_source, source_active)
                            .id("preview-source")
                            .track_focus(&focus_source)
                            .focus(|style| style.border_color(rgb(theme::TEXT)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.preview_tab = PreviewTab::Source;
                                if let Some(input) = this
                                    .queue_selected
                                    .and_then(|index| this.state.queue.get(index))
                                    .map(|item| item.input.clone())
                                {
                                    this.load_queue_preview(input, cx);
                                }
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.preview_result, self.preview_tab == PreviewTab::Result)
                            .id("preview-result")
                            .track_focus(&focus_result)
                            .focus(|style| style.border_color(rgb(theme::TEXT)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.preview_tab = PreviewTab::Result;
                                cx.notify();
                            })),
                    )
                    .when(has_result && self.source_preview.is_some(), |this| {
                        this.child(
                            self.segment(t.preview_compare, compare)
                                .id("preview-compare")
                                .track_focus(&focus_compare)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .cursor_pointer()
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.preview_tab = PreviewTab::Compare;
                                    cx.notify();
                                })),
                        )
                    })
                    .child(div().flex_1())
                    .when(self.zoom > 1.0 || self.pan != (0., 0.), |this| {
                        this.child(
                            div()
                                .id("preview-fit")
                                .cursor_pointer()
                                .rounded_md()
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .px(px(7.))
                                .py(px(3.))
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.reset_preview();
                                    cx.notify();
                                }))
                                .child(t.fit),
                        )
                    })
                    .child(badge.map_or_else(
                        || div().text_xs().text_color(rgb(theme::MUTED)),
                        |badge| div().text_xs().text_color(rgb(theme::MUTED)).child(badge),
                    )),
            )
            .child(
                div()
                    .flex_1()
                    .min_h(px(0.))
                    .bg(rgb(theme::SUNKEN))
                    .child(body),
            )
            .child(self.run_bar(cx))
    }

    fn compare_panel(
        &self,
        label: &'static str,
        image: Option<Arc<gpui::RenderImage>>,
    ) -> AnyElement {
        div()
            .flex()
            .flex_col()
            .flex_1()
            .min_w(px(0.))
            .gap(px(4.))
            .child(div().text_xs().text_color(rgb(theme::MUTED)).child(label))
            .child(
                div()
                    .flex_1()
                    .min_h(px(0.))
                    .bg(rgb(theme::SURFACE))
                    .rounded_md()
                    .overflow_hidden()
                    .children(image.map(|image| img(image).size_full())),
            )
            .into_any_element()
    }

    fn run_bar(&mut self, cx: &mut Context<Self>) -> AnyElement {
        if self.state.is_folder_source() {
            let batch = self.state.batch.clone();
            return Self::batch_run_bar(self, batch, cx).into_any_element();
        }
        let t = self.strings();
        let running = self.state.running.clone();
        let result = self.state.result.clone();
        let failure_text = self.failure_text();
        let issue_lines: Vec<SharedString> = self
            .state
            .issues
            .iter()
            .take(3)
            .map(|issue| SharedString::from(i18n::issue_text(self.locale, issue)))
            .collect();
        let can_run = self.can_run();
        let focus_run = self.focus_run.clone();
        let focus_cancel = self.focus_cancel.clone();
        let focus_save = self.focus_save.clone();

        let status: AnyElement = if let Some(running) = &running {
            let stage = if running.model_loading {
                t.loading_model
            } else {
                match running.stage {
                    Stage::Decode => t.reading_image,
                    Stage::Resize => t.resizing,
                    Stage::Upscale => t.upscaling,
                    Stage::Write => t.writing,
                }
            };
            let fraction = if running.tiles_total > 0 {
                running.tiles_done as f32 / running.tiles_total as f32
            } else {
                0.0
            };
            let elapsed = running.started.elapsed().as_secs_f32();
            div()
                .flex()
                .flex_col()
                .gap(px(6.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .text_sm()
                        .child(div().font_weight(FontWeight::MEDIUM).child(stage))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .child(format!("{elapsed:.1} s")),
                        )
                        .when(running.tiles_total > 0, |this| {
                            this.child(div().text_xs().text_color(rgb(theme::MUTED)).child(
                                format!(
                                    "{} {}/{}",
                                    t.tiles, running.tiles_done, running.tiles_total
                                ),
                            ))
                        })
                        .child(div().flex_1())
                        .when_some(running.device.clone(), |this, device| {
                            this.child(div().text_xs().text_color(rgb(theme::MUTED)).child(device))
                        }),
                )
                .child(
                    div()
                        .h(px(4.))
                        .w_full()
                        .rounded_full()
                        .bg(rgb(theme::FIELD))
                        .child(
                            div()
                                .h_full()
                                .w(gpui::relative(fraction.clamp(0.01, 1.0)))
                                .rounded_full()
                                .bg(rgb(theme::PRIMARY)),
                        ),
                )
                .into_any_element()
        } else if let Some(text) = failure_text {
            div()
                .text_sm()
                .text_color(rgb(theme::DANGER))
                .child(text)
                .into_any_element()
        } else if self.state.cancelled {
            div()
                .text_sm()
                .text_color(rgb(theme::WARNING))
                .child(t.cancelled)
                .into_any_element()
        } else if let Some(result) = &result {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_sm()
                .child(
                    div()
                        .text_color(rgb(theme::SUCCESS))
                        .font_weight(FontWeight::MEDIUM)
                        .child(t.done),
                )
                .child(format!(
                    "{}×{} · {:.2} s · {}",
                    result.summary.width,
                    result.summary.height,
                    result.summary.elapsed.as_secs_f32(),
                    result.summary.device
                ))
                .child(div().flex_1())
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .truncate()
                        .child(result.summary.output.to_string_lossy().into_owned()),
                )
                .into_any_element()
        } else if !issue_lines.is_empty() {
            div()
                .flex()
                .flex_col()
                .gap(px(2.))
                .child(
                    div()
                        .text_xs()
                        .font_weight(FontWeight::MEDIUM)
                        .text_color(rgb(theme::WARNING))
                        .child(t.issues_title),
                )
                .children(
                    issue_lines
                        .into_iter()
                        .map(|line| div().text_xs().text_color(rgb(theme::MUTED)).child(line)),
                )
                .into_any_element()
        } else {
            div()
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(t.ready)
                .into_any_element()
        };

        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .px(px(12.))
            .py(px(10.))
            .border_t_1()
            .border_color(rgb(theme::BORDER))
            .child(status)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(div().flex_1())
                    .when(result.is_some(), |this| {
                        this.child(
                            button(t.save_result, false, true)
                                .id("save-result")
                                .track_focus(&focus_save)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.save_result(cx);
                                })),
                        )
                    })
                    .when(running.is_some(), |this| {
                        let label = if running.as_ref().is_some_and(app::Running::cancelled) {
                            t.cancelling
                        } else {
                            t.cancel
                        };
                        this.child(
                            button(label, false, true)
                                .id("cancel-run")
                                .track_focus(&focus_cancel)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .hover(|style| style.border_color(rgb(theme::DANGER)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.cancel_run(cx);
                                })),
                        )
                    })
                    .when(running.is_none(), |this| {
                        this.child(
                            button(t.run, true, can_run)
                                .id("run-pipeline")
                                .track_focus(&focus_run)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .hover(|style| style.opacity(0.9))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.start_run(cx);
                                })),
                        )
                    }),
            )
            .into_any_element()
    }

    fn batch_run_bar(
        &mut self,
        batch: Option<app::BatchView>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.strings();
        let focus_run = self.focus_run.clone();
        let focus_cancel = self.focus_cancel.clone();
        let running = self.state.batch_job.is_some();
        let failure_text = self.failure_text();
        let current_name = batch
            .as_ref()
            .and_then(|batch| batch.current)
            .and_then(|index| self.state.queue.get(index))
            .map(|item| {
                item.input
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned()
            });
        let tile_fraction = batch.as_ref().map_or(0.0, |batch| {
            if batch.tiles_total > 0 {
                batch.tiles_done as f32 / batch.tiles_total as f32
            } else {
                0.0
            }
        });
        let total = self.state.queue.len().max(1);
        let queue_done = self
            .state
            .queue
            .iter()
            .filter(|item| matches!(item.status, app::batch::QueueStatus::Done { .. }))
            .count();
        let done = queue_done;
        let failed = batch.as_ref().map(|batch| batch.failed).unwrap_or_else(|| {
            self.state
                .queue
                .iter()
                .filter(|item| matches!(item.status, app::batch::QueueStatus::Failed(_)))
                .count()
        });
        let fraction = ((done as f32 + tile_fraction) / total as f32).clamp(0.01, 1.0);
        let cancelled_run = batch.as_ref().is_some_and(|batch| batch.cancelled);
        let elapsed = batch
            .as_ref()
            .map(|batch| batch.started.elapsed().as_secs_f32())
            .unwrap_or(0.0);
        let stage = match batch.as_ref() {
            Some(batch) if batch.model_loading => t.loading_model,
            Some(batch) => match batch.stage {
                Stage::Decode => t.reading_image,
                Stage::Resize => t.resizing,
                Stage::Upscale => t.upscaling,
                Stage::Write => t.writing,
            },
            None => t.ready,
        };
        let device = batch.as_ref().and_then(|batch| batch.device.clone());
        let pending = self
            .state
            .queue
            .iter()
            .filter(|item| !matches!(item.status, app::batch::QueueStatus::Done { .. }))
            .count();
        let has_failed = failed > 0;
        let status: AnyElement = if running {
            div()
                .flex()
                .flex_col()
                .gap(px(6.))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .text_sm()
                        .child(div().font_weight(FontWeight::MEDIUM).child(stage))
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .child(format!("{}/{} · {:.1} s", done, total, elapsed)),
                        )
                        .when_some(current_name.clone(), |this, name| {
                            this.child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .truncate()
                                    .child(name),
                            )
                        })
                        .child(div().flex_1())
                        .when_some(device.clone(), |this, device| {
                            this.child(div().text_xs().text_color(rgb(theme::MUTED)).child(device))
                        }),
                )
                .child(
                    div()
                        .h(px(4.))
                        .w_full()
                        .rounded_full()
                        .bg(rgb(theme::FIELD))
                        .child(
                            div()
                                .h_full()
                                .w(relative(fraction))
                                .rounded_full()
                                .bg(rgb(theme::PRIMARY)),
                        ),
                )
                .into_any_element()
        } else if cancelled_run {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_sm()
                .text_color(rgb(theme::WARNING))
                .child(t.cancelled)
                .child(format!("{done}/{total} · {} {}", pending, t.pending))
                .into_any_element()
        } else if let Some(text) = failure_text {
            div()
                .text_sm()
                .text_color(rgb(theme::DANGER))
                .child(text)
                .into_any_element()
        } else if batch.is_none() {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(if self.state.queue.is_empty() {
                    t.queue_empty.to_string()
                } else {
                    format!(
                        "{} · {}",
                        i18n::count_files(self.locale, self.state.queue.len()),
                        t.ready
                    )
                })
                .into_any_element()
        } else {
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .text_sm()
                .child(
                    div()
                        .text_color(rgb(theme::SUCCESS))
                        .font_weight(FontWeight::MEDIUM)
                        .child(t.done),
                )
                .child(format!(
                    "{done}/{total} · {}",
                    i18n::count_errors(self.locale, failed)
                ))
                .child(div().flex_1())
                .child(
                    div()
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .child(i18n::count_files(self.locale, self.state.queue.len())),
                )
                .into_any_element()
        };

        div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .px(px(12.))
            .py(px(10.))
            .border_t_1()
            .border_color(rgb(theme::BORDER))
            .child(status)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(div().flex_1())
                    .when(running, |this| {
                        let label = if self.state.batch.as_ref().is_some_and(|batch| {
                            batch.cancel.load(std::sync::atomic::Ordering::Relaxed)
                        }) {
                            t.cancelling
                        } else {
                            t.cancel
                        };
                        this.child(
                            button(label, false, true)
                                .id("batch-cancel")
                                .track_focus(&focus_cancel)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .hover(|style| style.border_color(rgb(theme::DANGER)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.cancel_run(cx);
                                })),
                        )
                    })
                    .when(!running && has_failed, |this| {
                        this.child(
                            button(t.retry_failed, false, true)
                                .id("batch-retry")
                                .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.retry_failed(cx);
                                })),
                        )
                    })
                    .when(!running, |this| {
                        this.child(
                            button(t.run_batch, true, pending > 0 && self.can_run())
                                .id("batch-run")
                                .track_focus(&focus_run)
                                .focus(|style| style.border_color(rgb(theme::TEXT)))
                                .hover(|style| style.opacity(0.9))
                                .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                    this.start_batch_run(None, cx);
                                })),
                        )
                    }),
            )
    }

    fn failure_text(&self) -> Option<String> {
        match self.state.failure.as_ref()? {
            Failure::Open(error) => Some(i18n::open_error_text(self.locale, error)),
            Failure::Run(error) => Some(i18n::run_error_text(self.locale, error)),
        }
    }

    fn segment(&self, label: &'static str, active: bool) -> gpui::Div {
        div()
            .px(px(9.))
            .py(px(4.))
            .rounded_md()
            .text_xs()
            .bg(if active {
                rgb(theme::SURFACE_RAISED)
            } else {
                rgb(theme::FIELD)
            })
            .text_color(if active {
                rgb(theme::TEXT)
            } else {
                rgb(theme::MUTED)
            })
            .border_1()
            .border_color(if active {
                rgb(theme::BORDER_STRONG)
            } else {
                rgb(theme::BORDER)
            })
            .child(label)
    }

    fn inspector_pane(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.strings();
        let focus_node = self.focus_inspector_node.clone();
        let focus_settings = self.focus_inspector_settings.clone();
        let focus_queue = self.focus_inspector_queue.clone();
        let node_tab = self.inspector_tab == InspectorTab::Node;
        let settings_tab = self.inspector_tab == InspectorTab::Settings;
        let queue_tab = self.inspector_tab == InspectorTab::Queue;
        let content: AnyElement = if node_tab {
            self.node_inspector(cx)
        } else if settings_tab {
            self.settings_inspector(cx)
        } else {
            self.queue_inspector(cx)
        };
        div()
            .flex()
            .flex_col()
            .w(px(self.right_width))
            .flex_shrink_0()
            .bg(rgb(theme::SURFACE))
            .border_1()
            .border_color(rgb(theme::BORDER))
            .rounded_lg()
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .px(px(10.))
                    .py(px(8.))
                    .border_b_1()
                    .border_color(rgb(theme::BORDER))
                    .child(
                        self.segment(t.tab_node, node_tab)
                            .id("inspector-node")
                            .track_focus(&focus_node)
                            .focus(|style| style.border_color(rgb(theme::TEXT)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.inspector_tab = InspectorTab::Node;
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.tab_settings, settings_tab)
                            .id("inspector-settings")
                            .track_focus(&focus_settings)
                            .focus(|style| style.border_color(rgb(theme::TEXT)))
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.inspector_tab = InspectorTab::Settings;
                                cx.notify();
                            })),
                    )
                    .when(
                        self.state.is_folder_source() || !self.state.queue.is_empty(),
                        |this| {
                            this.child(
                                self.segment(t.queue, queue_tab)
                                    .id("inspector-queue")
                                    .track_focus(&focus_queue)
                                    .focus(|style| style.border_color(rgb(theme::TEXT)))
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.inspector_tab = InspectorTab::Queue;
                                        cx.notify();
                                    })),
                            )
                        },
                    )
                    .child(div().flex_1()),
            )
            .child(
                div()
                    .id("inspector-body")
                    .flex()
                    .flex_col()
                    .gap(px(10.))
                    .p(px(12.))
                    .flex_1()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .min_h(px(0.))
                    .overflow_y_scroll()
                    .child(content),
            )
    }

    fn field(&self, label: &'static str) -> impl IntoElement {
        div().text_xs().text_color(rgb(theme::MUTED)).child(label)
    }

    fn node_inspector(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.strings();
        let Some(node) = self.state.selected_node().cloned() else {
            return div()
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(t.select_node)
                .into_any_element();
        };
        let id = node.id;

        let mut body = div().flex().flex_col().gap(px(10.)).child(
            div()
                .flex()
                .items_center()
                .gap(px(8.))
                .child(
                    div()
                        .text_lg()
                        .font_weight(FontWeight::SEMIBOLD)
                        .child(self.node_label(node.kind())),
                )
                .child(div().flex_1())
                .child(
                    div()
                        .id("toggle-enabled")
                        .cursor_pointer()
                        .px(px(8.))
                        .py(px(3.))
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(if node.enabled {
                            theme::SUCCESS
                        } else {
                            theme::BORDER
                        }))
                        .text_xs()
                        .text_color(rgb(if node.enabled {
                            theme::SUCCESS
                        } else {
                            theme::MUTED
                        }))
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.state.toggle_enabled(id);
                            cx.notify();
                        }))
                        .child(if node.enabled {
                            t.enabled
                        } else {
                            t.node_disabled
                        }),
                )
                .child(
                    div()
                        .id("move-up")
                        .cursor_pointer()
                        .px(px(7.))
                        .py(px(3.))
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.state.move_node(id, -1);
                            cx.notify();
                        }))
                        .child("↑"),
                )
                .child(
                    div()
                        .id("move-down")
                        .cursor_pointer()
                        .px(px(7.))
                        .py(px(3.))
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .text_xs()
                        .text_color(rgb(theme::MUTED))
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.state.move_node(id, 1);
                            cx.notify();
                        }))
                        .child("↓"),
                )
                .child(
                    div()
                        .id("remove-node")
                        .cursor_pointer()
                        .px(px(7.))
                        .py(px(3.))
                        .rounded_md()
                        .border_1()
                        .border_color(rgb(theme::BORDER))
                        .text_xs()
                        .text_color(rgb(theme::DANGER))
                        .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                            this.state.remove_node(id);
                            cx.notify();
                        }))
                        .child("×"),
                ),
        );

        if self.state.preset_dirty() {
            body = body.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::WARNING))
                            .child(t.unsaved_changes),
                    )
                    .child(div().flex_1())
                    .child(
                        button(t.save_preset, false, true)
                            .id("save-dirty-preset")
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.save_preset(cx);
                            })),
                    ),
            );
        }

        match node.options {
            NodeOptions::Source {
                path,
                folder,
                recursive,
                ..
            } => {
                body = body
                    .child(self.field(if folder {
                        t.source_folder
                    } else {
                        t.source_file
                    }))
                    .child(
                        div()
                            .px(px(8.))
                            .py(px(6.))
                            .rounded_md()
                            .bg(rgb(theme::FIELD))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .text_xs()
                            .truncate()
                            .child(
                                path.as_ref()
                                    .map(|path| path.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| t.no_image.to_string()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .child(
                                button(t.choose_image, false, true)
                                    .id("choose-image")
                                    .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.pick_source(cx);
                                    })),
                            )
                            .child(
                                button(t.open_folder, false, true)
                                    .id("choose-folder")
                                    .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.pick_folder(cx);
                                    })),
                            ),
                    );
                let recursive_now = recursive;
                if folder {
                    body = body
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(
                                    div()
                                        .id("recursive-toggle")
                                        .cursor_pointer()
                                        .w(px(28.))
                                        .h(px(16.))
                                        .rounded_full()
                                        .p(px(2.))
                                        .bg(if recursive {
                                            rgb(theme::SUCCESS)
                                        } else {
                                            rgb(theme::BORDER)
                                        })
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.state.set_recursive(!recursive_now);
                                                cx.notify();
                                            },
                                        ))
                                        .child(
                                            div()
                                                .size(px(12.))
                                                .rounded_full()
                                                .bg(rgb(theme::BG))
                                                .ml(if recursive { px(12.) } else { px(0.) }),
                                        ),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(rgb(theme::MUTED))
                                        .child(t.include_subfolders),
                                ),
                        )
                        .child(
                            div()
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .child(i18n::count_files(self.locale, self.state.queue.len())),
                        );
                } else {
                    let size = self.state.source.as_ref().map(|image| {
                        format!("{}: {}×{}", t.image_size, image.width(), image.height())
                    });
                    if let Some(size) = size {
                        body =
                            body.child(div().text_xs().text_color(rgb(theme::MUTED)).child(size));
                    }
                }
            }
            NodeOptions::Resize { percent } => {
                let index = RESIZE_STEPS
                    .iter()
                    .position(|value| *value == percent)
                    .unwrap_or(3);
                let lower = RESIZE_STEPS[index.saturating_sub(1)];
                let higher = RESIZE_STEPS[(index + 1).min(RESIZE_STEPS.len() - 1)];
                body = body.child(self.field(t.resize_percent)).child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(8.))
                        .child(
                            button("−", false, percent > RESIZE_STEPS[0])
                                .id("resize-down")
                                .hover(|style| style.border_color(rgb(theme::BORDER_STRONG)))
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.state.set_resize(id, lower);
                                    cx.notify();
                                })),
                        )
                        .child(
                            div()
                                .flex_1()
                                .text_center()
                                .text_sm()
                                .child(format!("{percent}{}", t.percent)),
                        )
                        .child(
                            button("+", false, percent < *RESIZE_STEPS.last().unwrap())
                                .id("resize-up")
                                .hover(|style| style.border_color(rgb(theme::BORDER_STRONG)))
                                .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                    this.state.set_resize(id, higher);
                                    cx.notify();
                                })),
                        ),
                );
            }
            NodeOptions::Upscale { model, tiler, tile } => {
                let model_label = model
                    .as_ref()
                    .and_then(|path| path.file_stem())
                    .map(|stem| stem.to_string_lossy().into_owned())
                    .unwrap_or_else(|| t.unknown_model.to_string());
                let menu_open = self.model_menu_open;
                let models = self.state.models.clone();
                body = body
                    .child(self.field(t.model))
                    .child(
                        div()
                            .id("model-menu")
                            .cursor_pointer()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .px(px(8.))
                            .py(px(6.))
                            .rounded_md()
                            .bg(rgb(theme::FIELD))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .text_xs()
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.model_menu_open = !this.model_menu_open;
                                cx.notify();
                            }))
                            .child(div().truncate().child(model_label))
                            .child(div().flex_1())
                            .child(div().text_color(rgb(theme::MUTED)).child("▾")),
                    )
                    .when(menu_open, |this| {
                        this.child(
                            div()
                                .flex()
                                .flex_col()
                                .gap(px(2.))
                                .p(px(4.))
                                .rounded_md()
                                .border_1()
                                .border_color(rgb(theme::BORDER))
                                .bg(rgb(theme::SUNKEN))
                                .when(models.is_empty(), |this| {
                                    this.child(
                                        div()
                                            .px(px(6.))
                                            .py(px(4.))
                                            .text_xs()
                                            .text_color(rgb(theme::WARNING))
                                            .child(t.no_models),
                                    )
                                })
                                .children(models.iter().enumerate().map(|(index, path)| {
                                    let choice = path.clone();
                                    div()
                                        .id(("model-entry", index as u64))
                                        .cursor_pointer()
                                        .px(px(6.))
                                        .py(px(4.))
                                        .rounded_md()
                                        .text_xs()
                                        .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.state.set_model(id, choice.clone());
                                                this.model_menu_open = false;
                                                cx.notify();
                                            },
                                        ))
                                        .child(
                                            path.file_stem()
                                                .map(|stem| stem.to_string_lossy().into_owned())
                                                .unwrap_or_default(),
                                        )
                                }))
                                .child(
                                    div()
                                        .id("browse-model")
                                        .cursor_pointer()
                                        .px(px(6.))
                                        .py(px(4.))
                                        .rounded_md()
                                        .text_xs()
                                        .text_color(rgb(theme::PRIMARY))
                                        .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.pick_model(id, cx);
                                            },
                                        ))
                                        .child(t.choose_model),
                                ),
                        )
                    })
                    .child(self.field(t.tiling))
                    .child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .child(
                                self.segment(t.tiling_exact, tiler == Tiler::Exact)
                                    .id("tiler-exact")
                                    .cursor_pointer()
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.state.set_tiler(id, Tiler::Exact);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                self.segment(t.tiling_max, tiler == Tiler::Max)
                                    .id("tiler-max")
                                    .cursor_pointer()
                                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                        this.state.set_tiler(id, Tiler::Max);
                                        cx.notify();
                                    })),
                            ),
                    )
                    .when(tiler == Tiler::Exact, |this| {
                        let index = TILE_SIZES
                            .iter()
                            .position(|value| *value == tile)
                            .unwrap_or(5);
                        let lower = TILE_SIZES[index.saturating_sub(1)];
                        let higher = TILE_SIZES[(index + 1).min(TILE_SIZES.len() - 1)];
                        this.child(self.field(t.tile_size)).child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.))
                                .child(
                                    button("−", false, tile > TILE_SIZES[0])
                                        .id("tile-down")
                                        .hover(|style| {
                                            style.border_color(rgb(theme::BORDER_STRONG))
                                        })
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.state.set_tile(id, lower);
                                                cx.notify();
                                            },
                                        )),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .text_center()
                                        .text_sm()
                                        .child(format!("{tile} px")),
                                )
                                .child(
                                    button("+", false, tile < *TILE_SIZES.last().unwrap())
                                        .id("tile-up")
                                        .hover(|style| {
                                            style.border_color(rgb(theme::BORDER_STRONG))
                                        })
                                        .on_click(cx.listener(
                                            move |this, _: &ClickEvent, _, cx| {
                                                this.state.set_tile(id, higher);
                                                cx.notify();
                                            },
                                        )),
                                ),
                        )
                    })
                    .child(
                        div()
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(t.model_scale_hint),
                    );
            }
            NodeOptions::Output {
                path,
                format,
                folder,
                ..
            } => {
                body = body
                    .child(self.field(if folder {
                        t.output_folder
                    } else {
                        t.output_file
                    }))
                    .child(
                        div()
                            .px(px(8.))
                            .py(px(6.))
                            .rounded_md()
                            .bg(rgb(theme::FIELD))
                            .border_1()
                            .border_color(rgb(theme::BORDER))
                            .text_xs()
                            .truncate()
                            .child(
                                path.as_ref()
                                    .map(|path| path.to_string_lossy().into_owned())
                                    .unwrap_or_else(|| t.no_image.to_string()),
                            ),
                    )
                    .child(
                        button(t.choose_output, false, true)
                            .id("choose-output")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                                let node =
                                    this.state.nodes.iter().find(|node| node.id == id).cloned();
                                let current = node.and_then(|node| match node.options {
                                    NodeOptions::Output { path, .. } => path,
                                    _ => None,
                                });
                                this.pick_output(id, current.as_ref(), cx);
                            })),
                    )
                    .child(self.field(t.output_format))
                    .child(
                        div()
                            .flex()
                            .gap(px(6.))
                            .child(
                                self.segment(t.format_png, format == OutputFormat::Png)
                                    .id("format-png")
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.state.set_output_format(OutputFormat::Png);
                                        cx.notify();
                                    })),
                            )
                            .child(
                                self.segment(t.format_jpeg, format == OutputFormat::Jpeg)
                                    .id("format-jpeg")
                                    .cursor_pointer()
                                    .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                        this.state.set_output_format(OutputFormat::Jpeg);
                                        cx.notify();
                                    })),
                            ),
                    );
            }
        }

        body.into_any_element()
    }

    fn settings_inspector(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.strings();
        let language = self.state.settings.language;
        let device = self.state.settings.device;
        let runtime_ok = self.runtime.loaded;
        let cuda = self.runtime.cuda_libraries;
        let runtime_error = self.runtime.error.clone();
        let preload_error = self.runtime.cuda_dll_error.clone();

        div()
            .flex()
            .flex_col()
            .gap(px(12.))
            .child(
                div()
                    .text_lg()
                    .font_weight(FontWeight::SEMIBOLD)
                    .child(t.settings),
            )
            .child(self.field(t.language))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.segment(t.language_system, language == LanguageChoice::System)
                            .id("lang-system")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_language(LanguageChoice::System);
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.language_english, language == LanguageChoice::English)
                            .id("lang-en")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_language(LanguageChoice::English);
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.language_russian, language == LanguageChoice::Russian)
                            .id("lang-ru")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_language(LanguageChoice::Russian);
                                cx.notify();
                            })),
                    ),
            )
            .child(self.field(t.device))
            .child(
                div()
                    .flex()
                    .gap(px(6.))
                    .child(
                        self.segment(t.device_auto, device == DeviceChoice::Auto)
                            .id("device-auto")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_device(DeviceChoice::Auto);
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.device_nvidia, device == DeviceChoice::Nvidia)
                            .id("device-nvidia")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_device(DeviceChoice::Nvidia);
                                cx.notify();
                            })),
                    )
                    .child(
                        self.segment(t.device_cpu, device == DeviceChoice::Cpu)
                            .id("device-cpu")
                            .cursor_pointer()
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.set_device(DeviceChoice::Cpu);
                                cx.notify();
                            })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.))
                    .p(px(8.))
                    .rounded_md()
                    .bg(rgb(theme::SUNKEN))
                    .border_1()
                    .border_color(rgb(theme::BORDER))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_xs()
                            .child(div().size(px(6.)).rounded_full().bg(if runtime_ok {
                                rgb(theme::SUCCESS)
                            } else {
                                rgb(theme::DANGER)
                            }))
                            .child(format!(
                                "{} {}",
                                t.runtime,
                                if runtime_ok {
                                    t.runtime_ready
                                } else {
                                    t.runtime_missing
                                }
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .text_xs()
                            .text_color(rgb(theme::MUTED))
                            .child(div().size(px(6.)).rounded_full().bg(if cuda {
                                rgb(theme::SUCCESS)
                            } else {
                                rgb(theme::WARNING)
                            }))
                            .child(if cuda {
                                t.cuda_files
                            } else {
                                t.cuda_files_missing
                            }),
                    )
                    .when_some(runtime_error, |this, error| {
                        this.child(div().text_xs().text_color(rgb(theme::DANGER)).child(error))
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(theme::MUTED))
                                    .child(t.runtime_hint),
                            )
                    })
                    .when_some(preload_error, |this, error| {
                        this.child(div().text_xs().text_color(rgb(theme::WARNING)).child(error))
                    }),
            )
            .child(self.field(t.preset))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        button(t.import_preset, false, true)
                            .id("import-preset")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.import_preset(cx);
                            })),
                    )
                    .child(
                        button(t.save_preset, false, true)
                            .id("save-preset")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.save_preset(cx);
                            })),
                    )
                    .child(
                        button(t.check_plugin, false, true)
                            .id("check-plugin")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.check_plugin(cx);
                            })),
                    )
                    .child(
                        button(t.apply_plugin, false, true)
                            .id("apply-plugin")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.apply_plugin(cx);
                            })),
                    ),
            )
            .child(self.field(t.model))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.))
                    .child(div().text_xs().text_color(rgb(theme::MUTED)).child(format!(
                        "{}: {}",
                        t.models_found,
                        self.state.models.len()
                    )))
                    .child(div().flex_1())
                    .child(
                        button(t.refresh, false, true)
                            .id("refresh-models")
                            .hover(|style| style.border_color(rgb(theme::PRIMARY)))
                            .on_click(cx.listener(|this, _: &ClickEvent, _, cx| {
                                this.state.refresh_models();
                                cx.notify();
                            })),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(self.state.models_dir.to_string_lossy().into_owned()),
            )
            .into_any_element()
    }

    fn queue_inspector(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.strings();
        if self.state.queue.is_empty() {
            return div()
                .text_sm()
                .text_color(rgb(theme::MUTED))
                .child(t.queue_empty)
                .into_any_element();
        }
        let rows: Vec<AnyElement> = self
            .state
            .queue
            .iter()
            .enumerate()
            .map(|(index, item)| {
                let selected = self.queue_selected == Some(index);
                let status: (String, u32) = match &item.status {
                    app::batch::QueueStatus::Pending => (t.pending.to_string(), theme::MUTED),
                    app::batch::QueueStatus::Running => {
                        let progress = self.state.batch.as_ref().map_or(String::new(), |batch| {
                            if batch.tiles_total > 0 {
                                format!(" · {}/{}", batch.tiles_done, batch.tiles_total)
                            } else {
                                String::new()
                            }
                        });
                        (format!("{}{progress}", t.running), theme::PRIMARY)
                    }
                    app::batch::QueueStatus::Done {
                        width,
                        height,
                        elapsed_ms,
                    } => (
                        format!("{width}×{height} · {elapsed_ms} ms"),
                        theme::SUCCESS,
                    ),
                    app::batch::QueueStatus::Failed(_) => {
                        (i18n::error_label(self.locale).to_string(), theme::DANGER)
                    }
                    app::batch::QueueStatus::Cancelled => (t.cancelled.to_string(), theme::WARNING),
                };
                let detail = match &item.status {
                    app::batch::QueueStatus::Failed(detail) => Some(detail.clone()),
                    _ => None,
                };
                let input = item.input.clone();
                let name = if item.relative.as_os_str().is_empty() {
                    item.input.to_string_lossy().into_owned()
                } else {
                    item.relative.to_string_lossy().into_owned()
                };
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .px(px(8.))
                    .py(px(6.))
                    .rounded_md()
                    .bg(if selected {
                        rgb(theme::SURFACE_RAISED)
                    } else {
                        rgb(theme::SURFACE)
                    })
                    .cursor_pointer()
                    .hover(|style| style.bg(rgb(theme::SURFACE_STRONG)))
                    .id(("queue-row", index))
                    .on_click(cx.listener(move |this, _: &ClickEvent, _, cx| {
                        this.queue_selected = Some(index);
                        this.load_queue_preview(input.clone(), cx);
                        this.preview_tab = PreviewTab::Source;
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w(px(0.))
                                    .truncate()
                                    .text_xs()
                                    .child(name),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(rgb(status.1))
                                    .truncate()
                                    .child(status.0),
                            ),
                    )
                    .when(
                        matches!(item.status, app::batch::QueueStatus::Running),
                        |this| {
                            let fraction = self.state.batch.as_ref().map_or(0.01, |batch| {
                                if batch.tiles_total > 0 {
                                    (batch.tiles_done as f32 / batch.tiles_total as f32)
                                        .clamp(0.01, 1.0)
                                } else {
                                    0.01
                                }
                            });
                            this.child(
                                div()
                                    .h(px(3.))
                                    .w_full()
                                    .rounded_full()
                                    .bg(rgb(theme::FIELD))
                                    .child(
                                        div()
                                            .h_full()
                                            .w(relative(fraction))
                                            .rounded_full()
                                            .bg(rgb(theme::PRIMARY)),
                                    ),
                            )
                        },
                    )
                    .when_some(detail, |this, detail| {
                        this.child(
                            div()
                                .w_full()
                                .min_w(px(0.))
                                .text_xs()
                                .text_color(rgb(theme::MUTED))
                                .whitespace_normal()
                                .child(detail),
                        )
                    })
                    .into_any_element()
            })
            .collect();
        let done = self
            .state
            .queue
            .iter()
            .filter(|item| matches!(item.status, app::batch::QueueStatus::Done { .. }))
            .count();
        div()
            .flex()
            .flex_col()
            .gap(px(6.))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.))
                    .text_xs()
                    .text_color(rgb(theme::MUTED))
                    .child(format!(
                        "{} · {} {}",
                        i18n::count_files(self.locale, self.state.queue.len()),
                        done,
                        t.done
                    )),
            )
            .child(
                div()
                    .id("queue-list")
                    .flex()
                    .flex_col()
                    .gap(px(3.))
                    .overflow_y_scroll()
                    .children(rows),
            )
            .into_any_element()
    }

    fn status_bar(&mut self, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.strings();
        let failure = self.failure_text();
        let notice: Option<String> = match self.notice.as_ref() {
            Some(Notice::Settings(detail)) => Some(format!("{} {detail}", t.settings_save_failed)),
            Some(Notice::Saved(path)) => {
                Some(format!("{}: {}", t.save_done, path.to_string_lossy()))
            }
            Some(Notice::SaveFailed(error)) => Some(format!(
                "{} {}",
                t.save_failed,
                i18n::run_error_text(self.locale, error)
            )),
            Some(Notice::Imported(report)) => {
                let mut text = t.preset_imported.to_string();
                if report.skipped_preprocess > 0 {
                    text.push_str(&format!(
                        " · {}: {}",
                        t.preset_skipped_preprocess, report.skipped_preprocess
                    ));
                }
                if report.skipped_nodes > 0 {
                    text.push_str(&format!(
                        " · {}: {}",
                        t.preset_skipped_nodes, report.skipped_nodes
                    ));
                }
                if let Some(model) = &report.unresolved_model {
                    text.push_str(&format!(" · {}: {model}", t.preset_unresolved_model));
                }
                if !report.unsupported.is_empty() {
                    text.push_str(&format!(
                        " · {} {}",
                        t.preset_unsupported,
                        report.unsupported.join(", ")
                    ));
                }
                if report.truncated {
                    text.push_str(&format!(" · {}", t.queue_truncated));
                }
                Some(text)
            }
            Some(Notice::PresetFailed(error)) => Some(i18n::preset_error_text(self.locale, error)),
            Some(Notice::Plugin { name, host }) => Some(format!(
                "{} {} · {} {}",
                t.plugin_manifest_ok,
                name,
                t.plugin_requires,
                i18n::host_text(self.locale, *host)
            )),
            Some(Notice::PluginApplied(name)) => Some(format!("{} {name}", t.plugin_applied)),
            Some(Notice::PluginCannotRun(host)) => Some(format!(
                "{} {}",
                t.plugin_needs,
                i18n::host_text(self.locale, *host)
            )),
            Some(Notice::PluginHostMissing) => Some(t.plugin_host_missing.to_string()),
            Some(Notice::PluginRunFailed(detail)) => {
                Some(format!("{} {detail}", t.plugin_run_failed))
            }
            Some(Notice::PluginFailed(error)) => Some(format!(
                "{} {}",
                t.plugin_manifest_error,
                i18n::manifest_error_text(self.locale, error)
            )),
            Some(Notice::FileTooLarge(path)) => {
                Some(format!("{} {}", t.file_too_large, path.to_string_lossy()))
            }
            Some(Notice::QueueEmpty) => Some(t.queue_empty.to_string()),
            Some(Notice::PresetSaved(path)) => {
                Some(format!("{} {}", t.preset_saved, path.to_string_lossy()))
            }
            Some(Notice::QueueTruncated) => Some(t.queue_truncated.to_string()),
            Some(Notice::DropOne) => Some(t.drop_one.to_string()),
            Some(Notice::Busy) => Some(t.stop_first.to_string()),
            None => None,
        };
        let left = failure
            .or(notice)
            .or_else(|| {
                self.state.result.as_ref().map(|result| {
                    format!(
                        "{}: {}",
                        t.output_saved,
                        result.summary.output.to_string_lossy()
                    )
                })
            })
            .unwrap_or_else(|| t.status_ready.to_string());
        let danger =
            self.state.failure.is_some() || matches!(self.notice, Some(Notice::SaveFailed(_)));
        div()
            .flex()
            .items_center()
            .gap(px(8.))
            .px(px(16.))
            .py(px(6.))
            .border_t_1()
            .border_color(rgb(theme::BORDER))
            .bg(rgb(theme::BG))
            .text_xs()
            .text_color(if danger {
                rgb(theme::DANGER)
            } else {
                rgb(theme::MUTED)
            })
            .child(div().flex_1().truncate().child(left))
            .child(
                div()
                    .id("locale-hint")
                    .text_color(rgb(theme::MUTED))
                    .child(format!("{} · {}", t.app_title, self.locale.id())),
            )
            .on_action(cx.listener(Self::select_previous))
            .on_action(cx.listener(Self::select_next))
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_prev))
            .on_action(cx.listener(Self::activate_focused))
    }
}

impl Render for Workspace {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(rgb(theme::BG))
            .text_color(rgb(theme::TEXT))
            .track_focus(&self.focus)
            .key_context("Workspace")
            .id("workspace-root")
            .on_drop::<ExternalPaths>(cx.listener(|this, paths: &ExternalPaths, _, cx| {
                let paths = paths.paths();
                match paths {
                    [path] if path.is_dir() => this.load_folder(path.clone(), cx),
                    [path] if path.is_file() => this.load_source(path.clone(), cx, false),
                    _ => {
                        this.notice = Some(Notice::DropOne);
                        cx.notify();
                    }
                }
            }))
            .on_action(cx.listener(Self::open_image))
            .on_action(cx.listener(Self::open_folder_action))
            .on_action(cx.listener(Self::save_preset_action))
            .on_action(cx.listener(Self::reset_preview_action))
            .on_action(cx.listener(Self::run_pipeline))
            .on_action(cx.listener(Self::cancel_action))
            .on_action(cx.listener(Self::save_action))
            .on_action(cx.listener(Self::select_previous))
            .on_action(cx.listener(Self::select_next))
            .on_action(cx.listener(Self::focus_next))
            .on_action(cx.listener(Self::focus_prev))
            .on_action(cx.listener(Self::activate_focused))
            .child(self.header(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h(px(0.))
                    .gap(px(8.))
                    .p(px(8.))
                    .child(self.left_pane(cx))
                    .child(self.splitter(ResizePane::Left, cx))
                    .child(self.preview_pane(window, cx))
                    .child(self.splitter(ResizePane::Right, cx))
                    .child(self.inspector_pane(cx)),
            )
            .child(self.status_bar(cx))
            .on_mouse_move(cx.listener(Self::resize_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::end_resize))
    }
}

/// Keep the system titlebar dark like the rest of the editor, independent of
/// the Windows app theme.
#[cfg(windows)]
fn apply_dark_titlebar(window: &Window) {
    use raw_window_handle::RawWindowHandle;
    use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};

    let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window) else {
        return;
    };
    if let RawWindowHandle::Win32(win32) = handle.as_raw() {
        let enabled: i32 = 1;
        unsafe {
            DwmSetWindowAttribute(
                win32.hwnd.get() as *mut core::ffi::c_void,
                DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
                &enabled as *const i32 as *const core::ffi::c_void,
                std::mem::size_of::<i32>() as u32,
            );
        }
    }
}

#[cfg(not(windows))]
fn apply_dark_titlebar(_window: &Window) {}

fn button(label: &'static str, primary: bool, enabled: bool) -> gpui::Div {
    div()
        .px(px(12.))
        .py(px(6.))
        .rounded_md()
        .text_sm()
        .bg(if primary {
            rgb(theme::PRIMARY)
        } else {
            rgb(theme::FIELD)
        })
        .border_1()
        .border_color(rgb(if primary {
            theme::PRIMARY
        } else {
            theme::BORDER
        }))
        .text_color(if enabled {
            rgb(theme::TEXT)
        } else {
            rgb(theme::MUTED)
        })
        .opacity(if enabled { 1.0 } else { 0.5 })
        .child(label)
}

/// Convert an RGB image to the BGRA buffer GPUI renders.
fn render_image(image: &RgbImage) -> Arc<gpui::RenderImage> {
    let (width, height) = image.dimensions();
    let mut bgra = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for pixel in image.pixels() {
        bgra.extend_from_slice(&[pixel[2], pixel[1], pixel[0], 255]);
    }
    let buffer = RgbaImage::from_raw(width, height, bgra).expect("preview buffer size");
    Arc::new(gpui::RenderImage::new(vec![Frame::new(buffer)]))
}

fn absolute_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    #[cfg(windows)]
    {
        let text = absolute.to_string_lossy();
        if let Some(rest) = text.strip_prefix(r"\\?\") {
            if let Some(unc) = rest.strip_prefix("UNC\\") {
                return PathBuf::from(format!(r"\\{unc}"));
            }
            return PathBuf::from(rest);
        }
    }
    absolute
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
fn pick_image_file(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Images", &["png", "jpg", "jpeg"])
        .pick_file()
}

#[cfg(not(windows))]
fn pick_image_file(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_folder_dialog(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_title(title).pick_folder()
}

#[cfg(not(windows))]
fn pick_folder_dialog(_title: &str) -> Option<PathBuf> {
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
fn pick_preset_file(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("JSON presets", &["json"])
        .pick_file()
}

#[cfg(not(windows))]
fn pick_preset_file(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_model_file(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("ONNX models", &["onnx"])
        .pick_file()
}

#[cfg(not(windows))]
fn pick_model_file(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_save_file(title: &str, suggested: &str, start: Option<&Path>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new()
        .set_title(title)
        .set_file_name(suggested)
        .add_filter("PNG", &["png"])
        .add_filter("JPEG", &["jpg", "jpeg"]);
    if let Some(start) = start {
        dialog = dialog.set_directory(start);
    }
    dialog.save_file()
}

#[cfg(not(windows))]
fn pick_save_file(_title: &str, _suggested: &str, _start: Option<&Path>) -> Option<PathBuf> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_buffer_is_bgra() {
        let image = RgbImage::from_pixel(1, 1, image::Rgb([10, 20, 30]));
        let rendered = render_image(&image);
        let bytes = rendered.as_bytes(0).unwrap();
        assert_eq!(&bytes[..4], &[30, 20, 10, 255]);
    }
}
