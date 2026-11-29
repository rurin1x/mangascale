//! Native MangaScale editor and the small platform helpers it shares.

mod editor;
pub mod i18n;
pub mod markdown;
mod theme;
pub use editor::run as run_editor;

use std::path::PathBuf;

use gpui::Window;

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

#[cfg(windows)]
fn pick_folder_dialog(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_title(title).pick_folder()
}

#[cfg(not(windows))]
fn pick_folder_dialog(_title: &str) -> Option<PathBuf> {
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
