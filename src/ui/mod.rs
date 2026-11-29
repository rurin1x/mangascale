//! Native MangaScale editor and the small platform helpers it shares.

mod editor;
pub mod i18n;
pub mod markdown;
mod theme;
pub use editor::run as run_editor;

use std::borrow::Cow;
use std::path::PathBuf;

use gpui::{AssetSource, Result, SharedString, Window};

/// Icons are embedded so an installed package needs no adjacent asset folder.
/// The paths are the Tabler outline set used by the reference editor.
pub struct Assets;

macro_rules! icons {
    ($($name:literal => $file:literal),* $(,)?) => {
        impl AssetSource for Assets {
            fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
                match path {
                    $($name => Ok(Some(Cow::Borrowed(include_bytes!(concat!("../../assets/icons/", $file))))),)*
                    _ => Ok(None),
                }
            }

            fn list(&self, path: &str) -> Result<Vec<SharedString>> {
                Ok(if path == "icons" {
                    vec![$(SharedString::from($file)),*]
                } else {
                    Vec::new()
                })
            }
        }
    };
}

icons! {
    "icons/check.svg" => "check.svg",
    "icons/chevron-down.svg" => "chevron-down.svg",
    "icons/chevron-right.svg" => "chevron-right.svg",
    "icons/chevron-up.svg" => "chevron-up.svg",
    "icons/chevrons-down.svg" => "chevrons-down.svg",
    "icons/chevrons-up.svg" => "chevrons-up.svg",
    "icons/copy.svg" => "copy.svg",
    "icons/download.svg" => "download.svg",
    "icons/folder.svg" => "folder.svg",
    "icons/drag-drop.svg" => "drag-drop.svg",
    "icons/layout-sidebar.svg" => "layout-sidebar.svg",
    "icons/layout-sidebar-right.svg" => "layout-sidebar-right.svg",
    "icons/menu-2.svg" => "menu-2.svg",
    "icons/pencil.svg" => "pencil.svg",
    "icons/play.svg" => "play.svg",
    "icons/plus.svg" => "plus.svg",
    "icons/refresh.svg" => "refresh.svg",
    "icons/search.svg" => "search.svg",
    "icons/stop.svg" => "stop.svg",
    "icons/swap.svg" => "swap.svg",
    "icons/trash.svg" => "trash.svg",
    "icons/upload.svg" => "upload.svg",
    "icons/x.svg" => "x.svg",
}

/// Keep the system titlebar dark like the rest of the editor, independent of
/// the Windows app theme.
#[cfg(windows)]
fn apply_window_appearance(window: &Window) {
    use raw_window_handle::RawWindowHandle;
    use windows_sys::Win32::Graphics::Dwm::{DWMWA_USE_IMMERSIVE_DARK_MODE, DwmSetWindowAttribute};
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetSystemMetrics, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_SHARED, LoadImageW, SM_CXICON,
        SM_CXSMICON, SM_CYICON, SM_CYSMICON, SendMessageW, WM_SETICON,
    };

    let Ok(handle) = raw_window_handle::HasWindowHandle::window_handle(window) else {
        return;
    };
    if let RawWindowHandle::Win32(win32) = handle.as_raw() {
        let hwnd = win32.hwnd.get() as *mut core::ffi::c_void;
        let enabled: i32 = 1;
        unsafe {
            let module = GetModuleHandleW(std::ptr::null());
            if !module.is_null() {
                // Resource 101 is embedded in the executable by assets/windows.rc.
                let icon_resource = 101usize as *const u16;
                for (kind, width, height) in [
                    (ICON_SMALL, SM_CXSMICON, SM_CYSMICON),
                    (ICON_BIG, SM_CXICON, SM_CYICON),
                ] {
                    let icon = LoadImageW(
                        module,
                        icon_resource,
                        IMAGE_ICON,
                        GetSystemMetrics(width),
                        GetSystemMetrics(height),
                        LR_SHARED,
                    );
                    if !icon.is_null() {
                        SendMessageW(hwnd, WM_SETICON, kind as usize, icon as isize);
                    }
                }
            }
            DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE as u32,
                &enabled as *const i32 as *const core::ffi::c_void,
                std::mem::size_of::<i32>() as u32,
            );
        }
    }
}

#[cfg(not(windows))]
fn apply_window_appearance(_window: &Window) {}

#[cfg(windows)]
fn pick_folder_dialog(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new().set_title(title).pick_folder()
}

#[cfg(not(windows))]
fn pick_folder_dialog(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_model_file(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("MangaScale models", &["onnx", "pth", "safetensors"])
        .pick_file()
}

#[cfg(windows)]
fn pick_runtime_archive(title: &str) -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter("Runtime archives", &["zip"])
        .pick_file()
}

#[cfg(not(windows))]
fn pick_runtime_archive(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(not(windows))]
fn pick_model_file(_title: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_output_file(title: &str, format: crate::pipeline::OutputFormat) -> Option<PathBuf> {
    let (label, extension) = match format {
        crate::pipeline::OutputFormat::Png => ("PNG", "png"),
        crate::pipeline::OutputFormat::Jpeg => ("JPEG", "jpg"),
    };
    rfd::FileDialog::new()
        .set_title(title)
        .add_filter(label, &[extension])
        .save_file()
}

#[cfg(not(windows))]
fn pick_output_file(_title: &str, _format: crate::pipeline::OutputFormat) -> Option<PathBuf> {
    None
}
