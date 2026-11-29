//! MangaScale: a native workspace for upscaling manga and illustration.

fn main() {
    match mangascale::app::updates::apply_pending() {
        Ok(Some(version)) => eprintln!("MangaScale update {version} staged files applied"),
        Ok(None) => {}
        Err(error) => eprintln!("MangaScale update could not be applied: {error}"),
    }
    mangascale::ui::run_editor();
}
