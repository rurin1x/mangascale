//! MangaScale: a native workspace for upscaling manga and illustration.

fn main() {
    match mangascale::app::updates::launch_update() {
        Ok(true) => return,
        Ok(false) => {}
        Err(error) => eprintln!("MangaScale update could not be applied: {error}"),
    }
    mangascale::ui::run_editor();
}
