//! MangaScale library: pipeline, inference, application state and the native
//! UI. Keeping the core here lets tests run without opening a window.

pub mod app;
pub mod compat;
mod fsutil;
pub mod inference;
pub mod pipeline;
pub mod ui;
