//! Small renderer for the node guides copied from the MIT-licensed ReLine
//! editor. It supports exactly the Markdown those files use: headings,
//! paragraphs, flat nested bullets, bold text and inline code.

use gpui::prelude::*;
use gpui::{AnyElement, div, px, rgb};

use super::theme;

fn inline(text: &str) -> AnyElement {
    let mut pieces: Vec<AnyElement> = Vec::new();
    let mut copy = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(start) = rest.find("**")
            && let Some(end) = rest[start + 2..].find("**")
        {
            copy.push_str(&rest[..start]);
            if !copy.is_empty() {
                pieces.push(div().child(std::mem::take(&mut copy)).into_any_element());
            }
            let bold = &rest[start + 2..start + 2 + end];
            pieces.push(
                div()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child(bold.to_string())
                    .into_any_element(),
            );
            rest = &rest[start + 2 + end + 2..];
            continue;
        }
        if let Some(start) = rest.find('`')
            && let Some(end) = rest[start + 1..].find('`')
        {
            copy.push_str(&rest[..start]);
            if !copy.is_empty() {
                pieces.push(div().child(std::mem::take(&mut copy)).into_any_element());
            }
            let code = &rest[start + 1..start + 1 + end];
            pieces.push(
                div()
                    .font_family("monospace")
                    .px(px(4.))
                    .rounded_sm()
                    .bg(rgb(theme::SURFACE_RAISED))
                    .text_color(rgb(0x7ee787))
                    .child(code.to_string())
                    .into_any_element(),
            );
            rest = &rest[start + 1 + end + 1..];
            continue;
        }
        copy.push_str(rest);
        break;
    }
    if !copy.is_empty() {
        pieces.push(div().child(copy).into_any_element());
    }
    div()
        .flex()
        .flex_wrap()
        .items_baseline()
        .text_sm()
        .line_height(px(20.))
        .children(pieces)
        .into_any_element()
}

pub fn render(source: &str) -> AnyElement {
    let mut blocks: Vec<AnyElement> = Vec::new();
    let mut paragraph = String::new();
    let flush = |paragraph: &mut String, blocks: &mut Vec<AnyElement>| {
        if paragraph.is_empty() {
            return;
        }
        let text = std::mem::take(paragraph);
        blocks.push(div().mb(px(8.)).child(inline(&text)).into_any_element());
    };
    for line in source.lines() {
        let trimmed = line.trim_end();
        if trimmed.is_empty() {
            flush(&mut paragraph, &mut blocks);
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix("## ") {
            flush(&mut paragraph, &mut blocks);
            blocks.push(
                div()
                    .mt(px(12.))
                    .mb(px(6.))
                    .text_sm()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child(heading.to_string())
                    .into_any_element(),
            );
            continue;
        }
        if let Some(heading) = trimmed.strip_prefix("# ") {
            flush(&mut paragraph, &mut blocks);
            blocks.push(
                div()
                    .mb(px(8.))
                    .text_base()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .child(heading.to_string())
                    .into_any_element(),
            );
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("- ") {
            flush(&mut paragraph, &mut blocks);
            blocks.push(
                div()
                    .flex()
                    .gap(px(8.))
                    .mb(px(4.))
                    .child(div().w(px(9.)).text_color(rgb(theme::MUTED)).child("•"))
                    .child(inline(item))
                    .into_any_element(),
            );
            continue;
        }
        if let Some(item) = trimmed.strip_prefix("  - ") {
            flush(&mut paragraph, &mut blocks);
            blocks.push(
                div()
                    .flex()
                    .gap(px(8.))
                    .ml(px(16.))
                    .mb(px(4.))
                    .child(div().w(px(9.)).text_color(rgb(theme::MUTED)).child("◦"))
                    .child(inline(item))
                    .into_any_element(),
            );
            continue;
        }
        if !paragraph.is_empty() {
            paragraph.push(' ');
        }
        paragraph.push_str(trimmed);
    }
    flush(&mut paragraph, &mut blocks);
    div()
        .flex()
        .flex_col()
        .text_color(rgb(theme::TEXT))
        .children(blocks)
        .into_any_element()
}

pub fn guide(kind: &str, locale: super::i18n::Locale) -> &'static str {
    use super::i18n::Locale;
    match (locale, kind) {
        (Locale::En, "folder_reader") => include_str!("../instructions/en/folder_reader.md"),
        (Locale::En, "folder_writer") => include_str!("../instructions/en/folder_writer.md"),
        (Locale::En, "upscale") => include_str!("../instructions/en/upscale.md"),
        (Locale::En, "sharp") => include_str!("../instructions/en/sharp.md"),
        (Locale::En, "resize") => include_str!("../instructions/en/resize.md"),
        (Locale::En, "screentone") => include_str!("../instructions/en/screentone.md"),
        (Locale::En, "level") => include_str!("../instructions/en/level.md"),
        (Locale::En, "cvt_color") => include_str!("../instructions/en/cvt_color.md"),
        (Locale::En, "hyst_norm") => include_str!("../instructions/en/hyst_norm.md"),
        (Locale::En, "noise") => include_str!("../instructions/en/noise.md"),
        (Locale::Ru, "folder_reader") => include_str!("../instructions/ru/folder_reader.md"),
        (Locale::Ru, "folder_writer") => include_str!("../instructions/ru/folder_writer.md"),
        (Locale::Ru, "upscale") => include_str!("../instructions/ru/upscale.md"),
        (Locale::Ru, "sharp") => include_str!("../instructions/ru/sharp.md"),
        (Locale::Ru, "resize") => include_str!("../instructions/ru/resize.md"),
        (Locale::Ru, "screentone") => include_str!("../instructions/ru/screentone.md"),
        (Locale::Ru, "level") => include_str!("../instructions/ru/level.md"),
        (Locale::Ru, "cvt_color") => include_str!("../instructions/ru/cvt_color.md"),
        (Locale::Ru, "hyst_norm") => include_str!("../instructions/ru/hyst_norm.md"),
        (Locale::Ru, "noise") => include_str!("../instructions/ru/noise.md"),
        _ => "",
    }
}

pub fn beta_chart(a: f32, b: f32) -> AnyElement {
    const BARS: usize = 72;
    let log_beta = ln_gamma(a) + ln_gamma(b) - ln_gamma(a + b);
    let mut heights = Vec::with_capacity(BARS);
    let mut peak: f32 = 0.0;
    for index in 0..BARS {
        let x = (index as f32 + 0.5) / BARS as f32;
        let y = ((a - 1.0) * x.ln() + (b - 1.0) * (1.0 - x).ln() - log_beta).exp();
        peak = peak.max(y);
        heights.push(y);
    }
    let bars = heights
        .into_iter()
        .map(|value| {
            let normalized = if peak > 0.0 { value / peak } else { 0.0 };
            div()
                .flex_1()
                .h(px((normalized * 54.0).max(1.0)))
                .bg(rgb(theme::PRIMARY))
                .into_any_element()
        })
        .collect::<Vec<_>>();
    div()
        .flex()
        .flex_col()
        .gap(px(2.))
        .mb(px(10.))
        .child(
            div()
                .h(px(56.))
                .flex()
                .items_end()
                .gap(px(1.))
                .children(bars),
        )
        .child(
            div()
                .flex()
                .justify_between()
                .text_xs()
                .text_color(rgb(theme::MUTED))
                .child("−255")
                .child("0")
                .child("+255"),
        )
        .into_any_element()
}

fn ln_gamma(x: f32) -> f32 {
    // Lanczos approximation; accuracy is ample for a 56 px chart.
    const G: [f32; 9] = [
        0.999_999_99,
        676.520_4,
        -1_259.139_2,
        771.323_4,
        -176.615_03,
        12.507_343,
        -0.138_571_1,
        9.984_37e-6,
        1.505_632_7e-7,
    ];
    if x < 0.5 {
        return std::f32::consts::PI.ln()
            - (std::f32::consts::PI * x).sin().abs().ln()
            - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (index, coefficient) in G.iter().enumerate().skip(1) {
        a += coefficient / (x + index as f32);
    }
    0.5 * (2.0 * std::f32::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}
