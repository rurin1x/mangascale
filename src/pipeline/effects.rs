//! Reference effect nodes that are not plain resize or colour operations.
//!
//! Sharpening follows the pinned ReLine node code. The screentone matrix and
//! SSAA rotation are a Rust port of PEPELINE 1.4.0 (MIT); see
//! `THIRD_PARTY_NOTICES.md` for the required notice.

use super::frame::Frame;
use super::ops;
use super::parity::{ScreentoneOptions, SharpOptions};

pub fn sharp(frame: &mut Frame, options: &SharpOptions) {
    if frame.channels > 1 {
        *frame = to_gray(frame);
    }
    if options.low_input != 0.0 || options.high_input != 255.0 || options.gamma != 1.0 {
        ops::level(
            frame,
            options.low_input,
            options.high_input,
            0.0,
            255.0,
            options.gamma,
        );
    }
    if options.diapason_white >= 0.0 {
        diapason_white(frame, options.diapason_white);
    }
    if options.diapason_black >= 0.0 {
        diapason_black(frame, options.diapason_black);
    }
    if options.canny {
        canny_unsharp(frame, &options.canny_type);
    }
}

fn to_gray(frame: &Frame) -> Frame {
    let mut data = Vec::with_capacity(frame.pixel_count());
    for index in 0..frame.pixel_count() {
        let r = frame.component(index, 0);
        let g = if frame.channels > 1 {
            frame.component(index, 1)
        } else {
            r
        };
        let b = if frame.channels > 2 {
            frame.component(index, 2)
        } else {
            r
        };
        data.push(0.2627 * r + 0.6780 * g + 0.0593 * b);
    }
    Frame::new(frame.width, frame.height, 1, data)
}

fn u8_values(frame: &Frame) -> Vec<u8> {
    frame
        .data
        .iter()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0) as u8)
        .collect()
}

fn median3(values: &[u8], width: u32, height: u32) -> Vec<u8> {
    let mut out = vec![0u8; values.len()];
    let w = width as i64;
    let h = height as i64;
    let mut window = [0u8; 9];
    for y in 0..h {
        for x in 0..w {
            let mut count = 0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let nx = (x + dx).clamp(0, w - 1) as usize;
                    let ny = (y + dy).clamp(0, h - 1) as usize;
                    window[count] = values[ny * width as usize + nx];
                    count += 1;
                }
            }
            window.sort_unstable();
            out[(y * w + x) as usize] = window[4];
        }
    }
    out
}

fn diapason_white(frame: &mut Frame, diapason: f32) {
    let values = u8_values(frame);
    let median = median3(&values, frame.width, frame.height);
    // ReLine computes the threshold as a float (`255 - diapason / 255`),
    // not as an integer subtraction. For diapason 2 this keeps median value
    // 254, and the node effectively only touches median 255.
    let threshold = 255.0 - diapason / 255.0;
    for (value, median) in frame.data.iter_mut().zip(median) {
        if f32::from(median) > threshold {
            *value = 1.0;
        }
    }
}

fn gaussian3(values: &[f32], width: u32, height: u32, kernel: &[f32]) -> Vec<f32> {
    let mut horizontal = vec![0.0; values.len()];
    let mut out = vec![0.0; values.len()];
    let radius = (kernel.len() / 2) as i64;
    let w = width as i64;
    let h = height as i64;
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            for (index, weight) in kernel.iter().enumerate() {
                let offset = index as i64 - radius;
                let nx = reflect(x + offset, w);
                sum += values[(y * w + nx) as usize] * weight;
            }
            horizontal[(y * w + x) as usize] = sum;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut sum = 0.0;
            for (index, weight) in kernel.iter().enumerate() {
                let offset = index as i64 - radius;
                let ny = reflect(y + offset, h);
                sum += horizontal[(ny * w + x) as usize] * weight;
            }
            out[(y * w + x) as usize] = sum;
        }
    }
    out
}

fn reflect(index: i64, length: i64) -> i64 {
    if length <= 1 {
        return 0;
    }
    let period = 2 * (length - 1);
    let value = index.rem_euclid(period);
    if value < length {
        value
    } else {
        period - value
    }
}

fn diapason_black(frame: &mut Frame, diapason: f32) {
    let threshold = diapason / 255.0;
    let mask: Vec<f32> = frame
        .data
        .iter()
        .map(|value| if *value > threshold { 1.0 } else { 0.0 })
        .collect();
    let kernel = [0.25, 0.5, 0.25];
    let blurred = gaussian3(&mask, frame.width, frame.height, &kernel);
    for (value, blur) in frame.data.iter_mut().zip(blurred) {
        if blur <= 0.9 {
            *value = 0.0;
        }
    }
}

fn dilate(mask: &[bool], width: u32, height: u32) -> Vec<bool> {
    let mut out = vec![false; mask.len()];
    let w = width as i64;
    let h = height as i64;
    for y in 0..h {
        for x in 0..w {
            let mut any = false;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let nx = (x + dx).clamp(0, w - 1) as usize;
                    let ny = (y + dy).clamp(0, h - 1) as usize;
                    if mask[ny * width as usize + nx] {
                        any = true;
                    }
                }
            }
            out[(y * w + x) as usize] = any;
        }
    }
    out
}

fn canny_unsharp(frame: &mut Frame, canny_type: &str) {
    let values = u8_values(frame);
    let edges = canny(&values, frame.width, frame.height, 750.0, 800.0);
    let no_edge: Vec<f32> = edges
        .iter()
        .map(|edge| if *edge { 0.0 } else { 1.0 })
        .collect();
    if canny_type != "unsharp" {
        for (value, edge) in frame.data.iter_mut().zip(edges) {
            if edge {
                *value = if canny_type == "invert" { 1.0 } else { 0.0 };
            }
        }
        return;
    }
    let blurred = gaussian3(
        &frame.data,
        frame.width,
        frame.height,
        &[
            0.000_263_865_1,
            0.106_450_77,
            0.786_570_7,
            0.106_450_77,
            0.000_263_865_1,
        ],
    );
    let white: Vec<bool> = frame
        .data
        .iter()
        .zip(&no_edge)
        .map(|(value, edge)| *value * *edge > 0.988_235_3)
        .collect();
    let black: Vec<bool> = frame
        .data
        .iter()
        .zip(&no_edge)
        .map(|(value, edge)| *value < 0.011_764_706 && *edge > 0.0)
        .collect();
    let white = dilate(&white, frame.width, frame.height);
    let black = dilate(&black, frame.width, frame.height);
    for index in 0..frame.data.len() {
        let selected = white[index] && black[index];
        if selected {
            let value = (frame.data[index] * 11.0 - blurred[index] * 10.0).clamp(0.0, 1.0);
            frame.data[index] = value;
        }
    }
}

fn canny(values: &[u8], width: u32, height: u32, low: f32, high: f32) -> Vec<bool> {
    let w = width as i64;
    let h = height as i64;
    if w < 3 || h < 3 {
        return vec![false; values.len()];
    }
    let sample = |x: i64, y: i64| -> f32 {
        values[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] as f32
    };
    let mut magnitude = vec![0.0f32; values.len()];
    let mut direction = vec![0u8; values.len()];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let gx = -sample(x - 1, y - 1) - 2.0 * sample(x - 1, y) - sample(x - 1, y + 1)
                + sample(x + 1, y - 1)
                + 2.0 * sample(x + 1, y)
                + sample(x + 1, y + 1);
            let gy = -sample(x - 1, y - 1) - 2.0 * sample(x, y - 1) - sample(x + 1, y - 1)
                + sample(x - 1, y + 1)
                + 2.0 * sample(x, y + 1)
                + sample(x + 1, y + 1);
            let index = (y * w + x) as usize;
            // OpenCV's L2gradient=false mode uses |gx| + |gy|.
            magnitude[index] = gx.abs() + gy.abs();
            let ax = gx.abs();
            let ay = gy.abs();
            direction[index] = if ay <= ax * 0.414_213_56 {
                0
            } else if ax <= ay * 0.414_213_56 {
                2
            } else if gx * gy >= 0.0 {
                1
            } else {
                3
            };
        }
    }
    let at =
        |x: i64, y: i64| -> f32 { magnitude[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize] };
    let mut strong = vec![false; values.len()];
    let mut weak = vec![false; values.len()];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let index = (y * w + x) as usize;
            let value = magnitude[index];
            if value == 0.0 {
                continue;
            }
            let (a, b) = match direction[index] {
                0 => (at(x - 1, y), at(x + 1, y)),
                1 => (at(x + 1, y + 1), at(x - 1, y - 1)),
                2 => (at(x, y - 1), at(x, y + 1)),
                _ => (at(x - 1, y + 1), at(x + 1, y - 1)),
            };
            if value >= a && value >= b {
                if value >= high {
                    strong[index] = true;
                } else if value >= low {
                    weak[index] = true;
                }
            }
        }
    }
    let mut out = strong.clone();
    loop {
        let mut changed = false;
        for y in 1..h - 1 {
            for x in 1..w - 1 {
                let index = (y * w + x) as usize;
                if out[index] || !weak[index] {
                    continue;
                }
                let mut linked = false;
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        let nx = x + dx;
                        let ny = y + dy;
                        if nx >= 0 && nx < w && ny >= 0 && ny < h && out[(ny * w + nx) as usize] {
                            linked = true;
                        }
                    }
                }
                if linked {
                    out[index] = true;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    out
}

pub fn screentone(frame: &mut Frame, options: &ScreentoneOptions) {
    let scale = options.ssaa_scale.unwrap_or(1.0).clamp(1.0, 16.0);
    match options.mode.as_str() {
        "rgb" => {
            let rgb = to_rgb(frame);
            let mut channels = Vec::with_capacity(3);
            for channel in 0..3 {
                let plane: Vec<f32> = rgb
                    .data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|pixel| pixel[channel])
                    .collect();
                channels.push(screentone_plane(
                    &plane, rgb.width, rgb.height, options, channel, scale, false,
                ));
            }
            let mut data = Vec::with_capacity(rgb.pixel_count() * 3);
            for pixel in 0..rgb.pixel_count() {
                data.extend([
                    channels[0].data[pixel],
                    channels[1].data[pixel],
                    channels[2].data[pixel],
                ]);
            }
            *frame = Frame::new(rgb.width, rgb.height, 3, data);
        }
        "hsv" => {
            let rgb = to_rgb(frame);
            let mut data = Vec::with_capacity(rgb.pixel_count() * 3);
            for pixel in rgb.data.as_chunks::<3>().0 {
                data.extend(rgb_to_hsv(pixel[0], pixel[1], pixel[2]));
            }
            let value: Vec<f32> = data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| pixel[2])
                .collect();
            let halftoned =
                screentone_plane(&value, rgb.width, rgb.height, options, 0, scale, true);
            for (pixel, value) in data
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(halftoned.data.iter().copied())
            {
                pixel[2] = value;
            }
            let mut out = Vec::with_capacity(rgb.pixel_count() * 3);
            for pixel in data.as_chunks::<3>().0 {
                out.extend(hsv_to_rgb(pixel[0], pixel[1], pixel[2]));
            }
            *frame = Frame::new(rgb.width, rgb.height, 3, out);
        }
        "cmyk" => {
            let rgb = to_rgb(frame);
            let mut cmyk = Vec::with_capacity(rgb.pixel_count() * 4);
            for pixel in rgb.data.as_chunks::<3>().0 {
                cmyk.extend(rgb_to_cmyk(pixel[0], pixel[1], pixel[2]));
            }
            let mut channels = Vec::with_capacity(4);
            for channel in 0..4 {
                let plane: Vec<f32> = cmyk
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|pixel| pixel[channel])
                    .collect();
                channels.push(screentone_plane(
                    &plane, rgb.width, rgb.height, options, channel, scale, false,
                ));
            }
            let mut out = Vec::with_capacity(rgb.pixel_count() * 3);
            for pixel in 0..rgb.pixel_count() {
                out.extend(cmyk_to_rgb(
                    channels[0].data[pixel],
                    channels[1].data[pixel],
                    channels[2].data[pixel],
                    channels[3].data[pixel],
                ));
            }
            *frame = Frame::new(rgb.width, rgb.height, 3, out);
        }
        _ => {
            let gray = if frame.channels > 1 {
                to_gray(frame)
            } else {
                frame.clone()
            };
            let screened =
                screentone_plane(&gray.data, gray.width, gray.height, options, 0, scale, true);
            *frame = screened;
        }
    }
}

fn screentone_plane(
    data: &[f32],
    width: u32,
    height: u32,
    options: &ScreentoneOptions,
    channel: usize,
    scale: f32,
    bias_coordinates: bool,
) -> Frame {
    let dot_size = options
        .dot_size
        .get(channel % options.dot_size.len().max(1))
        .copied()
        .unwrap_or(7)
        .clamp(2, 128);
    let angle = options
        .angle
        .get(channel % options.angle.len().max(1))
        .copied()
        .unwrap_or(0.0);
    let dot_type = options
        .dot_type
        .get(channel % options.dot_type.len().max(1))
        .map(String::as_str)
        .unwrap_or("circle");
    let effective = if options.disable_auto_dot {
        dot_size as usize
    } else {
        (dot_size as f32 * scale).round() as usize
    };
    let matrix = dot_matrix(effective, dot_type);
    let double = effective * 2;
    let high_w = (width as f32 * scale) as usize;
    let high_h = (height as f32 * scale) as usize;
    let cos = angle.to_radians().cos();
    let sin = angle.to_radians().sin();
    // PEPELINE's multi-channel SSAA path passes its half-size centre into a
    // helper that halves it again; the single-channel path does not. Keep the
    // observable geometry of each path rather than "fixing" the reference.
    let center_divisor = if bias_coordinates { 2.0 } else { 4.0 };
    let cx = high_w as f32 / center_divisor;
    let cy = high_h as f32 / center_divisor;
    let mut high = vec![0.0f32; high_w * high_h];
    let x_tab: Vec<usize> = (0..high_w)
        .map(|x| ((x as f32 / scale).floor() as usize).min(width as usize - 1))
        .collect();
    let y_tab: Vec<usize> = (0..high_h)
        .map(|y| ((y as f32 / scale).floor() as usize).min(height as usize - 1))
        .collect();
    let bias = if bias_coordinates { effective / 2 } else { 0 };
    for ly in 0..high_h {
        let y = y_tab[ly];
        for lx in 0..high_w {
            let x = x_tab[lx];
            let source = data[y * width as usize + x];
            let dx = lx as f32 + bias as f32 - cx;
            let dy = ly as f32 + bias as f32 - cy;
            let rx = cos * dx - sin * dy + cx;
            let ry = sin * dx + cos * dy + cy;
            let mx = wrap_index(rx.round() as i32, double);
            let my = wrap_index(ry.round() as i32, double);
            high[ly * high_w + lx] = if source < matrix[mx + my * double] {
                0.0
            } else {
                1.0
            };
        }
    }
    let image = Frame::new(high_w as u32, high_h as u32, 1, high);
    ops::resize(&image, width, height, options.ssaa_filter)
}

fn to_rgb(frame: &Frame) -> Frame {
    if frame.channels == 3 {
        return frame.clone();
    }
    let mut data = Vec::with_capacity(frame.pixel_count() * 3);
    for index in 0..frame.pixel_count() {
        let value = frame.component(index, 0);
        data.extend([value, value, value]);
    }
    Frame::new(frame.width, frame.height, 3, data)
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;
    let hue = if delta <= f32::EPSILON {
        0.0
    } else if max == r {
        ((g - b) / delta).rem_euclid(6.0) * 60.0
    } else if max == g {
        ((b - r) / delta + 2.0) * 60.0
    } else {
        ((r - g) / delta + 4.0) * 60.0
    };
    let saturation = if max <= f32::EPSILON {
        0.0
    } else {
        delta / max
    };
    [hue, saturation, max]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    if s <= f32::EPSILON {
        return [v, v, v];
    }
    let sector = (h / 60.0).rem_euclid(6.0);
    let chroma = v * s;
    let x = chroma * (1.0 - (sector.rem_euclid(2.0) - 1.0).abs());
    let (r, g, b) = match sector as u32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let m = v - chroma;
    [r + m, g + m, b + m]
}

fn rgb_to_cmyk(r: f32, g: f32, b: f32) -> [f32; 4] {
    let k = 1.0 - r.max(g).max(b);
    if k >= 1.0 {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let scale = 1.0 - k;
    [
        (1.0 - r - k) / scale,
        (1.0 - g - k) / scale,
        (1.0 - b - k) / scale,
        k,
    ]
}

fn cmyk_to_rgb(c: f32, m: f32, y: f32, k: f32) -> [f32; 3] {
    [
        (1.0 - c) * (1.0 - k),
        (1.0 - m) * (1.0 - k),
        (1.0 - y) * (1.0 - k),
    ]
}

fn wrap_index(value: i32, size: usize) -> usize {
    let size = size as i32;
    ((value % size + size) % size) as usize
}

fn dot_matrix(dot_size: usize, dot_type: &str) -> Vec<f32> {
    let dot_size = dot_size.clamp(2, 128);
    let mut dots = vec![0.0f32; dot_size * dot_size];
    let mut inverse = vec![0.0f32; dot_size * dot_size];
    let step = 0.5f32 / (dot_size as f32 * dot_size as f32 - 1.0);
    let mut coordinates: Vec<(usize, usize, f32)> = if dot_type == "circle" {
        let px = dot_size as f32 / 2.0 + 0.1;
        let py = dot_size as f32 / 2.0 + 0.15;
        (0..dot_size)
            .flat_map(|i| {
                (0..dot_size).map(move |j| {
                    let distance = ((i as f32 - px).powi(2) + (j as f32 - py).powi(2)).sqrt();
                    (i, j, distance)
                })
            })
            .collect()
    } else {
        let function: fn(f32, f32, f32) -> bool = match dot_type {
            "cross" => |x, y, b| {
                let h = x + b;
                let g = x - b;
                let hh = -x + b;
                let gg = -x - b;
                let c = y > g;
                let hu = y > gg;
                let mut jj = false;
                if hu {
                    jj = hh > y;
                }
                if c && !jj {
                    jj = h > y;
                }
                jj
            },
            "ellipse" => |x, y, h| {
                let fi = 60.0_f32.to_radians();
                let cos = fi.cos();
                let sin = fi.sin();
                x * x + y * y - 2.0 * x * y * cos < sin * sin * h * h
            },
            "invline" => |x, y, h| {
                let g = -x + h;
                let gg = -x - h;
                let mut jj = false;
                if gg < y {
                    jj = g > y;
                }
                jj
            },
            "line" => |x, y, h| {
                let g = x + h;
                let gg = x - h;
                let mut jj = false;
                if gg < y {
                    jj = g > y;
                }
                jj
            },
            _ => return dot_matrix(dot_size, "circle"),
        };
        let mut buffer = vec![0.0f32; dot_size * dot_size];
        let mut coordinates = Vec::with_capacity(dot_size * dot_size);
        for ii in 0..dot_size {
            for i in 0..dot_size {
                for b in 0..dot_size {
                    if !function(
                        i as f32 - (dot_size / 2) as f32,
                        b as f32 - (dot_size / 2) as f32,
                        ii as f32 + 1.0,
                    ) {
                        buffer[i + b * dot_size] += 1.0;
                    }
                }
            }
        }
        for i in 0..dot_size {
            for b in 0..dot_size {
                coordinates.push((i, b, buffer[i + b * dot_size]));
            }
        }
        coordinates
    };
    coordinates.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    for (n, &(i, j, _)) in coordinates.iter().enumerate() {
        let value = step * n as f32;
        dots[i * dot_size + j] = 0.5 + value;
        inverse[i * dot_size + j] = 0.503 - value;
    }
    let double = dot_size * 2;
    let mut matrix = vec![0.0f32; double * double];
    for y in 0..double {
        let (y_base, y_src) = if y < dot_size {
            (0, y)
        } else {
            (dot_size, y - dot_size)
        };
        for x in 0..double {
            let (x_base, x_src) = if x < dot_size {
                (0, x)
            } else {
                (dot_size, x - dot_size)
            };
            let source = if (x_base ^ y_base) == 0 {
                &dots
            } else {
                &inverse
            };
            matrix[y * double + x] = source[y_src * dot_size + x_src];
        }
    }
    matrix
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::frame::Frame;
    use crate::pipeline::parity::ResizeFilter;

    #[test]
    fn colour_screentone_modes_keep_their_channel_shapes() {
        let data: Vec<f32> = (0..(32 * 24 * 3))
            .map(|index| (index % 251) as f32 / 250.0)
            .collect();
        for mode in ["rgb", "hsv", "cmyk"] {
            let mut frame = Frame::new(32, 24, 3, data.clone());
            screentone(
                &mut frame,
                &ScreentoneOptions {
                    mode: mode.into(),
                    dot_size: vec![5, 6, 7, 8],
                    angle: vec![0.0, 15.0, 30.0, 45.0],
                    dot_type: vec![
                        "circle".into(),
                        "line".into(),
                        "cross".into(),
                        "ellipse".into(),
                    ],
                    ssaa_scale: Some(2.0),
                    ssaa_filter: ResizeFilter::Shamming4,
                    disable_auto_dot: false,
                },
            );
            assert_eq!(
                (frame.width, frame.height, frame.channels),
                (32, 24, 3),
                "{mode}"
            );
            assert!(frame.data.iter().all(|value| (0.0..=1.0).contains(value)));
        }
    }

    #[test]
    fn screentone_is_binary_and_keeps_the_canvas() {
        let mut frame = Frame::new(64, 48, 1, vec![0.4; 64 * 48]);
        screentone(
            &mut frame,
            &ScreentoneOptions {
                mode: "gray".into(),
                dot_size: vec![7],
                angle: vec![0.0],
                dot_type: vec!["circle".into()],
                ssaa_scale: Some(2.0),
                ssaa_filter: ResizeFilter::Shamming4,
                disable_auto_dot: false,
            },
        );
        assert_eq!((frame.width, frame.height), (64, 48));
        assert!(frame.data.iter().all(|value| (0.0..=1.0).contains(value)));
        assert!(frame.data.iter().any(|value| *value < 0.2));
        assert!(frame.data.iter().any(|value| *value > 0.8));
    }

    #[test]
    fn dot_shapes_change_the_matrix() {
        let circle = dot_matrix(14, "circle");
        let cross = dot_matrix(14, "cross");
        assert_eq!(circle.len(), 28 * 28);
        assert_ne!(circle, cross);
    }

    #[test]
    fn sharp_keeps_finite_grayscale_values() {
        let mut frame = Frame::new(
            32,
            32,
            3,
            (0..32 * 32 * 3)
                .map(|value| (value % 256) as f32 / 255.0)
                .collect(),
        );
        sharp(
            &mut frame,
            &SharpOptions {
                low_input: 2.0,
                high_input: 253.0,
                gamma: 1.0,
                diapason_white: 2.0,
                diapason_black: -1.0,
                canny: true,
                canny_type: "unsharp".into(),
            },
        );
        assert_eq!(frame.channels, 1);
        assert!(
            frame
                .data
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        );
    }
}

/// Reference `pepe_hyst.monochrome` port: builds per-channel histograms,
/// finds dominant neutral peaks and stretches the channels to a Rec.601 luma.
/// Non-neutral images pass through unchanged.
pub fn hyst_norm(
    frame: &mut Frame,
    blur_n: u32,
    window_radius: u32,
    min_prominence: f32,
    min_distance: u32,
    percentage: f32,
) {
    let blur_n = blur_n.min(32);
    let window_radius = window_radius.clamp(1, 64);
    let min_prominence = min_prominence.clamp(0.0, 10.0);
    let min_distance = min_distance.clamp(1, 64);
    let percentage = percentage.clamp(0.01, 1.0);
    let width = frame.width;
    let height = frame.height;
    let mut rgb = Vec::with_capacity(width as usize * height as usize * 3);
    for index in 0..frame.pixel_count() {
        let [r, g, b] = frame.rgb_at(index);
        rgb.extend_from_slice(&[r, g, b]);
    }
    let pixel_count = width as usize * height as usize;
    let mut hists = [[0usize; 256]; 3];
    for pixel in rgb.as_chunks::<3>().0 {
        for channel in 0..3 {
            hists[channel][pixel[channel] as usize] += 1;
        }
    }
    for hist in &mut hists {
        for _ in 0..blur_n {
            let previous = *hist;
            for index in 0usize..256 {
                let low = previous[index.saturating_sub(1)];
                let mid = previous[index];
                let high = previous[(index + 1).min(255)];
                hist[index] = low / 4 + mid / 2 + high / 4;
            }
        }
    }
    let minimum = ((pixel_count as f64 * f64::from(min_prominence) / 100.0) as usize).max(1);
    let radius = window_radius as usize;
    let distance = min_distance as usize;
    let peaks: Vec<Vec<Peak>> = hists
        .iter()
        .map(|hist| detect_peaks(hist, radius, minimum, distance))
        .collect();
    if peaks
        .iter()
        .any(|channel| channel.is_empty() || channel.len() >= 3)
    {
        return;
    }
    let low = [peaks[0][0], peaks[1][0], peaks[2][0]];
    let high = [
        *peaks[0].get(1).unwrap_or(&peaks[0][0]),
        *peaks[1].get(1).unwrap_or(&peaks[1][0]),
        *peaks[2].get(1).unwrap_or(&peaks[2][0]),
    ];
    let neutral = [&low, &high]
        .iter()
        .all(|[r, g, b]| neutral_peak(r, g, b, f64::from(percentage)));
    if !neutral {
        return;
    }
    let lows = low.map(|peak| peak.index as f32 / 255.0);
    let highs = high.map(|peak| peak.index as f32 / 255.0);
    let ranges = std::array::from_fn::<_, 3, _>(|channel| {
        (highs[channel] - lows[channel]).max(f32::EPSILON)
    });
    const LUMA: [f32; 3] = [0.299, 1.0 - 0.299 - 0.114, 0.114];
    for pixel in rgb.as_chunks_mut::<3>().0 {
        let luma: f32 = (0..3)
            .map(|channel| {
                ((f32::from(pixel[channel]) / 255.0 - lows[channel]) / ranges[channel])
                    .clamp(0.0, 1.0)
                    * LUMA[channel]
            })
            .sum();
        let value = (luma * 255.0).round().clamp(0.0, 255.0) as u8;
        pixel.fill(value);
    }
    let data = rgb
        .into_iter()
        .map(|value| f32::from(value) / 255.0)
        .collect();
    *frame = Frame::new(width, height, 3, data);
}

#[derive(Clone, Copy, Debug)]
struct Peak {
    index: u8,
    mass: usize,
}

fn detect_peaks(hist: &[usize; 256], radius: usize, minimum: usize, distance: usize) -> Vec<Peak> {
    let mut candidates: Vec<(usize, usize)> = Vec::new();
    let mut index = 0;
    while index < 256 {
        let value = hist[index];
        let mut end = index;
        while end + 1 < 256 && hist[end + 1] == value {
            end += 1;
        }
        let left = index.saturating_sub(radius);
        let right = (end + radius).min(255);
        let is_peak = (left..=right)
            .filter(|&bin| bin < index || bin > end)
            .all(|bin| hist[bin] <= value)
            && !(index == 0 && end == 255);
        if is_peak {
            let peak = (index + end) / 2;
            candidates.push((peak, prominence(hist, peak)));
        }
        index = end + 1;
    }
    candidates.retain(|&(_, height)| height >= minimum);
    candidates.sort_by_key(|&(_, height)| std::cmp::Reverse(height));
    let mut kept: Vec<u8> = Vec::new();
    for (index, _) in candidates {
        let index = index as u8;
        if kept
            .iter()
            .all(|&other| usize::from(other.abs_diff(index)) >= distance)
        {
            kept.push(index);
        }
    }
    kept.sort_unstable();
    let count = kept.len();
    (0..count)
        .map(|position| {
            let index = usize::from(kept[position]);
            let left = if position == 0 {
                0
            } else {
                (usize::from(kept[position - 1]) + index) / 2
            };
            let right = if position + 1 == count {
                255
            } else {
                (index + usize::from(kept[position + 1])) / 2
            };
            Peak {
                index: kept[position],
                mass: hist[left..=right].iter().sum(),
            }
        })
        .collect()
}

fn prominence(hist: &[usize; 256], peak: usize) -> usize {
    let height = hist[peak];
    let mut left = height;
    for index in (0..peak).rev() {
        left = left.min(hist[index]);
        if hist[index] > height {
            break;
        }
    }
    let mut right = height;
    for value in &hist[peak + 1..] {
        right = right.min(*value);
        if *value > height {
            break;
        }
    }
    let base = match peak {
        0 => right,
        255 => left,
        _ => left.max(right),
    };
    height - base
}

fn neutral_peak(left: &Peak, mid: &Peak, right: &Peak, percentage: f64) -> bool {
    let mean = (left.mass + mid.mass + right.mass) as f64 / 3.0;
    if mean == 0.0 {
        return true;
    }
    [left, mid, right]
        .iter()
        .all(|peak| (peak.mass as f64 - mean).abs() / mean < percentage)
}

/// Reference noise node. RGB uses independent beta noise per component;
/// gray/chrome change only L or U/V in Luv, with the same threshold mask
/// restored after the transform. The sequence is deterministic for a seed but
/// uses Rust's RNG rather than NumPy's bit stream.
#[allow(clippy::too_many_arguments)]
pub fn noise(
    frame: &mut Frame,
    a: f32,
    b: f32,
    alpha: f32,
    mode: &str,
    th_min: u8,
    th_max: u8,
    seed: Option<u64>,
) {
    use rand::SeedableRng;
    use rand_distr::{Beta, Distribution};
    let mut rng = match seed {
        Some(seed) => rand::rngs::StdRng::seed_from_u64(seed),
        None => rand::rngs::StdRng::from_os_rng(),
    };
    let distribution = match Beta::new(f64::from(a.max(0.01)), f64::from(b.max(0.01))) {
        Ok(distribution) => distribution,
        Err(_) => return,
    };
    let mut beta = || ((distribution.sample(&mut rng) as f32) * 2.0 - 1.0) * alpha;
    let original = frame.clone();
    let low = f32::from(th_min) / 255.0;
    let high = f32::from(th_max) / 255.0;
    let keep: Vec<bool> = original
        .data
        .iter()
        .map(|value| *value <= low || *value >= high)
        .collect();
    match frame.channels {
        1 => {
            for (index, keep) in keep.iter().enumerate() {
                if !keep {
                    frame.data[index] = (original.data[index] + beta()).clamp(0.0, 1.0);
                }
            }
        }
        3 | 4 => {
            let channels = frame.channels as usize;
            if mode == "gray" || mode == "chrome" {
                let mut rgb_input = Vec::with_capacity(frame.pixel_count() * 3);
                for pixel in 0..frame.pixel_count() {
                    let start = pixel * channels;
                    rgb_input.extend_from_slice(&frame.data[start..start + 3]);
                }
                let (mut luv, minimum, maximum) = rgb_to_luv(&rgb_input, frame.pixel_count());
                if mode == "gray" {
                    for index in 0..frame.pixel_count() {
                        luv[index * 3] = ((luv[index * 3] - minimum[0])
                            / (maximum[0] - minimum[0]))
                            .clamp(0.0, 1.0);
                        luv[index * 3] = (luv[index * 3] + beta()).clamp(0.0, 1.0);
                    }
                    for index in 0..frame.pixel_count() {
                        luv[index * 3] = luv[index * 3] * (maximum[0] - minimum[0]) + minimum[0];
                    }
                } else {
                    for channel in 0..3 {
                        for value in luv.iter_mut().skip(channel).step_by(3) {
                            *value =
                                (*value - minimum[channel]) / (maximum[channel] - minimum[channel]);
                        }
                    }
                    for index in 0..frame.pixel_count() {
                        for channel in 1..3 {
                            let value = index * 3 + channel;
                            luv[value] = (luv[value] + beta()).clamp(0.0, 1.0);
                        }
                    }
                    for channel in 0..3 {
                        for value in luv.iter_mut().skip(channel).step_by(3) {
                            *value =
                                *value * (maximum[channel] - minimum[channel]) + minimum[channel];
                        }
                    }
                }
                let rgb = luv_to_rgb(&luv, frame.pixel_count());
                for pixel in 0..frame.pixel_count() {
                    for channel in 0..channels {
                        let index = pixel * channels + channel;
                        frame.data[index] = if keep[index] {
                            original.data[index]
                        } else if channel < 3 {
                            rgb[pixel * 3 + channel].clamp(0.0, 1.0)
                        } else {
                            original.data[index]
                        };
                    }
                }
            } else {
                for pixel in 0..frame.pixel_count() {
                    for channel in 0..channels {
                        let index = pixel * channels + channel;
                        if !keep[index] {
                            frame.data[index] = (original.data[index] + beta()).clamp(0.0, 1.0);
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

fn rgb_to_luv(data: &[f32], pixels: usize) -> (Vec<f32>, [f32; 3], [f32; 3]) {
    let mut luv = vec![0.0; pixels * 3];
    let mut minimum = [f32::INFINITY; 3];
    let mut maximum = [f32::NEG_INFINITY; 3];
    for index in 0..pixels {
        let r = srgb_to_linear(data[index * 3].clamp(0.0, 1.0)) as f64;
        let g = srgb_to_linear(data[index * 3 + 1].clamp(0.0, 1.0)) as f64;
        let b = srgb_to_linear(data[index * 3 + 2].clamp(0.0, 1.0)) as f64;
        let x = r * 0.412_456_4 + g * 0.357_576_1 + b * 0.180_437_5;
        let y = r * 0.212_672_9 + g * 0.715_152_2 + b * 0.072_175_0;
        let z = r * 0.019_333_9 + g * 0.119_192 + b * 0.950_304_1;
        let denom = x + 15.0 * y + 3.0 * z;
        let u = if denom.abs() < 1e-12 {
            0.0
        } else {
            4.0 * x / denom
        };
        let v = if denom.abs() < 1e-12 {
            0.0
        } else {
            9.0 * y / denom
        };
        let un = 0.200_9;
        let vn = 0.468_3;
        let l = if y > 0.008_856 {
            116.0 * y.powf(1.0 / 3.0) - 16.0
        } else {
            903.3 * y
        } as f32;
        let values = [
            l,
            (13.0 * l as f64 * (u - un)) as f32,
            (13.0 * l as f64 * (v - vn)) as f32,
        ];
        for channel in 0..3 {
            luv[index * 3 + channel] = values[channel];
            minimum[channel] = minimum[channel].min(values[channel]);
            maximum[channel] = maximum[channel].max(values[channel]);
        }
    }
    for channel in 0..3 {
        if !minimum[channel].is_finite() {
            minimum[channel] = 0.0;
        }
        if !maximum[channel].is_finite() {
            maximum[channel] = 1.0;
        }
        if (maximum[channel] - minimum[channel]).abs() < f32::EPSILON {
            maximum[channel] = minimum[channel] + 1.0;
        }
    }
    (luv, minimum, maximum)
}

fn luv_to_rgb(data: &[f32], pixels: usize) -> Vec<f32> {
    let mut out = vec![0.0; pixels * 3];
    let un = 0.200_9;
    let vn = 0.468_3;
    for index in 0..pixels {
        let l = f64::from(data[index * 3].max(0.0));
        let u = f64::from(data[index * 3 + 1]) / (13.0 * l) + un;
        let v = f64::from(data[index * 3 + 2]) / (13.0 * l) + vn;
        let y = if l > 8.0 {
            ((l + 16.0) / 116.0).powi(3)
        } else {
            l / 903.3
        };
        let x = y * 9.0 * u / (4.0 * v);
        let z = y * (12.0 - 3.0 * u - 20.0 * v) / (4.0 * v);
        let r = x * 3.240_454_2 + y * -1.537_138_5 + z * -0.498_531_4;
        let g = x * -0.969_266 + y * 1.876_010_8 + z * 0.041_556;
        let b = x * 0.055_643_4 + y * -0.204_025_9 + z * 1.057_225_2;
        out[index * 3] = linear_to_srgb(r as f32).clamp(0.0, 1.0);
        out[index * 3 + 1] = linear_to_srgb(g as f32).clamp(0.0, 1.0);
        out[index * 3 + 2] = linear_to_srgb(b as f32).clamp(0.0, 1.0);
    }
    out
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

#[cfg(test)]
mod added_tests {
    use super::*;

    #[test]
    fn hyst_norm_stretches_a_neutral_gradient() {
        let mut data = Vec::new();
        for _y in 0..32u32 {
            for x in 0..32u32 {
                let value = (x * 8) as f32 / 255.0;
                data.extend_from_slice(&[value, value, value]);
            }
        }
        let mut frame = Frame::new(32, 32, 3, data);
        hyst_norm(&mut frame, 0, 3, 0.5, 10, 0.22);
        assert_eq!(frame.channels, 3);
        let first = frame.data[0];
        let last = frame.data[31 * 3];
        assert!(first < last, "the gradient must keep its direction");
        assert!(frame.data.iter().all(|value| (0.0..=1.0).contains(value)));
    }

    #[test]
    fn noise_is_reproducible_with_a_seed() {
        let source = Frame::new(16, 16, 1, vec![0.5; 256]);
        let mut first = source.clone();
        let mut second = source.clone();
        noise(&mut first, 1.0, 1.0, 0.2, "rgb", 1, 254, Some(7));
        noise(&mut second, 1.0, 1.0, 0.2, "rgb", 1, 254, Some(7));
        assert_eq!(first, second);
        assert_ne!(first, source);
        let mut none = source.clone();
        noise(&mut none, 1.0, 1.0, 0.0, "rgb", 1, 254, Some(7));
        assert_eq!(none, source);
    }

    #[test]
    fn noise_keeps_values_outside_the_thresholds() {
        let source = Frame::new(4, 1, 1, vec![0.0, 0.002, 0.5, 1.0]);
        let mut frame = source.clone();
        noise(&mut frame, 1.0, 1.0, 1.0, "rgb", 1, 254, Some(1));
        assert_eq!(frame.data[0], source.data[0]);
        assert!(frame.data[2].is_finite());
        assert_eq!(frame.data[3], source.data[3]);
    }

    #[test]
    fn gray_noise_ignores_the_alpha_channel() {
        let mut rgb = Vec::new();
        let mut rgba = Vec::new();
        for pixel in 0..16 {
            let value = pixel as f32 / 15.0;
            rgb.extend_from_slice(&[value, 1.0 - value, value * 0.5]);
            rgba.extend_from_slice(&[value, 1.0 - value, value * 0.5, 0.25]);
        }
        let mut rgb = Frame::new(16, 1, 3, rgb);
        let mut rgba = Frame::new(16, 1, 4, rgba);
        noise(&mut rgb, 1.0, 1.0, 0.5, "gray", 0, 255, Some(9));
        noise(&mut rgba, 1.0, 1.0, 0.5, "gray", 0, 255, Some(9));
        for pixel in 0..16 {
            assert!((rgb.data[pixel * 3] - rgba.data[pixel * 4]).abs() < 1e-6);
            assert!((rgb.data[pixel * 3 + 1] - rgba.data[pixel * 4 + 1]).abs() < 1e-6);
            assert!((rgb.data[pixel * 3 + 2] - rgba.data[pixel * 4 + 2]).abs() < 1e-6);
            assert!((rgba.data[pixel * 4 + 3] - 0.25).abs() < 1e-6);
        }
    }
}
