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
        data.push(0.2126 * r + 0.7152 * g + 0.0722 * b);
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
    if frame.channels > 1 {
        *frame = to_gray(frame);
    }
    let dot_size = options.dot_size.first().copied().unwrap_or(7).max(1);
    let angle = options.angle.first().copied().unwrap_or(0.0);
    let scale = options.ssaa_scale.unwrap_or(1.0).max(1.0);
    let dot_type = options
        .dot_type
        .first()
        .map(String::as_str)
        .unwrap_or("circle");
    // The reference screentone path is always the SSAA rotated variant when
    // both an angle and a scale are present, which is the stock configuration.
    let dot_size = dot_size as usize;
    let effective = if options.disable_auto_dot {
        dot_size
    } else {
        (dot_size as f32 * scale).round() as usize
    };
    let matrix = dot_matrix(effective, dot_type);
    let double = effective * 2;
    let high_w = (frame.width as f32 * scale) as usize;
    let high_h = (frame.height as f32 * scale) as usize;
    let cos = angle.to_radians().cos();
    let sin = angle.to_radians().sin();
    let cx = high_w as f32 / 2.0;
    let cy = high_h as f32 / 2.0;
    let mut high = vec![0.0f32; high_w * high_h];
    let x_tab: Vec<usize> = (0..high_w)
        .map(|x| ((x as f32 / scale).floor() as usize).min(frame.width as usize - 1))
        .collect();
    let y_tab: Vec<usize> = (0..high_h)
        .map(|y| ((y as f32 / scale).floor() as usize).min(frame.height as usize - 1))
        .collect();
    let bias = effective / 2;
    for ly in 0..high_h {
        let y = y_tab[ly];
        for lx in 0..high_w {
            let x = x_tab[lx];
            let source = frame.data[y * frame.width as usize + x];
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
    let resized = ops::resize(&image, frame.width, frame.height, options.ssaa_filter);
    *frame = resized;
}

fn wrap_index(value: i32, size: usize) -> usize {
    let size = size as i32;
    ((value % size + size) % size) as usize
}

fn dot_matrix(dot_size: usize, dot_type: &str) -> Vec<f32> {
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
