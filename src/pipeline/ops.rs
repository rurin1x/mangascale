//! Deterministic image nodes shared by the editor and the reference checks.

use fast_image_resize::ImageView;
use fast_image_resize::images::TypedImage;
use fast_image_resize::pixels::{F32, F32x2, F32x3, F32x4, InnerPixel};
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, Resizer};

use super::frame::Frame;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResizeFilter {
    Nearest,
    Box,
    Sbox4,
    Sbox8,
    Ibox,
    Linear,
    Slinear4,
    Slinear8,
    Ilinear,
    Hamming,
    Shamming4,
    Shamming8,
    Ihamming,
    CatmullRom,
    Scatmullrom4,
    Scatmullrom8,
    Icatmullrom,
    Mitchell,
    Smitchell4,
    Smitchell8,
    Imitchell,
    Lanczos,
    Slanczos4,
    Slanczos8,
    Ilanczos,
    Gauss,
    Sgauss4,
    Sgauss8,
    Igauss,
    Dpid025,
    Dpid05,
    Dpid075,
    Dpid1,
}

impl ResizeFilter {
    pub fn from_wire(value: &str) -> Option<Self> {
        Some(match value {
            "nearest" => Self::Nearest,
            "box" => Self::Box,
            "sbox4" => Self::Sbox4,
            "sbox8" => Self::Sbox8,
            "ibox" => Self::Ibox,
            "linear" => Self::Linear,
            "slinear4" => Self::Slinear4,
            "slinear8" => Self::Slinear8,
            "ilinear" => Self::Ilinear,
            "hamming" => Self::Hamming,
            "shamming4" => Self::Shamming4,
            "shamming8" => Self::Shamming8,
            "ihamming" => Self::Ihamming,
            "catmullrom" => Self::CatmullRom,
            "scatmullrom4" => Self::Scatmullrom4,
            "scatmullrom8" => Self::Scatmullrom8,
            "icatmullrom" => Self::Icatmullrom,
            "mitchell" => Self::Mitchell,
            "smitchell4" => Self::Smitchell4,
            "smitchell8" => Self::Smitchell8,
            "imitchell" => Self::Imitchell,
            "lanczos" => Self::Lanczos,
            "slanczos4" => Self::Slanczos4,
            "slanczos8" => Self::Slanczos8,
            "ilanczos" => Self::Ilanczos,
            "gauss" => Self::Gauss,
            "sgauss4" => Self::Sgauss4,
            "sgauss8" => Self::Sgauss8,
            "igauss" => Self::Igauss,
            "dpid_0.25" => Self::Dpid025,
            "dpid_0.5" => Self::Dpid05,
            "dpid_0.75" => Self::Dpid075,
            "dpid_1" => Self::Dpid1,
            _ => return None,
        })
    }

    pub fn wire(self) -> &'static str {
        match self {
            Self::Nearest => "nearest",
            Self::Box => "box",
            Self::Sbox4 => "sbox4",
            Self::Sbox8 => "sbox8",
            Self::Ibox => "ibox",
            Self::Linear => "linear",
            Self::Slinear4 => "slinear4",
            Self::Slinear8 => "slinear8",
            Self::Ilinear => "ilinear",
            Self::Hamming => "hamming",
            Self::Shamming4 => "shamming4",
            Self::Shamming8 => "shamming8",
            Self::Ihamming => "ihamming",
            Self::CatmullRom => "catmullrom",
            Self::Scatmullrom4 => "scatmullrom4",
            Self::Scatmullrom8 => "scatmullrom8",
            Self::Icatmullrom => "icatmullrom",
            Self::Mitchell => "mitchell",
            Self::Smitchell4 => "smitchell4",
            Self::Smitchell8 => "smitchell8",
            Self::Imitchell => "imitchell",
            Self::Lanczos => "lanczos",
            Self::Slanczos4 => "slanczos4",
            Self::Slanczos8 => "slanczos8",
            Self::Ilanczos => "ilanczos",
            Self::Gauss => "gauss",
            Self::Sgauss4 => "sgauss4",
            Self::Sgauss8 => "sgauss8",
            Self::Igauss => "igauss",
            Self::Dpid025 => "dpid_0.25",
            Self::Dpid05 => "dpid_0.5",
            Self::Dpid075 => "dpid_0.75",
            Self::Dpid1 => "dpid_1",
        }
    }

    fn algorithm(self) -> Option<ResizeAlg> {
        use FilterType::*;
        Some(match self {
            Self::Nearest => ResizeAlg::Nearest,
            Self::Box => ResizeAlg::Convolution(FilterType::Box),
            Self::Sbox4 => ResizeAlg::SuperSampling(FilterType::Box, 4),
            Self::Sbox8 => ResizeAlg::SuperSampling(FilterType::Box, 8),
            Self::Ibox => ResizeAlg::Interpolation(FilterType::Box),
            Self::Linear => ResizeAlg::Convolution(Bilinear),
            Self::Slinear4 => ResizeAlg::SuperSampling(Bilinear, 4),
            Self::Slinear8 => ResizeAlg::SuperSampling(Bilinear, 8),
            Self::Ilinear => ResizeAlg::Interpolation(Bilinear),
            Self::Hamming => ResizeAlg::Convolution(Hamming),
            Self::Shamming4 => ResizeAlg::SuperSampling(Hamming, 4),
            Self::Shamming8 => ResizeAlg::SuperSampling(Hamming, 8),
            Self::Ihamming => ResizeAlg::Interpolation(Hamming),
            Self::CatmullRom => ResizeAlg::Convolution(CatmullRom),
            Self::Scatmullrom4 => ResizeAlg::SuperSampling(CatmullRom, 4),
            Self::Scatmullrom8 => ResizeAlg::SuperSampling(CatmullRom, 8),
            Self::Icatmullrom => ResizeAlg::Interpolation(CatmullRom),
            Self::Mitchell => ResizeAlg::Convolution(Mitchell),
            Self::Smitchell4 => ResizeAlg::SuperSampling(Mitchell, 4),
            Self::Smitchell8 => ResizeAlg::SuperSampling(Mitchell, 8),
            Self::Imitchell => ResizeAlg::Interpolation(Mitchell),
            Self::Lanczos => ResizeAlg::Convolution(Lanczos3),
            Self::Slanczos4 => ResizeAlg::SuperSampling(Lanczos3, 4),
            Self::Slanczos8 => ResizeAlg::SuperSampling(Lanczos3, 8),
            Self::Ilanczos => ResizeAlg::Interpolation(Lanczos3),
            Self::Gauss => ResizeAlg::Convolution(Gaussian),
            Self::Sgauss4 => ResizeAlg::SuperSampling(Gaussian, 4),
            Self::Sgauss8 => ResizeAlg::SuperSampling(Gaussian, 8),
            Self::Igauss => ResizeAlg::Interpolation(Gaussian),
            Self::Dpid025 | Self::Dpid05 | Self::Dpid075 | Self::Dpid1 => return None,
        })
    }
}

pub fn resize(frame: &Frame, width: u32, height: u32, filter: ResizeFilter) -> Frame {
    let Some(algorithm) = filter.algorithm() else {
        return dpid_resize(frame, width, height, filter);
    };
    let options = ResizeOptions::new().resize_alg(algorithm);
    let mut resizer = Resizer::new();
    match frame.channels {
        1 => {
            let src = typed::<F32, 1>(frame, |p| F32::new(p[0]));
            let mut dst = TypedImage::new(width.max(1), height.max(1));
            if resizer.resize_typed(&src, &mut dst, &options).is_err() {
                return frame.clone();
            }
            frame_from::<F32, 1>(&dst, 1, |p| [p.0])
        }
        2 => {
            let src = typed::<F32x2, 2>(frame, |p| F32x2::new([p[0], p[1]]));
            let mut dst = TypedImage::new(width.max(1), height.max(1));
            if resizer.resize_typed(&src, &mut dst, &options).is_err() {
                return frame.clone();
            }
            frame_from::<F32x2, 2>(&dst, 2, |p| p.0)
        }
        4 => {
            let src = typed::<F32x4, 4>(frame, |p| F32x4::new([p[0], p[1], p[2], p[3]]));
            let mut dst = TypedImage::new(width.max(1), height.max(1));
            if resizer.resize_typed(&src, &mut dst, &options).is_err() {
                return frame.clone();
            }
            frame_from::<F32x4, 4>(&dst, 4, |p| p.0)
        }
        _ => {
            let src = typed::<F32x3, 3>(frame, |p| F32x3::new([p[0], p[1], p[2]]));
            let mut dst = TypedImage::new(width.max(1), height.max(1));
            if resizer.resize_typed(&src, &mut dst, &options).is_err() {
                return frame.clone();
            }
            frame_from::<F32x3, 3>(&dst, 3, |p| p.0)
        }
    }
}

fn typed<P: InnerPixel, const N: usize>(
    frame: &Frame,
    make: impl Fn(&[f32]) -> P,
) -> TypedImage<'static, P> {
    let pixels = frame
        .data
        .as_chunks::<N>()
        .0
        .iter()
        .map(|pixel| make(pixel))
        .collect::<Vec<_>>();
    TypedImage::from_pixels(frame.width, frame.height, pixels).expect("frame dimensions")
}

fn frame_from<P: InnerPixel, const N: usize>(
    image: &TypedImage<'_, P>,
    channels: u8,
    components: impl Fn(&P) -> [f32; N],
) -> Frame {
    let mut data = Vec::with_capacity(image.width() as usize * image.height() as usize * N);
    for pixel in image.pixels() {
        data.extend(components(pixel).into_iter().map(|v| v.clamp(0.0, 1.0)));
    }
    Frame::new(image.width(), image.height(), channels, data)
}

fn dpid_resize(frame: &Frame, width: u32, height: u32, filter: ResizeFilter) -> Frame {
    let lambda = match filter {
        ResizeFilter::Dpid025 => 0.25,
        ResizeFilter::Dpid05 => 0.5,
        ResizeFilter::Dpid075 => 0.75,
        ResizeFilter::Dpid1 => 1.0,
        _ => 1.0,
    };
    let mut out = vec![0.0; width as usize * height as usize * frame.channels as usize];
    let pw = frame.width as f32 / width as f32;
    let ph = frame.height as f32 / height as f32;
    for oy in 0..height {
        for ox in 0..width {
            let mut sums = vec![0.0f64; frame.channels as usize];
            // 3x3 smoothed patch means in output space.
            let mut means = vec![0.0f64; frame.channels as usize];
            let mut count = 0.0;
            for dy in -1i64..=1 {
                for dx in -1i64..=1 {
                    let nx = (ox as i64 + dx).clamp(0, width as i64 - 1) as u32;
                    let ny = (oy as i64 + dy).clamp(0, height as i64 - 1) as u32;
                    let weight = if dx == 0 && dy == 0 {
                        4.0f64
                    } else if dx == 0 || dy == 0 {
                        2.0
                    } else {
                        1.0
                    };
                    for (c, mean) in means.iter_mut().enumerate() {
                        *mean += weight * patch_mean(frame, nx, ny, pw, ph, c);
                    }
                    count += weight;
                }
            }
            for value in &mut means {
                *value /= count;
            }
            for c in 0..frame.channels as usize {
                let mut weight_sum = 0.0;
                let y0 = oy as f32 * ph;
                let y1 = (oy + 1) as f32 * ph;
                let x0 = ox as f32 * pw;
                let x1 = (ox + 1) as f32 * pw;
                let iy0 = y0.floor().max(0.0) as u32;
                let iy1 = y1.ceil().min(frame.height as f32) as u32;
                let ix0 = x0.floor().max(0.0) as u32;
                let ix1 = x1.ceil().min(frame.width as f32) as u32;
                for sy in iy0..iy1 {
                    let fy = (y1.min(sy as f32 + 1.0) - y0.max(sy as f32)).max(0.0);
                    for sx in ix0..ix1 {
                        let fx = (x1.min(sx as f32 + 1.0) - x0.max(sx as f32)).max(0.0);
                        let coverage = (fx * fy) as f64;
                        let value = f64::from(
                            frame.data[(sy as usize * frame.width as usize + sx as usize)
                                * frame.channels as usize
                                + c],
                        );
                        let dist = (value - means[c]).abs();
                        let weight = if lambda == 0.0 {
                            coverage
                        } else {
                            dist.powf(lambda) * coverage
                        };
                        sums[c] += value * weight;
                        weight_sum += weight;
                    }
                }
                let result = if weight_sum == 0.0 {
                    means[c]
                } else {
                    sums[c] / weight_sum
                };
                out[(oy as usize * width as usize + ox as usize) * frame.channels as usize + c] =
                    result as f32;
            }
        }
    }
    Frame::new(width, height, frame.channels, out)
}

fn patch_mean(frame: &Frame, ox: u32, oy: u32, pw: f32, ph: f32, c: usize) -> f64 {
    let x0 = ox as f32 * pw;
    let x1 = (ox + 1) as f32 * pw;
    let y0 = oy as f32 * ph;
    let y1 = (oy + 1) as f32 * ph;
    let ix0 = x0.floor().max(0.0) as u32;
    let ix1 = x1.ceil().min(frame.width as f32) as u32;
    let iy0 = y0.floor().max(0.0) as u32;
    let iy1 = y1.ceil().min(frame.height as f32) as u32;
    let mut sum = 0.0;
    let mut coverage_sum = 0.0;
    for sy in iy0..iy1 {
        let fy = (y1.min(sy as f32 + 1.0) - y0.max(sy as f32)).max(0.0);
        for sx in ix0..ix1 {
            let fx = (x1.min(sx as f32 + 1.0) - x0.max(sx as f32)).max(0.0);
            let coverage = (fx * fy) as f64;
            sum += f64::from(
                frame.data[(sy as usize * frame.width as usize + sx as usize)
                    * frame.channels as usize
                    + c],
            ) * coverage;
            coverage_sum += coverage;
        }
    }
    if coverage_sum == 0.0 {
        0.0
    } else {
        sum / coverage_sum
    }
}

pub fn level(
    frame: &mut Frame,
    low_input: f32,
    high_input: f32,
    low_output: f32,
    high_output: f32,
    gamma: f32,
) {
    let low = low_input / 255.0;
    let high = high_input / 255.0;
    let lo = low_output / 255.0;
    let hi = high_output / 255.0;
    let denom = if (high - low).abs() < f32::EPSILON {
        f32::EPSILON
    } else {
        high - low
    };
    for value in &mut frame.data {
        let mut result = ((*value - low) / denom * (hi - lo) + lo).clamp(0.0, 1.0);
        if gamma != 1.0 {
            result = result.powf(gamma);
        }
        *value = result;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CvtColorType {
    Rgb2Gray,
    Rgb2Gray709,
    Rgb2Gray2020,
    Gray2Rgb,
}

impl CvtColorType {
    pub fn from_wire(value: &str) -> Option<Self> {
        Some(match value {
            "RGB2Gray" => Self::Rgb2Gray,
            "RGB2Gray709" => Self::Rgb2Gray709,
            "RGB2Gray2020" => Self::Rgb2Gray2020,
            "Gray2RGB" => Self::Gray2Rgb,
            _ => return None,
        })
    }
    pub fn wire(self) -> &'static str {
        match self {
            Self::Rgb2Gray => "RGB2Gray",
            Self::Rgb2Gray709 => "RGB2Gray709",
            Self::Rgb2Gray2020 => "RGB2Gray2020",
            Self::Gray2Rgb => "Gray2RGB",
        }
    }
}

pub fn cvt_color(frame: &mut Frame, kind: CvtColorType) {
    match kind {
        CvtColorType::Gray2Rgb if frame.channels == 1 => {
            let mut data = Vec::with_capacity(frame.pixel_count() * 3);
            for value in &frame.data {
                data.extend([*value, *value, *value]);
            }
            frame.channels = 3;
            frame.data = data;
        }
        CvtColorType::Rgb2Gray | CvtColorType::Rgb2Gray709 | CvtColorType::Rgb2Gray2020
            if frame.channels == 3 =>
        {
            let (kr, kb) = match kind {
                CvtColorType::Rgb2Gray => (0.299, 0.114),
                CvtColorType::Rgb2Gray709 => (0.2126, 0.0722),
                CvtColorType::Rgb2Gray2020 => (0.2627, 0.0593),
                _ => unreachable!(),
            };
            // Match pepeline's F32 conversion: KG is derived and the three
            // lanes are evaluated as fused multiply-adds in R, G, B order.
            let kg = 1.0 - kr - kb;
            let mut data = Vec::with_capacity(frame.pixel_count());
            for pixel in frame.data.as_chunks::<3>().0 {
                data.push(pixel[0].mul_add(kr, pixel[1].mul_add(kg, pixel[2] * kb)));
            }
            frame.channels = 1;
            frame.data = data;
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_reference_filter_round_trips_and_resizes() {
        let filters = [
            ResizeFilter::Nearest,
            ResizeFilter::Box,
            ResizeFilter::Sbox4,
            ResizeFilter::Sbox8,
            ResizeFilter::Ibox,
            ResizeFilter::Linear,
            ResizeFilter::Slinear4,
            ResizeFilter::Slinear8,
            ResizeFilter::Ilinear,
            ResizeFilter::Hamming,
            ResizeFilter::Shamming4,
            ResizeFilter::Shamming8,
            ResizeFilter::Ihamming,
            ResizeFilter::CatmullRom,
            ResizeFilter::Scatmullrom4,
            ResizeFilter::Scatmullrom8,
            ResizeFilter::Icatmullrom,
            ResizeFilter::Mitchell,
            ResizeFilter::Smitchell4,
            ResizeFilter::Smitchell8,
            ResizeFilter::Imitchell,
            ResizeFilter::Lanczos,
            ResizeFilter::Slanczos4,
            ResizeFilter::Slanczos8,
            ResizeFilter::Ilanczos,
            ResizeFilter::Gauss,
            ResizeFilter::Sgauss4,
            ResizeFilter::Sgauss8,
            ResizeFilter::Igauss,
            ResizeFilter::Dpid025,
            ResizeFilter::Dpid05,
            ResizeFilter::Dpid075,
            ResizeFilter::Dpid1,
        ];
        let frame = Frame::new(8, 8, 1, (0..64).map(|value| value as f32 / 63.0).collect());
        for filter in filters {
            assert_eq!(ResizeFilter::from_wire(filter.wire()), Some(filter));
            let out = resize(&frame, 4, 16, filter);
            assert_eq!((out.width, out.height), (4, 16));
            assert!(out.data.iter().all(|value| value.is_finite()));
        }
    }

    #[test]
    fn rgb_to_gray_2020_matches_reference_fma_bits() {
        let mut frame = Frame::new(1, 1, 3, vec![0.2, 0.4, 0.6]);
        cvt_color(&mut frame, CvtColorType::Rgb2Gray2020);
        assert_eq!(frame.data[0].to_bits(), 0x3eb7_f8cb);
    }
}
