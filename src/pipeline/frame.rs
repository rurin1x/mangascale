//! Float working frame for the editor pipeline.
//!
//! The reference runner keeps images as interleaved `f32` from decode through
//! every processing node and only quantizes in the writer. The native pipeline
//! follows the same rule so levels, resize and colour conversion do not lose
//! precision between nodes.

use image::{DynamicImage, GrayImage, ImageBuffer, Luma, Rgb, RgbImage, Rgba, RgbaImage};

use super::RunError;

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    /// Interleaved components in 0..1 (nodes may briefly exceed the range).
    pub data: Vec<f32>,
}

impl Frame {
    pub fn new(width: u32, height: u32, channels: u8, data: Vec<f32>) -> Self {
        debug_assert_eq!(
            data.len(),
            width as usize * height as usize * channels as usize
        );
        Self {
            width,
            height,
            channels,
            data,
        }
    }

    pub fn from_rgb8(image: &RgbImage) -> Self {
        let mut data = Vec::with_capacity(image.as_raw().len());
        data.extend(image.as_raw().iter().map(|value| f32::from(*value) / 255.0));
        Self::new(image.width(), image.height(), 3, data)
    }

    pub fn from_luma8(image: &GrayImage) -> Self {
        let data = image
            .as_raw()
            .iter()
            .map(|value| f32::from(*value) / 255.0)
            .collect();
        Self::new(image.width(), image.height(), 1, data)
    }

    pub fn from_rgba8(image: &RgbaImage) -> Self {
        let data = image
            .as_raw()
            .iter()
            .map(|value| f32::from(*value) / 255.0)
            .collect();
        Self::new(image.width(), image.height(), 4, data)
    }

    pub fn from_dynamic(image: &DynamicImage, mode: &str) -> Self {
        match mode {
            "gray" => Self::from_luma8(&image.to_luma8()),
            "dynamic" => match image {
                DynamicImage::ImageLuma8(image) => Self::from_luma8(image),
                DynamicImage::ImageLumaA8(image) => {
                    let data = image
                        .as_raw()
                        .iter()
                        .map(|value| f32::from(*value) / 255.0)
                        .collect();
                    Self::new(image.width(), image.height(), 2, data)
                }
                DynamicImage::ImageRgba8(image) => Self::from_rgba8(image),
                _ => Self::from_rgb8(&image.to_rgb8()),
            },
            _ => Self::from_rgb8(&image.to_rgb8()),
        }
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }

    pub fn component(&self, index: usize, channel: usize) -> f32 {
        self.data[index * self.channels as usize + channel]
    }

    pub fn set_component(&mut self, index: usize, channel: usize, value: f32) {
        self.data[index * self.channels as usize + channel] = value;
    }

    pub fn to_rgb8(&self) -> RgbImage {
        let mut out = RgbImage::new(self.width, self.height);
        for (index, pixel) in out.pixels_mut().enumerate() {
            *pixel = Rgb(self.rgb_at(index));
        }
        out
    }

    pub fn rgb_at(&self, index: usize) -> [u8; 3] {
        match self.channels {
            1 => {
                let value = quantize(self.data[index]);
                [value, value, value]
            }
            2 => {
                let value = quantize(self.data[index * 2]);
                [value, value, value]
            }
            3 => {
                let base = index * 3;
                [
                    quantize(self.data[base]),
                    quantize(self.data[base + 1]),
                    quantize(self.data[base + 2]),
                ]
            }
            4 => {
                let base = index * 4;
                [
                    quantize(self.data[base]),
                    quantize(self.data[base + 1]),
                    quantize(self.data[base + 2]),
                ]
            }
            _ => [0, 0, 0],
        }
    }

    pub fn to_dynamic(&self) -> DynamicImage {
        match self.channels {
            1 | 2 => DynamicImage::ImageLuma8(self.to_luma8()),
            4 => DynamicImage::ImageRgba8(self.to_rgba8()),
            _ => DynamicImage::ImageRgb8(self.to_rgb8()),
        }
    }

    pub fn to_luma8(&self) -> GrayImage {
        let mut out = GrayImage::new(self.width, self.height);
        for (index, pixel) in out.pixels_mut().enumerate() {
            let value = match self.channels {
                1 => self.data[index],
                2 => self.data[index * 2],
                _ => {
                    let [r, g, b] = self.rgb_at(index);
                    (0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b))
                        .round()
                        .clamp(0.0, 255.0)
                }
            };
            *pixel = Luma([if self.channels <= 2 {
                quantize(value)
            } else {
                value as u8
            }]);
        }
        out
    }

    pub fn to_rgba8(&self) -> RgbaImage {
        let mut out = RgbaImage::new(self.width, self.height);
        for (index, pixel) in out.pixels_mut().enumerate() {
            let [r, g, b] = self.rgb_at(index);
            let alpha = match self.channels {
                2 => quantize(self.data[index * 2 + 1]),
                4 => quantize(self.data[index * 4 + 3]),
                _ => 255,
            };
            *pixel = Rgba([r, g, b, alpha]);
        }
        out
    }

    pub fn save(
        &self,
        path: &std::path::Path,
        format: super::OutputFormat,
    ) -> Result<(), RunError> {
        let dynamic = self.to_dynamic();
        let mut target = path.to_path_buf();
        if target.extension().is_none() {
            target.set_extension(match format {
                super::OutputFormat::Png => "png",
                super::OutputFormat::Jpeg => "jpeg",
            });
        }
        dynamic.save(&target).map_err(|error| RunError::Encode {
            path: target,
            detail: error.to_string(),
        })
    }

    pub fn convert_channels(&self, channels: u8) -> Self {
        if channels == self.channels {
            return self.clone();
        }
        let mut data = Vec::with_capacity(self.pixel_count() * channels as usize);
        for index in 0..self.pixel_count() {
            let rgb = self.rgb_at(index);
            match channels {
                1 => data.push(
                    (0.2126 * f32::from(rgb[0])
                        + 0.7152 * f32::from(rgb[1])
                        + 0.0722 * f32::from(rgb[2]))
                        / 255.0,
                ),
                3 => {
                    data.push(f32::from(rgb[0]) / 255.0);
                    data.push(f32::from(rgb[1]) / 255.0);
                    data.push(f32::from(rgb[2]) / 255.0);
                }
                4 => {
                    data.push(f32::from(rgb[0]) / 255.0);
                    data.push(f32::from(rgb[1]) / 255.0);
                    data.push(f32::from(rgb[2]) / 255.0);
                    data.push(1.0);
                }
                _ => {}
            }
        }
        Self::new(self.width, self.height, channels, data)
    }
}

fn quantize(value: f32) -> u8 {
    (value * 255.0).clamp(0.0, 255.0) as u8
}

pub fn image_buffer_from_frame(frame: &Frame) -> DynamicImage {
    frame.to_dynamic()
}

pub fn _assert_image_types(_: &ImageBuffer<Luma<u8>, Vec<u8>>) {}
