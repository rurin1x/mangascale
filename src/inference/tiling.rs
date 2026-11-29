//! Tiling and seam blending, matching the reference pipeline's tiler.
//!
//! The reference splits an axis into segments with a fixed 32 px overlap and
//! blends the leading overlap of every tile after the first with a half-sine
//! ramp over twice the overlap. Segment geometry and blend order are reproduced
//! here so results can be compared with the original runner.

/// Overlap in source pixels.
pub const OVERLAP: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Segment {
    pub start: u32,
    pub end: u32,
    pub start_padding: u32,
    pub end_padding: u32,
}

/// Split one axis into tile segments. `tile` must exceed twice the overlap.
pub fn split_into_segments(length: u32, tile: u32, overlap: u32) -> Vec<Segment> {
    assert!(tile > overlap * 2, "tile must exceed twice the overlap");
    if length <= tile {
        return vec![Segment {
            start: 0,
            end: length,
            start_padding: 0,
            end_padding: 0,
        }];
    }

    let mut result = vec![Segment {
        start: 0,
        end: tile - overlap,
        start_padding: 0,
        end_padding: overlap,
    }];

    while result.last().map(|segment| segment.end).unwrap_or(0) < length {
        let start = result.last().expect("at least one segment").end;
        let end = start + tile - overlap * 2;
        // Interior segments are always longer than the overlap because
        // `tile > 2 * overlap`; the final one runs to the image edge.
        if end + overlap >= length {
            result.push(Segment {
                start,
                end: length,
                start_padding: overlap,
                end_padding: 0,
            });
        } else {
            result.push(Segment {
                start,
                end,
                start_padding: overlap,
                end_padding: overlap,
            });
        }
    }
    result
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    X,
    Y,
}

/// Mixing weights for a blend of `size` samples, half-sine shaped.
pub fn blend_weights(size: u32) -> Vec<f32> {
    assert!(size > 1);
    (0..size)
        .map(|index| {
            let t = index as f32 / (size - 1) as f32;
            let u = (t * 2.0 - 0.5).clamp(0.0, 1.0);
            ((u * std::f32::consts::PI - std::f32::consts::FRAC_PI_2).sin() + 1.0) * 0.5
        })
        .collect()
}

/// Accumulates tiles of a fixed output size, blending overlaps.
pub struct TileBlender {
    width: u32,
    height: u32,
    channels: u32,
    axis: Axis,
    data: Vec<f32>,
    offset: u32,
}

impl TileBlender {
    pub fn new(width: u32, height: u32, channels: u32, axis: Axis) -> Self {
        Self {
            width,
            height,
            channels,
            axis,
            data: vec![0.0; (width as usize) * (height as usize) * (channels as usize)],
            offset: 0,
        }
    }

    #[inline]
    fn pixel(&self, x: u32, y: u32) -> usize {
        ((y as usize) * (self.width as usize) + (x as usize)) * (self.channels as usize)
    }

    /// Add one tile of `tile_w` x `tile_h` pixels whose crop starts `start`
    /// pixels before the already written part and ends `end` pixels before the
    /// next crop starts. Tile values are interleaved floats.
    pub fn add_tile(&mut self, tile: &[f32], tile_w: u32, tile_h: u32, start: u32, end: u32) {
        let channels = self.channels as usize;
        assert_eq!(tile.len(), (tile_w as usize) * (tile_h as usize) * channels);
        match self.axis {
            Axis::X => assert_eq!(tile_h, self.height),
            Axis::Y => assert_eq!(tile_w, self.width),
        }
        let extent = match self.axis {
            Axis::X => tile_w,
            Axis::Y => tile_h,
        };
        assert!(extent > start + end, "tile must be longer than its overlap");
        assert!(self.offset < self.canvas_extent(), "all tiles filled");
        assert!(
            self.offset == 0 || start > 0,
            "overlap required after the first tile"
        );

        let source_pixel = |x: u32, y: u32| -> usize {
            ((y as usize) * (tile_w as usize) + (x as usize)) * channels
        };

        // Copy the non-overlapping middle: destination
        // [offset + start, offset + extent - start), source
        // [2 * start, extent).
        let copy_len = extent - 2 * start;
        match self.axis {
            Axis::X => {
                for row in 0..self.height {
                    for column in 0..copy_len {
                        let source_x = 2 * start + column;
                        let target = self.pixel(self.offset + start + column, row);
                        let source = source_pixel(source_x, row);
                        self.data[target..target + channels]
                            .copy_from_slice(&tile[source..source + channels]);
                    }
                }
            }
            Axis::Y => {
                for row in 0..copy_len {
                    let source_y = 2 * start + row;
                    let target = self.pixel(0, self.offset + start + row);
                    let source = source_pixel(0, source_y);
                    let length = (self.width as usize) * channels;
                    self.data[target..target + length]
                        .copy_from_slice(&tile[source..source + length]);
                }
            }
        }

        // Blend the leading overlap into what is already there.
        if start > 0 {
            let weights = blend_weights(start * 2);
            for (index, weight) in weights.iter().enumerate() {
                let index = index as u32;
                match self.axis {
                    Axis::X => {
                        for row in 0..self.height {
                            let target = self.pixel(self.offset - start + index, row);
                            let source = source_pixel(index, row);
                            for channel in 0..channels {
                                self.data[target + channel] = self.data[target + channel]
                                    * (1.0 - weight)
                                    + tile[source + channel] * weight;
                            }
                        }
                    }
                    Axis::Y => {
                        let target = self.pixel(0, self.offset - start + index);
                        let source = source_pixel(0, index);
                        let length = (self.width as usize) * channels;
                        for offset in 0..length {
                            self.data[target + offset] = self.data[target + offset]
                                * (1.0 - weight)
                                + tile[source + offset] * weight;
                        }
                    }
                }
            }
        }

        self.offset += extent - start - end;
    }

    pub fn canvas_extent(&self) -> u32 {
        match self.axis {
            Axis::X => self.width,
            Axis::Y => self.height,
        }
    }

    pub fn into_data(self) -> Vec<f32> {
        assert_eq!(
            self.offset,
            match self.axis {
                Axis::X => self.width,
                Axis::Y => self.height,
            },
            "blender did not cover the whole axis"
        );
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_match_the_reference_split() {
        let cases = [
            (100, 128, vec![(0, 100, 0, 0)]),
            (320, 256, vec![(0, 224, 0, 32), (224, 320, 32, 0)]),
            (224, 256, vec![(0, 224, 0, 0)]),
            (
                512,
                256,
                vec![(0, 224, 0, 32), (224, 416, 32, 32), (416, 512, 32, 0)],
            ),
            (
                1000,
                256,
                vec![
                    (0, 224, 0, 32),
                    (224, 416, 32, 32),
                    (416, 608, 32, 32),
                    (608, 800, 32, 32),
                    (800, 1000, 32, 0),
                ],
            ),
        ];
        for (length, tile, expected) in cases {
            let actual: Vec<_> = split_into_segments(length, tile, OVERLAP)
                .into_iter()
                .map(|segment| {
                    (
                        segment.start,
                        segment.end,
                        segment.start_padding,
                        segment.end_padding,
                    )
                })
                .collect();
            assert_eq!(actual, expected, "length {length}, tile {tile}");
        }
    }

    #[test]
    fn uniform_tiles_blend_without_seams() {
        let mut blender = TileBlender::new(100, 1, 1, Axis::X);
        let tile_a = vec![0.4f32; 96];
        let tile_b = vec![0.4f32; 68];
        blender.add_tile(&tile_a, 96, 1, 0, 32);
        blender.add_tile(&tile_b, 68, 1, 32, 0);
        let data = blender.into_data();
        assert!(data.iter().all(|value| (value - 0.4).abs() < 1e-6));
    }

    #[test]
    fn blend_covers_the_whole_axis() {
        // 100 px wide, first tile 96 (0..96), second crop 32..100.
        let mut blender = TileBlender::new(100, 1, 3, Axis::X);
        let first: Vec<f32> = (0..96 * 3).map(|index| index as f32).collect();
        let second: Vec<f32> = (0..68 * 3).map(|index| index as f32).collect();
        blender.add_tile(&first, 96, 1, 0, 32);
        blender.add_tile(&second, 68, 1, 32, 0);
        let data = blender.into_data();
        assert_eq!(data.len(), 100 * 3);
        // Column 99 comes from the second tile's column 67.
        assert_eq!(&data[99 * 3..], &[201.0, 202.0, 203.0]);
        // Column 0 is the untouched start of the first tile.
        assert_eq!(&data[0..3], &[0.0, 1.0, 2.0]);
    }

    #[test]
    fn blend_uses_the_half_sine_ramp() {
        let mut blender = TileBlender::new(100, 1, 1, Axis::X);
        let first = vec![0.0f32; 96];
        let second = vec![1.0f32; 68];
        blender.add_tile(&first, 96, 1, 0, 32);
        blender.add_tile(&second, 68, 1, 32, 0);
        let data = blender.into_data();
        let weights = blend_weights(64);
        for (index, weight) in weights.iter().enumerate() {
            assert!(
                (data[32 + index] - weight).abs() < 1e-6,
                "column {} is {}, expected {weight}",
                32 + index,
                data[32 + index]
            );
        }
        assert_eq!(data[96], 1.0);
    }

    #[test]
    fn a_short_final_tile_covers_the_last_pixel() {
        let segments = split_into_segments(257, 128, OVERLAP);
        let mut blender = TileBlender::new(257, 1, 1, Axis::X);
        for segment in &segments {
            let start = segment.start - segment.start_padding;
            let end = segment.end + segment.end_padding;
            let tile = vec![0.5f32; (end - start) as usize];
            blender.add_tile(
                &tile,
                end - start,
                1,
                segment.start_padding,
                segment.end_padding,
            );
        }
        let data = blender.into_data();
        assert!(data.iter().all(|value| (value - 0.5).abs() < 1e-6));
    }

    #[test]
    fn vertical_blending_matches_horizontal_shape() {
        let mut blender = TileBlender::new(2, 100, 1, Axis::Y);
        let first: Vec<f32> = (0..96 * 2).map(|index| index as f32).collect();
        let second: Vec<f32> = (0..68 * 2).map(|index| index as f32).collect();
        blender.add_tile(&first, 2, 96, 0, 32);
        blender.add_tile(&second, 2, 68, 32, 0);
        let data = blender.into_data();
        assert_eq!(data.len(), 200);
        assert_eq!(&data[198..], &[134.0, 135.0]);
    }
}
