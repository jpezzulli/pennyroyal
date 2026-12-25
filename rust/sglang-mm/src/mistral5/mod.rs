//! Native Tekken v15 image processing. One structural image token in the
//! submitted prompt becomes a rectangular grid with a terminator on every row.

mod pixels;

use std::sync::Arc;

use crate::common::token_layout;
use crate::driver::Output;
use crate::pipeline::{
    DecodedMedia, Geometry, ImageDevice, MistralImage, MmFamilyProcessor, PositionOutput,
    ProcessedItem, Segment, Tensor, TensorData, TokenLayout, TokenPattern,
};

#[derive(Clone, Copy, Debug, serde::Deserialize)]
pub struct Mistral5Spec {
    pub image_token_id: i32,
    pub image_break_token_id: i32,
    pub image_end_token_id: i32,
    pub patch_size: usize,
    pub merge_size: usize,
    pub max_image_size: usize,
}

pub struct Mistral5Processor {
    spec: Mistral5Spec,
    stride: usize,
    device: Option<Arc<dyn ImageDevice>>,
}

impl Mistral5Processor {
    pub fn new(spec: Mistral5Spec) -> Result<Self, String> {
        Self::new_inner(spec, None)
    }

    pub(crate) fn new_with_device(
        spec: Mistral5Spec,
        device: Arc<dyn ImageDevice>,
    ) -> Result<Self, String> {
        Self::new_inner(spec, Some(device))
    }

    fn new_inner(spec: Mistral5Spec, device: Option<Arc<dyn ImageDevice>>) -> Result<Self, String> {
        let stride = spec
            .patch_size
            .checked_mul(spec.merge_size)
            .filter(|&n| n > 0)
            .ok_or("mistral5: invalid patch or merge size")?;
        let side = spec
            .max_image_size
            .div_ceil(stride)
            .checked_mul(stride)
            .filter(|&n| n > 0 && u32::try_from(n).is_ok())
            .ok_or("mistral5: invalid image size")?;
        side.checked_mul(side)
            .and_then(|n| n.checked_mul(3 * size_of::<f32>()))
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or("mistral5: invalid pixel buffer size")?;
        let ids = [
            spec.image_token_id,
            spec.image_break_token_id,
            spec.image_end_token_id,
        ];
        if ids
            .iter()
            .enumerate()
            .any(|(i, id)| *id < 0 || ids[..i].contains(id))
        {
            return Err("mistral5: invalid image marker IDs".into());
        }
        Ok(Self {
            spec,
            stride,
            device,
        })
    }

    /// Match mistral-common ImageEncoder._image_to_num_tokens. Scaling only
    /// determines the grid. The original pixels are resized once to that grid.
    fn grid(&self, height: usize, width: usize) -> (usize, usize) {
        let ratio = height.max(width) as f64 / self.spec.max_image_size as f64;
        let extent = |n: usize| {
            let n = if ratio > 1.0 {
                ((n as f64 / ratio).round_ties_even() as usize).max(1)
            } else {
                n
            };
            n.div_ceil(self.stride)
        };
        (extent(height), extent(width))
    }

    fn grid_for_rgb(
        &self,
        rgb: &[u8],
        height: usize,
        width: usize,
    ) -> Result<(usize, usize, usize, usize), String> {
        if height == 0
            || width == 0
            || height.checked_mul(width).and_then(|n| n.checked_mul(3)) != Some(rgb.len())
        {
            return Err("mistral5: invalid RGB image dimensions".into());
        }
        let (rows, cols) = self.grid(height, width);
        let out_h = rows
            .checked_mul(self.stride)
            .ok_or("mistral5: output height overflow")?;
        let out_w = cols
            .checked_mul(self.stride)
            .ok_or("mistral5: output width overflow")?;
        out_h
            .checked_mul(out_w)
            .and_then(|area| area.checked_mul(3))
            .ok_or("mistral5: output pixel buffer overflow")?;
        Ok((rows, cols, out_h, out_w))
    }

    fn processed(
        &self,
        pixels: Vec<f32>,
        height: usize,
        width: usize,
        rows: usize,
        cols: usize,
    ) -> Result<ProcessedItem, String> {
        let out_h = rows
            .checked_mul(self.stride)
            .ok_or("mistral5: output height overflow")?;
        let out_w = cols
            .checked_mul(self.stride)
            .ok_or("mistral5: output width overflow")?;
        let expected = out_h
            .checked_mul(out_w)
            .and_then(|area| area.checked_mul(3))
            .ok_or("mistral5: output pixel buffer overflow")?;
        u32::try_from(rows).map_err(|_| "mistral5: output rows do not fit u32")?;
        u32::try_from(cols).map_err(|_| "mistral5: output columns do not fit u32")?;
        if pixels.len() != expected {
            return Err("mistral5: device pixel buffer has unexpected length".into());
        }
        Ok(ProcessedItem {
            feature: Tensor {
                shape: vec![3, out_h, out_w],
                data: TensorData::F32(pixels),
            },
            aux: vec![(
                "image_sizes".into(),
                Tensor {
                    shape: vec![1, 2],
                    data: TensorData::I64(vec![height as i64, width as i64]),
                },
            )],
            geometry: Geometry::Grid([1, rows as u32, cols as u32]),
        })
    }

    fn process_rgb(
        &self,
        rgb: &[u8],
        height: usize,
        width: usize,
        use_device: bool,
    ) -> Result<ProcessedItem, String> {
        let (rows, cols, out_h, out_w) = self.grid_for_rgb(rgb, height, width)?;
        if use_device {
            if let Some(device) = self.device.as_deref() {
                let horizontal = pixels::axis_samples(width, out_w);
                let vertical = pixels::axis_samples(height, out_h);
                let image = MistralImage {
                    rgb,
                    height,
                    width,
                    horizontal: &horizontal,
                    vertical: &vertical,
                    mean: pixels::MEAN,
                    std: pixels::STD,
                };
                let pixel_values = device.mistral(image)?;
                return self.processed(pixel_values, height, width, rows, cols);
            }
        }
        let pixels = pixels::transform(rgb, height, width, out_h, out_w);
        self.processed(pixels, height, width, rows, cols)
    }
}

impl MmFamilyProcessor for Mistral5Processor {
    fn decode_image(&self, bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
        pixels::decode_rgb(bytes)
    }

    fn image_digest(&self, bytes: &[u8]) -> [u8; 32] {
        if self.device.is_some() {
            crate::pipeline::cuda_image_digest(bytes)
        } else {
            crate::common::content_digest(bytes)
        }
    }

    fn process_image(&self, bytes: &[u8]) -> Result<ProcessedItem, String> {
        // Mistral5's decoder is deliberately not replaced by the generic image
        // decoder, including its alpha and sixteen-bit PNG conventions.
        let (rgb, height, width) = self.decode_image(bytes)?;
        self.process_rgb(&rgb, height, width, true)
    }

    fn process_video_frame(
        &self,
        rgb: &[u8],
        height: usize,
        width: usize,
        frame_count: usize,
        video_limits: Option<(usize, usize)>,
    ) -> Result<ProcessedItem, String> {
        if frame_count < 2 || frame_count % 2 != 0 {
            return Err("mistral5: video frame_count must be a positive even length".into());
        }
        let _ = video_limits;
        self.process_rgb(rgb, height, width, true)
    }

    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem, String> {
        let DecodedMedia::Image { rgb, height, width } = media;
        self.process_rgb(rgb, *height, *width, false)
    }

    fn layout(
        &self,
        input_ids: &[i32],
        items: &[Geometry],
        image_slots: Option<&[bool]>,
    ) -> Result<TokenLayout, String> {
        let id = self.spec.image_token_id;
        let mut layout =
            token_layout::layout_by_placeholder(input_ids, id, &vec![1; items.len()], image_slots)?;
        for segment in &mut layout.segments {
            let Segment::Media { item, pattern } = segment else {
                continue;
            };
            let Geometry::Grid([_, rows, cols]) = items[*item];
            let mut tokens = Vec::new();
            for r in 0..rows {
                tokens.extend(std::iter::repeat_n(id, cols as usize));
                tokens.push(if r + 1 == rows {
                    self.spec.image_end_token_id
                } else {
                    self.spec.image_break_token_id
                });
            }
            *pattern = TokenPattern::Explicit(tokens);
        }
        Ok(layout)
    }
}

/// One CHW buffer per image, concatenated without padding to a common size.
pub struct Mistral5Drain {
    pub input_ids: Vec<i32>,
    pub features: Vec<f32>,
    pub shapes: Vec<[u32; 3]>,
    pub hashes: Vec<u64>,
    pub image_sizes: Vec<(u32, u32)>,
    pub row_offsets: Vec<Vec<(u32, u32)>>,
}

/// The generic layout gives each image a complete range. Project it to
/// inclusive *pixel-token* rows before the scheduler pads it. Break/end IDs
/// keep their ordinary token embeddings, including across adjacent images.
pub fn pack_drain(spec: Mistral5Spec, output: Output) -> Result<Mistral5Drain, String> {
    if !matches!(output.positions, PositionOutput::Rope1D)
        || output.items.len() != output.offsets.len()
    {
        return Err("mistral5: inconsistent image positions".into());
    }
    let processor = Mistral5Processor::new(spec)?;
    let mut drain = Mistral5Drain {
        input_ids: output.input_ids,
        features: Vec::new(),
        shapes: Vec::new(),
        hashes: Vec::new(),
        image_sizes: Vec::new(),
        row_offsets: Vec::new(),
    };
    for (item, (start, end)) in output.items.into_iter().zip(output.offsets) {
        let (h, w) = item
            .aux
            .iter()
            .find_map(|(name, t)| match (&t.data, name.as_str()) {
                (TensorData::I64(v), "image_sizes") if v.len() == 2 => {
                    Some((v[0] as u32, v[1] as u32))
                }
                _ => None,
            })
            .ok_or("mistral5: missing original dimensions")?;
        let (rows, cols) = processor.grid(h as usize, w as usize);
        let (height, width) = (rows * processor.stride, cols * processor.stride);
        let TensorData::F32(pixels) = item.feature.data else {
            return Err("mistral5: expected float32 pixels".into());
        };
        if item.feature.shape != [3, height, width] || pixels.len() != 3 * height * width {
            return Err("mistral5: unexpected pixel shape".into());
        }
        let span = drain
            .input_ids
            .get(start as usize..=end as usize)
            .filter(|s| s.len() == rows * (cols + 1))
            .ok_or("mistral5: invalid image range")?;
        let mut offsets = Vec::with_capacity(rows);
        for (index, row) in span.chunks_exact(cols + 1).enumerate() {
            let separator = if index + 1 == rows {
                spec.image_end_token_id
            } else {
                spec.image_break_token_id
            };
            if row[cols] != separator || row[..cols].iter().any(|&id| id != spec.image_token_id) {
                return Err("mistral5: invalid image token grid".into());
            }
            let first = start + (index * (cols + 1)) as u32;
            offsets.push((first, first + cols as u32 - 1));
        }
        drain.row_offsets.push(offsets);
        drain.image_sizes.push((h, w));
        drain.shapes.push([3, height as u32, width as u32]);
        drain.hashes.push(item.hash);
        if drain.features.is_empty() {
            drain.features = pixels;
        } else {
            drain.features.extend(pixels);
        }
    }
    Ok(drain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{self, ImageSource, MmInput};
    use crate::registry::{PipelineSpec, build_pipeline};

    const SPEC: Mistral5Spec = Mistral5Spec {
        image_token_id: 10,
        image_break_token_id: 12,
        image_end_token_id: 13,
        patch_size: 14,
        merge_size: 2,
        max_image_size: 1540,
    };

    fn png(w: u32, h: u32, rgba: [u8; 4]) -> ImageSource {
        let img = image::RgbaImage::from_pixel(w, h, image::Rgba(rgba));
        let mut buf = std::io::Cursor::new(Vec::new());
        img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
        ImageSource::Bytes(buf.into_inner())
    }

    fn process(ids: &[i32], images: Vec<ImageSource>) -> Result<Output, String> {
        let pipeline = build_pipeline(PipelineSpec::Mistral5(SPEC))?;
        driver::process(
            pipeline.as_ref(),
            MmInput {
                text: None,
                input_ids: Some(ids.into()),
                images,
            },
            |_| panic!("native IDs must never be re-tokenized"),
        )
    }

    #[test]
    fn mixed_sizes_preserve_row_breaks_order_and_original_sizes() {
        let red = png(56, 56, [255, 0, 0, 255]);
        let blue = png(57, 20, [0, 0, 255, 255]);
        let output = process(&[1, 3, 101, 10, 102, 10, 4], vec![red, blue]).unwrap();
        let drain = pack_drain(SPEC, output).unwrap();
        assert_eq!(
            drain.input_ids,
            [1, 3, 101, 10, 10, 12, 10, 10, 13, 102, 10, 10, 10, 13, 4]
        );
        assert_eq!(drain.row_offsets, [vec![(3, 4), (6, 7)], vec![(10, 12)]]);
        assert_eq!(drain.shapes, [[3, 56, 56], [3, 28, 84]]);
        assert_eq!(drain.image_sizes, [(56, 56), (20, 57)]);
        assert_ne!(drain.hashes[0], drain.hashes[1]);
        let offset = 3 * 56 * 56;
        assert_eq!(drain.features.len(), offset + 3 * 28 * 84);
        assert!(drain.features[0] > 1. && drain.features[2 * 56 * 56] < 0.);
        assert!(drain.features[offset] < 0. && drain.features[offset + 2 * 28 * 84] > 1.);
    }

    #[test]
    fn sixteen_bit_pngs_follow_native_rgb_conversion() {
        use image::{DynamicImage, ImageBuffer, ImageFormat, Luma, LumaA, Rgb, Rgba};
        for (image, expected) in [
            (
                DynamicImage::ImageRgb16(ImageBuffer::from_pixel(
                    1,
                    1,
                    Rgb([0x80ff, 0x4001, 0x1000]),
                )),
                [128, 64, 16],
            ),
            (
                DynamicImage::ImageRgba16(ImageBuffer::from_pixel(
                    1,
                    1,
                    Rgba([65535, 0, 0, 0x8080]),
                )),
                [255, 127, 127],
            ),
            (
                DynamicImage::ImageLuma16(ImageBuffer::from_pixel(1, 1, Luma([256]))),
                [255; 3],
            ),
            (
                DynamicImage::ImageLuma16(ImageBuffer::from_pixel(1, 1, Luma([53]))),
                [53; 3],
            ),
            (
                DynamicImage::ImageLumaA16(ImageBuffer::from_pixel(1, 1, LumaA([53, 0x804f]))),
                [127; 3],
            ),
        ] {
            let mut buf = std::io::Cursor::new(Vec::new());
            image.write_to(&mut buf, ImageFormat::Png).unwrap();
            let data = buf.into_inner();
            assert!(crate::common::decode_rgb(&data).is_err());
            let actual = pack_drain(
                SPEC,
                process(&[10], vec![ImageSource::Bytes(data)]).unwrap(),
            )
            .unwrap();
            let [r, g, b] = expected;
            let reference = pack_drain(
                SPEC,
                process(&[10], vec![png(1, 1, [r, g, b, 255])]).unwrap(),
            )
            .unwrap();
            assert!(actual.features == reference.features, "{:?}", image.color());
        }
    }

    #[test]
    fn jpeg_matches_mistral_common_rgb_bytes() {
        // Hash the full RGB output from mistral-common 1.13.0 / Pillow 12.3.0.
        // The 28x28 case is Pillow's default JPEG of (9x, 9y, (11x+5y)%256).
        // Its 4:2:0 chroma reconstruction differs from the common decoder.
        for (jpeg, w, h, expected) in [
            (
                include_bytes!("../../tests/fixtures/mistral5/gradient.jpg").as_slice(),
                28,
                28,
                "82ad669594ff02d75e9becd019545895c7849e907ddebe13ce53a741ee0cfc23",
            ),
            (
                include_bytes!("../../tests/fixtures/mistral5/progressive.jpg").as_slice(),
                31,
                29,
                "bad0620a7855decc67412af37691940b5fd1f575918e86d8bd3d3ca79a759969",
            ),
            (
                include_bytes!("../../tests/fixtures/mistral5/gray.jpg").as_slice(),
                31,
                29,
                "d676b23f977e784d00243a2f20fa9d832de3b65f2cf5136040b71a3244d9f6e6",
            ),
            (
                include_bytes!("../../tests/fixtures/mistral5/cmyk.jpg").as_slice(),
                9,
                7,
                "f8d3f0db6c420e133f6565a07f08969494da090bc18875a92891a36f2b411b95",
            ),
        ] {
            let (rgb, height, width) = Mistral5Processor::new(SPEC)
                .unwrap()
                .decode_image(jpeg)
                .unwrap();
            assert_eq!((width, height), (w, h));
            assert_eq!(blake3::hash(&rgb).to_hex().as_str(), expected);
        }
    }

    #[test]
    fn jpeg_reaches_native_worker_without_changing_common_decode() {
        let jpeg = include_bytes!("../../tests/fixtures/mistral5/gradient.jpg");
        let output = process(&[10], vec![ImageSource::Bytes(jpeg.to_vec())]).unwrap();
        let drain = pack_drain(SPEC, output).unwrap();
        assert_eq!(drain.shapes, [[3, 28, 28]]);
        let pixel = 5 * 28 + 27;
        let blue = drain.features[2 * 28 * 28 + pixel];
        assert!((blue - (36.0 / 255.0 - 0.40821073) / 0.27577711).abs() < 1e-6);
        let (common, _, _) = crate::common::decode_rgb(jpeg).unwrap();
        assert_eq!(common[pixel * 3 + 2], 49);
    }

    #[test]
    fn jpeg_ignores_an_incomplete_color_profile_but_not_incomplete_pixels() {
        let jpeg = include_bytes!("../../tests/fixtures/mistral5/gradient.jpg");
        // One of two ICC APP2 chunks. This cannot change raw RGB conversion.
        let mut partial = jpeg[..2].to_vec();
        let marker = b"ICC_PROFILE\0\x01\x02metadata";
        partial.extend_from_slice(&[0xff, 0xe2]);
        partial.extend_from_slice(&((marker.len() + 2) as u16).to_be_bytes());
        partial.extend_from_slice(marker);
        partial.extend_from_slice(&jpeg[2..]);
        assert_eq!(
            pixels::decode_rgb(&partial).unwrap(),
            pixels::decode_rgb(jpeg).unwrap()
        );
        assert!(pixels::decode_rgb(&partial[..partial.len() - 30]).is_err());
    }

    #[test]
    fn jpeg_rejects_truncation_and_oversized_frame_before_pixel_allocation() {
        let jpeg = include_bytes!("../../tests/fixtures/mistral5/gradient.jpg");
        assert!(pixels::decode_rgb(&jpeg[..16]).is_err());
        assert!(pixels::decode_rgb(&jpeg[..jpeg.len() / 2]).is_err());
        let mut oversized = jpeg.to_vec();
        let sof = oversized
            .windows(2)
            .position(|v| v == [0xff, 0xc0])
            .unwrap();
        // 20,000 x 20,000 RGB exceeds the existing image crate allocation limit.
        oversized[sof + 5..sof + 9].copy_from_slice(&[0x4e, 0x20, 0x4e, 0x20]);
        assert!(
            pixels::decode_rgb(&oversized)
                .unwrap_err()
                .contains("JPEG allocation limit")
        );
    }

    #[test]
    fn grayscale16_png_uses_pillow_key() {
        use base64::{Engine, engine::general_purpose::STANDARD};

        // mistral-common 1.13.0 / Pillow 12.3.0 composites these I;16
        // images on white. The second key doesn't occur in the source pixels.
        for (encoded, expected) in [
            // Samples [0, 53, 256], transparency key 256.
            (
                concat!(
                    "iVBORw0KGgoAAAANSUhEUgAAAAMAAAABEAAAAABuG5crAAAAAnRSTlMBAG+I/HkA",
                    "AAAPSURBVHicY2BgYDBlZAAAAKgAN4RChtwAAAAASUVORK5CYII="
                ),
                &[255, 53, 255][..],
            ),
            // Samples [0, 53, 255, 256, 65535], transparency key 309.
            (
                concat!(
                    "iVBORw0KGgoAAAANSUhEUgAAAAUAAAABEAAAAABjBedsAAAAAnRSTlMBNTk7OFoA",
                    "AAATSURBVHicY2BgYDBl+M/I8P8/AAl6AzQIgVS5AAAAAElFTkSuQmCC"
                ),
                &[0, 255, 255, 255, 255][..],
            ),
            // Samples [53, 20], key 309 with a trailing byte. Both the
            // PNG decoder and Pillow accept this nonstandard tRNS length.
            (
                concat!(
                    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABEAAAAACB2fwVAAAAA3RSTlMBNQBZhWxf",
                    "AAAADUlEQVR4nGNgMGUQAQAAuABKlPj8hwAAAABJRU5ErkJggg=="
                ),
                &[255, 20][..],
            ),
        ] {
            let bytes = STANDARD.decode(encoded).unwrap();
            let (rgb, height, width) = pixels::decode_rgb(&bytes).unwrap();
            assert_eq!((height, width), (1, expected.len()));
            assert_eq!(
                rgb,
                expected.iter().flat_map(|&v| [v; 3]).collect::<Vec<u8>>()
            );
        }
    }

    #[test]
    fn rgb_png_with_color_key_keeps_rgb_pixels() {
        // PIL opens this 1x1 red PNG as RGB with a tRNS key. The native
        // encoder takes the RGB fast path even when red is the key.
        let png = concat!(
            "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAABnRSTlMA",
            "/wAAAACkwsAdAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC",
        );
        let output = process(&[10], vec![ImageSource::String(png.into())]).unwrap();
        let d = pack_drain(SPEC, output).unwrap();
        assert!(d.features[0] > 1. && d.features[28 * 28] < 0. && d.features[2 * 28 * 28] < 0.);
    }

    #[test]
    fn alpha_over_white_is_specific_to_mistral() {
        let ImageSource::Bytes(rgba) = png(1, 1, [255, 0, 0, 128]) else {
            unreachable!()
        };
        assert_eq!(crate::common::decode_rgb(&rgba).unwrap().0, [255, 0, 0]);
        let output = process(
            &[10, 10],
            vec![ImageSource::Bytes(rgba), png(1, 1, [0, 0, 0, 0])],
        )
        .unwrap();
        let d = pack_drain(SPEC, output).unwrap();
        assert_eq!(d.input_ids, [10, 13, 10, 13]);
        assert_eq!(d.row_offsets, [vec![(0, 0)], vec![(2, 2)]]);
        let plane = 28 * 28;
        assert!((d.features[plane] - (127.0 / 255.0 - 0.4578275) / 0.26130258).abs() < 2e-6);
        assert!(d.features[3 * plane..].iter().all(|&v| v > 1.));
    }

    #[test]
    fn scale_to_max_rounds_ties_even_before_ceil_to_stride() {
        let p = Mistral5Processor::new(SPEC).unwrap();
        assert_eq!(p.grid(1540, 1), (55, 1));
        assert_eq!(p.grid(1, 10000), (1, 55));
        assert_eq!(p.grid(3080, 57), (55, 1)); // 28.5 rounds down to 28.
        assert_eq!(p.grid(58, 3080), (2, 55));
        assert_eq!(p.grid(1901, 1627), (55, 48));
    }

    #[test]
    fn reject_invalid_geometry_images_and_slot_counts() {
        assert!(
            Mistral5Processor::new(Mistral5Spec {
                merge_size: 0,
                ..SPEC
            })
            .is_err()
        );
        assert!(
            Mistral5Processor::new(Mistral5Spec {
                image_end_token_id: 10,
                ..SPEC
            })
            .is_err()
        );
        assert!(process(&[10], vec![ImageSource::Bytes(vec![1, 2, 3])]).is_err());
        for ids in [vec![101], vec![10, 10]] {
            assert!(process(&ids, vec![png(1, 1, [0; 4])]).is_err());
        }
        let mut output = process(&[10], vec![png(56, 56, [0; 4])]).unwrap();
        output.input_ids[2] = 10;
        assert!(pack_drain(SPEC, output).is_err());
    }
}
