const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// PIL's RGB conversion in mistral-common composites alpha over white.
fn over_white([r, g, b, a]: [u8; 4]) -> [u8; 3] {
    let a = u32::from(a);
    [r, g, b].map(|c| ((u32::from(c) * a + 255 * (255 - a) + 127) / 255) as u8)
}

// Called only after a grayscale PNG decoded with an expanded key. The
// decoder exposes alpha but not tRNS itself. Walk chunk boundaries up to
// the first image data, never matching bytes inside a chunk's payload.
fn grayscale_key_byte(png: &[u8]) -> Option<u8> {
    let mut chunks = png.get(8..)?;
    loop {
        let (header, rest) = chunks.split_at_checked(8)?;
        let len = u32::from_be_bytes(header[..4].try_into().ok()?) as usize;
        let (data, rest) = rest.split_at_checked(len)?;
        match &header[4..] {
            // Pillow reads the first two bytes even if the chunk is longer.
            b"tRNS" => return data.get(1).copied(),
            b"IDAT" | b"IEND" => return None,
            _ => chunks = rest.get(4..)?, // skip CRC
        }
    }
}

fn decode_jpeg(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    use turbojpeg::{Colorspace, Decompressor, Image, PixelFormat};

    let error = |err| format!("image decode: {err}");
    let mut decoder = Decompressor::new().map_err(error)?;
    // Retain the previous decoder's progressive scan and allocation limits.
    decoder.set_scan_limit(100).map_err(error)?;
    let mut limits = image::Limits::default();
    decoder
        .set_max_memory(limits.max_alloc.map(|n| n as usize))
        .map_err(error)?;
    // Header parsing also assembles optional ICC metadata. Pillow ignores an
    // incomplete profile. TurboJPEG repeats this read inside decompress(), so
    // check the pixel decode's own warning separately before consuming output.
    decoder.set_accept_warnings(true);
    let header = decoder.read_header(bytes).map_err(error)?;
    let (width, height) = (header.width, header.height);
    let cmyk = matches!(header.colorspace, Colorspace::CMYK | Colorspace::YCCK);
    let format = if cmyk {
        PixelFormat::CMYK
    } else {
        PixelFormat::RGB
    };
    let pitch = width
        .checked_mul(format.size())
        .ok_or("image decode: row too wide")?;
    let size = pitch
        .checked_mul(height)
        .ok_or("image decode: image too large")?;
    limits
        .reserve_usize(size)
        .map_err(|e| format!("image decode: JPEG allocation limit: {e}"))?;
    let mut pixels = vec![0; size];
    decoder
        .decompress(
            bytes,
            Image {
                pixels: &mut pixels[..],
                width,
                height,
                pitch,
                format,
            },
        )
        .map_err(error)?;
    if let Some(warning) = decoder.warning() {
        return Err(format!("image decode: {warning}"));
    }
    if cmyk {
        // Pillow requests inverted CMYK (CMYK;I) and converts without an
        // ICC transform. The decoder's inverted samples are already 255-C
        // through 255-K. Compact in place, rounding the product as Pillow does.
        for i in 0..width * height {
            let black = u16::from(pixels[i * 4 + 3]);
            for channel in 0..3 {
                let color = u16::from(pixels[i * 4 + channel]);
                pixels[i * 3 + channel] = ((color * black + 127) / 255) as u8;
            }
        }
        pixels.truncate(width * height * 3);
    }
    Ok((pixels, height, width))
}

pub(super) fn decode_rgb(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    use image::ColorType;
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return decode_jpeg(bytes);
    }
    let image = image::load_from_memory(bytes).map_err(|e| format!("image decode: {e}"))?;
    let (h, w) = (image.height() as usize, image.width() as usize);
    // The decoder expands PNG color keys (tRNS) into alpha. The validated
    // IHDR color type distinguishes these from actual alpha channels. PIL
    // leaves truecolor PNGs in RGB mode and keeps the keyed pixels verbatim.
    let png_type = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        bytes.get(25).copied()
    } else {
        None
    };
    let rgb = match image.color() {
        ColorType::Rgb8 | ColorType::L8 => image.into_rgb8().into_raw(),
        ColorType::Rgba8 if png_type == Some(2) => image.into_rgb8().into_raw(),
        ColorType::La8 | ColorType::Rgba8 => image
            .into_rgba8()
            .pixels()
            .flat_map(|p| over_white(p.0))
            .collect(),
        ColorType::L16 | ColorType::La16 if png_type == Some(0) => {
            // Pillow converts I;16 to RGBA by clipping to 8 bits before
            // comparing with the low byte of tRNS. The decoder compares the
            // original 16-bit samples, so its alpha can miss transparent pixels.
            let key = if image.color() == ColorType::La16 {
                Some(grayscale_key_byte(bytes).ok_or("image decode: invalid grayscale PNG key")?)
            } else {
                None
            };
            image
                .into_luma16()
                .into_raw()
                .into_iter()
                .flat_map(|sample| {
                    let gray = sample.min(255) as u8;
                    [if Some(gray) == key { 255 } else { gray }; 3]
                })
                .collect()
        }
        ColorType::Rgb16 | ColorType::Rgba16 | ColorType::L16 | ColorType::La16 => {
            // Pillow takes the high byte of real alpha and RGB channels.
            image
                .into_rgba16()
                .pixels()
                .flat_map(|p| {
                    let [r, g, b, a] = p.0;
                    let channel = |c: u16| (c >> 8) as u8;
                    let alpha = if png_type == Some(2) {
                        255
                    } else {
                        (a >> 8) as u8
                    };
                    over_white([channel(r), channel(g), channel(b), alpha])
                })
                .collect()
        }
        color => return Err(format!("image decode: unsupported color {color:?}")),
    };
    Ok((rgb, h, w))
}

struct CubicSample {
    indices: [usize; 4],
    weights: [f32; 4],
}

fn axis_samples(input: usize, output: usize) -> Vec<CubicSample> {
    // Match OpenCV's generic float INTER_CUBIC: four taps centered at
    // half-pixel coordinates, with edge replication and fixed support.
    let scale = 1.0 / (output as f64 / input as f64);
    (0..output)
        .map(|i| {
            let coord = ((i as f64 + 0.5) * scale - 0.5) as f32;
            let start = coord.floor() as isize;
            let x = coord - start as f32;
            let indices = [start - 1, start, start + 1, start + 2]
                .map(|tap| tap.clamp(0, input as isize - 1) as usize);
            let weights = cubic_weights(x);
            CubicSample { indices, weights }
        })
        .collect()
}

fn cubic_weights(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let left = x + 1.0;
    let right = 1.0 - x;
    let w0 = ((A * left - 5.0 * A) * left + 8.0 * A) * left - 4.0 * A;
    let w1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let w2 = ((A + 2.0) * right - (A + 3.0)) * right * right + 1.0;
    [w0, w1, w2, 1.0 - w0 - w1 - w2]
}

/// Resize RGB using the checkpoint's OpenCV float32 cubic convention and emit
/// normalized CHW. Keep interpolation overshoot through both passes and
/// normalization, as in mistral-common's image encoder.
pub(super) fn transform(
    rgb: &[u8],
    height: usize,
    width: usize,
    out_h: usize,
    out_w: usize,
) -> Vec<f32> {
    let (rgb, remainder) = rgb.as_chunks::<3>();
    debug_assert!(remainder.is_empty());
    debug_assert_eq!(rgb.len(), height * width);

    let output_area = out_h * out_w;
    let mut out = vec![0.0; 3 * output_area];
    let (red, rest) = out.split_at_mut(output_area);
    let (green, blue) = rest.split_at_mut(output_area);
    let horizontal = axis_samples(width, out_w);
    let vertical = axis_samples(height, out_h);

    // At most four consecutive source rows contribute to an output row.
    // Cache just their horizontally resized pixels. A source-sized float
    // intermediate can be much larger than the output for large inputs.
    let mut cached_rows: [Vec<[f32; 3]>; 4] = std::array::from_fn(|_| vec![[0.0; 3]; out_w]);
    let mut cached_indices = [usize::MAX; 4];
    for (y, sample) in vertical.iter().enumerate() {
        let slots = sample.indices.map(|source_y| {
            let slot = source_y % cached_rows.len();
            if cached_indices[slot] != source_y {
                let source = &rgb[source_y * width..][..width];
                for (pixel, x) in cached_rows[slot].iter_mut().zip(&horizontal) {
                    let [p0, p1, p2, p3] = x.indices.map(|index| source[index]);
                    let [w0, w1, w2, w3] = x.weights;
                    for channel in 0..3 {
                        pixel[channel] = f32::from(p0[channel]) * w0
                            + f32::from(p1[channel]) * w1
                            + f32::from(p2[channel]) * w2
                            + f32::from(p3[channel]) * w3;
                    }
                }
                cached_indices[slot] = source_y;
            }
            slot
        });
        let [r0, r1, r2, r3] = slots.map(|slot| &cached_rows[slot]);
        let [w0, w1, w2, w3] = sample.weights;
        for x in 0..out_w {
            let pixel: [f32; 3] = std::array::from_fn(|c| {
                r0[x][c] * w0 + r1[x][c] * w1 + r2[x][c] * w2 + r3[x][c] * w3
            });
            let i = y * out_w + x;
            red[i] = (pixel[0] / 255.0 - MEAN[0]) / STD[0];
            green[i] = (pixel[1] / 255.0 - MEAN[1]) / STD[1];
            blue[i] = (pixel[2] / 255.0 - MEAN[2]) / STD[2];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::transform;

    // Values from the Heretic Tekken v15 encoder in mistral-common 1.13.0,
    // using OpenCV 4.13.0 with its optional IPP backend disabled.
    const PIXEL_TOLERANCE: f32 = 2e-6;

    fn assert_pixel(out: &[f32], h: usize, w: usize, y: usize, x: usize, expected: [f32; 3]) {
        for (channel, value) in expected.into_iter().enumerate() {
            let actual = out[(channel * h + y) * w + x];
            assert!(
                (actual - value).abs() <= PIXEL_TOLERANCE,
                "channel {channel} at ({y}, {x}): expected {value}, got {actual}"
            );
        }
    }

    #[test]
    fn single_source_pixel_replicates_at_every_edge() {
        let out = transform(&[20, 110, 240], 1, 1, 28, 28);
        assert_eq!(out.len(), 3 * 28 * 28);
        for y in 0..28 {
            for x in 0..28 {
                assert_pixel(&out, 28, 28, y, x, [-1.500294, -0.10124261, 1.9325962]);
            }
        }
    }

    #[test]
    fn cubic_upsample_preserves_negative_and_above_white_pixels() {
        let checker = [0, 255, 0, 255, 0, 255, 255, 0, 255, 0, 255, 0];
        let out = transform(&checker, 2, 2, 28, 28);
        assert_pixel(&out, 28, 28, 0, 0, [-2.61064, 2.9162087, -2.277387]);
        assert_pixel(&out, 28, 28, 14, 14, [0.05703122, 0.17373544, 0.3211442]);
        assert_pixel(&out, 28, 28, 27, 27, [-2.6106412, 2.9162102, -2.2773879]);
    }

    #[test]
    fn nonsquare_resize_downsamples_width_and_upsamples_height() {
        let (height, width) = (53, 2003);
        let rgb: Vec<u8> = (0..height)
            .flat_map(|y| {
                (0..width).flat_map(move |x| {
                    [
                        (7 * x + 13 * y) as u8,
                        (19 * x + 3 * y) as u8,
                        (11 * x + 23 * y) as u8,
                    ]
                })
            })
            .collect();
        let (out_h, out_w) = (56, 1540);
        let out = transform(&rgb, height, width, out_h, out_w);
        assert_eq!(out.len(), 3 * out_h * out_w);
        assert_pixel(
            &out,
            out_h,
            out_w,
            0,
            0,
            [-1.7842655, -1.7205632, -1.4686747],
        );
        assert_pixel(
            &out,
            out_h,
            out_w,
            28,
            770,
            [0.9456954, 0.7413898, 0.03869804],
        );
        assert_pixel(
            &out,
            out_h,
            out_w,
            55,
            1539,
            [-0.3696092, -1.0332304, 1.0394138],
        );
    }
}
