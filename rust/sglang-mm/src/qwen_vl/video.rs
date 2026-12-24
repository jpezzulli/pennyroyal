use super::{MAX_RATIO, QwenVlProcessor, Resampler, normalize_lut, round_half_even};
use crate::common::resize;
use crate::pipeline::{Geometry, ProcessedItem, QwenImage, Tensor, TensorData};

const VIDEO_IMAGE_FACTOR: usize = 28;
const PREPROCESS_MIN_PIXELS: usize = 128 * 28 * 28;
const PREPROCESS_MAX_PIXELS: usize = 768 * 28 * 28;
const PREPROCESS_TOTAL_PIXELS: usize = 90_316_800;

fn rgb_len(height: usize, width: usize) -> Result<usize, String> {
    height
        .checked_mul(width)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| "qwen_vl: video RGB size overflow".to_string())
}

/// One output coordinate's source start and normalized triangular weights.
fn bilinear_axis(input: usize, output: usize) -> Result<Vec<(usize, Vec<f32>)>, String> {
    if input == 0 || output == 0 {
        return Err("qwen_vl: bilinear dimensions must be positive".into());
    }
    if input == output {
        return Ok((0..output).map(|i| (i, vec![1.0])).collect());
    }
    let scale = input as f32 / output as f32;
    let filterscale = scale.max(1.0);
    let support = filterscale;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut samples = Vec::with_capacity(output);
    for i in 0..output {
        let center = scale * (i as f32 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(input as i64) as usize;
        let count = xmax.saturating_sub(xmin);
        let xmin_center = xmin as f32 - center;
        let mut weights = Vec::with_capacity(count);
        let mut total = 0.0f32;
        for j in 0..count {
            let x = ((j as f32 + xmin_center + 0.5) * invscale).abs();
            let weight = if x < 1.0 { 1.0 - x } else { 0.0 };
            weights.push(weight);
            total += weight;
        }
        if total != 0.0 {
            for weight in &mut weights {
                *weight /= total;
            }
        }
        samples.push((xmin, weights));
    }
    Ok(samples)
}

fn bilinear_row(src: &[u8], horizontal: &[(usize, Vec<f32>)], row: &mut [f32]) {
    for (x, (start, weights)) in horizontal.iter().enumerate() {
        for channel in 0..3 {
            let mut value = 0.0f32;
            for (j, &weight) in weights.iter().enumerate() {
                value = (src[(start + j) * 3 + channel] as f32).mul_add(weight, value);
            }
            row[x * 3 + channel] = value;
        }
    }
}

/// Torchvision's uint8 bilinear path: float32 separable passes, no intermediate
/// uint8 rounding, and one ties-to-even conversion after both axes.
fn bilinear_resize_rgb(
    src: &[u8],
    height: usize,
    width: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<u8>, String> {
    let source_len = rgb_len(height, width)?;
    let output_len = rgb_len(out_h, out_w)?;
    if src.len() != source_len {
        return Err("qwen_vl: bilinear source length mismatch".into());
    }
    if (height, width) == (out_h, out_w) {
        return Ok(src.to_vec());
    }
    let horizontal = bilinear_axis(width, out_w)?;
    let vertical = bilinear_axis(height, out_h)?;
    let row_len = out_w
        .checked_mul(3)
        .ok_or_else(|| "qwen_vl: bilinear row overflow".to_string())?;
    let mut row = vec![0.0f32; row_len];
    let mut acc = vec![0.0f32; row_len];
    let mut out = vec![0u8; output_len];
    for (y, (start, weights)) in vertical.iter().enumerate() {
        acc.fill(0.0);
        for (j, &weight) in weights.iter().enumerate() {
            let source_y = start + j;
            let source_row = &src[source_y * width * 3..(source_y + 1) * width * 3];
            bilinear_row(source_row, &horizontal, &mut row);
            for i in 0..row_len {
                acc[i] = row[i].mul_add(weight, acc[i]);
            }
        }
        for x in 0..out_w {
            for channel in 0..3 {
                let value = acc[x * 3 + channel].round_ties_even().clamp(0.0, 255.0) as u8;
                out[(y * out_w + x) * 3 + channel] = value;
            }
        }
    }
    Ok(out)
}

fn multiple_dim(multiple: f64, factor: usize) -> Result<usize, String> {
    if !multiple.is_finite() || multiple < 0.0 || multiple > usize::MAX as f64 {
        return Err("qwen_vl: video dimension is not finite".into());
    }
    (multiple as usize)
        .checked_mul(factor)
        .ok_or_else(|| "qwen_vl: video dimension overflow".to_string())
}

fn rounded_dim(value: f64, factor: usize) -> Result<usize, String> {
    multiple_dim(round_half_even(value / factor as f64), factor)
}

fn floored_dim(value: f64, factor: usize) -> Result<usize, String> {
    multiple_dim((value / factor as f64).floor(), factor)
}

fn ceiled_dim(value: f64, factor: usize) -> Result<usize, String> {
    multiple_dim((value / factor as f64).ceil(), factor)
}

/// The Qwen3VL video processor's clip-volume resize. The caller has already
/// performed the reference preprocess_video bilinear pass, so `height` and
/// `width` are the dimensions of that intermediate RGB frame.
fn clip_smart_resize(
    frame_count: usize,
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), String> {
    if factor == 0 || min_pixels == 0 || max_pixels == 0 || min_pixels > max_pixels {
        return Err("qwen_vl: invalid video limits or patch factor".into());
    }
    if frame_count < 2 || frame_count % 2 != 0 {
        return Err("qwen_vl: video frame_count must be a positive even length".into());
    }
    if height < factor || width < factor {
        return Err(format!(
            "qwen_vl: video dimensions {height}x{width} are smaller than factor {factor}"
        ));
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_RATIO {
        return Err(format!(
            "qwen_vl: absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}"
        ));
    }

    let (h, w) = (height as f64, width as f64);
    let mut h_bar = rounded_dim(h, factor)?.max(factor);
    let mut w_bar = rounded_dim(w, factor)?.max(factor);
    let input_volume = frame_count
        .checked_mul(height)
        .and_then(|volume| volume.checked_mul(width))
        .ok_or_else(|| "qwen_vl: video input volume overflow".to_string())?;
    let rounded_volume = frame_count
        .checked_mul(h_bar)
        .and_then(|volume| volume.checked_mul(w_bar))
        .ok_or_else(|| "qwen_vl: video rounded volume overflow".to_string())?;

    if rounded_volume > max_pixels {
        let beta = (input_volume as f64 / max_pixels as f64).sqrt();
        h_bar = floored_dim(h / beta, factor)?.max(factor);
        w_bar = floored_dim(w / beta, factor)?.max(factor);
    } else if rounded_volume < min_pixels {
        let beta = (min_pixels as f64 / input_volume as f64).sqrt();
        h_bar = ceiled_dim(h * beta, factor)?;
        w_bar = ceiled_dim(w * beta, factor)?;
    }
    if h_bar == 0 || w_bar == 0 {
        return Err("qwen_vl: video resize degenerated to an empty dimension".into());
    }
    Ok((h_bar, w_bar))
}

/// preprocess_video's image smart_resize, retaining its floating-point
/// per-frame maximum instead of truncating it to usize.
fn preprocess_smart_resize(
    height: usize,
    width: usize,
    max_pixels: f64,
) -> Result<(usize, usize), String> {
    if height == 0 || width == 0 {
        return Err("empty image".into());
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_RATIO {
        return Err(format!(
            "absolute aspect ratio must be smaller than {MAX_RATIO}, got {ratio}"
        ));
    }
    let (h, w) = (height as f64, width as f64);
    let factor = VIDEO_IMAGE_FACTOR;
    let mut h_bar = rounded_dim(h, factor)?.max(factor);
    let mut w_bar = rounded_dim(w, factor)?.max(factor);
    let area = h_bar
        .checked_mul(w_bar)
        .ok_or_else(|| "qwen_vl: preprocess area overflow".to_string())?;
    let input_area = height
        .checked_mul(width)
        .ok_or_else(|| "qwen_vl: preprocess input area overflow".to_string())?;
    if (area as f64) > max_pixels {
        let beta = (input_area as f64 / max_pixels).sqrt();
        h_bar = floored_dim(h / beta, factor)?.max(factor);
        w_bar = floored_dim(w / beta, factor)?.max(factor);
    } else if area < PREPROCESS_MIN_PIXELS {
        let beta = (PREPROCESS_MIN_PIXELS as f64 / input_area as f64).sqrt();
        h_bar = ceiled_dim(h * beta, factor)?;
        w_bar = ceiled_dim(w * beta, factor)?;
    }
    if h_bar == 0 || w_bar == 0 {
        return Err("qwen_vl: preprocess resize degenerated to an empty dimension".into());
    }
    Ok((h_bar, w_bar))
}

pub(super) fn process_video_frame(
    processor: &QwenVlProcessor,
    rgb: &[u8],
    height: usize,
    width: usize,
    frame_count: usize,
    video_limits: Option<(usize, usize)>,
) -> Result<ProcessedItem, String> {
    if height == 0 || width == 0 {
        return Err("qwen_vl: video dimensions must be positive".into());
    }
    let source_len = rgb_len(height, width)?;
    if rgb.len() != source_len {
        return Err(format!(
            "qwen_vl: video RGB length {} does not match {height}x{width}x3",
            rgb.len()
        ));
    }
    if frame_count < 2 || frame_count % 2 != 0 {
        return Err("qwen_vl: video frame_count must be a positive even length".into());
    }
    let (clip_min_pixels, clip_max_pixels) =
        video_limits.ok_or_else(|| "qwen_vl: video limits are required".to_string())?;
    if clip_min_pixels == 0 || clip_max_pixels == 0 || clip_min_pixels > clip_max_pixels {
        return Err("qwen_vl: invalid video pixel limits".into());
    }
    let factor = processor
        .spec
        .patch_size
        .checked_mul(processor.spec.merge_size)
        .filter(|&factor| factor > 0)
        .ok_or_else(|| "qwen_vl: invalid video patch factor".to_string())?;

    // preprocess_video's default per-frame budget is independent of the
    // whole-clip limits supplied for the second resize.
    let lower_bound = (PREPROCESS_MIN_PIXELS as f64 * 1.05) as usize;
    let first_max = (PREPROCESS_MAX_PIXELS as f64)
        .min(PREPROCESS_TOTAL_PIXELS as f64 / frame_count as f64 * 2.0)
        .max(lower_bound as f64);
    let (first_h, first_w) = preprocess_smart_resize(height, width, first_max)?;
    let first_len = rgb_len(first_h, first_w)?;
    let (out_h, out_w) = clip_smart_resize(
        frame_count,
        first_h,
        first_w,
        factor,
        clip_min_pixels,
        clip_max_pixels,
    )?;
    let final_len = rgb_len(out_h, out_w)?;
    let patch = processor.spec.patch_size;
    let merge = processor.spec.merge_size;
    let (gh, gw) = (out_h / patch, out_w / patch);
    if gh == 0 || gw == 0 || gh % merge != 0 || gw % merge != 0 {
        return Err("qwen_vl: video patch grid is empty or not merge-aligned".into());
    }
    let patch_area = processor
        .spec
        .patch_size
        .checked_mul(processor.spec.patch_size)
        .ok_or_else(|| "qwen_vl: video patch area overflow".to_string())?;
    let dim = 3usize
        .checked_mul(patch_area)
        .ok_or_else(|| "qwen_vl: video feature row overflow".to_string())?;
    let rows = gh
        .checked_mul(gw)
        .ok_or_else(|| "qwen_vl: video patch count overflow".to_string())?;
    let expected = rows
        .checked_mul(dim)
        .ok_or_else(|| "qwen_vl: video feature buffer overflow".to_string())?;
    u32::try_from(gh).map_err(|_| "qwen_vl: video grid height does not fit u32")?;
    u32::try_from(gw).map_err(|_| "qwen_vl: video grid width does not fit u32")?;

    let first_resized;
    let frame = if (first_h, first_w) == (height, width) {
        rgb
    } else {
        first_resized = bilinear_resize_rgb(rgb, height, width, first_h, first_w)?;
        if first_resized.len() != first_len {
            return Err("qwen_vl: bilinear video resize returned the wrong length".into());
        }
        first_resized.as_slice()
    };

    // Video always uses the AtenU8 normalization, even for a PIL-configured
    // still-image processor. Compute it locally so still fingerprints/LUTs stay
    // untouched.
    let lut = core::array::from_fn(|channel| {
        normalize_lut(
            Resampler::AtenU8,
            processor.spec.image_mean[channel],
            processor.spec.image_std[channel],
        )
    });

    if let Some(device) = processor.device.as_deref() {
        let horizontal_coeffs = (out_w != first_w)
            .then(|| resize::precompute_coeffs(first_w, out_w, resize::Resample::AtenU8));
        let vertical_coeffs = (out_h != first_h)
            .then(|| resize::precompute_coeffs(first_h, out_h, resize::Resample::AtenU8));
        let horizontal = horizontal_coeffs.as_ref().map(resize::device_axis);
        let vertical = vertical_coeffs.as_ref().map(resize::device_axis);
        let image = QwenImage {
            bytes: frame,
            jpeg: false,
            height: first_h,
            width: first_w,
            out_h,
            out_w,
            patch: processor.spec.patch_size,
            merge: processor.spec.merge_size,
            temporal: 1,
            lut: &lut,
            horizontal,
            vertical,
        };
        let pixel_values = device
            .qwen(image)?
            .ok_or_else(|| "qwen_vl: device returned no features for video RGB".to_string())?;
        if pixel_values.len() != expected {
            return Err("qwen_vl: device video feature buffer has unexpected length".into());
        }
        return processor.processed(pixel_values, gh, gw, dim);
    }

    let final_resized;
    let data = if (out_h, out_w) == (first_h, first_w) {
        frame
    } else {
        final_resized = resize::resize_rgb(
            frame,
            first_h,
            first_w,
            out_h,
            out_w,
            resize::Resample::AtenU8,
        );
        if final_resized.len() != final_len {
            return Err("qwen_vl: bicubic video resize returned the wrong length".into());
        }
        final_resized.as_slice()
    };
    let pixel_values = processor.patchify_with(data, out_h, out_w, &lut, 1);
    if pixel_values.len() != expected {
        return Err("qwen_vl: CPU video feature buffer has unexpected length".into());
    }
    processor.processed(pixel_values, gh, gw, dim)
}

/// Combine two temporal-1 frame rows into `(C, T=2, py, px)` patch rows.
/// Patch order and the temporal-1 geometry are deliberately retained; the
/// outer video caller concatenates these pair rows into the complete clip.
pub fn pair_video_frames(
    first: ProcessedItem,
    second: ProcessedItem,
) -> Result<ProcessedItem, String> {
    let ProcessedItem {
        feature: first_feature,
        aux,
        geometry: first_geometry,
    } = first;
    let ProcessedItem {
        feature: second_feature,
        geometry: second_geometry,
        ..
    } = second;
    let Geometry::Grid(first_grid) = first_geometry;
    let Geometry::Grid(second_grid) = second_geometry;
    if first_grid != second_grid || first_grid[0] != 1 || first_grid[1] == 0 || first_grid[2] == 0 {
        return Err("qwen_vl: video pair grids must match temporal-1 grids".into());
    }

    let Tensor {
        shape: first_shape,
        data: first_data,
    } = first_feature;
    let Tensor {
        shape: second_shape,
        data: second_data,
    } = second_feature;
    if first_shape.len() != 2 || second_shape.as_slice() != first_shape.as_slice() {
        return Err("qwen_vl: video pair feature shapes must match [rows, dim]".into());
    }
    let (rows, dim) = (first_shape[0], first_shape[1]);
    let grid_rows = (first_grid[1] as usize)
        .checked_mul(first_grid[2] as usize)
        .ok_or_else(|| "qwen_vl: video pair grid overflow".to_string())?;
    if rows != grid_rows || dim == 0 || dim % 3 != 0 {
        return Err("qwen_vl: invalid temporal-free video feature shape".into());
    }
    let plane = dim / 3;
    let expected = rows
        .checked_mul(dim)
        .ok_or_else(|| "qwen_vl: video pair input length overflow".to_string())?;
    let output_len = expected
        .checked_mul(2)
        .ok_or_else(|| "qwen_vl: video pair output length overflow".to_string())?;
    let TensorData::F32(first_values) = first_data else {
        return Err("qwen_vl: video pair requires f32 features".into());
    };
    let TensorData::F32(second_values) = second_data else {
        return Err("qwen_vl: video pair requires f32 features".into());
    };
    if first_values.len() != expected || second_values.len() != expected {
        return Err("qwen_vl: video pair feature length does not match its shape".into());
    }

    let mut output = Vec::with_capacity(output_len);
    for (first_row, second_row) in first_values
        .chunks_exact(dim)
        .zip(second_values.chunks_exact(dim))
    {
        for channel in 0..3 {
            let start = channel * plane;
            let end = start + plane;
            output.extend_from_slice(&first_row[start..end]);
            output.extend_from_slice(&second_row[start..end]);
        }
    }
    Ok(ProcessedItem {
        feature: Tensor {
            shape: vec![rows, dim * 2],
            data: TensorData::F32(output),
        },
        aux,
        geometry: Geometry::Grid(first_grid),
    })
}
