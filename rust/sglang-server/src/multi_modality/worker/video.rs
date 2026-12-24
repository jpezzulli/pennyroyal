//! Typed video assembly for the MM worker.
//!
//! The scheduler only carries the ordered sources and their slot masks. This
//! module resolves the already-prefetched bytes, decodes each clip once, and
//! builds the family-specific prompt and sidecar geometry.

use std::borrow::Cow;

use sglang_mm::cache::ItemKey;
use sglang_mm::common::{self, token_layout};
use sglang_mm::driver::{ImageSource, MmInput, Output, OutputItem};
use sglang_mm::pipeline::{Geometry, ProcessedItem, TensorData};
use sglang_mm::qwen_vl::{MropeItem, pair_video_frames};

use super::super::video::Frame;
use super::{Context, VideoMetadata};
use crate::message::request::{MediaKind, MmWorkItem, VideoPlan};
use crate::tokenizer_manager::tekken::special;
use crate::tokenizer_manager::tokenizer::TextTokenizer;

/// A request's retained f32 feature payload is capped independently of the
/// encoded-source and shared-cache budgets.
const MAX_FEATURE_BYTES: usize = 512 << 20;

pub(super) struct WorkerOutput {
    pub input_ids: Vec<i32>,
    pub features: Vec<f32>,
    pub grids: Vec<[u32; 3]>,
    pub hashes: Vec<u64>,
    pub offsets: Vec<(u32, u32)>,
    pub row_offsets: Vec<Vec<(u32, u32)>>,
    pub image_sizes: Vec<(u32, u32)>,
    pub mrope: Vec<i64>,
    pub mrope_delta: i64,
}

pub(super) fn process(ctx: &Context, mut work: MmWorkItem) -> Result<WorkerOutput, String> {
    let plan = work
        .video_plan
        .take()
        .ok_or_else(|| "video worker called without a video plan".to_string())?;
    if plan.kinds.len() > sglang_mm::driver::MAX_ITEMS_PER_REQUEST {
        return Err(format!(
            "multimodal request exceeds {} media items",
            sglang_mm::driver::MAX_ITEMS_PER_REQUEST
        ));
    }
    if !plan.kinds.iter().any(|kind| *kind == MediaKind::Video) {
        return Err("video plan contains no video sources".into());
    }
    let image_slots = work.image_slots.take();
    let input = super::super::payload::to_mm_input(work)?;
    if plan.kinds.len() != input.images.len() {
        return Err(format!(
            "video plan has {} sources but image_data has {}",
            plan.kinds.len(),
            input.images.len()
        ));
    }
    let MmInput {
        text,
        input_ids,
        images,
    } = input;
    let input_ids = prompt_ids(ctx, text, input_ids)?;
    if ctx.tokenizer.is_none() {
        return Err("skip_tokenizer_init is set: video timestamps require a tokenizer".into());
    }
    let encoded = resolve_sources(&images)?;
    if ctx.mistral5.is_some() {
        process_mistral(ctx, &plan, image_slots.as_deref(), input_ids, encoded)
    } else {
        process_qwen(ctx, &plan, image_slots.as_deref(), input_ids, encoded)
    }
}

fn prompt_ids(
    ctx: &Context,
    text: Option<String>,
    input_ids: Option<Vec<i32>>,
) -> Result<Vec<i32>, String> {
    match input_ids {
        Some(ids) if !ids.is_empty() => Ok(ids),
        _ => {
            let text = text.ok_or("multimodal request without text or input_ids")?;
            let tokenizer = ctx.tokenizer.as_ref().ok_or_else(|| {
                "skip_tokenizer_init is set: multimodal text prompts require input_ids".to_string()
            })?;
            tokenizer.encode(&text).map_err(|error| error.to_string())
        }
    }
}

/// Timestamp fragments are rendered prompt text, not a new whole prompt. Use
/// the tokenizer's rendered_encode fast path when available, otherwise remove
/// exactly the same automatic prefix that ordinary chat encoding removes.
fn encode_fragment(tokenizer: &dyn TextTokenizer, text: &str) -> Result<Vec<i32>, String> {
    if let Some(result) = tokenizer.encode_rendered(text) {
        return result.map_err(|error| error.to_string());
    }
    let mut ids = tokenizer.encode(text).map_err(|error| error.to_string())?;
    let automatic = tokenizer.auto_specials();
    if !automatic.is_empty() && ids.starts_with(automatic.as_slice()) {
        ids.drain(..automatic.len());
    }
    Ok(ids)
}

fn timestamp_text(time_s: f64) -> String {
    format!("<{:.1} seconds>", time_s)
}

fn resolve_sources(images: &[ImageSource]) -> Result<Vec<Cow<'_, [u8]>>, String> {
    if images.len() > sglang_mm::driver::MAX_ITEMS_PER_REQUEST {
        return Err(format!(
            "multimodal request exceeds {} media items",
            sglang_mm::driver::MAX_ITEMS_PER_REQUEST
        ));
    }
    let mut resolved = Vec::new();
    resolved
        .try_reserve(images.len())
        .map_err(|error| format!("mm video: source allocation failed: {error}"))?;
    let mut total = 0u64;
    for source in images {
        let bytes = sglang_mm::driver::resolve(source)?;
        let len = bytes.len() as u64;
        if len > sglang_mm::common::fetch::MAX_FETCH_BYTES {
            return Err("mm video: source exceeds the 64 MiB per-source limit".into());
        }
        total = total
            .checked_add(len)
            .ok_or_else(|| "mm video: encoded source size overflow".to_string())?;
        if total > sglang_mm::driver::MAX_REQUEST_BYTES {
            return Err("multimodal request exceeds 256 MiB total media bytes".into());
        }
        resolved.push(bytes);
    }
    Ok(resolved)
}

#[derive(Default)]
struct FeatureBudget {
    used: usize,
}

impl FeatureBudget {
    fn check_len(&self, len: usize) -> Result<(), String> {
        let bytes = len
            .checked_mul(4)
            .ok_or_else(|| "mm video: feature size overflow".to_string())?;
        let total = self
            .used
            .checked_add(bytes)
            .ok_or_else(|| "mm video: feature size overflow".to_string())?;
        if total > MAX_FEATURE_BYTES {
            return Err(format!(
                "mm video: decoded features exceed {} MiB",
                MAX_FEATURE_BYTES >> 20
            ));
        }
        Ok(())
    }

    fn add_len(&mut self, len: usize) -> Result<(), String> {
        self.check_len(len)?;
        self.used += len * 4;
        Ok(())
    }

    fn check_item(&self, item: &ProcessedItem) -> Result<(), String> {
        self.check_len(feature_len(item)?)
    }

    fn add_item(&mut self, item: &ProcessedItem) -> Result<(), String> {
        let len = feature_len(item)?;
        if len == 0 {
            return Err("mm video: empty processed feature".into());
        }
        self.add_len(len)
    }

    fn append(&mut self, output: &mut Vec<f32>, mut values: Vec<f32>) -> Result<(), String> {
        self.check_len(values.len())?;
        output
            .try_reserve(values.len())
            .map_err(|error| format!("mm video: feature allocation failed: {error}"))?;
        self.used += values.len() * 4;
        output.append(&mut values);
        Ok(())
    }
}

fn feature_len(item: &ProcessedItem) -> Result<usize, String> {
    match &item.feature.data {
        TensorData::F32(values) => Ok(values.len()),
        TensorData::I64(_) => Err("mm video: expected f32 feature data".into()),
    }
}

/// Process an ordinary still through the same family and optional cache as the
/// non-video driver. Video outputs never enter this cache.
fn still(
    ctx: &Context,
    bytes: &[u8],
    fingerprint: Option<u64>,
) -> Result<(ProcessedItem, u64), String> {
    let digest = ctx.family.image_digest(bytes);
    let hash = common::hash_u64_of(&digest);
    let key = fingerprint.map(|processor| ItemKey {
        processor,
        content: digest,
    });
    let cached = if let (Some(cache), Some(key)) = (ctx.cache.as_ref(), key) {
        cache.get(key)
    } else {
        None
    };
    let item = match cached {
        Some(item) => item,
        None => {
            let item = ctx.family.process_image(bytes)?;
            if let (Some(cache), Some(key)) = (ctx.cache.as_ref(), key) {
                cache.insert(key, &item);
            }
            item
        }
    };
    Ok((item, hash))
}

/// Domain-separated identity for a clip or one of its sampled frames. The
/// family digest covers the complete encoded clip; settings, device and sample
/// ordinal make the video identities distinct from still identities.
fn video_hash(
    ctx: &Context,
    metadata: VideoMetadata,
    clip_digest: [u8; 32],
    sample_ordinal: u64,
    sample_count: usize,
) -> u64 {
    let mut identity = Vec::new();
    identity.extend_from_slice(b"sglang-server/video-frame/v1\0");
    identity.extend_from_slice(&clip_digest);
    match metadata.device {
        Some(device) => {
            identity.push(1);
            identity.extend_from_slice(&device.to_le_bytes());
        }
        None => identity.push(0),
    }
    match ctx.family.processor_fingerprint() {
        Some(fingerprint) => {
            identity.push(1);
            identity.extend_from_slice(&fingerprint.to_le_bytes());
        }
        None => identity.push(0),
    }
    if let Some(spec) = metadata.video {
        identity.extend_from_slice(b"video-spec\0");
        identity.extend_from_slice(&spec.video_token_id.to_le_bytes());
        identity.extend_from_slice(&spec.vision_start_token_id.to_le_bytes());
        identity.extend_from_slice(&spec.vision_end_token_id.to_le_bytes());
        identity.extend_from_slice(&(spec.min_pixels as u64).to_le_bytes());
        identity.extend_from_slice(&(spec.max_pixels as u64).to_le_bytes());
    }
    if let Some(spec) = ctx.mistral5 {
        identity.extend_from_slice(b"mistral5-spec\0");
        identity.extend_from_slice(&spec.image_token_id.to_le_bytes());
        identity.extend_from_slice(&spec.image_break_token_id.to_le_bytes());
        identity.extend_from_slice(&spec.image_end_token_id.to_le_bytes());
        identity.extend_from_slice(&(spec.patch_size as u64).to_le_bytes());
        identity.extend_from_slice(&(spec.merge_size as u64).to_le_bytes());
        identity.extend_from_slice(&(spec.max_image_size as u64).to_le_bytes());
    }
    identity.extend_from_slice(&sample_ordinal.to_le_bytes());
    identity.extend_from_slice(&(sample_count as u64).to_le_bytes());
    common::hash_u64_of(&common::content_digest(&identity))
}

fn check_frame(frame: &Frame<'_>, expected: &mut usize, next: &mut usize) -> Result<(), String> {
    if frame.sample_count == 0 || frame.sample_count % 2 != 0 {
        return Err("mm video: sampled frame count must be nonzero and even".into());
    }
    if *expected == 0 {
        *expected = frame.sample_count;
    } else if *expected != frame.sample_count {
        return Err("mm video: inconsistent sampled frame counts".into());
    }
    if frame.sample_index != *next || frame.sample_index >= *expected {
        return Err("mm video: sampled frame indices are not contiguous".into());
    }
    if !frame.time_s.is_finite() {
        return Err("mm video: non-finite frame timestamp".into());
    }
    let rgb_len = frame
        .width
        .checked_mul(frame.height)
        .and_then(|pixels| pixels.checked_mul(3));
    if frame.width == 0 || frame.height == 0 || rgb_len != Some(frame.rgb.len()) {
        return Err("mm video: invalid decoded RGB dimensions".into());
    }
    *next += 1;
    Ok(())
}

fn qwen_feature_dim(patch_size: usize, temporal: usize) -> Result<usize, String> {
    3usize
        .checked_mul(temporal)
        .and_then(|dim| dim.checked_mul(patch_size))
        .and_then(|dim| dim.checked_mul(patch_size))
        .ok_or_else(|| "mm video: Qwen feature dimension overflow".to_string())
}

fn check_qwen_feature(
    item: &ProcessedItem,
    patch_size: usize,
    temporal: usize,
) -> Result<([u32; 3], usize), String> {
    let grid = match &item.geometry {
        Geometry::Grid(grid) => *grid,
    };
    if grid[0] != 1 || grid[1] == 0 || grid[2] == 0 {
        return Err("mm video: Qwen frame geometry must be temporal-1".into());
    }
    let rows = (grid[1] as usize)
        .checked_mul(grid[2] as usize)
        .ok_or_else(|| "mm video: Qwen grid size overflow".to_string())?;
    let expected_dim = qwen_feature_dim(patch_size, temporal)?;
    let shape = &item.feature.shape;
    if shape.len() != 2 || shape[0] != rows || shape[1] != expected_dim {
        return Err("mm video: Qwen feature shape does not match its grid".into());
    }
    let expected = rows
        .checked_mul(expected_dim)
        .ok_or_else(|| "mm video: Qwen feature size overflow".to_string())?;
    match &item.feature.data {
        TensorData::F32(values) if values.len() == expected => Ok((grid, expected)),
        TensorData::F32(_) => Err("mm video: Qwen feature length does not match its shape".into()),
        TensorData::I64(_) => Err("mm video: expected f32 Qwen features".into()),
    }
}

fn take_qwen_feature(
    item: ProcessedItem,
    patch_size: usize,
    temporal: usize,
) -> Result<([u32; 3], Vec<f32>), String> {
    let (grid, expected) = check_qwen_feature(&item, patch_size, temporal)?;
    let ProcessedItem { feature, .. } = item;
    let sglang_mm::pipeline::Tensor { data, .. } = feature;
    let TensorData::F32(values) = data else {
        return Err("mm video: expected f32 Qwen features".into());
    };
    if values.len() != expected {
        return Err("mm video: Qwen feature length changed during pairing".into());
    }
    Ok((grid, values))
}

fn tokens_per_grid(grid: [u32; 3], merge_size: usize) -> Result<usize, String> {
    if merge_size == 0 {
        return Err("mm video: Qwen merge size is zero".into());
    }
    let cells = (grid[1] as usize)
        .checked_mul(grid[2] as usize)
        .ok_or_else(|| "mm video: Qwen grid size overflow".to_string())?;
    let merge = merge_size
        .checked_mul(merge_size)
        .ok_or_else(|| "mm video: merge size overflow".to_string())?;
    if cells == 0 || cells % merge != 0 {
        return Err("mm video: Qwen grid is not divisible by merge size".into());
    }
    Ok(cells / merge)
}

enum QwenSource {
    Image {
        grid: [u32; 3],
        hash: u64,
    },
    Video {
        grid: [u32; 3],
        hash: u64,
        times: Vec<f64>,
    },
}

fn process_qwen(
    ctx: &Context,
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
    input_ids: Vec<i32>,
    encoded: Vec<Cow<'_, [u8]>>,
) -> Result<WorkerOutput, String> {
    let metadata = ctx.video_metadata;
    let video = metadata
        .video
        .ok_or_else(|| "mm video: Qwen video spec is missing".to_string())?;
    let image_token_id = metadata
        .qwen_image_token_id
        .ok_or_else(|| "mm video: Qwen image token id is missing".to_string())?;
    let patch_size = metadata
        .qwen_patch_size
        .ok_or_else(|| "mm video: Qwen patch size is missing".to_string())?;
    let temporal_patch_size = metadata
        .qwen_temporal_patch_size
        .ok_or_else(|| "mm video: Qwen temporal patch size is missing".to_string())?;
    let merge_size = metadata
        .merge_size
        .ok_or_else(|| "mm video: Qwen merge size is missing".to_string())?;
    if temporal_patch_size != 2 {
        return Err("mm video: Qwen video requires temporal_patch_size=2".into());
    }
    if image_token_id == video.video_token_id {
        return Err("mm video: Qwen image and video token ids must differ".into());
    }
    validate_qwen_slots(
        &input_ids,
        image_token_id,
        video.video_token_id,
        plan,
        image_slots,
    )?;
    let fingerprint = ctx
        .cache
        .as_ref()
        .and_then(|_| ctx.family.processor_fingerprint());
    let mut budget = FeatureBudget::default();
    let mut features = Vec::new();
    let mut sources = Vec::new();
    sources
        .try_reserve(plan.kinds.len())
        .map_err(|error| format!("mm video: source allocation failed: {error}"))?;
    for (kind, bytes) in plan.kinds.iter().zip(encoded.iter()) {
        match kind {
            MediaKind::Image => {
                let (item, hash) = still(ctx, bytes.as_ref(), fingerprint)?;
                let (grid, values) = take_qwen_feature(item, patch_size, temporal_patch_size)?;
                budget.append(&mut features, values)?;
                sources.push(QwenSource::Image { grid, hash });
            }
            MediaKind::Video => {
                let (grid, hash, times) = process_qwen_video(
                    ctx,
                    bytes.as_ref(),
                    video,
                    metadata,
                    patch_size,
                    &mut budget,
                    &mut features,
                )?;
                sources.push(QwenSource::Video { grid, hash, times });
            }
        }
    }
    let (input_ids, offsets, row_offsets) = expand_qwen(
        ctx,
        &input_ids,
        plan,
        image_slots,
        &sources,
        video,
        image_token_id,
        merge_size,
    )?;
    let mut mrope_items = Vec::new();
    for ((source, offset), rows) in sources.iter().zip(offsets.iter()).zip(row_offsets.iter()) {
        match source {
            QwenSource::Image { grid, .. } => mrope_items.push(MropeItem {
                start: offset.0,
                end: offset.1,
                grid: *grid,
            }),
            QwenSource::Video { grid, .. } => {
                for &(start, end) in rows {
                    mrope_items.push(MropeItem {
                        start,
                        end,
                        grid: [1, grid[1], grid[2]],
                    });
                }
            }
        }
    }
    let (mrope, mrope_delta) =
        sglang_mm::qwen_vl::mrope_image_only(input_ids.len(), &mrope_items, merge_size)?;
    let mut grids = Vec::with_capacity(sources.len());
    let mut hashes = Vec::with_capacity(sources.len());
    for source in &sources {
        let (grid, hash) = match source {
            QwenSource::Image { grid, hash } | QwenSource::Video { grid, hash, .. } => {
                (*grid, *hash)
            }
        };
        grids.push(grid);
        hashes.push(hash);
    }
    validate_qwen_result(
        &input_ids,
        &features,
        &grids,
        &offsets,
        &row_offsets,
        &sources,
        image_token_id,
        video,
        merge_size,
        patch_size,
    )?;
    Ok(WorkerOutput {
        input_ids,
        features,
        grids,
        hashes,
        offsets,
        row_offsets,
        image_sizes: Vec::new(),
        mrope,
        mrope_delta,
    })
}

fn validate_qwen_result(
    ids: &[i32],
    features: &[f32],
    grids: &[[u32; 3]],
    offsets: &[(u32, u32)],
    row_offsets: &[Vec<(u32, u32)>],
    sources: &[QwenSource],
    image_token_id: i32,
    video: crate::message::config::VideoSpec,
    merge_size: usize,
    patch_size: usize,
) -> Result<(), String> {
    if grids.len() != sources.len()
        || offsets.len() != sources.len()
        || row_offsets.len() != sources.len()
    {
        return Err("mm video: inconsistent Qwen sidecar lengths".into());
    }
    let mut previous_end = None;
    let mut feature_values = 0usize;
    for (index, source) in sources.iter().enumerate() {
        let (grid, is_video, pad_id) = match source {
            QwenSource::Image { grid, .. } => (*grid, false, image_token_id),
            QwenSource::Video { grid, .. } => (*grid, true, video.video_token_id),
        };
        if grid[0] == 0 || grid[1] == 0 || grid[2] == 0 {
            return Err("mm video: empty Qwen output grid".into());
        }
        let spans: &[(u32, u32)] = if is_video {
            if grid[0] as usize != row_offsets[index].len()
                || row_offsets[index].first().map(|span| *span) != Some(offsets[index])
            {
                return Err("mm video: video row offsets do not match its grid".into());
            }
            row_offsets[index].as_slice()
        } else {
            if grid[0] != 1 || !row_offsets[index].is_empty() {
                return Err("mm video: still has video row offsets".into());
            }
            std::slice::from_ref(&offsets[index])
        };
        let dim = qwen_feature_dim(patch_size, 2)?;
        let span_len = tokens_per_grid([1, grid[1], grid[2]], merge_size)?;
        for &(start, end) in spans {
            if end < start
                || end as usize - start as usize + 1 != span_len
                || previous_end.is_some_and(|previous| start <= previous)
            {
                return Err("mm video: overlapping or inconsistent pad spans".into());
            }
            let start_usize = start as usize;
            let end_usize = end as usize;
            let tokens = ids
                .get(start_usize..=end_usize)
                .ok_or_else(|| "mm video: pad span is outside the prompt".to_string())?;
            if tokens.iter().any(|&id| id != pad_id) {
                return Err("mm video: pad span contains a non-pad token".into());
            }
            previous_end = Some(end);
        }
        let rows = (grid[0] as usize)
            .checked_mul(grid[1] as usize)
            .and_then(|rows| rows.checked_mul(grid[2] as usize))
            .ok_or_else(|| "mm video: output grid size overflow".to_string())?;
        feature_values = feature_values
            .checked_add(
                rows.checked_mul(dim)
                    .ok_or_else(|| "mm video: feature size overflow".to_string())?,
            )
            .ok_or_else(|| "mm video: feature size overflow".to_string())?;
    }
    if feature_values != features.len() {
        return Err("mm video: feature buffer does not match Qwen grids".into());
    }
    Ok(())
}

fn process_qwen_video(
    ctx: &Context,
    bytes: &[u8],
    video: crate::message::config::VideoSpec,
    metadata: VideoMetadata,
    patch_size: usize,
    budget: &mut FeatureBudget,
    features: &mut Vec<f32>,
) -> Result<([u32; 3], u64, Vec<f64>), String> {
    let clip_digest = ctx.family.image_digest(bytes);
    let limits = Some((video.min_pixels, video.max_pixels));
    let mut expected = 0usize;
    let mut next = 0usize;
    let mut pending: Option<(ProcessedItem, f64, [u32; 3])> = None;
    let mut pair_grid: Option<[u32; 3]> = None;
    let mut times = Vec::new();
    super::super::video::decode(bytes, metadata.device, &mut |frame| {
        check_frame(&frame, &mut expected, &mut next)?;
        let item = ctx.family.process_video_frame(
            frame.rgb,
            frame.height,
            frame.width,
            frame.sample_count,
            limits,
        )?;
        // Reject an individually impossible frame before pairing. The final
        // request-wide budget is checked when the pair is appended.
        let (frame_grid, _) = check_qwen_feature(&item, patch_size, 1)?;
        budget.check_item(&item)?;
        if frame.sample_index % 2 == 0 {
            if pending.is_some() {
                return Err("mm video: unpaired even frame".into());
            }
            pending = Some((item, frame.time_s, frame_grid));
        } else {
            let (first, first_time, first_grid) = pending
                .take()
                .ok_or_else(|| "mm video: odd frame has no first frame".to_string())?;
            if first_grid[1] != frame_grid[1] || first_grid[2] != frame_grid[2] {
                return Err("mm video: frame geometry changes within a pair".into());
            }
            let paired = pair_video_frames(first, item)?;
            let (grid, values) = take_qwen_feature(paired, patch_size, 2)?;
            if let Some(previous) = pair_grid {
                if previous[1] != grid[1] || previous[2] != grid[2] {
                    return Err("mm video: pair geometry changes within a clip".into());
                }
            } else {
                pair_grid = Some(grid);
            }
            let midpoint = (first_time + frame.time_s) * 0.5;
            if !midpoint.is_finite() {
                return Err("mm video: non-finite pair timestamp".into());
            }
            times
                .try_reserve(1)
                .map_err(|error| format!("mm video: timestamp allocation failed: {error}"))?;
            times.push(midpoint);
            budget.append(features, values)?;
        }
        Ok(())
    })?;
    if expected == 0 || next != expected || pending.is_some() || times.len() * 2 != expected {
        return Err("mm video: decoder did not produce a complete even sample set".into());
    }
    let pair_grid = pair_grid.ok_or_else(|| "mm video: clip has no frame pairs".to_string())?;
    let temporal = u32::try_from(times.len())
        .map_err(|_| "mm video: too many frame pairs for Qwen grid".to_string())?;
    let grid = [temporal, pair_grid[1], pair_grid[2]];
    let hash = video_hash(ctx, metadata, clip_digest, u64::MAX, expected);
    Ok((grid, hash, times))
}

fn validate_mask(
    what: &str,
    mask: Option<&[bool]>,
    occurrences: usize,
    expected_real: usize,
) -> Result<(), String> {
    match mask {
        None if occurrences != expected_real => Err(format!(
            "mm video: prompt has {occurrences} real {what} placeholders but plan has {expected_real}"
        )),
        Some(mask) if mask.len() != occurrences => Err(format!(
            "mm video: {what}_slots has {} entries for {occurrences} placeholders",
            mask.len()
        )),
        Some(mask) => {
            let real = mask.iter().filter(|&&slot| slot).count();
            if real != expected_real {
                Err(format!(
                    "mm video: {what}_slots marks {real} real placeholders but plan has {expected_real}"
                ))
            } else {
                Ok(())
            }
        }
        None => Ok(()),
    }
}

fn validate_qwen_slots(
    ids: &[i32],
    image_token_id: i32,
    video_token_id: i32,
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
) -> Result<(), String> {
    let image_occurrences = ids.iter().filter(|&&id| id == image_token_id).count();
    let video_occurrences = ids.iter().filter(|&&id| id == video_token_id).count();
    let images = plan
        .kinds
        .iter()
        .filter(|kind| **kind == MediaKind::Image)
        .count();
    let videos = plan
        .kinds
        .iter()
        .filter(|kind| **kind == MediaKind::Video)
        .count();
    validate_mask("image", image_slots, image_occurrences, images)?;
    validate_mask(
        "video",
        plan.video_slots.as_deref(),
        video_occurrences,
        videos,
    )?;
    let mut source = 0usize;
    let mut image_occurrence = 0usize;
    let mut video_occurrence = 0usize;
    for &id in ids {
        let (kind, real) = if id == image_token_id {
            let real = image_slots.map_or(true, |mask| mask[image_occurrence]);
            image_occurrence += 1;
            (MediaKind::Image, real)
        } else if id == video_token_id {
            let real = plan
                .video_slots
                .as_deref()
                .map_or(true, |mask| mask[video_occurrence]);
            video_occurrence += 1;
            (MediaKind::Video, real)
        } else {
            continue;
        };
        if real {
            let expected = plan
                .kinds
                .get(source)
                .ok_or_else(|| "mm video: more real placeholders than plan sources".to_string())?;
            if *expected != kind {
                return Err(format!(
                    "mm video: placeholder kind {kind:?} does not match plan kind {expected:?}"
                ));
            }
            source += 1;
        }
    }
    if source != plan.kinds.len() {
        return Err("mm video: not all planned sources have real placeholders".into());
    }
    Ok(())
}

fn extend_ids(output: &mut Vec<i32>, ids: &[i32]) -> Result<(), String> {
    output
        .try_reserve(ids.len())
        .map_err(|error| format!("mm video: prompt allocation failed: {error}"))?;
    output.extend_from_slice(ids);
    Ok(())
}

fn repeat_id(output: &mut Vec<i32>, id: i32, count: usize) -> Result<(), String> {
    let new_len = output
        .len()
        .checked_add(count)
        .ok_or_else(|| "mm video: prompt length overflow".to_string())?;
    output
        .try_reserve(count)
        .map_err(|error| format!("mm video: prompt allocation failed: {error}"))?;
    output.resize(new_len, id);
    Ok(())
}

fn token_span(start: usize, end: usize) -> Result<(u32, u32), String> {
    if end < start {
        return Err("mm video: invalid token span".into());
    }
    Ok((
        u32::try_from(start).map_err(|_| "mm video: token span exceeds u32".to_string())?,
        u32::try_from(end).map_err(|_| "mm video: token span exceeds u32".to_string())?,
    ))
}

fn expand_qwen(
    ctx: &Context,
    ids: &[i32],
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
    sources: &[QwenSource],
    video: crate::message::config::VideoSpec,
    image_token_id: i32,
    merge_size: usize,
) -> Result<(Vec<i32>, Vec<(u32, u32)>, Vec<Vec<(u32, u32)>>), String> {
    let tokenizer = ctx.tokenizer.as_ref().ok_or_else(|| {
        "skip_tokenizer_init is set: video timestamps require a tokenizer".to_string()
    })?;
    let mut output = Vec::new();
    output
        .try_reserve(ids.len())
        .map_err(|error| format!("mm video: prompt allocation failed: {error}"))?;
    let mut offsets = vec![None; plan.kinds.len()];
    let mut row_offsets = vec![Vec::new(); plan.kinds.len()];
    let mut source_index = 0usize;
    let mut image_occurrence = 0usize;
    let mut video_occurrence = 0usize;
    for &id in ids {
        let (kind, real) = if id == image_token_id {
            let real = image_slots.map_or(true, |mask| mask[image_occurrence]);
            image_occurrence += 1;
            (MediaKind::Image, real)
        } else if id == video.video_token_id {
            let real = plan
                .video_slots
                .as_deref()
                .map_or(true, |mask| mask[video_occurrence]);
            video_occurrence += 1;
            (MediaKind::Video, real)
        } else {
            output.push(id);
            continue;
        };
        if !real {
            output.push(id);
            continue;
        }
        let source = sources
            .get(source_index)
            .ok_or_else(|| "mm video: placeholder has no processed source".to_string())?;
        match (kind, source) {
            (MediaKind::Image, QwenSource::Image { grid, .. }) => {
                let count = tokens_per_grid(*grid, merge_size)?;
                let start = output.len();
                repeat_id(&mut output, image_token_id, count)?;
                let end = output.len() - 1;
                offsets[source_index] = Some(token_span(start, end)?);
            }
            (MediaKind::Video, QwenSource::Video { grid, times, .. }) => {
                let count = tokens_per_grid(*grid, merge_size)?;
                for &time in times {
                    let timestamp = encode_fragment(tokenizer.as_ref(), &timestamp_text(time))?;
                    extend_ids(&mut output, &timestamp)?;
                    repeat_id(&mut output, video.vision_start_token_id, 1)?;
                    let start = output.len();
                    repeat_id(&mut output, video.video_token_id, count)?;
                    let end = output.len() - 1;
                    let span = token_span(start, end)?;
                    if row_offsets[source_index].is_empty() {
                        offsets[source_index] = Some(span);
                    }
                    row_offsets[source_index].push(span);
                    repeat_id(&mut output, video.vision_end_token_id, 1)?;
                }
            }
            _ => return Err("mm video: processed source kind does not match placeholder".into()),
        }
        source_index += 1;
    }
    if source_index != sources.len() {
        return Err("mm video: not all processed sources were placed".into());
    }
    let offsets = offsets
        .into_iter()
        .enumerate()
        .map(|(index, offset)| {
            offset.ok_or_else(|| format!("mm video: source {index} has no token offset"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((output, offsets, row_offsets))
}

struct MistralFrame {
    item: ProcessedItem,
    hash: u64,
    time_s: f64,
}

struct MistralSource {
    video: bool,
    frames: Vec<MistralFrame>,
}

fn process_mistral(
    ctx: &Context,
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
    input_ids: Vec<i32>,
    encoded: Vec<Cow<'_, [u8]>>,
) -> Result<WorkerOutput, String> {
    let metadata = ctx.video_metadata;
    validate_mistral_slots(&input_ids, plan, image_slots)?;
    let fingerprint = ctx
        .cache
        .as_ref()
        .and_then(|_| ctx.family.processor_fingerprint());
    let mut budget = FeatureBudget::default();
    let mut sources = Vec::new();
    sources
        .try_reserve(plan.kinds.len())
        .map_err(|error| format!("mm video: source allocation failed: {error}"))?;
    for (kind, bytes) in plan.kinds.iter().zip(encoded.iter()) {
        match kind {
            MediaKind::Image => {
                let (item, hash) = still(ctx, bytes.as_ref(), fingerprint)?;
                budget.add_item(&item)?;
                sources.push(Some(MistralSource {
                    video: false,
                    frames: vec![MistralFrame {
                        item,
                        hash,
                        time_s: 0.0,
                    }],
                }));
            }
            MediaKind::Video => {
                let clip_digest = ctx.family.image_digest(bytes.as_ref());
                let mut expected = 0usize;
                let mut next = 0usize;
                let mut frames = Vec::new();
                super::super::video::decode(bytes.as_ref(), metadata.device, &mut |frame| {
                    check_frame(&frame, &mut expected, &mut next)?;
                    let item = ctx.family.process_video_frame(
                        frame.rgb,
                        frame.height,
                        frame.width,
                        frame.sample_count,
                        None,
                    )?;
                    budget.add_item(&item)?;
                    frames
                        .try_reserve(1)
                        .map_err(|error| format!("mm video: frame allocation failed: {error}"))?;
                    frames.push(MistralFrame {
                        hash: video_hash(
                            ctx,
                            metadata,
                            clip_digest,
                            frame.sample_index as u64,
                            expected,
                        ),
                        item,
                        time_s: frame.time_s,
                    });
                    Ok(())
                })?;
                if expected == 0 || next != expected || frames.len() != expected {
                    return Err("mm video: decoder did not produce a complete sample set".into());
                }
                sources.push(Some(MistralSource {
                    video: true,
                    frames,
                }));
            }
        }
    }
    let output = expand_mistral(ctx, &input_ids, plan, image_slots, sources)?;
    if output.features.len().checked_mul(4) != Some(budget.used) {
        return Err("mm video: Mistral feature buffer does not match processed frames".into());
    }
    Ok(output)
}

fn validate_mistral_slots(
    ids: &[i32],
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
) -> Result<(), String> {
    if plan
        .video_slots
        .as_ref()
        .is_some_and(|mask| !mask.is_empty())
    {
        return Err("mm video: Mistral5 uses IMG slots, not video_slots".into());
    }
    let occurrences = ids.iter().filter(|&&id| id == special::IMG).count();
    validate_mask("image", image_slots, occurrences, plan.kinds.len())
}

fn expand_mistral(
    ctx: &Context,
    ids: &[i32],
    plan: &VideoPlan,
    image_slots: Option<&[bool]>,
    mut sources: Vec<Option<MistralSource>>,
) -> Result<WorkerOutput, String> {
    let tokenizer = ctx.tokenizer.as_ref().ok_or_else(|| {
        "skip_tokenizer_init is set: video timestamps require a tokenizer".to_string()
    })?;
    let spec = ctx
        .mistral5
        .ok_or_else(|| "mm video: Mistral5 spec is missing".to_string())?;
    let mut output_ids = Vec::new();
    output_ids
        .try_reserve(ids.len())
        .map_err(|error| format!("mm video: prompt allocation failed: {error}"))?;
    let mut output_slots = Vec::new();
    let mut items = Vec::new();
    let mut geometries = Vec::new();
    let mut source_index = 0usize;
    let mut occurrence = 0usize;
    for &id in ids {
        if id != special::IMG {
            output_ids.push(id);
            continue;
        }
        let real = image_slots.map_or(true, |mask| mask[occurrence]);
        occurrence += 1;
        if !real {
            output_ids.push(id);
            output_slots.push(false);
            continue;
        }
        let source = sources
            .get_mut(source_index)
            .and_then(Option::take)
            .ok_or_else(|| "mm video: placeholder has no processed source".to_string())?;
        let is_video = plan.kinds[source_index] == MediaKind::Video;
        if source.video != is_video {
            return Err("mm video: Mistral source kind does not match plan".into());
        }
        if !is_video && source.frames.len() != 1 {
            return Err("mm video: still source has an invalid frame count".into());
        }
        for frame in source.frames {
            if is_video {
                let timestamp = encode_fragment(tokenizer.as_ref(), &timestamp_text(frame.time_s))?;
                extend_ids(&mut output_ids, &timestamp)?;
            }
            output_ids.push(special::IMG);
            output_slots.push(true);
            let ProcessedItem {
                feature,
                aux,
                geometry,
            } = frame.item;
            geometries.push(geometry);
            items.push(OutputItem {
                feature,
                aux,
                hash: frame.hash,
            });
        }
        source_index += 1;
    }
    if source_index != plan.kinds.len() {
        return Err("mm video: not all Mistral sources were placed".into());
    }
    let layout = ctx
        .family
        .layout(&output_ids, &geometries, Some(output_slots.as_slice()))?;
    let expanded = token_layout::apply_layout(&output_ids, &layout, items.len())?;
    let positions =
        ctx.family
            .positions(expanded.input_ids.len(), &expanded.offsets, &geometries)?;
    let output = Output {
        input_ids: expanded.input_ids,
        items,
        offsets: expanded.offsets,
        positions,
    };
    let drain = sglang_mm::mistral5::pack_drain(spec, output)?;
    Ok(WorkerOutput {
        input_ids: drain.input_ids,
        features: drain.features,
        grids: drain.shapes,
        hashes: drain.hashes,
        offsets: Vec::new(),
        row_offsets: drain.row_offsets,
        image_sizes: drain.image_sizes,
        mrope: Vec::new(),
        mrope_delta: 0,
    })
}
