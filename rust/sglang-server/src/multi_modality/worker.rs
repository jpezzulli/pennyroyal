//! The worker pool: drain MM requests, run the `sglang-mm` pipeline, park
//! the result buffers.

mod video;

use std::sync::{Arc, OnceLock, Weak};

use super::sidecar::{FeatureStore, MmSidecarEntry, Sidecar, park_features_in_shm};
use crate::message::config::MmSpec;
use crate::message::ids::Rid;
use crate::message::request::{MmRequest, MmWorkItem};
use crate::tokenizer_manager::tokenizer::TextTokenizer;
use crate::tokenizer_manager::wiring::TmEvent;
use crate::utils::runtime::Runnable;

/// Python parity: caller hashes override the computed ones so an external
/// router's keys align with the prefix cache. A length mismatch or malformed
/// entry warns and keeps the computed hash — never blocks the request.
fn apply_caller_hashes(hashes: &mut [u64], caller: &[String]) {
    if caller.is_empty() {
        return;
    }
    if caller.len() != hashes.len() {
        tracing::warn!(
            caller = caller.len(),
            items = hashes.len(),
            "mm_hashes length != mm item count; ignoring caller hashes"
        );
        return;
    }
    for (hash, entry) in hashes.iter_mut().zip(caller) {
        match parse_caller_hash(entry) {
            Some(v) => *hash = v,
            None => tracing::warn!(%entry, "malformed mm_hashes entry; keeping computed hash"),
        }
    }
}

/// Hex of any width, as Python's `int(hex_hash, 16)` takes it (a full SHA-256
/// being the common case), keeping the low 64 bits — only the low 30 are
/// observable, through `_compute_pad_value`.
fn parse_caller_hash(entry: &str) -> Option<u64> {
    let hex = entry.strip_prefix("0x").unwrap_or(entry);
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(&hex[hex.len().saturating_sub(16)..], 16).ok()
}

/// The API starts before the model supplies its image processor. Each runtime
/// publishes its own worker context here without keeping the pool alive.
pub(crate) type ContextSlot = Arc<OnceLock<Weak<Context>>>;

#[derive(Clone, Copy, Default)]
pub(crate) struct VideoMetadata {
    pub video: Option<crate::message::config::VideoSpec>,
    pub qwen_image_token_id: Option<i32>,
    pub qwen_patch_size: Option<usize>,
    pub qwen_temporal_patch_size: Option<usize>,
    pub merge_size: Option<usize>,
    pub device: Option<u32>,
}

/// Shared state of the mm path, built once at `start_mm_workers`.
pub struct Context {
    pub family: Box<dyn sglang_mm::pipeline::MmFamilyProcessor>,
    /// Native v15 drains CHW pixels and row spans, not a Qwen M-RoPE grid.
    pub(crate) mistral5: Option<sglang_mm::mistral5::Mistral5Spec>,
    pub(crate) video_metadata: VideoMetadata,
    /// `None` under `skip_tokenizer_init` (requests must carry `input_ids`).
    pub tokenizer: Option<Arc<dyn TextTokenizer>>,
    pub sidecar: Sidecar,
    /// Park feature buffers in POSIX shm. Set by the Python launcher
    /// (`NativeMmHost._use_feature_shm`) exactly when the scheduler broadcasts
    /// across TP ranks and will unwrap `ShmPointerMMData`.
    pub feature_shm: bool,
    /// Reusable per-image preprocessing outputs, shared by the whole pool (one
    /// `Context` per pool, so its byte budget bounds the pool rather than a
    /// thread). `None` unless the private `SGL_MM_RS_CACHE_BYTES` knob (or its
    /// `SGLANG_MM_RS_CACHE_BYTES` replacement) is set: the production default
    /// stays uncached. The legacy key wins when both are set.
    pub cache: Option<sglang_mm::cache::MmPreprocessCache>,
}

/// Byte budget for the shared preprocessing cache, from the private
/// `SGL_MM_RS_CACHE_BYTES` knob or, when that key is absent,
/// `SGLANG_MM_RS_CACHE_BYTES` (unset, invalid or `0` → off, as
/// `SGL_MM_RS_THREADS` is read by `sglang-mm`). Deliberately not a `MmSpec`
/// field: the comparison runs before anything about it is public configuration.
fn cache_from_env() -> Option<sglang_mm::cache::MmPreprocessCache> {
    let key = if std::env::var_os("SGL_MM_RS_CACHE_BYTES").is_none() {
        "SGLANG_MM_RS_CACHE_BYTES"
    } else {
        "SGL_MM_RS_CACHE_BYTES"
    };
    cache_from_budget(crate::utils::environ::env_u64(key, 0))
}

/// The knob's value → cache mapping. `0` is off; a budget too wide for `usize`
/// saturates rather than wrapping to something tiny.
fn cache_from_budget(bytes: u64) -> Option<sglang_mm::cache::MmPreprocessCache> {
    let bytes = usize::try_from(bytes).unwrap_or(usize::MAX);
    (bytes > 0).then(|| sglang_mm::cache::MmPreprocessCache::new(bytes))
}

impl Context {
    pub fn new(
        spec: MmSpec,
        tokenizer: Option<Arc<dyn TextTokenizer>>,
        sidecar: Sidecar,
    ) -> Result<Self, String> {
        Self::new_inner(spec, tokenizer, sidecar, None)
    }

    /// CUDA startup shares one native image device across the whole MM pool.
    /// CPU startup takes the `None` branch and never probes a driver/library.
    pub fn new_cuda(
        spec: MmSpec,
        tokenizer: Option<Arc<dyn TextTokenizer>>,
        sidecar: Sidecar,
        device: u32,
    ) -> Result<Self, String> {
        Self::new_inner(spec, tokenizer, sidecar, Some(device))
    }

    fn new_inner(
        spec: MmSpec,
        tokenizer: Option<Arc<dyn TextTokenizer>>,
        sidecar: Sidecar,
        device: Option<u32>,
    ) -> Result<Self, String> {
        use crate::tokenizer_manager::tekken::special;
        use sglang_mm::registry::PipelineSpec;
        let mistral5 = match &spec.pipeline {
            PipelineSpec::QwenVl(_) => None,
            PipelineSpec::Mistral5(v) => {
                if (
                    v.image_token_id,
                    v.image_break_token_id,
                    v.image_end_token_id,
                ) != (special::IMG, special::IMG_BREAK, special::IMG_END)
                {
                    return Err("mistral5: image markers disagree with the native renderer".into());
                }
                Some(*v)
            }
        };
        let (qwen_image_token_id, qwen_patch_size, qwen_temporal_patch_size, merge_size) =
            match &spec.pipeline {
                PipelineSpec::QwenVl(v) => (
                    Some(v.image_token_id),
                    Some(v.patch_size),
                    Some(v.temporal_patch_size),
                    Some(v.merge_size),
                ),
                PipelineSpec::Mistral5(_) => (None, None, None, None),
            };
        let video_metadata = VideoMetadata {
            video: spec.video,
            qwen_image_token_id,
            qwen_patch_size,
            qwen_temporal_patch_size,
            merge_size,
            device,
        };
        let family = match device {
            Some(device) => {
                let qwen = matches!(&spec.pipeline, PipelineSpec::QwenVl(_));
                let images = Arc::new(super::image_cuda::CudaImages::new(device, qwen)?);
                sglang_mm::registry::build_pipeline_with_device(spec.pipeline, images)?
            }
            None => sglang_mm::registry::build_pipeline(spec.pipeline)?,
        };
        Ok(Self {
            mistral5,
            video_metadata,
            family,
            tokenizer,
            sidecar,
            feature_shm: spec.feature_shm,
            cache: cache_from_env(),
        })
    }

    /// Counting and generation must use the same processor, cache, tokenizer
    /// and image-slot mask. Only a generation packs and parks the features.
    pub(crate) fn preprocess(
        &self,
        mut work: MmWorkItem,
    ) -> Result<sglang_mm::driver::Output, String> {
        let image_slots = work.image_slots.take();
        let input = super::payload::to_mm_input(work)?;
        if self.mistral5.is_some() && input.input_ids.as_ref().is_none_or(Vec::is_empty) {
            return Err("mistral5 images require native prompt IDs".into());
        }
        sglang_mm::driver::process_cached_with_slots(
            self.family.as_ref(),
            input,
            self.cache.as_ref(),
            image_slots.as_deref(),
            |text| {
                let tokenizer = self.tokenizer.as_ref().ok_or_else(|| {
                    "skip_tokenizer_init is set: multimodal text prompts require input_ids"
                        .to_string()
                })?;
                tokenizer.encode(text).map_err(|error| error.to_string())
            },
        )
    }
}

/// Run the pipeline for one request. `Ok` returns the final expanded ids, the
/// buffers already parked; `Err` rejects the request back to the client.
fn process(ctx: &Context, rid: &Rid, mut work: MmWorkItem) -> Result<Vec<i32>, String> {
    let caller_hashes = std::mem::take(&mut work.mm_hashes);
    let store = |features: Vec<f32>, shapes: &[[u32; 3]]| {
        if ctx.feature_shm {
            park_features_in_shm(&features, shapes)
        } else {
            FeatureStore::Inline(features)
        }
    };
    if work.video_plan.is_some() {
        let video::WorkerOutput {
            input_ids,
            features,
            grids,
            hashes,
            offsets,
            row_offsets,
            image_sizes,
            mrope,
            mrope_delta,
        } = video::process(ctx, work)?;
        let mut entry = MmSidecarEntry {
            features: store(features, &grids),
            grids,
            hashes,
            offsets,
            row_offsets,
            image_sizes,
            mrope,
            mrope_delta,
        };
        apply_caller_hashes(&mut entry.hashes, &caller_hashes);
        ctx.sidecar.park(rid.as_str().to_owned(), entry);
        return Ok(input_ids);
    }
    let output = ctx.preprocess(work)?;
    let (input_ids, mut entry) = if let Some(spec) = ctx.mistral5 {
        let drain = sglang_mm::mistral5::pack_drain(spec, output)?;
        (
            drain.input_ids,
            MmSidecarEntry {
                features: store(drain.features, &drain.shapes),
                grids: drain.shapes,
                hashes: drain.hashes,
                row_offsets: drain.row_offsets,
                image_sizes: drain.image_sizes,
                offsets: vec![],
                mrope: vec![],
                mrope_delta: 0,
            },
        )
    } else {
        let drain = sglang_mm::qwen_vl::pack_drain(output)?;
        (
            drain.input_ids,
            MmSidecarEntry {
                features: store(drain.features, &drain.grids),
                grids: drain.grids,
                hashes: drain.hashes,
                offsets: drain.offsets,
                row_offsets: vec![],
                image_sizes: vec![],
                mrope: drain.mrope,
                mrope_delta: drain.mrope_delta,
            },
        )
    };
    apply_caller_hashes(&mut entry.hashes, &caller_hashes);
    ctx.sidecar.park(rid.as_str().to_owned(), entry);
    Ok(input_ids)
}

/// One MM worker, spawned via `Runtime::spawn_mm_pool` (which owns the
/// pinning policy for this pool — see its docs).
pub struct MmWorker {
    rx: flume::Receiver<MmRequest>,
    tm: flume::Sender<TmEvent>,
    ctx: Arc<Context>,
}

impl MmWorker {
    pub fn new(
        rx: flume::Receiver<MmRequest>,
        tm: flume::Sender<TmEvent>,
        ctx: Arc<Context>,
    ) -> Self {
        Self { rx, tm, ctx }
    }
}

impl Runnable for MmWorker {
    /// Drain until the mm channel closes (to-scheduler drops its sender on
    /// shutdown). One request at a time, so the pool size bounds MM
    /// concurrency; an error rejects the request back to the client.
    fn run(self) {
        while let Ok(req) = self.rx.recv() {
            let rid = req.rid;
            let event = match process(&self.ctx, &rid, req.work) {
                Ok(input_ids) => {
                    tracing::debug!(%rid, tokens = input_ids.len(), "mm: processed");
                    TmEvent::MmEncoded { rid, input_ids }
                }
                Err(message) => {
                    tracing::warn!(%rid, %message, "mm processing rejected");
                    TmEvent::MmFailed { rid, message }
                }
            };
            if self.tm.send(event).is_err() {
                return; // to-scheduler gone: shutdown
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The knob's value → cache mapping, read straight from an argument: this
    /// test binary runs every server test in threads, so it must not mutate the
    /// shared process environment. Parsing/defaults of the variable itself are
    /// already covered by `utils::environ`.
    #[test]
    fn only_a_byte_count_turns_the_cache_on() {
        assert!(cache_from_budget(0).is_none(), "the production default");

        let cache = cache_from_budget(4096).expect("a byte count turns reuse on");
        assert!(cache.is_enabled() && cache.is_empty());
        assert_eq!(cache.budget_bytes(), 4096);

        // An unparsable value reaches this as the default 0 (off, with a warn),
        // and an absurd one saturates instead of wrapping to a tiny budget.
        assert_eq!(
            cache_from_budget(u64::MAX).map(|cache| cache.budget_bytes()),
            Some(usize::MAX)
        );
    }

    /// Caller hashes override computed ones; mismatched lengths and malformed
    /// entries fall back per item, never reject (Python parity).
    #[test]
    fn caller_hashes_override_with_fallback() {
        let mut hashes = vec![1, 2, 3];
        apply_caller_hashes(&mut hashes, &[]);
        assert_eq!(hashes, [1, 2, 3]);

        apply_caller_hashes(&mut hashes, &["ff".into()]); // length mismatch
        assert_eq!(hashes, [1, 2, 3]);

        apply_caller_hashes(&mut hashes, &["ff".into(), "not-hex".into(), "0x10".into()]);
        assert_eq!(hashes, [0xff, 2, 0x10]);
    }

    /// A full SHA-256 (what routers send) keeps its low 64 bits rather than
    /// falling back, so the pad value matches Python's wide `int`.
    #[test]
    fn caller_hashes_accept_arbitrary_width() {
        let sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let mut hashes = vec![1];
        apply_caller_hashes(&mut hashes, &[sha256.into()]);
        assert_eq!(hashes, [0xa495991b7852b855]);
        assert_eq!(hashes[0] % (1 << 30), 944_945_237); // int(sha256, 16) % (1 << 30)

        // Width alone is never malformed; a non-hex digit still is.
        assert_eq!(parse_caller_hash(&"f".repeat(64)), Some(u64::MAX));
        assert_eq!(parse_caller_hash("0x"), None);
        assert_eq!(parse_caller_hash(""), None);
    }
}
