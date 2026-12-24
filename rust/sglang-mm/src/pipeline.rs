//! The model-family seam of the server MM pipeline.
//!
//! Design rule: **families produce data, the driver owns control flow.** A
//! family never sees the request loop, the thread pool, or the failure
//! protocol — it implements [`MmFamilyProcessor`], turning decoded media into
//! named tensors and describing its prompt geometry as a [`TokenLayout`]
//! value. `driver::process` applies the layout mechanically, so expansion,
//! per-item offsets, and position inputs all derive from one declarative
//! structure and every family gets identical failure semantics for free.

/// Typed tensor payload. Grows a variant per dtype actually produced by a
/// family — not speculatively.
///
/// `Clone` is what lets [`crate::cache`] hand a request its own copy of a
/// resident item instead of aliasing cache-owned memory.
#[derive(Clone)]
pub enum TensorData {
    F32(Vec<f32>),
    I64(Vec<i64>),
}

#[derive(Clone)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: TensorData,
}

/// Named auxiliary tensors that reach the model runner as kwargs — the Rust
/// analogue of Python's `MultimodalDataItem.model_specific_data`, e.g. qwen's
/// `image_grid_thw`.
pub type NamedTensors = Vec<(String, Tensor)>;

/// One decoded media item handed to [`MmFamilyProcessor::process_item`].
/// Grows a variant per modality as families that need it are ported.
pub enum DecodedMedia {
    /// HWC u8 RGB.
    Image {
        rgb: Vec<u8>,
        height: usize,
        width: usize,
    },
}

/// Family-internal geometry of one processed item, consumed by
/// [`MmFamilyProcessor::layout`] / [`MmFamilyProcessor::positions`]. Grows a
/// variant per family style; the driver never interprets it.
#[derive(Clone, Debug)]
pub enum Geometry {
    /// `[t, h, w]` patch grid (`t` = 1 for still images).
    Grid([u32; 3]),
}

/// One processed media item, mirroring Python's `MultimodalDataItem`: the
/// primary feature tensor, named auxiliary tensors, and the geometry the
/// family's own `layout`/`positions` hooks need.
#[derive(Clone)]
pub struct ProcessedItem {
    /// The model's feature tensor for this item (qwen: `pixel_values`).
    pub feature: Tensor,
    pub aux: NamedTensors,
    pub geometry: Geometry,
}

/// The tokens one media item occupies in the expanded prompt.
pub enum TokenPattern {
    /// N copies of one placeholder id (qwen-style).
    Repeat { id: i32, n: usize },
    /// An explicit id sequence — tile markers, row separators, wrapper
    /// tokens (minicpm/internvl-style structured expansions).
    Explicit(Vec<i32>),
}

/// One span of the expanded prompt.
pub enum Segment {
    /// Copy `src` (a range into the original ids) verbatim.
    Text(std::ops::Range<usize>),
    /// Media item `item`'s token span.
    Media { item: usize, pattern: TokenPattern },
}

/// Prompt geometry as data: the family *describes* the expansion, the driver
/// *applies* it (`common::token_layout::apply_layout`) — deriving final input ids
/// and per-item offsets, and validating that every item is placed exactly
/// once.
pub struct TokenLayout {
    pub segments: Vec<Segment>,
}

/// Modalities a family accepts; the server's message layer rejects anything
/// a family does not declare.
#[derive(Clone, Copy, Debug, Default)]
pub struct Capabilities {
    pub video: bool,
    pub audio: bool,
}

/// One resized axis, using the same fixed-point coefficients as the CPU resize.
#[derive(Clone, Copy)]
pub struct ResizeAxis<'a> {
    pub bounds: &'a [(usize, usize)],
    pub weights: &'a [i32],
    pub ksize: usize,
    pub precision: u32,
}

/// Encoded JPEG or packed HWC RGB8, plus Qwen's resize and patch parameters.
#[derive(Clone, Copy)]
pub struct QwenImage<'a> {
    pub bytes: &'a [u8],
    pub jpeg: bool,
    pub height: usize,
    pub width: usize,
    pub out_h: usize,
    pub out_w: usize,
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
    pub lut: &'a [[f32; 256]; 3],
    pub horizontal: Option<ResizeAxis<'a>>,
    pub vertical: Option<ResizeAxis<'a>>,
}

/// Four cubic taps for one output coordinate on one axis.
#[derive(Clone, Copy)]
pub struct CubicTap {
    pub indices: [usize; 4],
    pub weights: [f32; 4],
}

/// Family-decoded HWC RGB8 and Mistral5's float32 cubic resize/normalize inputs.
#[derive(Clone, Copy)]
pub struct MistralImage<'a> {
    pub rgb: &'a [u8],
    pub height: usize,
    pub width: usize,
    pub horizontal: &'a [CubicTap],
    pub vertical: &'a [CubicTap],
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

/// Native image transforms. Implementations must explicitly pack their device
/// inputs; no Rust slice representation is part of this interface.
pub trait ImageDevice: Send + Sync {
    /// `Ok(None)` only for an unsupported JPEG format/bitstream. The caller
    /// then performs the family CPU decode and retries with `jpeg=false`.
    fn qwen(&self, image: QwenImage<'_>) -> Result<Option<Vec<f32>>, String>;
    fn mistral(&self, image: MistralImage<'_>) -> Result<Vec<f32>, String>;
}

/// Domain-separate CUDA outputs from CPU outputs in both cache and scheduler
/// identities. The domain is part of the digest, not just the processor spec.
pub(crate) fn cuda_image_digest(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"sglang-mm/cuda-image-device/v1\0");
    hasher.update(bytes);
    *hasher.finalize().as_bytes()
}

/// Position scheme of the expanded prompt.
pub enum PositionOutput {
    /// Plain sequential positions — the scheduler needs nothing extra.
    Rope1D,
    /// M-RoPE: flattened row-major `[3, input_len]` positions + the position
    /// delta (`max + 1 - input_len`).
    MRope { positions: Vec<i64>, delta: i64 },
}

/// The per-model-family hooks of the server pipeline. Adding a family =
/// implementing this in `src/<model>/mod.rs` and adding its `family` arm to
/// [`crate::registry::pipeline_from_spec`]. All parameters come from the
/// runtime spec JSON (resolved from the HF config on the Python side);
/// nothing is hardcoded per model.
pub trait MmFamilyProcessor: Send + Sync {
    /// Convert encoded input to HWC RGB. A family with a different alpha
    /// or sample-depth convention must apply it before information is lost.
    fn decode_image(&self, bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
        crate::common::decode_rgb(bytes)
    }

    /// Decode and preprocess one encoded image. Families with a native device
    /// override this to reuse their existing geometry and tensor construction.
    fn process_image(&self, bytes: &[u8]) -> Result<ProcessedItem, String> {
        let (rgb, height, width) = self.decode_image(bytes)?;
        self.process_item(&DecodedMedia::Image { rgb, height, width })
    }

    /// Content identity used for cache lookup and the reported image hash.
    /// CPU remains the original raw-byte BLAKE3 digest; CUDA families override
    /// this with a domain-separated digest so their outputs cannot be reused
    /// for CPU results.
    fn image_digest(&self, bytes: &[u8]) -> [u8; 32] {
        crate::common::content_digest(bytes)
    }

    /// Modalities beyond images this family accepts. Default: images only.
    fn capabilities(&self) -> Capabilities {
        Capabilities::default()
    }

    /// Preprocess one decoded video frame. `frame_count` is the sampled clip
    /// length; families without temporal video support reject it explicitly.
    fn process_video_frame(
        &self,
        rgb: &[u8],
        height: usize,
        width: usize,
        frame_count: usize,
        video_limits: Option<(usize, usize)>,
    ) -> Result<ProcessedItem, String> {
        let _ = (rgb, height, width, frame_count, video_limits);
        Err("video frame processing is not implemented for this family".into())
    }

    /// Preprocess one decoded media item: the model's HF processor
    /// equivalent (resize/tile/normalize/patchify → named tensors) plus the
    /// geometry `layout`/`positions` will need.
    fn process_item(&self, media: &DecodedMedia) -> Result<ProcessedItem, String>;

    /// Everything about this processor that changes the output of
    /// [`process_item`](Self::process_item), folded into one `u64` for
    /// [`crate::cache`] identity. `None` (the default) opts the family out of
    /// cross-request reuse entirely.
    ///
    /// Implementations must fold in **every** knob `process_item` reads: a
    /// setting change that leaves the fingerprint alone serves stale features.
    fn processor_fingerprint(&self) -> Option<u64> {
        None
    }

    /// Describe how the prompt expands around the processed items (in
    /// prompt order). Sees the full original prompt and all items, so
    /// structured schemes (tile markers, separators) are expressible.
    /// `image_slots`, when present, marks which placeholder occurrences are
    /// real images vs literal text tokens (see
    /// [`crate::common::token_layout::layout_by_placeholder`]).
    fn layout(
        &self,
        input_ids: &[i32],
        items: &[Geometry],
        image_slots: Option<&[bool]>,
    ) -> Result<TokenLayout, String>;

    /// Positions for the expanded prompt. Families without a custom scheme
    /// keep the default.
    fn positions(
        &self,
        input_len: usize,
        offsets: &[(u32, u32)],
        items: &[Geometry],
    ) -> Result<PositionOutput, String> {
        let _ = (input_len, offsets, items);
        Ok(PositionOutput::Rope1D)
    }
}
