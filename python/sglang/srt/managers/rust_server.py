"""Embedded Rust server lifecycle for the scheduler.

The Rust server replaces the Python api-server + `TokenizerManager` +
`DetokenizerManager` stack (hence this module sits beside them in `managers/`),
running them as Rust threads inside the scheduler process. This wrapper keeps
all `SGLANG_RUST_SERVER` plumbing — startup, CPU-core partitioning, the
typed `server_args` handoff, and control-response routing — out of `scheduler.py`. The
scheduler holds an `Optional[RustServer]` and delegates to it.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
from array import array
from itertools import chain
from math import prod
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, FrozenSet, List, Optional, Tuple

import msgspec

from sglang.srt.arg_groups.overrides import resolving_view
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
from sglang.srt.managers.utils import (
    MsgpackDecodeError,
    compute_num_reserved_tokens,
    msgpack_decode_explained,
)
from sglang.srt.runtime_context import (
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
)
from sglang.srt.utils.flatten import (
    FlatPairColumns,
    NestedRowColumns,
    RaggedPairColumns,
)
from sglang.version import __version__

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.managers.io_struct import BatchTokenIDOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.rust_extensions._server import MmSpec, Server, ServerArgs
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)


class NativeMmSpec(msgspec.Struct, frozen=True, kw_only=True):
    """Resolved parameters of the Qwen-VL native Rust MM pipeline,
    consumed by the Rust worker pool (as the typed extension ``MmSpec``, see
    :meth:`RustServer._build_mm_spec`), the ``_multimodal`` parity API
    (:meth:`rust_json`) and the drain adapter
    (:meth:`NativeMmHost.build_native_mm`)."""

    family: str
    feature_shm: bool
    image_token_id: int
    patch_size: int
    merge_size: int
    temporal_patch_size: int
    min_pixels: int
    max_pixels: int
    image_mean: Tuple[float, ...]
    image_std: Tuple[float, ...]
    # Which HF processor the Rust resize must reproduce bit-exactly, from
    # `NativeMmHost.NATIVE_IMAGE_PROCESSORS`.
    resample: str
    vision_start_token_id: Optional[int]
    vision_end_token_id: Optional[int]
    video_token_id: Optional[int]
    # Video-only pixel limits. None keeps the image-only spec unchanged.
    video_min_pixels: Optional[int] = None
    video_max_pixels: Optional[int] = None

    # Excluded from the image parity JSON; video limits use with_video.
    DRAIN_ONLY = (
        "vision_start_token_id",
        "vision_end_token_id",
        "video_token_id",
        "video_min_pixels",
        "video_max_pixels",
    )

    @property
    def feature_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size

    def rust_json(self) -> str:
        """The subset `sglang_mm::registry::pipeline_from_spec` parses — the
        JSON form the ``_multimodal`` parity API takes; the server itself is
        handed the typed ``MmSpec`` instead."""
        fields = (f for f in self.__struct_fields__ if f not in self.DRAIN_ONLY)
        return msgspec.json.encode({f: getattr(self, f) for f in fields}).decode()


class NativeMistral5MmSpec(msgspec.Struct, frozen=True, kw_only=True):
    """Image geometry and structural tokens shared by Tekken v15 and its tower."""

    feature_shm: bool
    image_token_id: int
    image_break_token_id: int
    image_end_token_id: int
    patch_size: int
    merge_size: int
    max_image_size: int


class NativeMmFamily(msgspec.Struct, frozen=True, kw_only=True):
    """Which registered HF image processors a Rust MM pipeline replaces."""

    name: str
    # The registered Python mm-processor the native pipeline replaces, as
    # "module:Class". Compared by identity, so an
    # SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE override still disables the native path.
    mm_processor: str
    # Model types whose image-only M-RoPE matches the family's fast path.
    model_types: FrozenSet[str]
    # HF image processors the native resize reproduces bit-exactly, each mapped
    # to the `resample` the Rust pipeline must use (see `NativeMmSpec.resample`).
    image_processors: Dict[str, str]

    def serves(self, mm_processor_cls: Any, model_type: Optional[str]) -> bool:
        module_name, _, class_name = self.mm_processor.partition(":")
        cls = getattr(importlib.import_module(module_name), class_name)
        return mm_processor_cls is cls and model_type in self.model_types


NATIVE_MM_FAMILIES: Tuple[NativeMmFamily, ...] = (
    NativeMmFamily(
        name="qwen_vl",
        mm_processor="sglang.srt.multimodal.processors.qwen_vl:QwenVLImageProcessor",
        model_types=frozenset(
            (
                "qwen2_vl",
                "qwen2_5_vl",
                "qwen3_vl",
                "qwen3_vl_moe",
                "qwen3_5",
                "qwen3_5_moe",
                "qwen4_exp",
            )
        ),
        image_processors={
            "Qwen2VLImageProcessor": "aten_u8",
            "Qwen2VLImageProcessorFast": "aten_u8",
            "Qwen2VLImageProcessorPil": "pil",
        },
    ),
)


def native_mm_family_for(
    mm_processor_cls: Any, model_type: Optional[str]
) -> Optional[NativeMmFamily]:
    """The declared family serving this model, or ``None`` — which
    :meth:`RustServer.launch` turns into a hard error (no Python fallback)."""
    return next(
        (f for f in NATIVE_MM_FAMILIES if f.serves(mm_processor_cls, model_type)), None
    )


class NativeMmHost:
    """Builds and validates the native Rust MM pipeline for one model.

    Construction registers the same ``mm_processor`` mapping the Python
    TokenizerManager would build — not to process requests (the Rust worker pool
    does that, GIL-free) but as the source of truth
    :meth:`resolve_native_spec` resolves the pipeline parameters from. At drain
    time :meth:`build_native_mm` wraps the Rust-produced buffers into the
    scheduler's ``MultimodalProcessorOutput``.

    There is no Python fallback: a model without a native spec fails at launch,
    and inputs outside the pipeline's scope are rejected per request.
    """

    # Rust mm-worker threads when --mm-processor-worker-num is 0. They are
    # GIL-free, so unlike the Python processor pool more than one always helps.
    AUTO_MM_WORKERS = 8

    def __init__(
        self,
        *,
        server_args: ServerArgs,
        model_config: ModelConfig,
        processor: Any = None,
    ):
        # Lazy: this class exists only for multimodal models under
        # SGLANG_RUST_SERVER.
        from sglang.srt.managers.multimodal_processor import import_processors
        from sglang.srt.managers.tokenizer_manager import get_processor_wrapper

        self.server_args = server_args
        self.model_config = model_config
        # Worker threads == max concurrently-processed mm requests.
        self.mm_workers = server_args.mm_processor_worker_num or self.AUTO_MM_WORKERS

        # The mapping the Python TokenizerManager builds in
        # init_tokenizer_and_processor. The caller's already-loaded HF
        # AutoProcessor is reused when available (identical construction args).
        import_processors("sglang.srt.multimodal.processors")
        if mm_process_pkg := envs.SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE.get():
            import_processors(mm_process_pkg, overwrite=True)
        self._processor = processor or get_processor_wrapper(self.server_args)

    def resolve_native_spec(self) -> NativeMmSpec | NativeMistral5MmSpec | None:
        """The native spec for this model, or ``None`` when it has no
        native pipeline (the launch gate turns that into a hard error).

        Carries only resolved settings — patch geometry, pixel limits,
        normalization, token ids — never the HF config, and is conservative by
        design: an unrecognized knob disables the native path rather than being
        approximated."""
        from sglang.srt.managers.multimodal_processor import get_mm_processor_cls

        hf_config = self.model_config.hf_config
        mm_processor_cls = get_mm_processor_cls(
            hf_config, self.server_args, model_config=self.model_config
        )
        if getattr(hf_config, "model_type", None) == "mistral5":
            # Tekken v15 owns its image encoder. There is no HF processor to
            # replace, and an external override must keep ownership of the path.
            return self._resolve_mistral5_spec() if mm_processor_cls is None else None
        family = native_mm_family_for(
            mm_processor_cls, getattr(hf_config, "model_type", None)
        )
        if family is None:
            return None
        ip = getattr(self._processor, "image_processor", None)
        resample = family.image_processors.get(type(ip).__name__)
        if resample is None:
            return None
        # The native pipeline always resizes, rescales by 1/255 and normalizes;
        # Rust's fused normalize constants assume that factor. Anything else
        # would silently produce different features.
        stages = ("do_resize", "do_rescale", "do_normalize")
        if not all(getattr(ip, stage, True) for stage in stages):
            return None
        if getattr(ip, "rescale_factor", None) != 1 / 255:
            return None

        # `--mm-process-config {"image": {...}}`: only pixel-limit overrides are
        # mirrored natively, anything else disables the pipeline.
        image_overrides = dict((get_mm().mm_process_config or {}).get("image", {}))
        if not set(image_overrides) <= {"min_pixels", "max_pixels"}:
            return None

        size = getattr(ip, "size", None) or {}
        min_pixels = image_overrides.get(
            "min_pixels", getattr(ip, "min_pixels", None) or size.get("shortest_edge")
        )
        max_pixels = image_overrides.get(
            "max_pixels", getattr(ip, "max_pixels", None) or size.get("longest_edge")
        )

        def video_pixel_limits(vp, ip, hf_config):
            """Return compatible native video limits, or None for image-only."""
            if vp is None or type(vp).__name__ != "Qwen3VLVideoProcessor":
                return None
            try:
                markers = (
                    hf_config.image_token_id,
                    hf_config.vision_start_token_id,
                    hf_config.vision_end_token_id,
                    hf_config.video_token_id,
                )
                video_resample = getattr(vp, "resample", 3)
                if video_resample is not None:
                    video_resample = getattr(video_resample, "value", video_resample)
                if (
                    vp.temporal_patch_size != 2
                    or ip.temporal_patch_size != 2
                    or vp.patch_size != ip.patch_size
                    or vp.merge_size != ip.merge_size
                    or vp.patch_size <= 0
                    or vp.merge_size <= 0
                    or not all(
                        getattr(vp, stage, True)
                        for stage in (
                            "do_resize",
                            "do_rescale",
                            "do_normalize",
                            "do_convert_rgb",
                        )
                    )
                    or getattr(vp, "rescale_factor", 1 / 255) != 1 / 255
                    or tuple(float(x) for x in vp.image_mean)
                    != tuple(float(x) for x in ip.image_mean)
                    or tuple(float(x) for x in vp.image_std)
                    != tuple(float(x) for x in ip.image_std)
                    or video_resample is None
                    or (
                        video_resample != 3 and str(video_resample).lower() != "bicubic"
                    )
                    or not all(
                        type(marker) is int and marker >= 0 for marker in markers
                    )
                    or len(set(markers)) != len(markers)
                ):
                    return None
                video_size = vp.size
                shortest_edge = (
                    video_size.get("shortest_edge")
                    if hasattr(video_size, "get")
                    else getattr(video_size, "shortest_edge", None)
                )
                longest_edge = (
                    video_size.get("longest_edge")
                    if hasattr(video_size, "get")
                    else getattr(video_size, "longest_edge", None)
                )
                min_pixels = int(shortest_edge)
                max_pixels = int(longest_edge)
                if not 0 < min_pixels <= max_pixels:
                    return None
                return min_pixels, max_pixels
            except (AttributeError, TypeError, ValueError, OverflowError):
                return None

        # A missing or mismatched video processor must not take down the
        # already-valid image pipeline. Only Flash-Next opts into video.
        video_min_pixels = video_max_pixels = None
        if getattr(hf_config, "model_type", None) == "qwen4_exp":
            video_overrides = (get_mm().mm_process_config or {}).get("video") or {}
            video_total_pixels = os.environ.get("VIDEO_MAX_PIXELS")
            unsupported = []
            if video_overrides:
                unsupported.append(
                    f"mm_process_config['video']={video_overrides!r} "
                    "(remove the mapping or use defaults)"
                )
            if video_total_pixels is not None:
                try:
                    if float(video_total_pixels) != 90_316_800:
                        unsupported.append(
                            f"VIDEO_MAX_PIXELS={video_total_pixels!r} "
                            "(unset it or use the native default 90316800)"
                        )
                except (TypeError, ValueError, OverflowError):
                    unsupported.append(
                        f"VIDEO_MAX_PIXELS={video_total_pixels!r} "
                        "(invalid; unset it or use 90316800)"
                    )
            if unsupported:
                logger.warning(
                    "rust server: native video disabled by unsupported setting(s): %s; "
                    "the viable image pipeline remains enabled",
                    "; ".join(unsupported),
                )
            else:
                video_min_pixels, video_max_pixels = video_pixel_limits(
                    getattr(self._processor, "video_processor", None), ip, hf_config
                ) or (None, None)
        try:
            spec = NativeMmSpec(
                family=family.name,
                feature_shm=self._use_feature_shm(),
                image_token_id=hf_config.image_token_id,
                patch_size=ip.patch_size,
                merge_size=ip.merge_size,
                temporal_patch_size=ip.temporal_patch_size,
                min_pixels=int(min_pixels),
                max_pixels=int(max_pixels),
                image_mean=tuple(float(x) for x in ip.image_mean),
                image_std=tuple(float(x) for x in ip.image_std),
                resample=resample,
                vision_start_token_id=getattr(hf_config, "vision_start_token_id", None),
                vision_end_token_id=getattr(hf_config, "vision_end_token_id", None),
                video_token_id=getattr(hf_config, "video_token_id", None),
                video_min_pixels=video_min_pixels,
                video_max_pixels=video_max_pixels,
            )
        except (AttributeError, TypeError):  # missing/odd processor attrs
            return None
        logger.info("rust server: native MM pipeline enabled (family=%s)", family.name)
        return spec

    def _resolve_mistral5_spec(self) -> NativeMistral5MmSpec | None:
        from transformers.tokenization_mistral_common import MistralCommonTokenizer

        from sglang.srt.configs.mistral5 import VLM_ARCH, Mistral5Config
        from sglang.srt.utils.hf_transformers.mistral_utils import (
            is_bare_tekken_checkpoint,
        )

        hf_config = self.model_config.hf_config
        if (
            not isinstance(hf_config, Mistral5Config)
            or hf_config.architectures != [VLM_ARCH]
            or getattr(hf_config, "language_model_only", False)
            or self.model_config.model_config_parser not in ("auto", "mistral")
            or get_model().load_format != "mistral"
            or get_mm().mm_process_config
            or resolving_view(self.server_args).chat_template is not None
            or self.server_args.skip_tokenizer_init
            or type(self._processor) is not MistralCommonTokenizer
        ):
            return None

        # The Rust formatter also selects v15 from a local bare Tekken source.
        source = Path(get_serving().tokenizer_path)
        tokenizer_dir = source if source.is_dir() else source.parent
        if not tokenizer_dir.is_dir() or not is_bare_tekken_checkpoint(tokenizer_dir):
            return None

        try:
            instruct = self._processor.tokenizer.instruct_tokenizer
            if instruct.tokenizer.version != "v15":
                return None
            encoder = instruct.image_encoder
            config = encoder.image_config
            markers = encoder.special_ids
            image_ids = (markers.img, markers.img_break, markers.img_end)
            geometry = (
                config.image_patch_size,
                config.spatial_merge_size,
                config.max_image_size,
            )
            vision = hf_config.vision_config
            # Match the structural tokens emitted by the native v15 renderer.
            if (
                image_ids != (10, 12, 13)
                or image_ids
                != (
                    hf_config.image_token_id,
                    hf_config.image_break_token_id,
                    hf_config.image_end_token_id,
                )
                or geometry
                != (vision.patch_size, vision.spatial_merge_size, vision.image_size)
                or vision.num_channels != 3
                or vision.mm_projector_id != "patch_merge"
            ):
                return None
        except AttributeError:
            return None

        if any(type(value) is not int or value <= 0 for value in geometry):
            return None

        logger.info("rust server: native MM pipeline enabled (family=mistral5)")
        return NativeMistral5MmSpec(
            feature_shm=self._use_feature_shm(),
            image_token_id=image_ids[0],
            image_break_token_id=image_ids[1],
            image_end_token_id=image_ids[2],
            patch_size=geometry[0],
            merge_size=geometry[1],
            max_image_size=geometry[2],
        )

    def _use_feature_shm(self) -> bool:
        """Whether to park feature buffers in POSIX shm rather than inline.

        On exactly when the drained request is broadcast across TP ranks *and*
        the receiver's ``unwrap_shm_features`` will materialize the stubs (its
        gates: non-default tensor transport, no ``skip_tokenizer_init``).

        Inline, the whole ~20 MB/image buffer rides ``broadcast_pyobj`` serially
        on the scheduler loop, so ranks 1..n start the TP-sharded ViT ~30 ms
        after rank 0 and every rank then stalls that long at the first
        collective. With shm the broadcast carries a ~100-byte stub and all ranks
        map in parallel — the transport the Python TokenizerManager already uses.
        Single-rank serving stays inline, where shm would only add a copy.
        """
        from sglang.srt.multimodal.transport import (
            determine_tensor_transport_mode,
        )

        return (
            get_parallel().config.tp_size > 1
            and determine_tensor_transport_mode() != "default"
            and not self.server_args.skip_tokenizer_init
        )

    @staticmethod
    def build_native_mm(spec: NativeMmSpec | NativeMistral5MmSpec, entry):
        """Drain-time adapter: wrap the Rust-produced buffers of one ``MmEncodeResult``
        into the scheduler's ``MultimodalProcessorOutput``. Wrapping only — load,
        resize, token expansion and any family-specific position work ran in Rust.

        Runs on the scheduler loop, so it must stay copy-free *and* hash-free:
        ``take_mm``'s numpy arrays own the Rust buffers, ``torch.from_numpy`` just
        views them, and each item's ``hash`` is worker-precomputed so
        ``set_pad_value`` skips ``hash_feature``. Any per-byte work here — memcpy,
        sha256, tens of MB per image-heavy request — measurably inflates every
        running request's inter-token latency."""
        import torch

        from sglang.srt.managers.mm_utils import ShmPointerMMData
        from sglang.srt.managers.schedule_batch import (
            Modality,
            MultimodalDataItem,
            MultimodalProcessorOutput,
        )

        if isinstance(spec, NativeMistral5MmSpec):
            # The tower derives patch dimensions from each resized CHW tensor.
            # The separate image_sizes metadata records the original H/W.
            item_specs = (
                (
                    shape,
                    item_hash,
                    offsets,
                    {"image_sizes": torch.tensor([size], dtype=torch.long)},
                    Modality.IMAGE,
                )
                for shape, item_hash, offsets, size in zip(
                    entry.grids,
                    entry.hashes,
                    entry.row_offsets,
                    entry.image_sizes,
                    strict=True,
                )
            )
            position_fields = {}
        else:

            def cleanup_shm(names):
                from multiprocessing import shared_memory

                for name in names:
                    try:
                        shm = shared_memory.SharedMemory(name=name)
                        try:
                            shm.unlink()
                        except FileNotFoundError:
                            pass
                        finally:
                            shm.close()
                    except FileNotFoundError:
                        pass
                    except Exception:
                        logger.warning(
                            "Failed to clean up multimodal SHM segment %s",
                            name,
                            exc_info=True,
                        )

            try:
                # Legacy Qwen entries have no row_offsets (or an empty outer
                # list). A populated outer list is parallel to grids; empty
                # inner lists are images and nonempty lists are videos.
                row_offsets = getattr(entry, "row_offsets", None)
                if row_offsets:
                    if len(row_offsets) != len(entry.grids):
                        raise ValueError("Qwen row_offsets must be parallel to grids")
                else:
                    row_offsets = [[] for _ in entry.grids]
                video_min_pixels = getattr(spec, "video_min_pixels", None)
                video_max_pixels = getattr(spec, "video_max_pixels", None)
                video_capable = (
                    video_min_pixels is not None or video_max_pixels is not None
                )
                if video_capable and (
                    video_min_pixels is None or video_max_pixels is None
                ):
                    raise ValueError("incomplete native video pixel limits")
                has_video = any(row_offsets)
                if has_video and not video_capable:
                    raise ValueError("video row_offsets require video settings")
                prompt_len = None
                if has_video:
                    if entry.mrope.size % 3:
                        raise ValueError("Qwen M-RoPE length must be divisible by 3")
                    prompt_len = entry.mrope.size // 3

                item_specs = []
                previous_end = -1
                for index, ((t, h, w), item_hash, offset) in enumerate(
                    zip(entry.grids, entry.hashes, entry.offsets, strict=True)
                ):
                    rows = row_offsets[index]
                    if rows is None:
                        raise ValueError("Qwen row_offsets entries must be lists")
                    first_offset = tuple(offset)
                    if rows:
                        merge = spec.merge_size
                        if (
                            t <= 0
                            or h <= 0
                            or w <= 0
                            or merge <= 0
                            or h % merge
                            or w % merge
                        ):
                            raise ValueError(
                                "video grid must be positive and merge-aligned"
                            )
                        if len(rows) != t:
                            raise ValueError(
                                "video row_offsets count must equal its temporal grid"
                            )
                        try:
                            spans = [tuple(span) for span in rows]
                        except TypeError:
                            raise ValueError("invalid video row_offsets") from None
                        item_offsets = spans
                        model_specific_data = {
                            "video_grid_thw": torch.tensor(
                                [[t, h, w]], dtype=torch.long
                            )
                        }
                        modality = Modality.VIDEO
                    else:
                        if t != 1:
                            raise ValueError("video grid is missing row_offsets")
                        spans = [first_offset]
                        item_offsets = spans
                        model_specific_data = {
                            "image_grid_thw": torch.tensor(
                                [[t, h, w]], dtype=torch.long
                            )
                        }
                        modality = Modality.IMAGE

                    # Only video-bearing entries need the new prompt and
                    # cross-item ordering checks; legacy images stay untouched.
                    if has_video:
                        if any(
                            len(span) != 2
                            or not all(type(value) is int for value in span)
                            for span in spans
                        ):
                            raise ValueError("invalid multimodal row_offsets")
                        for start_offset, end_offset in spans:
                            if (
                                start_offset < 0
                                or end_offset < start_offset
                                or end_offset >= prompt_len
                                or start_offset <= previous_end
                            ):
                                raise ValueError(
                                    "multimodal spans must be ordered, disjoint, "
                                    "and inside the prompt"
                                )
                            previous_end = end_offset
                    if rows:
                        if spans[0] != first_offset:
                            raise ValueError(
                                "video offsets must start with its first row_offset"
                            )
                        pad_len = h * w // (merge * merge)
                        if any(
                            end_offset - start_offset + 1 != pad_len
                            for start_offset, end_offset in spans
                        ):
                            raise ValueError(
                                "video row_offsets pad length does not match grid"
                            )
                    item_specs.append(
                        (
                            (t * h * w, spec.feature_dim),
                            item_hash,
                            item_offsets,
                            model_specific_data,
                            modality,
                        )
                    )
                position_fields = dict(
                    im_start_id=spec.vision_start_token_id,
                    im_end_id=spec.vision_end_token_id,
                    video_token_id=spec.video_token_id,
                    mrope_positions=torch.from_numpy(entry.mrope.reshape(3, -1)),
                    mrope_position_delta=torch.tensor(
                        [[entry.mrope_delta]], dtype=torch.long
                    ),
                )
            except Exception:
                if getattr(entry, "shm_names", None) is not None:
                    try:
                        cleanup_shm(entry.shm_names)
                    except Exception:
                        logger.warning(
                            "Failed to clean up transferred multimodal SHM",
                            exc_info=True,
                        )
                raise

        shm_names = entry.shm_names
        if shm_names is None:
            features = torch.from_numpy(entry.features.reshape(-1))
        items = []
        start = 0
        for index, (
            shape,
            item_hash,
            offsets,
            model_specific_data,
            modality,
        ) in enumerate(item_specs):
            end = start + prod(shape)
            if shm_names is None:
                feature = features[start:end].view(shape)
            else:
                # The worker parked this item's buffer in a named POSIX
                # segment (see `_use_feature_shm`). Build the stub in its
                # post-`__setstate__` form: rank 0 never pickle-roundtrips its
                # own copy, and `materialize()` needs the mapped view.
                # Ownership of the unlink moved here with `take_mm`.
                feature = ShmPointerMMData.__new__(ShmPointerMMData)
                feature.__setstate__(
                    {
                        "shm_name": shm_names[index],
                        "shape": shape,
                        "dtype": torch.float32,
                        "precomputed_hash": item_hash,
                    }
                )
            items.append(
                MultimodalDataItem(
                    modality=modality,
                    feature=feature,
                    hash=item_hash,
                    offsets=[tuple(offset) for offset in offsets],
                    model_specific_data=model_specific_data,
                )
            )
            start = end
        if envs.SGLANG_MM_PRECOMPUTE_HASH.get():
            for item in items:
                item.set_pad_value()
        return MultimodalProcessorOutput(
            mm_items=items,
            im_token_id=spec.image_token_id,
            **position_fields,
        )


def _nonzero_counts(column: Optional[List[int]]) -> List[int]:
    """A per-request counter column, or an empty one when every request's count is
    0 (or the producer sent nothing). The Rust decoder reads an absent entry as 0
    (``BatchHeader::cached_tokens`` / ``reasoning_tokens`` → ``get(i)`` → 0), so an
    empty column is the same statement as an all-zero one and costs a fraction of
    the msgpack bytes at a large batch size."""
    return column if column and any(column) else []


_SERVER_EXTENSION = "sglang.srt.rust_extensions._server"


def _load_server_extension():
    """Load only the shipped Rust HTTP module, never the source-tree loader."""
    try:
        return importlib.import_module(_SERVER_EXTENSION)
    except ImportError as exc:
        raise ImportError(
            f"Rust HTTP server extension {_SERVER_EXTENSION} is missing or broken: {exc}"
        ) from exc


def _typed_server_extension(ext=None):
    if ext is not None:
        return ext
    from sglang.srt.rust_extensions import load_rust_extension

    return load_rust_extension(_SERVER_EXTENSION)


class RustServer:
    """Owns the embedded multi-threaded Rust server (``sglang_server.Server``).

    The server owns the api-server, tokenizermanager, tokenizer, and detokenizer
    all implemented as Rust threads in scheduler process.
    """

    def __init__(
        self,
        server: Server,
        mm_spec: NativeMmSpec | NativeMistral5MmSpec | None = None,
        max_per_poll: int = 256,
    ):
        self.server = server
        self.mm_spec = mm_spec
        self._max_per_poll = max_per_poll

    @classmethod
    def launch(cls, scheduler: Scheduler) -> RustServer:
        """Start the embedded Rust server threads and bind the listen port.

        The caller gates this (``SGLANG_RUST_SERVER`` + rank 0); this always
        creates.
        """
        server_module = _load_server_extension()
        try:
            Server = server_module.Server
        except AttributeError as exc:
            raise ImportError(
                f"Rust HTTP server extension {_SERVER_EXTENSION} has no Server"
            ) from exc

        # Force turn off HF tokenizers rayon's unpinned global thread pool.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        server_args = scheduler.server_args
        # `TokenizerManager` merges these under each request's own sampling params
        # (`{**preferred, **obj.sampling_params}`), and this server replaces that
        # manager wholesale — so honouring the flag is not implemented here yet.
        # Refuse rather than run: silently dropping it means generating with
        # sampling the operator did not configure, and `/get_model_info` would go on
        # advertising values no request ever receives.
        if get_serving().preferred_sampling_params:
            raise ValueError(
                "--preferred-sampling-params is not supported by the Rust ingress "
                "(the Python TokenizerManager merges it into every request). "
                "Send those values per request."
            )
        http_addr = f"{get_serving().host}:{server_args.port}"

        # Per-DP-rank HTTP port with client load balancing. `None` when DP is off,
        # so the rank is not conflated with rank 0 of a one-rank group.
        dp_rank = scheduler.ps.attn_dp_rank if scheduler.ps.dp_size > 1 else None
        if dp_rank is not None:
            http_addr = f"{get_serving().host}:{server_args.port + dp_rank}"

        # Resolved counts: what the Rust pools are pinned with, so what the
        # launch reservation has to leave room for.
        sa = resolving_view(server_args)
        requested = sa.scheduler_launch_cores
        launch_cores, server_cores = cls._partition_cores(
            mm_workers=(
                (server_args.mm_processor_worker_num or NativeMmHost.AUTO_MM_WORKERS)
                if scheduler.model_config.is_multimodal
                else 0
            ),
            # None -> keep the automatic placement.
            launch_cores=requested,
            tokenizer_worker_num=sa.tokenizer_worker_num,
            detokenizer_worker_num=sa.detokenizer_worker_num,
        )

        # Every worker created below inherits this thread's affinity, so an
        # explicit reservation hands the pool slice over first and holds it
        # through every worker creation, taking the launch cores back only once
        # they all exist. Refusing here is free: no server is running yet.
        if requested is not None:
            cls._pin_verified(server_cores, "the worker pools")

        # `--enable-metrics` only: the Rust listener owns the port the Python
        # api-server used to serve Prometheus on, so `/metrics` is served here
        # instead — natively. The scheduler writes the multiprocess dir this
        # hands over (by `set_prometheus_multiproc_dir`, same env the Python
        # mount read), so at boot we pass the path, not a callable: no scrape
        # enters this interpreter. Off and the route does not exist, exactly as
        # the Python server leaves it; on, a dir that cannot be read fails
        # scrapes (each retrying clean), never the boot — the Python mount was
        # no more fatal at request time than this. `close` below is the
        # scheduler's own exit path for the server itself.
        metrics_dir = (
            os.environ.get("PROMETHEUS_MULTIPROC_DIR")
            if get_observability().enable_metrics
            else None
        )
        server = Server(
            cls._build_server_args(scheduler, ext=server_module),
            # None -> run unpinned; the list carries the pinning decision.
            cores=server_cores,
            http_addr=http_addr,
            metrics_dir=metrics_dir,
            # `--api-key` only. A boot argument rather than a `_build_server_args`
            # field on purpose: that blob is handed to `/server_info` and read
            # back from Python, so a key in it would be a key on the wire. The
            # Rust listener mounts no admin-level route, so `admin_api_key`
            # authorizes nothing here (Python's normal endpoints demand `api_key`
            # alone too); `--admin-api-key` alone keeps the listener open, as it
            # does there.
            api_key=server_args.api_key,
        )

        # Multimodal models must have a native Rust pipeline — there is no Python
        # fallback.
        mm_spec = None
        if scheduler.model_config.is_multimodal:
            # New threads inherit the spawning thread's affinity, so narrow it
            # first: every MM thread created below (the processor's executors,
            # the Rust MM workers) must stay off the scheduler's reserved cores,
            # where MM preprocessing would preempt the scheduler loop and inflate
            # inter-token latency. An explicit reservation already holds that
            # verified pool mask from above, so only the automatic path narrows
            # here, and best-effort as it always did.
            if server_cores is not None and requested is None:
                try:
                    os.sched_setaffinity(0, set(server_cores))
                except OSError as e:
                    logger.warning(
                        "rust server: cannot confine mm threads to server cores: %s", e
                    )
            mm_host = NativeMmHost(
                server_args=server_args,
                model_config=scheduler.model_config,
                processor=scheduler.processor,
            )
            mm_spec = mm_host.resolve_native_spec()
            if mm_spec is None:
                supported = sorted(
                    {"mistral5"}.union(
                        chain.from_iterable(f.model_types for f in NATIVE_MM_FAMILIES)
                    )
                )
                raise RuntimeError(
                    "SGLANG_RUST_SERVER=1: no native Rust MM pipeline for "
                    f"model_type={scheduler.model_config.hf_config.model_type!r} "
                    f"(supported: {', '.join(supported)}; "
                    "images only). No Python fallback is available for this model."
                )
            from sglang.srt.utils.common import resolve_mm_preprocess_device

            preprocess_device = resolve_mm_preprocess_device()
            image_cuda_device = None
            if preprocess_device is not None and preprocess_device != "cpu":
                if server_args.rl_on_policy_target is not None:
                    raise ValueError(
                        "SGLANG_MM_PREPROCESS_DEVICE cannot select CUDA when "
                        "rl_on_policy_target requires CPU preprocessing."
                    )
                if (
                    not isinstance(mm_spec, NativeMistral5MmSpec)
                    and mm_spec.resample == "pil"
                ):
                    raise ValueError(
                        "SGLANG_MM_PREPROCESS_DEVICE selects CUDA, but the PIL image "
                        "processor backend is configured. Enable the supported fast "
                        "torchvision image processor backend or select 'cpu'."
                    )
                image_cuda_device = int(preprocess_device.split(":", 1)[1])
            if (
                image_cuda_device is not None
                and envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.get()
            ):
                if (
                    server_args.base_gpu_id != 0
                    or scheduler.ps.dp_size != 1
                    or image_cuda_device != 0
                ):
                    raise ValueError(
                        "SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1 makes CUDA "
                        "indices process-local; "
                        f"SGLANG_MM_PREPROCESS_DEVICE={preprocess_device!r} with "
                        f"image index {image_cuda_device} is ambiguous for "
                        f"base_gpu_id={server_args.base_gpu_id} and "
                        f"dp_size={scheduler.ps.dp_size}. Disable isolation for a "
                        "secondary device or select 'cpu'."
                    )
            if image_cuda_device is None:
                server.start_mm_workers(
                    cls._build_mm_spec(mm_spec, ext=server_module), mm_host.mm_workers
                )
            else:
                server.start_mm_workers(
                    cls._build_mm_spec(mm_spec, ext=server_module),
                    mm_host.mm_workers,
                    image_cuda_device=image_cuda_device,
                )
            logger.info(
                "rust server: image preprocessing device=%s",
                preprocess_device or "cpu",
            )

        # Narrow the scheduler thread only after every worker is up.
        if launch_cores is not None:
            if requested is None:
                try:
                    # pid 0 == this thread (the scheduler event-loop / launch thread).
                    os.sched_setaffinity(0, set(launch_cores))
                except OSError as e:
                    logger.warning(
                        "rust server: cannot pin scheduler launch thread: %s", e
                    )
            else:
                try:
                    cls._pin_verified(launch_cores, "the scheduler launch thread")
                except ValueError:
                    # A reservation the kernel would not grant is not a server
                    # worth keeping: shut down before the success line is logged.
                    server.shutdown()
                    raise
                # The one placement line an explicit reservation gets, and only
                # now that both masks have been verified.
                logger.info(
                    "rust server cores=%s, scheduler launch cores=%s "
                    "(--scheduler-launch-cores=%s)",
                    server_cores,
                    launch_cores,
                    requested,
                )

        # Under DP every rank runs its own server on its own port, so the rank is
        # what tells two otherwise identical startup lines apart.
        dp_note = (
            "" if dp_rank is None else f" (DP rank {dp_rank}/{scheduler.ps.dp_size})"
        )
        logger.info(
            "SGLANG_RUST_SERVER enabled, Rust server listen on %s%s",
            http_addr,
            dp_note,
        )

        return cls(server, mm_spec=mm_spec)

    def wait_request(self, timeout_ms: int) -> None:
        """Block until a request is pushed into the in-process ring or the timeout
        elapses.
        """
        self.server.wait_request(timeout_ms)

    def close(self) -> None:
        """Stop the embedded server.

        A `/metrics` scrape in flight is a Rust file read and never touches this
        interpreter, so shutdown is a bounded join with the GIL handed back —
        nothing left to drain. The scheduler's exit path calls this
        (`run_scheduler_process`'s `finally`). Idempotent, so this and a drop can
        both happen.
        """
        self.server.shutdown()

    def drain(self, max_recv: int) -> List[Any]:
        """Ingress: non-blocking drain of the in-process ring → list of decoded
        request objects. The scheduler's request receiver calls this instead of
        polling the zmq socket when `rust_server_mode` is set.

        The transfer is **columnar**: `recv_requests` returns an `IngressBatch`
        of scalar msgpack `headers` (with `input_ids` omitted) plus one
        concatenated raw int64 `data` buffer and per-request `lengths`, so the
        large `input_ids` lists never go through msgpack. Each header is `msgpack_decode`d (yielding
        the same `TokenizedGenerateReqInput` / control objects the zmq path
        produces, so the IPC schema is tracked automatically) and its `input_ids`
        slice is wrapped as the `array("q")` the scheduler expects. `recv_requests`
        never waits: the ring drain is `try_recv` (returns the instant the ring
        is dry, capped at `max_recv`) and the rest is one memcpy per header
        plus one for the concatenated ids — same contract as `zmq.NOBLOCK`.
        Parking for work is :meth:`wait_request`, which does release the GIL.
        """
        limit = max_recv if max_recv > 0 else self._max_per_poll
        batch = self.server.recv_requests(limit)
        # Bind once: each attribute access converts the rust vec to a fresh list.
        headers, data, lengths = batch.headers, batch.data, batch.lengths
        if not headers:
            return []

        ids_view = memoryview(data)
        out = []
        pos = 0  # byte offset into ids_buf
        for header, n in zip(headers, lengths):
            nbytes = n * 8
            try:
                obj = msgpack_decode_explained(header)
            except MsgpackDecodeError as e:
                # Return 400 for malformed request field (e.g. token_ids_logprob=[[0]].
                logger.warning(
                    "rust ingress: dropping undecodable request %s: %s", e.rid, e.reason
                )
                if e.rid is not None:
                    self.server.push_error(e.rid, f"invalid request: {e.reason}")
                pos += nbytes
                continue
            if n:  # generate request: attach its int64 ids slice as array("q")
                ids = array("q")
                ids.frombytes(ids_view[pos : pos + nbytes])
                obj.input_ids = ids
                pos += nbytes
            if self.mm_spec is not None and isinstance(obj, TokenizedGenerateReqInput):
                # The buffers rode the Rust sidecar, parked before the ring push;
                # wrapping them into tensors is the only Python step of the native
                # path. `None` for a text-only request on a multimodal model.
                native = self.server.take_mm(obj.rid)
                if native is not None:
                    obj.mm_inputs = NativeMmHost.build_native_mm(self.mm_spec, native)
            out.append(obj)
        return out

    def push_control_output(self, recv_req, output) -> None:
        """Push a control-request response through the egress ring to the waiting
        request (routed by rid), encoded as **msgpack** (the ring's native
        format).

        A msgspec struct is converted to a *named map* (``structs.asdict``, since
        the IPC structs are ``array_like`` and would otherwise lose field names)
        so the Rust api_server can shape it per-endpoint (e.g. /server_info)
        before rendering JSON to the client — keeping JSON formatting off the
        scheduler's GIL.
        """

        # Invariant: control requests always carry a rust-minted rid; without
        # one the response is unroutable, so fail loudly rather than drop it.
        assert (
            recv_req.rid is not None
        ), f"control response without rid: {type(output).__name__}"
        # No local try/except: a failed push propagates to run_scheduler_process's
        # outer handler, which logs the full traceback (scheduler-fatal either way).
        payload = (
            msgspec.structs.asdict(output)
            if isinstance(output, msgspec.Struct)
            else output
        )
        # enc_hook stringifies non-native types (paths, enums); JSON
        # rendering happens in Rust.
        encoded = msgspec.msgpack.encode(payload, enc_hook=str)

        self.server.push_control_result(recv_req.rid, encoded)

    def push_generation(self, payload: BatchTokenIDOutput) -> None:
        """Egress redirect for generation output (replaces the zmq detokenizer).

        Push the WHOLE batch into the Rust egress ring as one frame (-> detokenizer
        shards -> client streams), mirroring the ingress ``input_ids`` split so the
        bulk numeric columns never go through msgpack:

          - ``header``: msgpack ``BatchHeader`` positional array — the per-request
            scalar columns (``rids, finish_reasons, prompt_tokens, tok_lens``) plus
            the shape metadata for the optional families (``*_lens`` element counts
            for the flat logprob columns, ``*_reqlens``/``*_poslens`` for the ragged
            and hidden ones), then the per-request ``cached_tokens`` /
            ``reasoning_tokens`` counters.
          - ``data``: the raw little-endian numeric buffer — every column is a
            4-byte element (``f32`` values, ``i32`` indices), concatenated in the
            order the Rust ``for_each_chunk`` reads them.

        Logprobs are columnar: output families are per-step deltas, input
        (prefill) families ride once on the first chunk. Ragged families (top-k,
        token-ids) flatten a per-position ``list[list]`` into flat ``val``/``idx``
        buffers plus a per-position ``lens`` vector (0 = null position). Hidden
        states flatten to rows of floats (one row per output position).

        The header is POSITIONAL and ``rmp_serde`` rejects an array longer than the
        decoder's struct, so a new column can only ever be APPENDED, and every
        column before it must hold its slot even when nothing asked for it — hence
        the always-emitted (empty when inactive) family columns below.
        """
        output_ids = payload.output_ids or []
        prompt_tokens = payload.prompt_tokens or []

        # Hot-path guard: almost no decode step wants logprobs / hidden states,
        # so only then pay the per-request flatten + buffer packing below.
        has_extra = bool(
            payload.output_token_logprobs_val
            or payload.input_token_logprobs_val
            or payload.output_top_logprobs_val
            or payload.input_top_logprobs_val
            or payload.output_token_ids_logprobs_val
            or payload.input_token_ids_logprobs_val
            or payload.output_hidden_states
        )

        # Runs on the scheduler's CUDA-launch thread every decode step, so each
        # Python-level pass over the batch costs inter-token latency: `rids` are
        # the plain rid strings (hashed to a routing key on the Rust side with a
        # per-process seed, off the GIL — not parsed; a rid is any string),
        # `finished_reasons` already `dict | None`, and `output_ids` entries are
        # always `array("i")` (never None) so `map(len)` and a bare
        # `chain.from_iterable` stay in C.
        rids = payload.rids
        finish_reasons = payload.finished_reasons
        tok_lens = list(map(len, output_ids))
        flat_ids = array("i", chain.from_iterable(output_ids))

        # Column order here MUST match BatchHeader (header_cols) and
        # for_each_chunk's read order (data_cols); the extras contribution
        # is ordered by the `extras` tuple below, the counters come last.
        header_cols = [rids, finish_reasons, prompt_tokens, tok_lens]
        data_cols = [flat_ids.tobytes()]

        # The `extras` tuple is the SINGLE source of the extras column order — it
        # must match the Rust ``BatchHeader`` fields and ``for_each_chunk``'s read
        # order. Building the seven families is cheap (no data touched until
        # ``accept``), so they exist even on a frame nobody asked for logprobs on:
        # their empty columns are what pins the positions of the counters appended
        # after them.
        #
        # TODO(perf): the per-request flatten assumes the logprob/hidden
        # columns are ragged, non-contiguous nested Python lists — which is
        # only an assumption. The scheduler moves these off the GPU with
        # `tensor.tolist()`, so revisit whether the upstream values are
        # still contiguous tensors; if so, ship raw bytes + a shape
        # descriptor and skip the flatten entirely.
        batch_size = len(rids)
        extras = (
            FlatPairColumns(
                "output_token_logprobs",
                payload.output_token_logprobs_val or [],
                payload.output_token_logprobs_idx or [],
            ),
            FlatPairColumns(
                "input_token_logprobs",
                payload.input_token_logprobs_val or [],
                payload.input_token_logprobs_idx or [],
                first_none_to_nan=True,
            ),
            RaggedPairColumns(
                "output_top_logprobs",
                payload.output_top_logprobs_val or [],
                payload.output_top_logprobs_idx or [],
            ),
            RaggedPairColumns(
                "input_top_logprobs",
                payload.input_top_logprobs_val or [],
                payload.input_top_logprobs_idx or [],
            ),
            RaggedPairColumns(
                "output_token_ids_logprobs",
                payload.output_token_ids_logprobs_val or [],
                payload.output_token_ids_logprobs_idx or [],
            ),
            RaggedPairColumns(
                "input_token_ids_logprobs",
                payload.input_token_ids_logprobs_val or [],
                payload.input_token_ids_logprobs_idx or [],
            ),
            NestedRowColumns(
                "output_hidden_states", payload.output_hidden_states or []
            ),
        )

        if has_extra:
            # Every column is all-or-nothing per payload — which is also what makes
            # a family's emptiness a reliable "nobody asked for this" signal.
            active = []
            for extra in extras:
                populated = False
                for name, col in extra.columns():
                    assert len(col) in (
                        0,
                        batch_size,
                    ), f"extras column {name}: {len(col)} entries for a batch of {batch_size}"
                    populated |= len(col) > 0
                if populated:
                    active.append(extra)

            # Flatten only the families someone asked for. `has_extra` above is a
            # per-FRAME guard, so one client enabling logprobs used to drag all
            # seven families through the per-request loop: at B=4096 that is 28,672
            # bound-method calls per decode step, materializing 12 columns of 4096
            # zeros nobody reads. Measured 0.37 ms -> 7.90 ms GIL-held per step,
            # i.e. 25-75% of a decode step added to the scheduler's critical path.
            #
            # Skipping `accept` leaves a family's buffers empty, which is exactly
            # the wire form the Rust decoder already treats as absent (`per_req_ok`
            # admits an empty column, `lens_i` reads 0 for every request). The
            # `header_cols`/`data_cols` loops below still walk all seven, so column
            # ORDER and arity are unchanged — an inactive family contributes empty
            # columns in place rather than disappearing.
            for extra in active:
                accept = extra.accept  # hoisted: this is the hottest loop here
                for i in range(batch_size):
                    accept(i)

        for extra in extras:
            header_cols += extra.header_cols()
            data_cols += extra.data_cols()

        # Per-request prefix-cache and reasoning counts, appended LAST (see the
        # docstring). An all-zero batch ships an empty column: the decoder reads a
        # missing entry as 0, so this trades one msgpack array header for one
        # integer per request on the (common) batch with no cache hit and no
        # reasoning tokens.
        header_cols.append(_nonzero_counts(payload.cached_tokens))
        header_cols.append(_nonzero_counts(payload.reasoning_tokens))

        header = msgspec.msgpack.encode(header_cols)
        # Pass the raw column list; the Rust side concatenates it into the frame
        # with the GIL released.
        if not self.server.push_decode_result_batch(header, data_cols):
            logger.warning(
                "Rust egress closed; dropped batch of %d requests during shutdown",
                len(rids),
            )

    @staticmethod
    def _build_mm_spec(spec: NativeMmSpec | NativeMistral5MmSpec, ext=None) -> MmSpec:
        """Pass the resolved family settings to ``Server.start_mm_workers``.

        The extension's ``MmSpec`` constructors take family-specific keyword
        arguments. Only the Qwen constructor uses ``MmFamily`` and ``MmResample``.
        """
        ext = _typed_server_extension(ext)
        if isinstance(spec, NativeMistral5MmSpec):
            return ext.MmSpec.mistral5(
                feature_shm=spec.feature_shm,
                image_token_id=spec.image_token_id,
                image_break_token_id=spec.image_break_token_id,
                image_end_token_id=spec.image_end_token_id,
                patch_size=spec.patch_size,
                merge_size=spec.merge_size,
                max_image_size=spec.max_image_size,
            )
        family = {"qwen_vl": ext.MmFamily.QwenVl}[spec.family]
        resample = {"aten_u8": ext.MmResample.AtenU8, "pil": ext.MmResample.Pil}[
            spec.resample
        ]
        mm_spec = ext.MmSpec(
            family=family,
            feature_shm=spec.feature_shm,
            image_token_id=spec.image_token_id,
            patch_size=spec.patch_size,
            merge_size=spec.merge_size,
            temporal_patch_size=spec.temporal_patch_size,
            min_pixels=spec.min_pixels,
            max_pixels=spec.max_pixels,
            image_mean=spec.image_mean,
            image_std=spec.image_std,
            resample=resample,
        )
        video_min_pixels = getattr(spec, "video_min_pixels", None)
        video_max_pixels = getattr(spec, "video_max_pixels", None)
        if video_min_pixels is not None or video_max_pixels is not None:
            if video_min_pixels is None or video_max_pixels is None:
                raise ValueError("incomplete native video pixel limits")
            if not 0 < video_min_pixels <= video_max_pixels:
                raise ValueError("invalid native video pixel limits")
            markers = (
                spec.image_token_id,
                spec.vision_start_token_id,
                spec.vision_end_token_id,
                spec.video_token_id,
            )
            if not all(type(marker) is int and marker >= 0 for marker in markers):
                raise ValueError("invalid native video markers")
            if len(set(markers)) != len(markers):
                raise ValueError("native video markers must be distinct")
            with_video = getattr(mm_spec, "with_video", None)
            if with_video is None:
                logger.warning(
                    "rust server: native video needs the matching rebuilt Rust "
                    "extension with MmSpec.with_video; using the image-only pipeline"
                )
            else:
                mm_spec = with_video(
                    video_token_id=spec.video_token_id,
                    vision_start_token_id=spec.vision_start_token_id,
                    vision_end_token_id=spec.vision_end_token_id,
                    min_pixels=video_min_pixels,
                    max_pixels=video_max_pixels,
                )
        return mm_spec

    @staticmethod
    def _build_server_args(scheduler: Scheduler, ext=None) -> ServerArgs:
        """The typed launch handoff for the scheduler's embedded Rust server:
        the ``server_args`` fields it reads, the already-resolved
        ``model_config``, and launch-time facts — as the Rust extension's own
        ``ServerArgs`` class. Its constructor takes required fields as typed
        keywords (see ``rust/sglang-server/src/message/config.rs``), so drift
        fails here at boot rather than running on a silently-defaulted knob.
        The optional suppression keyword is omitted when false for older
        extension binaries."""
        ext = _typed_server_extension(ext)

        sa = resolving_view(scheduler.server_args)
        mc = scheduler.model_config
        disaggregation_mode = {
            "null": ext.DisaggregationMode.Null,
            "prefill": ext.DisaggregationMode.Prefill,
            "decode": ext.DisaggregationMode.Decode,
        }[sa.disaggregation_mode]
        kwargs = dict(
            model_path=sa.model_path,
            served_model_name=sa.served_model_name,
            tokenizer_path=sa.tokenizer_path,
            revision=sa.revision,
            load_format=sa.load_format,
            weight_version=sa.weight_version,
            host=get_serving().host,
            port=sa.port,
            log_level=get_observability().log_level,
            log_level_http=sa.log_level_http,
            chat_template=sa.chat_template,
            tool_call_parser=sa.tool_call_parser,
            reasoning_parser=sa.reasoning_parser,
            # `--default-chat-template-kwargs`: the resolved template variables
            # the Rust chat renderer merges under each request's own
            # `chat_template_kwargs` (request wins; JSON text follows the
            # `preferred_sampling_params` carriage, `None` when unset).
            default_chat_template_kwargs=(
                json.dumps(sa.default_chat_template_kwargs)
                if sa.default_chat_template_kwargs is not None
                else None
            ),
            stream_response_default_include_usage=sa.stream_response_default_include_usage,
            tokenizer_worker_num=sa.tokenizer_worker_num,
            detokenizer_worker_num=sa.detokenizer_worker_num,
            skip_tokenizer_init=sa.skip_tokenizer_init,
            incremental_streaming_output=sa.incremental_streaming_output,
            disaggregation_mode=disaggregation_mode,
            model_config=ext.ModelConfig(
                context_len=mc.context_len,
                vocab_size=mc.vocab_size,
                is_multimodal=mc.is_multimodal,
                # Resolved default sampling params (generation_config.json when
                # `--sampling-defaults model`, {} otherwise). The rust server
                # consumes these for omitted temperature/top_p in chat
                # conversions instead of hard-coding the OpenAI terminal
                # defaults.
                default_sampling_params=ext.DefaultSamplingParams(
                    **mc.get_default_sampling_params()
                ),
            ),
            # `preferred_sampling_params` is deliberately absent: `launch`
            # refuses to start when it is set, so the Rust server never needs it.
            preferred_sampling_params=(
                json.dumps(sa.preferred_sampling_params)
                if sa.preferred_sampling_params is not None
                else None
            ),
            allow_auto_truncate=sa.allow_auto_truncate,
            enable_return_hidden_states=sa.enable_return_hidden_states,
            # `--enable-cache-report`: Python reports `usage.prompt_tokens_details.
            # cached_tokens` only when it is set (`UsageProcessor`), so the Rust
            # usage emitters need the same answer or the two servers bill alike.
            enable_cache_report=sa.enable_cache_report,
            # `--allowed-media-domains` / `--media-url-max-file-size-mb`: the
            # remote-media policy the Rust downloader enforces. The list is what
            # resolution already normalized (`_handle_media_url_security` →
            # `configure_media_url_security`), and Rust re-validates it at boot;
            # 0 keeps the per-file cap off, as it does on the Python path.
            allowed_media_domains=list(sa.allowed_media_domains),
            media_url_max_file_size_mb=sa.media_url_max_file_size_mb,
            # Not a `server_args` field: `TokenizerManager` derives it, and the
            # rust ingress needs the same number for its total-token check.
            num_reserved_tokens=compute_num_reserved_tokens(),
            # Launch-time facts Python's /server_info reports from
            # scheduler_info / the package — stamped here so the rust endpoint
            # can serve them statically (no scheduler round-trip).
            version=__version__,
            max_total_num_tokens=scheduler.max_total_num_tokens,
        )
        suppress_metrics_access_log = getattr(sa, "suppress_metrics_access_log", False)
        if suppress_metrics_access_log:
            kwargs["suppress_metrics_access_log"] = suppress_metrics_access_log
        return ext.ServerArgs(**kwargs)

    @staticmethod
    def _pin_verified(cores: List[int], who: str) -> None:
        """Pin this thread to `cores`, and believe it only after a readback.

        The explicit `--scheduler-launch-cores` path uses this; automatic
        placement stays best-effort. A mask the kernel refused or shrank is a
        reservation that was never made, so the caller must not report the cores
        it asked for nor keep a server running on them.
        """
        try:
            os.sched_setaffinity(0, set(cores))
            effective = sorted(os.sched_getaffinity(0))
        except OSError as e:
            raise ValueError(f"rust server: cannot pin {who} to {cores}: {e}") from e
        if effective != sorted(set(cores)):
            raise ValueError(
                f"rust server: pinned {who} to {cores}, but the kernel granted "
                f"{effective}."
            )

    @staticmethod
    def _partition_cores(
        mm_workers: int = 0,
        launch_cores: Optional[int] = None,
        tokenizer_worker_num: int = 1,
        detokenizer_worker_num: int = 1,
    ) -> Tuple[Optional[List[int]], Optional[List[int]]]:
        """Split this rank's allowed cores into ``(launch_cores, server_cores)``.

        Pure computation — no affinity is changed here. Both sets are a subset of
        this rank's NUMA-local cores (when affinity/NUMA bind is on), so the
        partition stays NUMA-local. Returns ``(None, None)`` (server runs
        unpinned, confined only by the process affinity) when the platform has no
        affinity API or too few cores to split.

        An explicit ``launch_cores`` (``--scheduler-launch-cores``) takes the
        first N cores of the sorted mask, however sparse that mask is. The
        bounded pool slice left behind must still be as wide as the automatic
        split would have made it, and wide enough for the server to pin; a count
        that does not fit raises instead of clamping, since a clamped
        reservation is not the one that was asked for. ``launch`` applies both
        masks, and reports an explicit one once the kernel has granted it.
        """

        def refused(why: str) -> ValueError:
            return ValueError(
                f"--scheduler-launch-cores {launch_cores}: {why} The count is "
                "neither clamped nor ignored; drop the flag for automatic "
                "placement."
            )

        if launch_cores is not None:
            if launch_cores < 1:
                raise ValueError(
                    f"--scheduler-launch-cores must be a positive integer "
                    f"(got {launch_cores})."
                )
            if not (
                hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity")
            ):
                raise refused("this platform exposes no CPU affinity API.")
        # Bound the pool instead of taking the whole remainder: this rank's
        # allowed cores are usually the entire NUMA node, shared with the sibling
        # TP ranks' processes, so an unbounded mask lets MM preprocessing bursts
        # preempt a sibling's CUDA-launch thread and inflate every rank's forward
        # through the TP collectives. Measured on Qwen3.5-35B TP4 at one 720p
        # image per request: ~20 ms of ViT wall time on the worst sibling, gone
        # once bounded. The budget covers the CPU-hot threads (MM workers, plus
        # the I/O-shaped tokenizer/ingress/egress/api ones that are rarely all hot
        # at once) and leaves the rest of the node to the scheduler ranks.
        pool_budget = max(8, mm_workers + 4)
        if not hasattr(os, "sched_getaffinity"):
            return None, None
        try:
            allowed = sorted(os.sched_getaffinity(0))
        except OSError as e:
            if launch_cores is not None:
                raise refused(f"cannot read this rank's allowed CPUs ({e}).") from e
            logger.warning("rust server: cannot read cpu affinity: %s", e)
            return None, None

        # What the automatic split would reserve here, and what it would leave
        # the pools: an explicit reservation may not cost them those cores.
        # The launch slice is capped at 2 (the event loop is effectively serial)
        # and never takes more than a quarter of the cores.
        auto_reserve = min(2, len(allowed) // 4)
        auto_pool = min(pool_budget, len(allowed) - auto_reserve)

        if launch_cores is None:
            # Need enough cores to reserve launch cores and still pin the pools.
            if len(allowed) < 4:
                logger.info(
                    "rust server: only %d cores allowed; running pools unpinned",
                    len(allowed),
                )
                return None, None
            reserve = auto_reserve
        else:
            if launch_cores > len(allowed):
                raise refused(f"only {len(allowed)} CPUs are allowed to this rank.")
            # The pools get the bounded slice, not the whole remainder, and that
            # is what has to clear the floor: under `auto_pool` the reservation
            # cost them cores they would otherwise have had, and under the
            # pinning floor `plan_cores` runs every pool unpinned
            # (rust/sglang-server/src/utils/threads.rs, its api pool from
            # `http_api_worker_num` in message/config.rs). Either way the launch
            # cores bought nothing.
            pool_floor = max(
                auto_pool,
                max(4, tokenizer_worker_num, detokenizer_worker_num)
                + tokenizer_worker_num
                + detokenizer_worker_num,
            )
            pool = min(pool_budget, len(allowed) - launch_cores)
            if pool < pool_floor:
                raise refused(
                    f"of the {len(allowed)} CPUs allowed here the pools would "
                    f"keep {pool} and need {pool_floor} to stay pinned."
                )
            reserve = launch_cores

        # The reservation off the front of the sorted mask, the bounded pool
        # slice after it: disjoint by construction, whatever the mask looks like.
        launch = allowed[:reserve]
        server_cores = allowed[reserve : reserve + pool_budget]
        if launch_cores is None:
            # Automatic placement is what `launch` goes on to apply best-effort;
            # an explicit one is reported there, after it is verified.
            logger.info(
                "rust server cores=%s, scheduler launch cores=%s",
                server_cores,
                launch,
            )
        return launch, server_cores
