"""CPU coverage for the model-local Mistral 5 image path.

Everything the vision half of ``Mistral5ForConditionalGeneration`` owns is real
here: ``_extract_vision_args``, the Pixtral tower (``models/pixtral.py``),
``pre_mm_projector_norm``, the 2x2 ``PatchMerger``, the tanh-GELU vision-language
adapter, ``get_image_feature``, and ``forward`` -> ``general_mm_embed_routine``
-> ``embed_mm_inputs`` placement. The stand-ins are the branch lanes
(``Mistral5MLP`` / ``Mistral5Attention``, which need the Nano CUDA/JIT lanes) and
``ForwardBatch`` (a whole scheduler) -- the smallest objects that satisfy the
contracts the vision path reads. No real weights are involved, so no claim below
is about model quality: these are naming, shape, dtype and ordering checks.

Checkpoint provenance: ``fixtures/mistral5_nano_params.json`` and
``fixtures/mistral5_nano_key_index.json``, captured from the official
``mistralai/NemoChonk-Nano-95B-A7B-Preview`` index and safetensors headers. The
276 image-related tensors totalling 3,339,231,232 bytes asserted below are what
the native Heretic and official Nano headers report for the vision prefixes
(these checkpoints share the layout); the byte total is the observed header
figure and it falls out of the parameter inventory the model builds.

``TestMistral5VisionCuda`` re-runs the contract on a device; it is skipped
wherever no CUDA device exists (i.e. in the CPU suite). Its reference uses a
device-local feature (the tower casts dtype, not device) while the request path
is fed the same pixels on the host, which is what ``embed_mm_inputs`` moves --
and, per ``mm_utils.py:703-708``, moves back: after the forward the item's
feature is expected on the host again, holding no GPU memory for later chunks.

One image placeholder span per merged grid row, not one per image: the shipped
v15 layout writes ``image_token_id`` copies separated by
``image_break_token_id`` and closes the last row with ``image_end_token_id``, so
the marker ids come from the fixture's own vision section and the markers are
expected to survive as ordinary text rows.

Process state: an already-initialised model-parallel group is borrowed, a bare
``torch.distributed`` group makes the module skip rather than reuse-and-destroy
someone else's group, and a group this module creates is the only thing it
destroys. The process-global embedding cache, the default dtype and
``MASTER_ADDR``/``MASTER_PORT`` are restored, so nothing leaks into an adjacent
module in the same pytest process.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import copy
import json
import os
import socket
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
from torch import nn

import sglang.srt.models.pixtral  # noqa: F401  (import before any meta-device build)
from sglang.srt.configs.mistral5 import Mistral5Config, Mistral5TextConfig
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.logits_processor import CaptureHiddenMode
from sglang.srt.managers import mm_schedule
from sglang.srt.managers.mm_schedule import init_mm_embedding_cache
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models.mistral5 import (
    MISTRAL5_VISION_PREFIXES,
    Mistral5ForCausalLM,
    Mistral5ForConditionalGeneration,
    _extract_vision_args,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.hf_transformers.mistral_utils import adapt_config_dict

FIXTURES = Path(__file__).parent / "fixtures"
NANO_PARAMS = json.loads((FIXTURES / "mistral5_nano_params.json").read_text())
NANO_KEYS = json.loads((FIXTURES / "mistral5_nano_key_index.json").read_text())
LANE_MODULES = (
    "sglang.srt.layers.mistral5_moe",
    "sglang.srt.layers.attention.mistral5_gdp_backend",
    "sglang.srt.layers.attention.mistral5_dsa_backend",
)
# safetensors-header figures for the vision prefixes of the native checkpoints.
NANO_VISION_HEADER_TENSORS = 276
NANO_VISION_HEADER_BYTES = 3_339_231_232
_OWNED = (False, False)  # (model parallel, distributed env) created by this module
_PRIOR_CACHE: object = None  # mm_schedule.embedding_cache as the process had it
_RESTORED_ENV: dict = {}  # env vars we set, undone on teardown

# 2 slots -> 2 blocks (dense MLP + full attention): the minimum text stack that
# still runs the wide-residual math, for the two lane stand-ins below.
TINY_PATTERN = "-*"
# The checkpoint's own vision layout (patch 14, 2x2 merge, pre-projector norm,
# patch-merge projector, bias-free adapter, tanh-approximated GELU) at a size a
# CPU pass can afford.
TINY_VISION = dict(
    model_type="pixtral",
    hidden_size=16,
    num_channels=3,
    image_size=56,
    max_image_size=56,
    patch_size=14,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    rope_theta=10000.0,
    image_token_id=10,
    spatial_merge_size=2,
    mm_projector_id="patch_merge",
    add_pre_mm_projector_layer_norm=True,
    adapter_bias=False,
    projector_gelu_tanh_approximate=True,
)


# ---------------------------------------------------------------------------
# lane stand-ins, launch context, fixtures
# ---------------------------------------------------------------------------


class _IdentityBranch(nn.Module):
    """``Mistral5MLP`` / ``Mistral5Attention``: the vision path never reads
    these, and the wide-residual math around them still runs."""

    def __init__(self, config, *args, **kwargs):
        super().__init__()
        del config, args, kwargs

    def forward(self, hidden_states, *args, **kwargs):
        del args, kwargs
        return hidden_states


def _lanes():
    """Patch the branch lanes for one test: the model resolves them lazily, so
    ``sys.modules`` is enough and nothing leaks into the rest of the suite."""
    moe = ModuleType(LANE_MODULES[0])
    moe.Mistral5MLP = moe.Mistral5MoE = _IdentityBranch
    gdp = ModuleType(LANE_MODULES[1])
    gdp.Mistral5GDPMixer = _IdentityBranch
    dsa = ModuleType(LANE_MODULES[2])
    dsa.Mistral5Attention = _IdentityBranch
    return mock.patch.dict(sys.modules, {m.__name__: m for m in (moe, gdp, dsa)})


def _install_launch(test):
    """Publish a one-process-per-device launch context for one test. The
    references are kept on the test: a dropped context manager is closed by the
    collector at an arbitrary point, which would un-publish the config."""
    context = get_context().override_server_args(
        model_path="/tmp", tp_size=1, dp_size=1
    )
    context.install()
    parallel = get_parallel().override(
        tp_size=1,
        tp_rank=0,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_dp_size=1,
        attn_cp_size=1,
        attn_dcp_size=1,
        moe_dp_size=1,
        moe_ep_size=1,
        world_size=1,
        world_rank=0,
    )
    parallel.__enter__()
    test._keep = (context, parallel)
    test.addCleanup(parallel.__exit__, None, None, None)
    test.addCleanup(context.restore)


def setUpModule():
    """One-rank CPU process group, so the real embedding/head layers can run.

    Borrowed when model parallel is already up, skipped when the process owns a
    bare ``torch.distributed`` group (``init_distributed_environment`` would
    silently reuse it and our teardown would destroy a group we never created),
    otherwise created -- and only what we created is destroyed.
    """
    global _OWNED, _PRIOR_CACHE
    from sglang.srt.distributed.parallel_state import model_parallel_is_initialized

    if model_parallel_is_initialized():
        _OWNED = (False, False)
    elif torch.distributed.is_initialized():
        raise unittest.SkipTest(
            "torch.distributed is already initialized without model parallel"
        )
    else:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        # The init method is passed explicitly; MASTER_* is exported only so a
        # torch default store cannot pick up a stale address, and is removed on
        # teardown rather than left in the process environment.
        for name, value in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", str(port))):
            if name not in os.environ:
                _RESTORED_ENV[name] = None
                os.environ[name] = value
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
        initialize_model_parallel(tensor_model_parallel_size=1, backend="gloo")
        _OWNED = (True, True)
    # The embedding cache is process-global and every test here starts from an
    # empty one; keep the previous object so nothing leaks out of this module.
    _PRIOR_CACHE = mm_schedule.embedding_cache


def tearDownModule():
    model_parallel, distributed = _OWNED
    if model_parallel:
        destroy_model_parallel()
    if distributed:
        destroy_distributed_environment()
    mm_schedule.embedding_cache = _PRIOR_CACHE
    for name, value in _RESTORED_ENV.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _RESTORED_ENV.clear()


def _tiny_text_config(**overrides):
    kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        hybrid_layer_pattern=TINY_PATTERN,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=8,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_latent_size=32,
        moe_intermediate_size=64,
    )
    kwargs.update(overrides)
    return Mistral5TextConfig(**kwargs)


def _vlm_config(*, language_model_only=False, vision=None, text=None):
    config = Mistral5Config(
        text_config=(_tiny_text_config() if text is None else text).to_dict(),
        vision_config=dict(TINY_VISION if vision is None else vision),
    )
    if language_model_only:
        # What --json-model-override-args '{"language_model_only":true}' leaves
        # behind on this base.
        config.update({"language_model_only": True})
    return config


def _build(config):
    with _lanes():
        return Mistral5ForConditionalGeneration(
            config=config, quant_config=object()
        ).eval()


def _fill(model, seed=0):
    """Deterministic weights (the checkpoints are not here), with the derived
    wide-residual buffers refreshed the way ``post_load_weights`` does."""
    torch.manual_seed(seed)
    for param in model.parameters():
        if param.dtype.is_floating_point:
            param.data.copy_(torch.randn(param.shape, dtype=param.dtype))
        else:
            param.data.fill_(1)
    model.model.language_model.finalize_weights()


def _item(feature, offsets, pad_value):
    return MultimodalDataItem(
        modality=Modality.IMAGE,
        feature=feature,
        offsets=[tuple(span) for span in offsets],
        pad_value=pad_value,
        hash=pad_value,
    )


class _FakeBatch:
    """The ``ForwardBatch`` fields ``general_mm_embed_routine`` and
    ``LogitsProcessor`` read for an extend batch that returns no logprobs."""

    def __init__(self, mm_inputs, prefix_lens, seq_lens, device=None):
        self.forward_mode = ForwardMode.EXTEND
        self.mm_inputs = mm_inputs
        self.extend_prefix_lens_cpu = list(prefix_lens)
        self.extend_seq_lens_cpu = list(seq_lens)
        self.extend_seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        self.extend_return_logprob = False
        self.return_logprob = False
        self.capture_hidden_mode = CaptureHiddenMode.NULL
        self.next_token_logits_buffer = None
        self.spec_algorithm = None
        self.input_embeds = None
        self.mm_input_embeds = None

    def contains_mm_inputs(self):
        return any(mm is not None for mm in self.mm_inputs)


def _nano_vision_config():
    """The checkpoint's vision section, through the parser under test."""
    _, config = adapt_config_dict(
        copy.deepcopy(NANO_PARAMS), "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    )
    return config.vision_config.to_dict()


def _nano_vision_key_names():
    names = set(NANO_KEYS["vision_other_keys"])
    for layer in range(NANO_KEYS["vision_num_hidden_layers"]):
        names.update(
            f"vision_encoder.transformer.layers.{layer}.{sub}"
            for sub in NANO_KEYS["vision_block_subkeys"]
        )
    return {n for n in names if n.startswith(MISTRAL5_VISION_PREFIXES)}


def _spy_language_model(model):
    """Record ``(input_ids, input_embeds)`` for every call the routine makes on
    the language model. A list: a chunked request calls it twice, and re-spying
    would wrap the first spy."""
    calls = []
    inner = model.model.language_model

    class Spy(nn.Module):
        def __init__(self):
            super().__init__()
            self.add_module("inner", inner)

        def get_input_embeddings(self):
            return inner.get_input_embeddings()

        def forward(self, input_ids, forward_batch, input_embeds=None, **kwargs):
            calls.append((input_ids, input_embeds))
            return inner(input_ids, forward_batch, input_embeds, **kwargs)

    model.model.language_model = Spy()
    return calls


class _Identity(nn.Module):
    """Drop the ViT blocks so every row keeps the identity of its own patch."""

    def forward(self, x, mask=None, freqs_cis=None):
        del mask, freqs_cis
        return x


def _reference_embeds(model, features):
    """The projector chain recomputed by hand: row-major patches, then a
    ``(d, kh, kw)``-major 2x2 merge vector, through the model's own layers."""
    rows = []
    for feature in features:
        batch = feature if feature.dim() == 4 else feature.unsqueeze(0)
        for image in batch:
            patches = model.vision_encoder.patch_conv(image.unsqueeze(0))  # (1,D,h,w)
            _, d, h, w = patches.shape
            x = model.vision_encoder.ln_pre(
                patches.flatten(2).permute(0, 2, 1).reshape(-1, d)
            )
            if model.pre_mm_projector_norm is not None:
                x = model.pre_mm_projector_norm(x)
            x = x.view(1, h, w, d)[:, : h - h % 2, : w - w % 2]
            h, w = h - h % 2, w - w % 2
            # unfold(kernel=2, stride=2) drops a trailing odd line and lays a
            # block out (d, kh, kw)-major.
            x = x.view(1, h // 2, 2, w // 2, 2, d).permute(0, 1, 3, 5, 2, 4)
            rows.append(x.reshape(-1, d * 4))
    merged = nn.functional.linear(
        torch.cat(rows, dim=0), model.patch_merger.merging_layer.weight
    )
    return model.vision_language_adapter(merged)


# Placement checks compare a feature recomputed inside the batch (a different
# matmul shape, so a different reduction order) against a reference: the rows
# must be the same rows, not the same last bit.
_PLACEMENT = dict(atol=1e-4, rtol=1e-4)


def _merged_row_count(feature, patch_size=14):
    """Rows one image contributes after the 2x2 merge (the placeholder count)."""
    h, w = feature.shape[-2] // patch_size, feature.shape[-1] // patch_size
    return (h // 2) * (w // 2)


# ---------------------------------------------------------------------------


class TestMistral5VisionInputs(unittest.TestCase):
    """The model-local contract: names, shapes, dtypes, and the order image rows
    take relative to text rows."""

    def setUp(self):
        _install_launch(self)
        # The embedding cache is process-level and keyed by item hash: start
        # every test with an empty one so a hit can only come from this test.
        init_mm_embedding_cache(1 << 24)

    # -- naming and shapes --------------------------------------------------

    def test_tower_inventory_matches_the_checkpoint_headers(self):
        """Every image tensor the native checkpoints ship has exactly one home in
        the model, at the shape the header bytes report -- checked against the
        real key index at real Nano dimensions, on the meta device."""
        config = Mistral5Config(
            # The adapter projects into the real text width; the blocks do not
            # matter for a name/shape inventory, so keep them minimal.
            text_config=_tiny_text_config(hidden_size=3072).to_dict(),
            vision_config=_nano_vision_config(),
        )
        with _lanes(), torch.device("meta"):
            model = Mistral5ForConditionalGeneration(
                config=config, quant_config=object()
            )
        params = dict(model.named_parameters())
        vision = {
            n: p for n, p in params.items() if n.startswith(MISTRAL5_VISION_PREFIXES)
        }
        self.assertEqual(set(vision), _nano_vision_key_names())
        self.assertEqual(len(vision), NANO_VISION_HEADER_TENSORS)
        # The weights are BF16: the header byte total *is* this inventory.
        self.assertEqual(
            sum(p.numel() for p in vision.values()) * 2, NANO_VISION_HEADER_BYTES
        )
        # 4 patches -> 1 row; a 2-layer bias-free adapter into the text width.
        self.assertEqual(
            tuple(vision["patch_merger.merging_layer.weight"].shape), (2048, 8192)
        )
        self.assertEqual(
            tuple(vision["vision_language_adapter.w_in.weight"].shape), (3072, 2048)
        )
        self.assertNotIn("vision_language_adapter.w_in.bias", params)

    def test_vision_args_come_from_the_checkpoint_vision_section(self):
        """``_extract_vision_args`` must not invent projector behaviour."""
        args = _extract_vision_args(
            SimpleNamespace(
                vision_config=SimpleNamespace(to_dict=lambda: _nano_vision_config()),
                image_token_id=10,
                spatial_merge_size=2,
            )
        )
        self.assertEqual(args.mm_projector_id, "patch_merge")
        self.assertEqual(args.spatial_merge_size, 2)
        self.assertTrue(args.add_pre_mm_projector_layer_norm)
        self.assertFalse(args.adapter_bias)
        self.assertEqual(args.image_token_id, 10)
        self.assertEqual((args.patch_size, args.image_size), (14, 1540))
        # transformers v5 keeps the ViT rope base under rope_parameters.
        self.assertEqual(args.rope_theta, 10000.0)

        self.assertEqual(
            _build(_vlm_config()).vision_language_adapter.gelu_approximate, "tanh"
        )
        off = _vlm_config(
            vision={**TINY_VISION, "projector_gelu_tanh_approximate": False}
        )
        self.assertEqual(_build(off).vision_language_adapter.gelu_approximate, "none")

    # -- the 2x2 merge ------------------------------------------------------

    def _tower(self):
        model = _build(_vlm_config())
        model.vision_encoder.transformer = _Identity()
        return model.eval()

    def test_patch_merge_matches_an_independent_reference(self):
        model = self._tower()
        torch.manual_seed(0)
        image = torch.randn(3, 56, 56)
        got = model.get_image_feature([_item(image, [(0, 3)], 1_000_001)])
        self.assertEqual(tuple(got.shape), (4, 32))  # (4x4)/2x2 rows x text hidden
        self.assertEqual(_merged_row_count(image), 4)
        self.assertTrue(
            torch.allclose(got, _reference_embeds(model, [image]), atol=1e-5)
        )

    def test_multiple_images_keep_item_order_and_per_item_counts(self):
        model = self._tower()
        torch.manual_seed(1)
        images = [
            torch.randn(3, 28, 28),  # 2x2 grid -> 1 row
            torch.randn(3, 56, 56),  # 4x4 grid -> 4 rows
            torch.randn(3, 56, 42),  # 4x3 grid -> 2 rows
        ]
        items = [_item(im, [(0, 0)], 1_000_001 + i) for i, im in enumerate(images)]
        got = model.get_image_feature(items)
        reference = _reference_embeds(model, images)
        self.assertEqual(tuple(got.shape), (7, 32))
        self.assertTrue(torch.allclose(got, reference, atol=1e-5))
        # And the per-item split every caller applies lands on item boundaries.
        counts = [_merged_row_count(im) for im in images]
        self.assertEqual(counts, [1, 4, 2])
        self.assertTrue(
            all(
                torch.allclose(a, b, atol=1e-5)
                for a, b in zip(
                    got.split(counts, dim=0), reference.split(counts, dim=0)
                )
            )
        )

    def test_encoder_rows_are_batch_major(self):
        """Why a stacked feature has to be un-stacked: the shared tower keeps its
        batch axis, so its flattened rows interleave images across the batch."""
        model = self._tower()
        torch.manual_seed(2)
        big, small = torch.randn(2, 3, 56, 56), torch.randn(2, 3, 28, 28)
        rows = model.vision_encoder([big, small]).reshape(-1, 16)
        single = {
            name: model.vision_encoder([image]).reshape(-1, 16)
            for name, image in (
                ("a0", big[0:1]),
                ("a1", big[1:2]),
                ("b0", small[0:1]),
                ("b1", small[1:2]),
            )
        }
        # batch-major (a0, b0, a1, b1) -- not item-major (a0, a1, b0, b1).
        for name, (start, end) in {
            "a0": (0, 16),
            "b0": (16, 20),
            "a1": (20, 36),
            "b1": (36, 40),
        }.items():
            self.assertTrue(
                torch.allclose(rows[start:end], single[name], atol=1e-6), name
            )

    def test_stacked_batch_features_split_item_major(self):
        """Regression: a ``(B, C, H, W)`` feature is legal input and every
        consumer of ``get_image_feature`` slices the result per *item*. Two
        stacked items used to interleave inside the merge, and a stacked item
        beside a single one never reached the encoder at all."""
        model = self._tower()
        encoder_image_counts = []

        def count_encoder_images(_module, args):
            encoder_image_counts.append(
                sum(image.shape[0] if image.dim() == 4 else 1 for image in args[0])
            )

        hook = model.vision_encoder.register_forward_pre_hook(count_encoder_images)
        self.addCleanup(hook.remove)
        torch.manual_seed(3)
        stacked_a, stacked_b = torch.randn(2, 3, 56, 56), torch.randn(2, 3, 28, 28)
        got = model.get_image_feature(
            [
                _item(stacked_a, [(0, 3), (10, 13)], 1_000_001),
                _item(stacked_b, [(20, 20), (30, 30)], 1_000_002),
            ]
        )
        self.assertEqual(tuple(got.shape), (10, 32))
        self.assertTrue(
            torch.allclose(got[:8], _reference_embeds(model, [stacked_a]), atol=1e-5)
        )
        self.assertTrue(
            torch.allclose(got[8:], _reference_embeds(model, [stacked_b]), atol=1e-5)
        )
        # Mixed batch sizes in one request now work too.
        mixed = model.get_image_feature(
            [
                _item(stacked_a, [(0, 3), (10, 13)], 1_000_001),
                _item(torch.randn(3, 28, 28), [(20, 20)], 1_000_002),
            ]
        )
        self.assertEqual(tuple(mixed.shape), (9, 32))
        self.assertEqual(encoder_image_counts, [1] * 7)

    def test_odd_patch_grid_drops_the_trailing_line(self):
        """A feature whose grid is not a multiple of the merge size loses the
        trailing patch row/column -- the same floor a placeholder count uses."""
        model = self._tower()
        torch.manual_seed(4)
        image = torch.randn(3, 56, 42)  # 4x3 grid
        got = model.get_image_feature([_item(image, [(0, 1)], 1_000_001)])
        self.assertEqual(tuple(got.shape), (2, 32))
        self.assertEqual(_merged_row_count(image), 2)

    def test_features_are_cast_to_the_build_dtype(self):
        """The processor hands over float32 pixels; the tower runs in the build
        dtype and hands that back to the embedding scatter."""
        prior_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = _build(_vlm_config())
        finally:
            torch.set_default_dtype(prior_dtype)
        self.assertEqual(model.vision_encoder.dtype, torch.bfloat16)
        got = model.get_image_feature([_item(torch.randn(3, 56, 56), [(0, 3)], 1)])
        self.assertEqual(got.dtype, torch.bfloat16)

    # -- placement through general_mm_embed_routine --------------------------

    def test_v15_placeholder_layout_pads_and_places_row_by_row(self):
        """The layout the shipped v15 tokenizer actually produces: one merged grid
        row is ``width`` copies of ``image_token_id`` followed by
        ``image_break_token_id``, and the last separator is ``image_end_token_id``.
        So an image is several *separate* placeholder spans, and the row markers
        between them are ordinary text tokens that keep their own embedding.
        Driven through the model's own ``pad_input_ids`` and ``forward``.
        """
        # The marker numbering the checkpoint's own vision section carries -- not a
        # convention invented here.
        vc = _nano_vision_config()
        img, brk, end = (
            int(vc["image_token_id"]),
            int(vc["image_break_token_id"]),
            int(vc["image_end_token_id"]),
        )
        self.assertEqual((img, brk, end), (10, 12, 13))
        self.assertEqual(img, TINY_VISION["image_token_id"])

        model = self._tower()
        _fill(model)
        torch.manual_seed(8)
        big, small = torch.randn(3, 56, 56), torch.randn(3, 28, 28)  # grids 4x4, 2x2
        item_a = _item(big, [(1, 2), (4, 5)], 1_000_001)  # merged grid 2x2
        item_b = _item(small, [(9, 9)], 1_000_002)  # merged grid 1x1

        # text, [img img / break / img img / end], text, text, [img / end], text
        ids = [3, img, img, brk, img, img, end, 4, 5, img, end, 6]
        padded = model.pad_input_ids(
            ids,
            MultimodalInputs(mm_items=[item_a, item_b], im_token_id=img),
        )
        self.assertEqual(
            padded,
            [
                3,
                1_000_001,
                1_000_001,
                brk,
                1_000_001,
                1_000_001,
                end,
                4,
                5,
                1_000_002,
                end,
                6,
            ],
        )
        # Without im_token_id the pattern skips the substitution entirely.
        self.assertEqual(
            model.pad_input_ids(ids, MultimodalInputs(mm_items=[item_a, item_b])), ids
        )

        truth_a = _reference_embeds(model, [big])  # 4 rows, row-major merged grid
        truth_b = _reference_embeds(model, [small])  # 1 row
        batch = _FakeBatch(
            [MultimodalInputs(mm_items=[item_a, item_b], im_token_id=img)], [0], [12]
        )
        calls = _spy_language_model(model)
        model.forward(torch.tensor(padded), None, batch)

        embeds = calls[0][1]
        self.assertEqual(tuple(embeds.shape), (12, 32))
        # Image A lands row by row: merged row 0 at tokens 1-2, row 1 at tokens 4-5.
        self.assertTrue(torch.allclose(embeds[1:3], truth_a[0:2], **_PLACEMENT))
        self.assertTrue(torch.allclose(embeds[4:6], truth_a[2:4], **_PLACEMENT))
        # Image B follows, after the row markers, in item order.
        self.assertTrue(torch.allclose(embeds[9:10], truth_b, **_PLACEMENT))
        # Text and the 12/13 row markers keep their token embeddings.
        tokens = model.model.language_model.get_input_embeddings()(
            torch.tensor(padded).clamp(max=63)
        )
        for pos in (0, 3, 6, 7, 8, 10, 11):
            self.assertTrue(torch.allclose(embeds[pos], tokens[pos], atol=1e-7), pos)

    def test_mixed_request_replaces_placeholder_rows_in_order(self):
        model = _build(_vlm_config())
        _fill(model)
        torch.manual_seed(5)
        a, b = torch.randn(3, 56, 56), torch.randn(3, 28, 28)
        item_a, item_b = _item(a, [(1, 4)], 1_000_001), _item(b, [(7, 7)], 1_000_002)
        expected = model.get_image_feature([item_a, item_b])
        self.assertEqual(tuple(expected.shape), (5, 32))

        # request 0 (8 tokens): text, 4 image rows, text, text, image row.
        # request 1 (4 tokens): text only, so its rows must stay token embeddings.
        input_ids = torch.tensor(
            [5, 1_000_001, 1_000_001, 1_000_001, 1_000_001, 6, 7, 1_000_002]
            + [8, 9, 10, 11]
        )
        batch = _FakeBatch(
            [MultimodalInputs(mm_items=[item_a, item_b]), None], [0, 0], [8, 4]
        )
        calls = _spy_language_model(model)
        out = model.forward(input_ids, None, batch)

        self.assertEqual(len(calls), 1)
        embeds = calls[0][1]
        self.assertEqual(tuple(embeds.shape), (12, 32))
        self.assertTrue(torch.allclose(embeds[1:5], expected[:4], **_PLACEMENT))
        self.assertTrue(torch.allclose(embeds[7:8], expected[4:], **_PLACEMENT))
        tokens = model.model.language_model.get_input_embeddings()(
            input_ids.clamp(max=63)
        )
        for pos in (0, 5, 6, 8, 9, 10, 11):  # every row outside the spans
            self.assertTrue(torch.allclose(embeds[pos], tokens[pos], atol=1e-7), pos)
        self.assertEqual(tuple(out.next_token_logits.shape), (2, 64))
        self.assertIsNone(batch.mm_inputs)  # the routine clears the batch
        self.assertIs(embeds, batch.mm_input_embeds)

    def test_stacked_request_places_every_image_at_its_own_span(self):
        """The same request through the real consumer: two items that each carry
        two images, so the per-item split (here ``get_embedding_chunk``, driven by
        the flattened offsets) has to see item-major rows. Ground truth is one
        image at a time, so a wrong row boundary cannot cancel out."""
        model = self._tower()
        _fill(model)
        torch.manual_seed(7)
        stacked_a, stacked_b = torch.randn(2, 3, 56, 56), torch.randn(2, 3, 28, 28)
        item_a = _item(stacked_a, [(1, 4), (5, 8)], 1_000_001)
        item_b = _item(stacked_b, [(10, 10), (11, 11)], 1_000_002)
        truth_a = _reference_embeds(model, [stacked_a])  # 4 rows per image
        truth_b = _reference_embeds(model, [stacked_b])  # 1 row per image

        # 1 text row, A's two images (4+4 rows), 1 text row, B's two (1+1 rows),
        # then 3 more text rows: 15 tokens, 10 of them image rows.
        ids = torch.tensor([5] + [1_000_001] * 8 + [6] + [1_000_002] * 2 + [7, 8, 9])
        batch = _FakeBatch([MultimodalInputs(mm_items=[item_a, item_b])], [0], [15])
        calls = _spy_language_model(model)
        model.forward(ids, None, batch)

        embeds = calls[0][1]
        self.assertEqual(tuple(embeds.shape), (15, 32))
        self.assertTrue(torch.allclose(embeds[1:5], truth_a[:4], **_PLACEMENT))
        self.assertTrue(torch.allclose(embeds[5:9], truth_a[4:], **_PLACEMENT))
        self.assertTrue(torch.allclose(embeds[10:11], truth_b[:1], **_PLACEMENT))
        self.assertTrue(torch.allclose(embeds[11:12], truth_b[1:], **_PLACEMENT))

    def test_chunked_request_continues_from_the_embedding_cache(self):
        """Split prefill: the second chunk has to receive the *tail* rows of the
        same image, in order, without a second tower pass."""
        model = _build(_vlm_config())
        _fill(model)
        torch.manual_seed(6)
        item = _item(torch.randn(3, 56, 56), [(2, 5)], 1_000_001)  # 4x4 -> 4 rows
        reference = model.get_image_feature([item])
        self.assertEqual(tuple(reference.shape), (4, 32))

        tower_calls = []
        real = model.get_image_feature
        model.get_image_feature = lambda items: (
            tower_calls.append(len(items)),
            real(items),
        )[1]

        ids = torch.tensor([1, 2, 1_000_001, 1_000_001, 1_000_001, 1_000_001, 3, 4])
        # embed_mm_inputs clamps input_ids in place, so each chunk gets its own.
        first = _FakeBatch([MultimodalInputs(mm_items=[item])], [0], [4])
        rows = _spy_language_model(model)
        model.forward(ids[:4].clone(), None, first)
        second = _FakeBatch([MultimodalInputs(mm_items=[item])], [4], [4])
        model.forward(ids[4:].clone(), None, second)

        self.assertEqual(len(rows), 2)
        # chunk 1 holds the image's first two rows, chunk 2 continues with the
        # tail -- and the tower ran once, for the first chunk only.
        self.assertTrue(torch.allclose(rows[0][1][2:4], reference[:2], **_PLACEMENT))
        self.assertTrue(torch.allclose(rows[1][1][0:2], reference[2:], **_PLACEMENT))
        self.assertEqual(tower_calls, [1])

    def test_text_only_control_matches_the_causal_lm(self):
        """A text-only request through the VLM class is bit-for-bit the text
        class: building the tower does not perturb the language path."""
        vlm = _build(_vlm_config())
        with _lanes():
            causal = Mistral5ForCausalLM(
                config=_tiny_text_config(), quant_config=object()
            ).eval()
        _fill(causal)
        _fill(vlm)
        ids = torch.tensor([1, 2, 3, 4, 5])
        batch = _FakeBatch([None], [0], [5])
        self.assertTrue(
            torch.allclose(
                vlm.forward(ids, None, batch).next_token_logits,
                causal.forward(ids, None, batch).next_token_logits,
                atol=1e-6,
            )
        )

    def test_language_model_only_launch_never_consults_the_tower(self):
        """Isolation: with vision disabled the request takes the plain text path,
        and there is no tower to fall back on."""
        model = _build(_vlm_config(language_model_only=True))
        _fill(model)
        self.assertFalse(model.has_vision)
        self.assertIsNone(getattr(model, "vision_encoder", None))
        calls = _spy_language_model(model)
        item = _item(torch.randn(3, 56, 56), [(1, 4)], 1_000_001)
        out = model.forward(
            torch.tensor([1, 2, 3, 4, 5]),
            None,
            _FakeBatch([MultimodalInputs(mm_items=[item])], [0], [5]),
        )
        self.assertEqual(len(calls), 1)
        self.assertIsNone(calls[0][1])  # embed_tokens path, not the routine
        self.assertEqual(tuple(out.next_token_logits.shape), (1, 64))
        with self.assertRaises(AttributeError):
            model.get_image_feature([item])


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device (SM120 runner)")
class TestMistral5VisionCuda(unittest.TestCase):
    """The same contract with the tower on-device. Skipped in the CPU suite;
    on the SM120 runner this is still a mechanical check, not a numerical one:
    the weights here are random, so it says nothing about output quality."""

    def setUp(self):
        _install_launch(self)
        init_mm_embedding_cache(1 << 24)

    def test_tower_and_placement_on_device(self):
        """Reference from a device-local feature (the tower casts dtype only, so a
        host tensor would fail in the convolution), then the real request path with
        the same pixels still on the host, which is what ``embed_mm_inputs`` gets
        from the scheduler. Unverified until a device exists: also whether the
        LM-head all-reduce and any cuda-graph capture of this tower tolerate a
        gloo one-rank group in a unit test rather than a launched server.

        The model is constructed under the serving compute dtype, the way
        ``ModelRunner`` builds a BF16 checkpoint, and for the same reason: the
        CUDA kernels behind the tower's RMSNorms are FP16/BF16 only
        (``kernels/ops/layernorm/__init__.py`` ``_NORM_DTYPES``), so at this
        file's FP32 default the build dies in kernel dispatch before any check
        below runs. The prior default is restored as soon as the model exists,
        so the host pixels stay the float32 the processor hands over."""
        device = torch.device("cuda", 0)
        prior_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            model = _build(_vlm_config()).to(device)
        finally:
            torch.set_default_dtype(prior_dtype)
        _fill(model)
        pixels = torch.randn(3, 56, 56)

        reference = model.get_image_feature(
            [_item(pixels.to(device), [(2, 5)], 1_000_001)]
        )
        self.assertEqual(reference.device, device)
        self.assertEqual(reference.dtype, model.vision_encoder.dtype)
        self.assertEqual(tuple(reference.shape), (4, 32))

        # The same pixels, arriving on the host, into the real forward.
        item = _item(pixels, [(2, 5)], 1_000_002)
        ids = torch.tensor(
            [1, 2, 1_000_002, 1_000_002, 1_000_002, 1_000_002, 3, 4], device=device
        )
        # Record where the pixels are when the tower is actually entered.
        seen_devices = []
        real = model.get_image_feature
        model.get_image_feature = lambda items: (
            seen_devices.extend(i.feature.device for i in items),
            real(items),
        )[1]

        batch = _FakeBatch([MultimodalInputs(mm_items=[item])], [0], [8], device=device)
        calls = _spy_language_model(model)
        model.forward(ids, None, batch)

        self.assertEqual(tuple(calls[0][1].shape), (8, 32))
        self.assertTrue(torch.allclose(calls[0][1][2:6], reference, **_PLACEMENT))
        # Every row outside the span is the on-device token embedding.
        tokens = model.model.language_model.get_input_embeddings()(ids)
        for pos in (0, 1, 6, 7):
            self.assertTrue(
                torch.allclose(calls[0][1][pos], tokens[pos], atol=1e-5), pos
            )
        # The tower ran on the device copy the routine made, and afterwards
        # mm_utils offloads the feature back to the host (mm_utils.py:703-708) so
        # a later chunk can still re-encode it: the item must not keep GPU memory.
        self.assertEqual(seen_devices, [device])
        self.assertEqual(item.feature.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
