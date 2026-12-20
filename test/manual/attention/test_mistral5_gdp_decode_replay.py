# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Does the *recorded* Mistral 5 GDP decode graph read live state?

An opt-in, single-GPU, no-server, no-checkpoint regression for
``Mistral5GDPAttnBackend``, sibling of ``test_mistral5_dsa_decode_replay.py``
(which covers the sparse full-attention side). It lives in ``test/manual``
because the device half needs one CUDA device plus the tree's Triton FLA and
causal-conv kernels, and it is not wired into CI.

What it pins: after ``torch.cuda.CUDAGraph`` capture of one GDP decode step, a
replay must read and advance the convolution history and the FP32 recurrent
state of the slots that are live *at replay* — the ones
``req_index_to_mamba_index_mapping`` names when the runner's replay-prep hook
runs — not the ones that were live at capture. *How* the implementation stays
correct (the captured storage refreshed in
``init_forward_metadata_out_graph``, the fused replay-indices kernel behind it,
...) is deliberately not asserted.

Method: no second implementation of GDP math. The baseline is the *production*
``forward_decode`` run eagerly on its own state pool; the thing under test is the
*same* production ``forward_decode`` recorded in a graph over a second,
independently initialized pool, so every step compares two executions of one
implementation on identical inputs. Both sit on a real ``HybridReqToTokenPool``
built from the Nano GDP geometry read off ``Mistral5TextConfig`` (three
Householder updates, 24 heads, key/value head dims 128/64, a 4-tap conv, BF16
conv state and the FP32 recurrent state of the default ``--mamba-ssm-dtype``),
fed realistic already-projected seeded inputs exactly as ``Mistral5GDPMixer``
splits them out of ``in_proj`` (``mixed_qkv`` / ``a`` / ``b``). The graph side
mirrors ``DecodeCudaGraphRunner``: static ``seq_lens`` / ``req_pool_indices`` and
their host mirror at the backend's dummy fill value, ``init_cuda_graph_state``
once, ``init_forward_metadata_out_graph(fb, in_capture=True)`` once per bucket
size, two deterministic warmups and the capture on a side stream in one shared
graph memory pool, the whole thing over the static buffer slices the capture batch
is built from; then per replay: refresh those same buffers in place, build
production's ``build_replay_fb_view`` preparation view over a separate runtime
batch, hand it to ``init_forward_metadata_out_graph``, and ``graph.replay()``.

Cases: exact batches 1 and 2 — two captured buckets over one pool, so a shrunken
batch replays through the other graph and the state carries across the bucket
switch — the two live request rows run in the opposite order over one fixed table
and back, one row re-pointed at another slot, in-place sequence-length growth, and
a slot cleared with the pool's own ``clear_slots`` and handed to a new request
while its neighbour keeps running. After every step the test compares the output,
then both whole state pools (so a slot that should not have moved is caught, not
only the ones that should), checks both halves of the state and the output for
finiteness, checks that the pool's padding row and the never-referenced spare are
still the zeros they started as, and reads the ordered slot ids back out of the
buffer the captured kernels index — independently of the equality between the two
paths, and against the conv window's last column, which names the batch position
that rolled it. Replaying with the table changed but the prep hook skipped must
disagree with the eager step *and* with the eager pool, on the stale order —
otherwise nothing here distinguishes a graph that follows the refreshed table from
one that never consults it.

Scope of the simulated recycle: the table is rewritten in place and
``MambaPool.clear_slots`` is called, which is what a free-then-alloc cycle ends
up doing to the state; the scheduler's own bookkeeping (real ``Req`` objects, the
allocator free-list, the radix track-save) is out of scope, as is the track-save
inside the graph — tracking is off here, so ``mamba_track_mask`` is None on the
batch just as it is for a runner whose input-buffer registry has no such slot.

``TestFusedSm120Decode`` covers the other half of the same decode step: the SM120
fused kernel (``kernels/ops/attention/gdp_sm120_decode``, adapted with credit from
the published vLLM-Moet SM120 GDP decode kernel) that replaces the FP32 gate math
and the ``n*T`` FLA recurrence when it is available. It steps production
``forward_decode`` twice over — once with the fused hook resolved, once with it
forced off — on two pools initialised the same way, and compares the BF16 output
and the whole FP32 pool over several steps, across a slot re-point, across a batch
row on the negative padding sentinel, and across a captured graph. It holds that
the fused path is reproducible (a path against itself, eager *and* recorded) and
that it is NOT bitwise identical to the FLA pool, which is what stops a silent
fallback from satisfying the numeric comparison; the fused hook's own return value
is recorded per step, so a ``None`` there fails the case outright. The step is fed
strided ``in_proj`` slices (``a`` / ``b`` as the mixer splits them out of one
packed row) rather than three dense buffers — the graph side of the file does the
same, see ``_split_projected``.

Run on the SM120 box:

    python test/manual/attention/test_mistral5_gdp_decode_replay.py -v

``TestFixture`` runs anywhere (no CUDA device, no graph): the geometry contract,
the replay preparation view, the per-bucket buffers read through reversed rows, the
capture batch's aliasing of the buffers a load refreshes, and the slot/clear
semantics are checked on CPU. ``TestRecordedGdpDecodeGraph`` needs the device and
any GPU; ``TestFusedSm120Decode`` needs an SM120 device *and* a working build of
the fused GDP decode kernel, and skips with the reason on a box missing either.
"""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.mistral5 import Mistral5TextConfig, mistral5_gdp_conv_dim
from sglang.srt.layers.attention import mistral5_gdp_backend as gdp_module
from sglang.srt.layers.attention.mistral5_gdp_backend import Mistral5GDPAttnBackend
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    build_replay_fb_view,
)
from sglang.srt.runtime_context import get_context, get_parallel

# Pool geometry: four request rows and four mamba slots, so the pool allocates
# five of each and index 4 stays the spare. Row 0 / slot 0 are the padding pair
# (a padded cuda-graph row gathers row 0, and the mamba allocator hands out slots
# from 1), so they are the rows no case may move.
POOL_ROWS = 4
REQ_PAD, REQ_A, REQ_B, REQ_C, REQ_SPARE = 0, 1, 2, 3, 4
SLOT_PAD, SLOT_A, SLOT_B, SLOT_FRESH, SLOT_SPARE = 0, 1, 2, 3, 4
MAX_BS = 2
# Lengths the decode steps grow through. None may equal the backend's dummy fill
# value (1), which the runner reads as batch padding.
LENGTHS = (8, 9, 10, 11, 12, 13)
SEED = 20260123

_CONTEXT = None
_PARALLEL = None
_GEO = None
_SERVER_ARGS = None


def setUpModule():
    """TP1 and non-speculative, with no process groups.

    ``override_server_args(...).install()`` is the fixture-facing publish entry
    point (the registered linear-attention kits use it for the same reason): it
    projects a dummy-boundary config for the lifetime of the module and gives the
    previous context back on ``restore()``. The parallel override pins the
    attention-TP geometry that ``mamba2_cache_params`` reads. Both are undone in
    ``tearDownModule``, so nothing is mutated globally at import.
    """
    global _CONTEXT, _PARALLEL, _GEO, _SERVER_ARGS
    _CONTEXT = get_context().override_server_args(
        attention_backend="triton",
        disable_radix_cache=True,
        enable_dp_attention=False,
        page_size=1,
        ple_offload_embedding=False,
        speculative_algorithm=None,
        speculative_eagle_topk=0,
        speculative_num_draft_tokens=0,
    )
    _SERVER_ARGS = _CONTEXT.install()
    _PARALLEL = get_parallel().override(attn_tp_size=1, attn_tp_rank=0)
    _PARALLEL.__enter__()
    _GEO = _geometry()


def tearDownModule():
    _PARALLEL.__exit__(None, None, None)
    _CONTEXT.restore()


# --------------------------------------------------------------------- fixture


def _geometry():
    """Every model-side number the fixture uses, derived from one config."""
    text = Mistral5TextConfig(
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=32,
        layer_types=["linear_attention", "full_attention"],
    )
    params = text.mamba2_cache_params
    conv_dim, window = params.shape.conv[0]
    return SimpleNamespace(
        text=text,
        params=params,
        layer_id=params.layers[0],
        heads=text.gdp_num_heads,
        head_k=text.gdp_key_head_dim,
        head_v=text.gdp_head_dim,
        n=text.gdp_num_householder,
        conv_kernel=text.gdp_conv_kernel,
        conv_dim=conv_dim,
        conv_window=window,
        conv_dtype=params.dtype.conv,
        ssm_dtype=params.dtype.temporal,
    )


def _pool(device):
    """A real hybrid pool: the request table plus one GDP layer's conv window and
    recurrent state per slot."""
    return HybridReqToTokenPool(
        size=POOL_ROWS,
        mamba_size=POOL_ROWS,
        mamba_spec_state_size=POOL_ROWS,
        max_context_len=4 * len(LENGTHS),
        device=device,
        enable_memory_saver=False,
        cache_params=_GEO.params,
        mamba_layer_ids=[_GEO.layer_id],
        enable_mamba_extra_buffer=False,
        enable_overlap_schedule=False,
    )


def _runner(pool, device):
    """Just enough ModelRunner for the backend's own reads. GDP decode touches no
    attention cache, so there is no KV pool to stand in."""
    return SimpleNamespace(
        device=device,
        is_draft_worker=False,
        model_config=SimpleNamespace(hf_text_config=_GEO.text),
        server_args=_SERVER_ARGS,
        req_to_token_pool=pool,
        token_to_kv_pool=None,
    )


def _layer(device):
    """The GDP layer's kernel-side surface, shared by both backends so the two
    executions cannot disagree about the weights: a seeded depthwise conv over the
    packed ``[V_0..V_{n-1}, K_0..K_{n-1}, Q]`` rows (the layout the mixer builds
    its ``conv1d`` in), no bias, silu, and FP32 decay parameters."""
    g = torch.Generator().manual_seed(SEED)

    def rand(*shape):
        return torch.rand(*shape, generator=g) * 2 - 1

    weight = rand(_GEO.conv_dim, 1, _GEO.conv_kernel).to(_GEO.conv_dtype).to(device)
    return RadixLinearAttention(
        layer_id=_GEO.layer_id,
        num_q_heads=_GEO.heads,
        num_k_heads=_GEO.heads,
        num_v_heads=_GEO.heads,
        head_q_dim=_GEO.head_k,
        head_k_dim=_GEO.head_k,
        head_v_dim=_GEO.head_v,
        conv_weights=weight.view(_GEO.conv_dim, -1),
        bias=None,
        activation="silu",
        A_log=(rand(_GEO.heads) - 3.0).to(torch.float32).to(device),
        dt_bias=rand(_GEO.heads).to(torch.float32).to(device),
    )


def _projected(bs, seed, device):
    """Already-projected GDP inputs for one decode step, in the order
    ``forward_decode`` takes them: ``mixed_qkv`` ``[bs, conv_dim]``, decay input
    ``a`` ``[bs, heads]``, beta gate ``b`` ``[bs, n * heads]``, all BF16.
    Deterministic in ``(bs, seed)``, so a case can hand the same step over.
    """
    g = torch.Generator().manual_seed(SEED + 101 * seed + bs)

    def rand(*shape):
        return (torch.rand(*shape, generator=g) * 2 - 1).to(_GEO.conv_dtype).to(device)

    return rand(bs, _GEO.conv_dim), rand(bs, _GEO.heads), rand(bs, _GEO.n * _GEO.heads)


def _split_sizes():
    """The mixer's packed ``in_proj`` row blocks: ``[z, conv rows, b, a]``."""
    return [
        _GEO.heads * _GEO.head_v,
        _GEO.conv_dim,
        _GEO.n * _GEO.heads,
        _GEO.heads,
    ]


def _pack(projected):
    """``_projected``'s three blocks as one packed ``in_proj`` row (with a zero
    gate block for ``z``), i.e. the storage ``Mistral5GDPMixer`` splits."""
    mixed_qkv, a, b = projected
    z = mixed_qkv.new_zeros((*mixed_qkv.shape[:-1], _split_sizes()[0]))
    return torch.cat([z, mixed_qkv, b, a], -1)


def _split_projected(packed):
    """One packed ``in_proj`` row as :class:`Mistral5GDPMixer` hands it to
    ``forward_decode``: ``mixed_qkv`` (conv rows), ``a``, ``b`` — all strided
    slices of ``packed``, because the blocks are neighbours in one row."""
    _z, mixed_qkv, b, a = packed.split(_split_sizes(), -1)
    return mixed_qkv, a, b


def _set_mapping(pool, row_to_slot):
    """Refresh the request-row -> mamba-slot table in place (what
    ``HybridReqToTokenPool.alloc`` does), leaving every other row at the padding
    slot."""
    mapping = pool.req_index_to_mamba_index_mapping
    mapping.zero_()
    for row, slot in row_to_slot.items():
        mapping[row] = slot


def _states(pool):
    """This layer's conv windows and recurrent states, one row per slot."""
    cache = pool.mamba2_layer_cache(_GEO.layer_id)
    return cache.conv[0], cache.temporal


def _nonzero(tensor):
    return bool(tensor.count_nonzero().item())


def _rows(tensor, rows):
    """The named rows of a state pool, as a selection (an empty list would otherwise
    become an empty float tensor and not an integer index)."""
    return tensor[torch.tensor(list(rows), dtype=torch.int64, device=tensor.device)]


def _batch(bs, rows, length, device, out_cache_loc=None):
    """A runtime decode batch: int32 lengths, int64 indices, no track fields."""
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=bs,
        input_ids=torch.arange(bs, dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor(rows, dtype=torch.int64, device=device),
        seq_lens=torch.full((bs,), length, dtype=torch.int32, device=device),
        out_cache_loc=(
            torch.arange(1, bs + 1, dtype=torch.int64, device=device)
            if out_cache_loc is None
            else out_cache_loc
        ),
        seq_lens_sum=length * bs,
        positions=torch.full((bs,), length - 1, dtype=torch.int64, device=device),
        seq_lens_cpu=torch.full((bs,), length, dtype=torch.int32),
    )


def _capturing():
    return (
        torch.cuda.is_current_stream_capturing() if torch.cuda.is_available() else False
    )


class _GdpGraphMirror:
    """``DecodeCudaGraphRunner`` reduced to one GDP decode graph per bucket size.

    The static buffers are the ones the runner keeps alive for the graphs' whole
    life, sized to the widest bucket and sliced per bucket; the hook order is
    ``capture_one_shape``'s and the two side-stream warmups plus the
    ``torch.cuda.CUDAGraph`` capture in one shared pool are
    ``FullCudaGraphBackend.capture_one``'s. Left out: the TP barrier, the
    memory-saver region, the TBO/DeepEP adapters and every other model layer.
    """

    def __init__(self, backend, layer, device):
        self.backend, self.layer, self.device = backend, layer, device
        self.fill = backend.get_cuda_graph_seq_len_fill_value()
        self.buffers = SimpleNamespace(
            input_ids=torch.zeros(MAX_BS, dtype=torch.int64, device=device),
            positions=torch.zeros(MAX_BS, dtype=torch.int64, device=device),
            req_pool_indices=torch.zeros(MAX_BS, dtype=torch.int64, device=device),
            seq_lens=torch.full((MAX_BS,), self.fill, dtype=torch.int64, device=device),
            seq_lens_cpu=torch.full((MAX_BS,), self.fill, dtype=torch.int64),
            encoder_lens=None,
            mamba_track_indices=None,  # tracking is off for this batch
        )
        # One static in_proj row set, split per step exactly as the mixer splits
        # it, so the conv input and both gate blocks reach the backend with the
        # strides the model actually produces (not three dense buffers).
        self.projected = torch.zeros(
            MAX_BS, sum(_split_sizes()), dtype=_GEO.conv_dtype, device=device
        )
        # The graph records its write through this buffer; the runtime batch's own
        # locations are a separate tensor that the replay view carries.
        self.out_cache_loc = torch.zeros(MAX_BS, dtype=torch.int64, device=device)
        self.runtime_out_cache_loc = torch.zeros_like(self.out_cache_loc)
        self.graphs, self.outs, self.preps = {}, {}, []
        self.pool_handle = None
        self.batch = None

    def _prep(self, bs, in_capture=False, forward_batch=None):
        """The runner's out-of-graph prep hook: once at capture, once per replay."""
        view = (
            forward_batch
            if in_capture
            else build_replay_fb_view(
                forward_batch,
                self.buffers,
                bs,
                bs,
                bs,
                self.fill,
                ForwardMode.DECODE,
                False,
            )
        )
        self.preps.append((bs, in_capture, _capturing()))
        self.backend.init_forward_metadata_out_graph(view, in_capture=in_capture)
        return view

    def step(self, bs):
        """The region the graph records, in the order ``run_once`` records it.

        The conv rows are made contiguous (the mixer does that for the unfused
        backend); the two gate blocks go over as strided slices.
        """
        self.backend.init_forward_metadata_in_graph(self.batch)
        mixed_qkv, a, b = _split_projected(self.projected[:bs])
        return self.backend.forward_decode(
            self.layer, self.batch, mixed_qkv.contiguous(), a, b
        )

    def capture_batch(self, bs):
        """The batch the runner captures with: slices of the SAME static buffers
        ``load_batch`` refreshes, over the padding rows and the fill length the
        buffers were allocated with — not a copy of them.
        """
        return ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=self.buffers.input_ids[:bs],
            req_pool_indices=self.buffers.req_pool_indices[:bs],
            seq_lens=self.buffers.seq_lens[:bs],
            seq_lens_cpu=self.buffers.seq_lens_cpu[:bs],
            out_cache_loc=self.out_cache_loc[:bs],
            seq_lens_sum=self.fill * bs,
            positions=self.buffers.positions[:bs],
        )

    def capture(self, bs):
        """``capture_one_shape`` and ``capture_one`` for one bucket size."""
        # Warmup and capture run on the dummy rows the buffers start with, so they
        # can only dirty state no live request owns.
        self.batch = self.capture_batch(bs)
        self._prep(bs, in_capture=True, forward_batch=self.batch)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):  # kernels loaded, one-time setup paid, pre-capture
                torch.cuda.synchronize()
                self.step(bs)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        if self.pool_handle is None:
            # One pool for every bucket, as the runner's graph backend keeps it.
            self.pool_handle = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(graph, stream=stream, pool=self.pool_handle):
            self.outs[bs] = self.step(bs)
        self.graphs[bs] = graph
        torch.cuda.synchronize()

    def runtime_batch(self, bs, rows, length):
        """A step's runtime batch, for ``build_replay_fb_view`` only: it carries the
        step's own write locations, which the view hands to the backend instead of
        the graph's copy of them."""
        return _batch(bs, rows, length, self.device, self.runtime_out_cache_loc[:bs])

    def load(self, bs, rows, length, projected):
        """Refresh the static buffers in place, as ``fill_from`` does per replay."""
        self.buffers.req_pool_indices[:bs].copy_(
            torch.tensor(rows, dtype=torch.int64, device=self.device)
        )
        self.buffers.seq_lens[:bs].fill_(length)
        self.buffers.seq_lens_cpu[:bs].fill_(length)
        self.buffers.positions[:bs].fill_(length - 1)
        locs = torch.arange(1, MAX_BS + 1, dtype=torch.int64, device=self.device)
        self.out_cache_loc[:bs].copy_(locs[:bs])
        self.runtime_out_cache_loc[:bs].copy_(locs[:bs])
        self.projected[:bs].copy_(_pack(projected))

    def replay(self, bs, forward_batch, prep=True):
        """Replay-prep over the production view, then the recorded region."""
        if prep:
            self._prep(bs, forward_batch=forward_batch)
        self.graphs[bs].replay()
        return self.outs[bs].clone()


@unittest.skipUnless(
    torch.cuda.is_available(), "recording a decode graph needs a CUDA device"
)
class TestRecordedGdpDecodeGraph(unittest.TestCase):
    """Replays of one captured GDP decode step, against the eager production step."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda")
        cls.eager_pool = _pool(cls.device)
        cls.graph_pool = _pool(cls.device)
        cls.eager = Mistral5GDPAttnBackend(_runner(cls.eager_pool, cls.device))
        cls.graphed = Mistral5GDPAttnBackend(_runner(cls.graph_pool, cls.device))
        cls.layer = _layer(cls.device)
        cls.mirror = _GdpGraphMirror(cls.graphed, cls.layer, cls.device)
        # Both tables start empty: the graph is captured against the padding slot.
        _set_mapping(cls.eager_pool, {})
        _set_mapping(cls.graph_pool, {})
        # One graph-state allocation for the runner, then one capture prep per
        # bucket size — each graph records its own per-bs buffer.
        cls.graphed.init_cuda_graph_state(MAX_BS, MAX_BS)
        cls.captured = {}
        for bs in (1, 2):
            cls.mirror.capture(bs)
            meta = cls.graphed.forward_metadata
            torch.cuda.synchronize()
            cls.captured[bs] = (
                meta.mamba_cache_indices,
                meta.mamba_cache_indices.tolist(),
                meta.query_start_loc.tolist(),
            )  # the buffer THIS bucket's own prep filled, and what it left in it
        cls.pristine = {
            pool: tuple(t.clone() for t in _states(pool))
            for pool in (cls.eager_pool, cls.graph_pool)
        }

    def setUp(self):
        # No case inherits another's state, whatever order they ran in. The
        # warmups and the capture touched the padding slot only, so every live row
        # of both pools starts at the zeros the pool was allocated with.
        for pool, (conv, ssm) in self.pristine.items():
            live_conv, live_ssm = _states(pool)
            live_conv.copy_(conv)
            live_ssm.copy_(ssm)
        _set_mapping(self.eager_pool, {})
        _set_mapping(self.graph_pool, {})
        self.assertEqual(
            [p for p in self.mirror.preps if p[1]],
            [(1, True, False), (2, True, False)],
            "the capture-time prep did not run exactly once per graph, and outside "
            "the capture region",
        )

    # -- the comparison every case runs ---------------------------------------

    def _step(
        self,
        bs,
        rows,
        length,
        seed,
        *,
        label,
        mapping,
        prep=True,
        agree=True,
        frozen=(),
        expect_slots=None,
    ):
        """One decode step through both paths, then everything that must match.

        ``frozen`` names slots this step must not move, ``expect_slots`` overrides
        the slot order this step must run on. Returns the replayed output, so a case
        can compare two steps of one bucket.
        """
        _set_mapping(self.eager_pool, mapping)
        _set_mapping(self.graph_pool, mapping)
        # What the step has to run on, derived here from the rows and the table —
        # not read back out of the code under test.
        expect_slots = (
            [mapping[row] for row in rows] if expect_slots is None else expect_slots
        )
        projected = _projected(bs, seed, self.device)
        self.mirror.load(bs, rows, length, projected)
        batch = self.mirror.runtime_batch(bs, rows, length)
        rows_frozen = list(frozen)
        quiet = {
            pool: [_rows(t, rows_frozen).clone() for t in _states(pool)]
            for pool in (self.eager_pool, self.graph_pool)
        }
        with self.subTest(step=label):
            self.eager.init_forward_metadata(batch)
            expected = self.eager.forward_decode(self.layer, batch, *projected)
            got = self.mirror.replay(bs, batch, prep=prep)
            conv_e, ssm_e = _states(self.eager_pool)
            conv_g, ssm_g = _states(self.graph_pool)
            if agree:
                torch.testing.assert_close(
                    got,
                    expected.clone(),
                    rtol=0,
                    atol=0,
                    msg=lambda msg: f"{label}: the replay is not the eager step\n{msg}",
                )
                self.assertTrue(
                    torch.equal(conv_g, conv_e) and torch.equal(ssm_g, ssm_e),
                    f"{label}: the two state pools disagree, so a slot that should "
                    "not have moved did",
                )
                for name, backend in (("eager", self.eager), ("graph", self.graphed)):
                    self.assertEqual(
                        backend.forward_metadata.mamba_cache_indices.tolist(),
                        expect_slots,
                        f"{label}: {name} ran on another slot order",
                    )  # the refresh reached the buffer the captured kernels read
            else:
                self.assertFalse(
                    torch.equal(got, expected.clone()),
                    f"{label}: skipping the prep hook changed nothing, so nothing "
                    "here distinguishes a graph that follows the refreshed table "
                    "from one that never consults it",
                )
                self.assertFalse(
                    torch.equal(conv_g, conv_e),
                    f"{label}: skipping the prep hook still wrote the same slots",
                )
                self.assertEqual(
                    self.graphed.forward_metadata.mamba_cache_indices.tolist(),
                    expect_slots,
                )  # and it is the stale order, not this step's
            for name, conv, ssm in (("eager", conv_e, ssm_e), ("graph", conv_g, ssm_g)):
                self.assertTrue(
                    bool(conv.isfinite().all())
                    and bool(ssm.isfinite().all())
                    and bool(got.isfinite().all()),
                    f"{label}: non-finite conv state, recurrent state or output",
                )
                for slot in (SLOT_PAD, SLOT_SPARE):
                    self.assertFalse(
                        _nonzero(conv[slot]) or _nonzero(ssm[slot]),
                        f"{label}: {name} slot {slot} is the padding row or the spare",
                    )
            for pool, snapshot in quiet.items():
                for i, what in enumerate(("conv window", "recurrent state")):
                    self.assertTrue(
                        torch.equal(
                            snapshot[i], _rows(_states(pool)[i], rows_frozen)
                        ),
                        f"{label}: {what} of a slot this step does not own moved in "
                        f"the {'eager' if pool is self.eager_pool else 'graph'} pool",
                    )
            if agree:
                # And which row went where, read straight off the conv history: the
                # kernel stores this step's raw input in the last column of the
                # window it rolled, so the window names the batch position that
                # owns the slot — no GDP math involved, and nothing shared with the
                # expectation above.
                for name, conv in (("eager", conv_e), ("graph", conv_g)):
                    for position, slot in enumerate(expect_slots):
                        self.assertTrue(
                            torch.equal(conv[slot][:, -1], projected[0][position]),
                            f"{label}: {name} slot {slot} rolled the conv window of "
                            f"batch position {position}",
                        )
        return got

    def _clear(self, *slots):
        """Retire a slot's state the way the pool does, on both pools."""
        for pool in (self.eager_pool, self.graph_pool):
            pool.mamba_pool.clear_slots(
                torch.tensor(list(slots), dtype=torch.int64, device=self.device)
            )
        torch.cuda.synchronize()

    # -- cases ----------------------------------------------------------------

    def test_capture_prep_left_each_bucket_its_own_indices(self):
        """The state each graph recorded a pointer to, at capture time."""
        pointers = {}
        for bs, (buffer, indices, start_loc) in self.captured.items():
            with self.subTest(bs=bs):
                self.assertEqual(buffer.shape, (bs,))
                self.assertEqual(
                    indices, [SLOT_PAD] * bs
                )  # the dummy batch: no live slot
                self.assertEqual(start_loc, list(range(bs + 1)))
                self.assertEqual(
                    buffer.data_ptr(),
                    self.graphed.state_indices_list[bs - 1].data_ptr(),
                )  # and it is this bucket's buffer, not the other one's
                pointers[bs] = buffer.data_ptr()
        self.assertNotEqual(pointers[1], pointers[2])

    def test_replay_matches_eager_for_more_than_one_step(self):
        """Two rows grown in place, four steps: each step reads the conv window and
        the recurrent state the previous one left, and both paths agree exactly."""
        mapping = {REQ_A: SLOT_A, REQ_B: SLOT_B}
        previous = None
        for tick, length in enumerate(LENGTHS[:4]):
            self._step(
                2,
                [REQ_A, REQ_B],
                length,
                tick,
                label=f"grow to {length}",
                mapping=mapping,
            )
            conv, ssm = _states(self.graph_pool)
            if previous is not None:
                self.assertFalse(
                    torch.equal(conv, previous[0]) and torch.equal(ssm, previous[1]),
                    f"a step at length {length} left the state exactly as it was",
                )
            previous = (conv.clone(), ssm.clone())
        for slot in (SLOT_A, SLOT_B):
            self.assertTrue(
                _nonzero(_states(self.graph_pool)[0][slot])
                and _nonzero(_states(self.graph_pool)[1][slot]),
                f"slot {slot} never advanced, so every match above was free",
            )

    def test_reversed_request_rows_run_on_the_reversed_slot_order(self):
        """The live rows of the batch, in the other order, over one fixed table.

        Two divergent histories first; then the same table read through reversed
        rows and back, with the lengths still growing. The ordered slot ids are
        spelled out per step, and each step's conv window says which batch position
        actually rolled it.
        """
        mapping = {REQ_A: SLOT_A, REQ_B: SLOT_B}
        for tick, length in enumerate(LENGTHS[:2]):
            self._step(
                2,
                [REQ_A, REQ_B],
                length,
                40 + tick,
                label=f"grow to {length}",
                mapping=mapping,
            )
        for tick, (rows, order) in enumerate(
            (
                ([REQ_B, REQ_A], [SLOT_B, SLOT_A]),
                ([REQ_B, REQ_A], [SLOT_B, SLOT_A]),
                ([REQ_A, REQ_B], [SLOT_A, SLOT_B]),
            )
        ):
            self._step(
                2,
                rows,
                LENGTHS[2 + tick],
                42 + tick,
                label=f"rows {[r for r in rows]} -> slots {order}",
                mapping=mapping,
                expect_slots=order,
            )

    def test_replay_follows_a_repointed_row_and_a_stale_table(self):
        """Move one live row to a fresh slot: the step must run on the new slot and
        leave the old one's history alone. Then move it again and replay without the
        prep hook, where the stale captured indices have to show."""
        mapping = {REQ_A: SLOT_A, REQ_B: SLOT_B}
        self._step(
            2, [REQ_A, REQ_B], LENGTHS[0], 10, label="before the move", mapping=mapping
        )
        self._step(
            2,
            [REQ_A, REQ_B],
            LENGTHS[1],
            11,
            label="row re-pointed at a fresh slot",
            mapping={REQ_A: SLOT_FRESH, REQ_B: SLOT_B},
            frozen=(SLOT_A,),
        )
        conv, ssm = _states(self.graph_pool)
        self.assertTrue(
            _nonzero(conv[SLOT_FRESH]) and _nonzero(ssm[SLOT_FRESH]),
            "the step did not run on the slot the live table names",
        )
        self._step(
            2,
            [REQ_A, REQ_B],
            LENGTHS[2],
            12,
            label="table moved, prep hook skipped",
            mapping={REQ_A: SLOT_A, REQ_B: SLOT_FRESH},
            prep=False,
            agree=False,
            expect_slots=[SLOT_FRESH, SLOT_B],  # what the last prep left behind
        )

    def _witness(self, slot):
        """One slot's conv window and recurrent state, cloned out of each pool."""
        return {
            pool: tuple(states[slot].clone() for states in _states(pool))
            for pool in (self.eager_pool, self.graph_pool)
        }

    def _assert_slot(self, slot, label, *, equals=None, zero=False, live=False):
        """What one slot of BOTH pools has to look like at this point of a case."""
        for name, pool in (("eager", self.eager_pool), ("graph", self.graph_pool)):
            with self.subTest(at=label, pool=name, slot=slot):
                conv, ssm = _states(pool)
                if equals is not None:
                    self.assertTrue(
                        torch.equal(conv[slot], equals[pool][0])
                        and torch.equal(ssm[slot], equals[pool][1]),
                        f"{label}: slot {slot} moved in the {name} pool",
                    )
                if zero:
                    self.assertFalse(
                        _nonzero(conv[slot]) or _nonzero(ssm[slot]),
                        f"{label}: slot {slot} still holds state in the {name} pool",
                    )
                if live:
                    self.assertTrue(
                        _nonzero(conv[slot]) and _nonzero(ssm[slot]),
                        f"{label}: slot {slot} never advanced in the {name} pool",
                    )

    def test_cleared_slot_is_reused_under_a_live_neighbour(self):
        """2 -> 1 request (the other bucket, the same pool), the retired slot
        cleared, then reused by a new request while its neighbour keeps running."""
        mapping = {REQ_A: SLOT_A, REQ_B: SLOT_B}
        self._step(
            2, [REQ_A, REQ_B], LENGTHS[0], 20, label="both live", mapping=mapping
        )
        # Everything from here touches request B's slot only, so the neighbour's
        # state is pinned in both pools, before the first B-only step.
        neighbour = self._witness(SLOT_A)
        # The batch shrinks to one request, so this step replays through the bs=1
        # graph over the same pool: the state has to carry across the bucket switch.
        alone = self._step(
            1,
            [REQ_B],
            LENGTHS[1],
            21,
            label="row B alone",
            mapping=mapping,
            frozen=(SLOT_A,),
        )
        self._assert_slot(SLOT_B, "before the clear", live=True)
        self._assert_slot(
            SLOT_A, "through the shrunk batch", equals=neighbour, live=True
        )
        self._clear(SLOT_B)
        self._assert_slot(SLOT_B, "after the clear", zero=True)
        self._assert_slot(SLOT_A, "after the clear", equals=neighbour, live=True)
        # Same request row, same projected inputs, zeroed history: the answer has to
        # move, because the window and the state it was read against are gone rather
        # than carried over.
        cleared = self._step(
            1,
            [REQ_B],
            LENGTHS[1],
            21,
            label="same inputs against a cleared slot",
            mapping=mapping,
            frozen=(SLOT_A,),
        )
        self.assertFalse(
            torch.equal(cleared, alone),
            "a cleared slot replayed the step its live history just produced",
        )
        # The probe wrote request B's history back in, so retire it again: the new
        # request must inherit nothing of B's.
        self._clear(SLOT_B)
        self._assert_slot(SLOT_B, "immediately before the new request", zero=True)
        self._assert_slot(
            SLOT_A, "immediately before the new request", equals=neighbour
        )
        # A new request takes the cleared slot while its neighbour is still live.
        recycled = {REQ_A: SLOT_A, REQ_C: SLOT_B}
        self._step(
            2,
            [REQ_A, REQ_C],
            LENGTHS[2],
            22,
            label="recycled slot beside a live neighbour",
            mapping=recycled,
        )
        self._assert_slot(SLOT_A, "after the recycled step", live=True)
        self.assertFalse(
            torch.equal(
                self._witness(SLOT_A)[self.graph_pool][1], neighbour[self.graph_pool][1]
            ),
            "the neighbour stopped advancing beside the recycled slot",
        )
        self._step(
            2,
            [REQ_A, REQ_C],
            LENGTHS[3],
            23,
            label="recycled slot, second step",
            mapping=recycled,
        )
        self._assert_slot(SLOT_B, "two steps in", live=True)

    def test_replay_ran_recorded_work_after_the_runner_replay_prep(self):
        """The replay path is out-of-graph prep plus the recorded region: no Python
        forward, and the recorded kernels are what moved the state."""
        _set_mapping(self.graph_pool, {REQ_A: SLOT_A, REQ_B: SLOT_B})
        self.mirror.load(2, [REQ_A, REQ_B], LENGTHS[0], _projected(2, 30, self.device))
        batch = self.mirror.runtime_batch(2, [REQ_A, REQ_B], LENGTHS[0])
        self.mirror._prep(2, forward_batch=batch)  # so this step is not all padding
        replays = len([p for p in self.mirror.preps if not p[1]])
        conv_before, ssm_before = (t.clone() for t in _states(self.graph_pool))

        def boom(*args, **kwargs):
            raise AssertionError("the replay called Python instead of the graph")

        self.graphed.forward_decode = boom
        self.graphed.init_forward_metadata_in_graph = boom
        try:
            self.mirror.replay(2, batch)
        finally:
            del self.graphed.forward_decode
            del self.graphed.init_forward_metadata_in_graph
        self.assertEqual(
            len([p for p in self.mirror.preps if not p[1]]),
            replays + 1,
            "the replay did not run the out-of-graph prep the runner runs",
        )
        torch.cuda.synchronize()
        conv_after, ssm_after = _states(self.graph_pool)
        self.assertFalse(
            torch.equal(conv_after, conv_before) and torch.equal(ssm_after, ssm_before),
            "no recorded kernel ran: the state is exactly what it was",
        )


@unittest.skipUnless(
    torch.cuda.is_available(), "the fused GDP decode step is a CUDA part"
)
class TestFusedSm120Decode(unittest.TestCase):
    """Device check of the SM120 fused decode step, against the FLA path it replaces.

    The thing under test is production ``forward_decode`` with its fused hook
    resolved; the baseline is the same ``forward_decode`` with that hook forced off
    -- the ``n*T`` FLA reduction -- on separate pools initialised the same way and
    stepped on identical inputs. Dispatch is proven by the hook: what it returned is
    recorded per step, so a silent fallback fails the case instead of quietly
    comparing FLA with FLA, and the fused path is also compared with itself (two
    pools, eager against recorded). Numerical agreement is a separate question,
    answered against the reference pools.

    Nothing is compiled in ``setUpClass``: production resolves the kernel lazily on
    the first eager step (or on a capture warmup), and a build that fails on a
    supported card must FAIL here rather than skip -- only an unavailable arch (or a
    fixture geometry the kernel was not compiled for) skips.

    Held here: several steps in a row, each reading what the previous one wrote; a
    live row re-pointed at another slot; a batch row on the negative sentinel (no
    state written, no unrelated state moved, and only the defined output rows
    compared, because the convolution leaves a sentinel row's output uninitialised
    on both paths); the BF16 output and the FP32 pool agreeing with FLA; the conv
    window agreeing exactly; strided ``in_proj`` gate slices; the recorded step
    replaying a bucket whose padding row carries the sentinel; and the slot rules at
    the kernel boundary itself -- slot 0 addressable and advanced like any other live
    row, a negative slot and a slot past the end of the pool computing an output
    while reading and writing no state.
    """

    # (request row -> mamba slot, batch rows, slots this step must not move) per
    # step. The third row carries the negative sentinel, which is how bucket padding
    # reaches a decode batch; step 2 swaps the two live rows over one table, step 3
    # re-points one row at a fresh slot and leaves the slot it came from behind. Only
    # the first ``LIVE_ROWS`` output rows of a step are comparable, for the reason
    # above.
    ROWS = (REQ_A, REQ_B, REQ_C)
    LIVE_ROWS = 2
    STEPS = (
        ({REQ_A: SLOT_A, REQ_B: SLOT_B, REQ_C: -1}, ROWS, ()),
        ({REQ_A: SLOT_A, REQ_B: SLOT_B, REQ_C: -1}, ROWS, ()),
        ({REQ_A: SLOT_B, REQ_B: SLOT_A, REQ_C: -1}, ROWS, ()),
        ({REQ_A: SLOT_A, REQ_B: SLOT_FRESH, REQ_C: -1}, ROWS, (SLOT_B,)),
    )

    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention import gdp_sm120_decode
        from sglang.srt.utils.common import is_sm120

        if not is_sm120():
            raise unittest.SkipTest("the fused GDP decode kernel is an SM120 part")
        if (_GEO.heads, _GEO.head_k, _GEO.head_v, _GEO.n) != (
            gdp_sm120_decode.HEADS,
            gdp_sm120_decode.HEAD_K,
            gdp_sm120_decode.HEAD_V,
            gdp_sm120_decode.RANK,
        ):
            raise unittest.SkipTest(
                "the fixture geometry is not the geometry the kernel is compiled for"
            )
        cls.fused = gdp_sm120_decode
        cls.device = torch.device("cuda")
        cls.layer = _layer(cls.device)

    def setUp(self):
        # FLA baseline, fused under test, and a second fused copy so the fused path
        # can be compared with itself. No kernel is built here: the first fused step
        # below is the production lazy compile.
        self.pools = {}
        for name in ("fla", "fused", "again"):
            pool = _pool(self.device)
            _set_mapping(pool, {})
            self.pools[name] = (
                pool,
                Mistral5GDPAttnBackend(_runner(pool, self.device)),
            )
        self.addCleanup(
            setattr, gdp_module, "_fused_gdp_decode", gdp_module._fused_gdp_decode
        )
        torch.cuda.synchronize()

    # -- one step, one path ---------------------------------------------------

    @contextlib.contextmanager
    def _watch(self, *, fused):
        """Force one path, recording what the fused hook returned per step."""
        real = gdp_module._fused_gdp_decode
        seen = []

        def hook(*args, **kwargs):
            out = real(*args, **kwargs) if fused else None
            seen.append(out is not None)
            return out

        gdp_module._fused_gdp_decode = hook
        try:
            yield seen
        finally:
            gdp_module._fused_gdp_decode = real

    def _step(self, name, projected, rows, length, *, fused):
        """One ``forward_decode`` on ``name``'s pool, over one packed in_proj row.

        The gate blocks reach the backend as strided slices of that row, as the
        mixer hands them; the conv rows are made contiguous first, as it does too.
        """
        _state_pool, backend = self.pools[name]
        batch = _batch(len(rows), rows, length, self.device)
        mixed_qkv, a, b = _split_projected(_pack(projected))
        # Both gate blocks must arrive as slices of ONE packed in_proj row, so the
        # row stride is the whole row at any batch size. ``is_contiguous()`` cannot
        # say that: a size-1 batch dimension is contiguous by definition, which is
        # exactly the padded-bucket step (one live row) below.
        gate_stride = (sum(_split_sizes()), 1)
        self.assertEqual(
            a.stride(), gate_stride, "the decay input is not a packed-row slice"
        )
        self.assertEqual(
            b.stride(), gate_stride, "the beta gate is not a packed-row slice"
        )
        with self._watch(fused=fused) as seen:
            backend.init_forward_metadata(batch)
            out = backend.forward_decode(
                self.layer, batch, mixed_qkv.contiguous(), a, b
            )
        self.assertEqual(len(seen), 1, "one decode step, one hook call")
        self.assertEqual(
            seen[0],
            fused,
            f"the {name} step "
            + (
                "fell back to FLA (a build failure is a failure, not a skip)"
                if fused
                else "ran the fused kernel"
            ),
        )
        return out

    def _ssm(self, name, slots=None):
        """One pool's recurrent state: whole, or at the named slots."""
        state = _states(self.pools[name][0])[1]
        return state if slots is None else _rows(state, slots)

    def _conv(self, name, slots=None):
        state = _states(self.pools[name][0])[0]
        return state if slots is None else _rows(state, slots)

    def _clear(self, *names):
        """Zero every slot of the named pools, the way the pool retires one."""
        rows = torch.arange(POOL_ROWS + 1, dtype=torch.int64, device=self.device)
        for name in names:
            self.pools[name][0].mamba_pool.clear_slots(rows)
        torch.cuda.synchronize()

    # -- cases ----------------------------------------------------------------

    def test_fused_decode_matches_the_fla_path_it_replaces(self):
        """Four steps, a re-pointed row and a padded row, against the unfused path."""
        for tick, (mapping, rows, frozen) in enumerate(self.STEPS):
            projected = _projected(len(rows), 60 + tick, self.device)
            for name in self.pools:
                _set_mapping(self.pools[name][0], mapping)
            quiet = {
                name: self._ssm(name, list(frozen)).clone() for name in ("fla", "fused")
            }
            with self.subTest(step=tick, mapping=mapping, rows=rows):
                args = (projected, rows, LENGTHS[tick])
                expected = self._step("fla", *args, fused=False)
                got = self._step("fused", *args, fused=True)
                again = self._step("again", *args, fused=True)
                live = (slice(None), slice(0, self.LIVE_ROWS))
                self.assertTrue(
                    torch.equal(got[live], again[live]),
                    "the fused path is not even reproducible, so nothing below is a "
                    "comparison with anything",
                )
                self.assertTrue(
                    bool(got[live].isfinite().all()),
                    "the fused step returned a non-finite output",
                )
                torch.testing.assert_close(
                    got[live].float(),
                    expected[live].float(),
                    rtol=2e-2,
                    atol=2e-2,
                    msg=lambda m: f"step {tick}: the fused output is not the FLA "
                    f"one\n{m}",
                )
                fused_ssm, fla_ssm = self._ssm("fused"), self._ssm("fla")
                torch.testing.assert_close(
                    fused_ssm,
                    fla_ssm,
                    rtol=1e-3,
                    atol=1e-5,
                    msg=lambda m: f"step {tick}: the fused FP32 pool is not the FLA "
                    f"one\n{m}",
                )
                self.assertTrue(
                    torch.equal(self._conv("fused"), self._conv("fla")),
                    "the convolution changed between the two paths",
                )
                for slot in (SLOT_PAD, SLOT_SPARE):
                    self.assertFalse(
                        _nonzero(fused_ssm[slot])
                        or _nonzero(self._conv("fused")[slot]),
                        f"the row on the negative sentinel wrote slot {slot}",
                    )
                for name, snapshot in quiet.items():
                    self.assertTrue(
                        torch.equal(snapshot, self._ssm(name, list(frozen))),
                        f"step {tick} moved a slot the {name} path does not own",
                    )
                for slot in (SLOT_A, SLOT_B, SLOT_FRESH):
                    if slot in mapping.values():
                        self.assertTrue(
                            _nonzero(fused_ssm[slot]),
                            f"slot {slot} never advanced, so the matches "
                            "above were free",
                        )

    def test_a_captured_fused_step_replays_on_the_refreshed_slot_table(self):
        """The lazy compile happens on the warmups, the replay is the eager fused
        step bitwise, and it follows the slot table the runner refreshed rather than
        the one the capture saw."""
        pool, backend = self.pools["fused"]
        backend.init_cuda_graph_state(MAX_BS, MAX_BS)
        mirror = _GdpGraphMirror(backend, self.layer, self.device)
        _set_mapping(pool, {REQ_A: SLOT_A, REQ_B: SLOT_B})
        with self._watch(fused=True) as seen:
            mirror.capture(MAX_BS)
        # Two side-stream warmups, then the captured region: three steps and every
        # one of them fused. A first compile reaching the capture would have left
        # the third entry a fallback, and an empty list would mean the hook -- and so
        # the kernel -- never ran at all.
        self.assertEqual(seen, [True, True, True])
        # The warmups and the capture ran against the padding slot; start the
        # comparisons with both pools empty again.
        self._clear("fused", "again")
        # Step 2 re-points row A at a fresh slot: the replay has to follow the
        # refreshed table and leave the slot row A came from alone.
        steps = (
            ({REQ_A: SLOT_A, REQ_B: SLOT_B}, [SLOT_A, SLOT_B], []),
            ({REQ_A: SLOT_FRESH, REQ_B: SLOT_B}, [SLOT_FRESH, SLOT_B], [SLOT_A]),
        )
        for tick, (mapping, live, frozen) in enumerate(steps):
            projected = _projected(MAX_BS, 70 + tick, self.device)
            for name in ("fused", "again"):
                _set_mapping(self.pools[name][0], mapping)
            mirror.load(MAX_BS, [REQ_A, REQ_B], LENGTHS[tick], projected)
            before = {
                name: _rows(self._ssm(name), frozen).clone()
                for name in ("fused", "again")
            }
            with self.subTest(step=tick, mapping=mapping):
                replayed = mirror.replay(
                    MAX_BS, mirror.runtime_batch(MAX_BS, [REQ_A, REQ_B], LENGTHS[tick])
                )
                eager = self._step(
                    "again", projected, [REQ_A, REQ_B], LENGTHS[tick], fused=True
                )
                self.assertTrue(
                    torch.equal(replayed, eager),
                    "the recorded step is not the eager fused step (a fallback would "
                    "show up here too)",
                )
                self.assertTrue(
                    torch.equal(self._ssm("fused", live), self._ssm("again", live))
                    and torch.equal(
                        self._conv("fused", live), self._conv("again", live)
                    ),
                    "the replay advanced different state than the eager step",
                )
                self.assertFalse(
                    _nonzero(self._ssm("fused", [SLOT_SPARE])),
                    "the replay wrote a slot no live row names",
                )
                for name, snapshot in before.items():
                    self.assertTrue(
                        torch.equal(snapshot, _rows(self._ssm(name), frozen)),
                        "the replay moved a slot this step does not own",
                    )

        # -- and a padded bucket: the replay prep hands the recorded kernels a
        # second row whose slot is the negative sentinel, so its state is read by
        # nothing, written by nothing, and only its live neighbour's output row is
        # defined (the conv leaves a sentinel row's conv output uninitialised).
        mapping = {REQ_A: SLOT_A, REQ_B: SLOT_B}
        for name in ("fused", "again"):
            _set_mapping(self.pools[name][0], mapping)
        padded_inputs = _projected(MAX_BS, 72, self.device)
        mirror.load(MAX_BS, [REQ_A, REQ_C], LENGTHS[2], padded_inputs)
        untouched = {name: self._ssm(name).clone() for name in ("fused", "again")}
        # The same step as a real one-row batch, on the reference pool.
        eager = self._step(
            "again",
            tuple(block[:1] for block in padded_inputs),
            [REQ_A],
            LENGTHS[2],
            fused=True,
        )
        view = build_replay_fb_view(
            mirror.runtime_batch(1, [REQ_A], LENGTHS[2]),
            mirror.buffers,
            MAX_BS,
            1,
            MAX_BS,
            mirror.fill,
            ForwardMode.DECODE,
            False,
        )
        backend.init_forward_metadata_out_graph(view)
        self.assertEqual(
            backend.forward_metadata.mamba_cache_indices.tolist(), [SLOT_A, -1]
        )  # the padding row arrives as the sentinel, not as slot 0
        mirror.graphs[MAX_BS].replay()
        torch.cuda.synchronize()
        padded = mirror.outs[MAX_BS].clone()
        self.assertTrue(
            torch.equal(padded[0, :1], eager[0, :1]),
            "a padded bucket replayed a different answer for its live row",
        )
        moved = [slot for slot in range(POOL_ROWS + 1) if slot != SLOT_A]
        self.assertTrue(
            torch.equal(
                _rows(self._ssm("fused"), moved), _rows(untouched["fused"], moved)
            ),
            "the sentinel row of the replay read or wrote state it does not own",
        )
        self.assertTrue(
            torch.equal(
                _rows(self._ssm("again"), moved), _rows(untouched["again"], moved)
            ),
            "the one-row eager step moved state beside its own slot",
        )

    def test_the_kernel_boundary_holds_slot_zero_padding_and_a_slot_past_the_pool(self):
        """The slot rules, checked on the fused step itself with initialised strided
        inputs and no convolution in the way (the conv hands the pool its own slots
        and expects valid ones).

        Slot 0 is an ordinary live row -- read, advanced, and bit-for-bit what the
        same row produces against an identical copy in another slot. A negative slot
        and a slot past the end of the pool compute an output from the zero state (the
        same answer the same rows give against zeroed, live slots) and neither read nor
        write pool state, so the pool is untouched and nothing is addressed outside it.
        """
        g = torch.Generator().manual_seed(SEED)
        rows, slots = 3, POOL_ROWS + 1

        def rand(*shape):
            return (
                (torch.rand(*shape, generator=g) * 2 - 1)
                .to(_GEO.conv_dtype)
                .to(self.device)
            )

        query, key, value = gdp_module.gdp_split_conv_output(
            rand(rows, _GEO.conv_dim),
            num_householder=_GEO.n,
            num_heads=_GEO.heads,
            head_k_dim=_GEO.head_k,
            head_v_dim=_GEO.head_v,
        )
        _z, _vkq, beta_logits, a = rand(rows, sum(_split_sizes())).split(
            _split_sizes(), -1
        )
        state = (
            torch.rand(slots, _GEO.heads, _GEO.head_v, _GEO.head_k, generator=g)
            .to(torch.float32)
            .to(self.device)
        )
        state[0] = state[1]  # slot 0 and slot 1 start identical, and non-zero
        before = state.clone()
        self.assertTrue(self.fused.covered(query, key, value, a, beta_logits,
                                          self.layer.A_log, self.layer.dt_bias, state,
                                          torch.tensor([0, -1, slots + 7],
                                                       dtype=torch.int32,
                                                       device=self.device)))

        def run(indices, where):
            out = self.fused.fused_decode(
                query,
                key,
                value,
                a,
                beta_logits,
                self.layer.A_log,
                self.layer.dt_bias,
                where,
                torch.tensor(indices, dtype=torch.int32, device=self.device),
            )
            self.assertIsNotNone(out, "the fused step refused what it is for")
            torch.cuda.synchronize()  # an out-of-range pool write lands here or traps
            return out

        def one_row(indices, where):
            out = self.fused.fused_decode(
                query[:1],
                key[:1],
                value[:1],
                a[:1],
                beta_logits[:1],
                self.layer.A_log,
                self.layer.dt_bias,
                where,
                torch.tensor(indices, dtype=torch.int32, device=self.device),
            )
            torch.cuda.synchronize()
            return out

        others = [slot for slot in range(slots) if slot != 0]

        out = run([0, -1, slots + 7], state)
        self.assertTrue(bool(out.isfinite().all()), "non-finite fused output")
        self.assertFalse(torch.equal(state[0], before[0]), "slot 0 was not advanced")
        self.assertTrue(
            torch.equal(_rows(state, others), _rows(before, others)),
            "a non-live slot -- the sentinel, or one past the end of the pool -- "
            "wrote state it does not own",
        )

        # Slot 0 is not a special case: the same row against an identical state in
        # slot 1 gives the same answer and the same advanced row.
        copy = before.clone()
        against_slot_1 = one_row([1], copy)
        self.assertTrue(
            torch.equal(against_slot_1[0], out[0]),
            "slot 0 is not an ordinary addressable row",
        )
        self.assertTrue(
            torch.equal(copy[1], state[0]),
            "slot 0 and slot 1 advanced differently",
        )

        # And the two non-live rows really were computed from the ZERO state rather
        # than from some other slot: the same three rows against explicitly zeroed,
        # live slots agree on rows 1 and 2 bitwise, and disagree on row 0, which read
        # state. Those zeroed slots come back advanced, so the agreement is not two
        # runs that wrote nothing anywhere.
        zeroed = torch.zeros_like(before)
        from_zero = run([0, 1, 2], zeroed)
        self.assertTrue(
            torch.equal(from_zero[1:], out[1:]),
            "the sentinel row and the past-the-pool row were not computed from the "
            "zero state (a read of the wrong slot shows up here)",
        )
        self.assertFalse(
            torch.equal(from_zero[0].float(), out[0].float()),
            "the live row read the zero state instead of its own slot",
        )
        for slot in (1, 2):
            self.assertTrue(
                _nonzero(zeroed[slot]),
                f"slot {slot} was never advanced, so the comparison above is vacuous",
            )




class TestFixture(unittest.TestCase):
    """The parts that cost nothing to check: no CUDA device, no graph."""

    device = "cpu"

    def test_geometry_is_the_documented_gdp_packing_contract(self):
        n, heads, head_k, head_v = _GEO.n, _GEO.heads, _GEO.head_k, _GEO.head_v
        value_dim, key_dim = heads * head_v, heads * head_k
        self.assertEqual(
            _GEO.conv_dim, n * value_dim + (n + 1) * key_dim
        )  # one conv row: [V_0..V_{n-1}, K_0..K_{n-1}, Q]
        self.assertEqual(_GEO.conv_window, _GEO.conv_kernel - 1)
        self.assertEqual(_GEO.params.shape.temporal, (heads, head_v, head_k))
        self.assertEqual(_GEO.ssm_dtype, torch.float32)
        self.assertEqual(_GEO.conv_dtype, torch.bfloat16)
        self.assertEqual(_GEO.params.layers, [_GEO.layer_id])
        # The pool's conv row, the state-shape helper's own answer and the packing
        # contract above are one number, not three that happen to look alike.
        self.assertEqual(_GEO.params.shape.conv_dim, _GEO.conv_dim)
        self.assertEqual(mistral5_gdp_conv_dim(_GEO.text), _GEO.conv_dim)

    def test_slots_are_positive_distinct_and_the_clear_reaches_one_row(self):
        pool = _pool(self.device)
        self.assertEqual(pool.req_index_to_mamba_index_mapping.shape, (POOL_ROWS + 1,))
        _set_mapping(pool, {REQ_A: SLOT_A, REQ_B: SLOT_B, REQ_C: SLOT_FRESH})
        self.assertEqual(
            pool.get_mamba_indices(torch.tensor([REQ_A, REQ_B, REQ_C])).tolist(),
            [SLOT_A, SLOT_B, SLOT_FRESH],
        )  # real request rows, positive distinct slots
        self.assertEqual(
            pool.req_index_to_mamba_index_mapping[REQ_SPARE].item(), SLOT_PAD
        )  # an unallocated row still reads the padding slot
        self.assertEqual(
            pool.translate_mamba_indices(torch.tensor([SLOT_A])).tolist(), [SLOT_A]
        )  # identity: the fused replay-indices path the backend takes
        conv, ssm = _states(pool)
        self.assertEqual(conv.shape, (POOL_ROWS + 1, _GEO.conv_dim, _GEO.conv_window))
        self.assertEqual(
            ssm.shape, (POOL_ROWS + 1,) + tuple(_GEO.params.shape.temporal)
        )
        # Two slots with real, different state: only one of them is about to be
        # retired, and the other is the neighbour that must survive whole.
        conv[SLOT_B] = 1
        ssm[SLOT_B] = 1
        conv[SLOT_FRESH] = 7
        ssm[SLOT_FRESH] = -3
        quiet = (conv[SLOT_FRESH].clone(), ssm[SLOT_FRESH].clone())
        pool.mamba_pool.clear_slots(torch.tensor([SLOT_B]))
        self.assertFalse(_nonzero(conv[SLOT_B]) or _nonzero(ssm[SLOT_B]))
        self.assertTrue(
            torch.equal(conv[SLOT_FRESH], quiet[0])
            and torch.equal(ssm[SLOT_FRESH], quiet[1])
        )  # the neighbour's live state survived, whole
        _set_mapping(pool, {REQ_C: SLOT_B})  # a new request reuses the cleared slot
        self.assertEqual(
            pool.get_mamba_indices(torch.tensor([REQ_C])).tolist(), [SLOT_B]
        )

    def _cpu_mirror(self):
        pool = _pool(self.device)
        backend = Mistral5GDPAttnBackend(_runner(pool, self.device))
        backend.init_cuda_graph_state(MAX_BS, MAX_BS)
        _set_mapping(pool, {REQ_A: SLOT_A, REQ_B: SLOT_B})
        return pool, backend, _GdpGraphMirror(backend, _layer(self.device), self.device)

    def test_packed_in_proj_rows_keep_the_mixer_strides_at_any_batch_size(self):
        """The gate blocks the fused step is handed are slices of one packed in_proj
        row, so the row stride -- not ``is_contiguous()``, which a size-1 batch
        dimension satisfies for any stride -- is what pins that. Checked here, on
        CPU, at both batch sizes the graphs are captured at."""
        gate_stride = (sum(_split_sizes()), 1)
        for bs in (1, MAX_BS):
            with self.subTest(bs=bs):
                projected = _projected(bs, bs, self.device)
                packed = _pack(projected)
                self.assertEqual(packed.shape, (bs, sum(_split_sizes())))
                for block, source in zip(_split_projected(packed), projected):
                    self.assertEqual(block.stride(), gate_stride)
                    self.assertTrue(torch.equal(block, source))

    def test_replay_view_is_the_production_view_and_refreshes_captured_storage(self):
        """The prep hook needs nothing the production view does not carry — and the
        refreshed table is what makes the captured indices live again."""
        pool, backend, mirror = self._cpu_mirror()
        mirror.load(1, [REQ_A], LENGTHS[0], _projected(1, 0, self.device))
        batch = mirror.runtime_batch(1, [REQ_A], LENGTHS[0])
        view = mirror._prep(1, forward_batch=batch)
        self.assertIsNot(view, batch)
        for name in ("seq_lens", "req_pool_indices", "positions", "input_ids"):
            self.assertEqual(
                getattr(view, name).data_ptr(),
                getattr(mirror.buffers, name).data_ptr(),
            )  # aliased slices of the storage the recorded work reads
        self.assertEqual(
            view.out_cache_loc.data_ptr(), mirror.runtime_out_cache_loc.data_ptr()
        )  # this step's own locations...
        self.assertNotEqual(
            view.out_cache_loc.data_ptr(), mirror.out_cache_loc.data_ptr()
        )  # ...not the storage the recorded write reads, though the same values
        self.assertTrue(
            torch.equal(view.out_cache_loc, mirror.out_cache_loc[: view.batch_size])
        )
        self.assertEqual(view.num_padding, 0)
        self.assertEqual(view.forward_mode, view.actual_forward_mode)
        self.assertIsNone(view.mamba_track_indices)
        self.assertIsNone(view.spec_info)
        self.assertNotIn("mamba_track_mask", vars(view))  # optional on a replay view
        self.assertEqual(
            backend.forward_metadata.mamba_cache_indices.tolist(), [SLOT_A]
        )
        self.assertEqual(backend.forward_metadata.query_start_loc.tolist(), [0, 1])
        captured = backend.forward_metadata.mamba_cache_indices
        _set_mapping(pool, {REQ_A: SLOT_FRESH})
        backend.init_forward_metadata_out_graph(view)
        self.assertEqual(
            captured.data_ptr(),
            backend.forward_metadata.mamba_cache_indices.data_ptr(),
        )  # refreshed in place, not swapped for a new tensor
        self.assertEqual(
            backend.forward_metadata.mamba_cache_indices.tolist(), [SLOT_FRESH]
        )

    def test_each_bucket_refreshes_its_own_captured_buffer(self):
        """``init_cuda_graph_state`` makes one buffer per bucket; a prep for bs=1 must
        not touch the bs=2 graph's storage, or the two graphs share state."""
        _, backend, mirror = self._cpu_mirror()
        self.assertEqual(len(backend.state_indices_list), MAX_BS)
        self.assertIsNot(
            backend.state_indices_list[0], backend.state_indices_list[1]
        )
        mirror.load(2, [REQ_A, REQ_B], LENGTHS[0], _projected(2, 2, self.device))
        mirror._prep(1, forward_batch=mirror.runtime_batch(1, [REQ_A], LENGTHS[0]))
        one = backend.forward_metadata.mamba_cache_indices
        mirror._prep(
            2, forward_batch=mirror.runtime_batch(2, [REQ_A, REQ_B], LENGTHS[0])
        )
        two = backend.forward_metadata.mamba_cache_indices
        self.assertEqual(one.data_ptr(), backend.state_indices_list[0].data_ptr())
        self.assertEqual(two.data_ptr(), backend.state_indices_list[1].data_ptr())
        self.assertEqual(one.tolist(), [SLOT_A])
        self.assertEqual(two.tolist(), [SLOT_A, SLOT_B])
        self.assertEqual(one.shape, (1,))
        self.assertEqual(two.shape, (2,))
        # The same bucket read through reversed live rows: the captured storage is
        # refreshed in place, so the graph's own index buffer now runs the other way.
        mirror.load(2, [REQ_B, REQ_A], LENGTHS[1], _projected(2, 3, self.device))
        mirror._prep(
            2, forward_batch=mirror.runtime_batch(2, [REQ_B, REQ_A], LENGTHS[1])
        )
        self.assertEqual(
            two.data_ptr(), backend.forward_metadata.mamba_cache_indices.data_ptr()
        )
        self.assertEqual(two.tolist(), [SLOT_B, SLOT_A])

    def test_capture_batch_reads_the_buffers_a_load_refreshes(self):
        """The captured region holds the addresses of the static buffers, so a per-step
        refresh has to reach it with nothing re-run: the capture batch is built over
        the buffers themselves, and an in-place load moves it.
        """
        _, _, mirror = self._cpu_mirror()
        batch = mirror.capture_batch(MAX_BS)
        aliased = (
            ("req_pool_indices", mirror.buffers.req_pool_indices),
            ("seq_lens", mirror.buffers.seq_lens),
            ("positions", mirror.buffers.positions),
            ("input_ids", mirror.buffers.input_ids),
            ("out_cache_loc", mirror.out_cache_loc),
        )
        for name, buffer in aliased:
            self.assertEqual(
                getattr(batch, name).data_ptr(), buffer.data_ptr()
            )  # the dummy rows the graph was recorded against
        self.assertEqual(batch.req_pool_indices.tolist(), [REQ_PAD, REQ_PAD])
        self.assertEqual(batch.seq_lens.tolist(), [mirror.fill, mirror.fill])
        mirror.load(
            MAX_BS, [REQ_B, REQ_A], LENGTHS[4], _projected(MAX_BS, 4, self.device)
        )  # no prep hook called here: the refresh alone has to land
        for name, buffer in aliased:
            self.assertEqual(getattr(batch, name).data_ptr(), buffer.data_ptr())
        self.assertEqual(batch.req_pool_indices.tolist(), [REQ_B, REQ_A])
        self.assertEqual(batch.seq_lens.tolist(), [LENGTHS[4], LENGTHS[4]])
        self.assertEqual(
            batch.seq_lens_cpu.tolist(), [LENGTHS[4], LENGTHS[4]]
        )  # the host mirror the padding count is read from, too

    def test_padded_rows_carry_the_skip_sentinel_not_slot_zero(self):
        """A bucket padded past the live batch must mark its rows for the kernels to
        skip, and see a query_start_loc that stops at the real batch."""
        _, backend, mirror = self._cpu_mirror()
        mirror.load(2, [REQ_A, REQ_B], LENGTHS[0], _projected(2, 1, self.device))
        view = build_replay_fb_view(
            mirror.runtime_batch(1, [REQ_B], LENGTHS[0]),
            mirror.buffers,
            MAX_BS,
            1,
            MAX_BS,
            mirror.fill,
            ForwardMode.DECODE,
            False,
        )
        self.assertEqual(view.num_padding, 1)
        backend.init_forward_metadata_out_graph(view)
        self.assertEqual(
            backend.forward_metadata.mamba_cache_indices.tolist(), [SLOT_A, -1]
        )  # the rows come from the recorded buffers, and only raw_bs of them live
        self.assertEqual(backend.forward_metadata.query_start_loc.tolist(), [0, 1, 1])
        self.assertEqual(mirror.buffers.req_pool_indices[1].item(), REQ_PAD)


if __name__ == "__main__":
    unittest.main()
