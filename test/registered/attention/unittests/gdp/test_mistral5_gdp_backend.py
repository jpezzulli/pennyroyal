"""CPU-only checks for the Mistral 5 GDP mixer / backend (W3).

Run with pytest (registered below for the CPU stage) or standalone, and without
a GPU, triton or the sglang package graph::

    python3 test/registered/attention/unittests/gdp/test_mistral5_gdp_backend.py
    python3 -m pytest -q test/registered/attention/unittests/gdp/test_mistral5_gdp_backend.py

``mistral5_gdp_backend`` is loaded from its source file with the one module-level
dependency it has (``MambaAttnBackendBase``) replaced by a fake, and its kernel
seams (``_fla_kernels`` / ``_conv_kernels``) replaced by the small sequential
torch implementations below, which transcribe the documented recurrences of the
repo kernels:

* ``kernels/ops/attention/fla/chunk.py`` + ``chunk_delta_h.py`` (varlen
  ``chunk_gated_delta_rule``: per step decay, then the delta update, in FP32;
  q/k l2-normalised with eps 1e-6 and q scaled by ``K ** -0.5``; each sequence's
  final state is written back into ``initial_state`` in place);
* ``kernels/ops/attention/fla/fused_recurrent.py``
  (``fused_recurrent_gated_delta_rule_update``: the same recurrence per row,
  rows whose state index is negative skipped entirely);
* the Triton causal conv1d in ``kernels/ops/mamba/causal_conv1d_triton.py``
  (depthwise, SiLU, the state window holds the RAW inputs).

What is held here:

* the ``n*T`` reduction is exact: prefill of a split-prompt varlen batch (with a
  padded row) matches an independent GDP reference written from the algebraic
  ``(I - beta k k^T)`` form, including the FP32 state written back to each pool
  slot and the conv window that prefill leaves behind;
* chunked continuation (extend, then a second extend carrying a prefix) and
  single decode steps match the same reference token by token, and independent
  sequences in one batch do not bleed into each other's slots;
* extra-buffer radix tracking snapshots state and conv window at the aligned
  cut for all three plan shapes (zero cut, mid-prompt cut, cut at the end), and
  that snapshot is then CONSUMED: two children restored out of it into their own
  live slots continue exactly as one fresh prefill of prefix+suffix does, in both
  halves of the checkpoint and with the checkpoint itself left intact
  (``TestTrackedPrefixFork``);
* target verify writes the per-draft-token state snapshots the shared MTP commit
  reads, and refuses tree drafts;
* the conv packing is ``[V_0..V_{n-1}, K_0..K_{n-1}, Q]`` (zeroing the Q block
  of the conv weight moves the read only, zeroing V moves the state only);
* the mixer's packed ``in_proj`` row blocks, its loader slice tables and the
  head-major -> Householder-major sharding are right for TP1 and TP2, at the
  Nano/Flash geometry the module documents (n=3, 24 heads, K=128, V=64, conv 4);
* target verify keys its per-token scratch by BATCH POSITION (what
  ``scatter_mamba_states_after_mtp_verify`` reads), not by ``req_pool_indices``,
  for BOTH scratch buffers (state and conv window): a non-identity request
  layout with padding is checked, NEITHER live state row moves (the conv kernel
  stores the rolled window unconditionally, so verify hands it a private
  gathered batch), and committing a rejected suffix through the documented commit
  rule leaves the accepted prefix in one request and BOTH halves of the state
  intact in the request that committed nothing;
* a strided (envelope) state pool is refused before anything is mutated, and
  target verify -- which gathers by construction -- still works on it;
* ``forward_sp`` refuses to half-work without the sequence-parallel collectives;
* the source shape: only stdlib/torch plus the hybrid base are imported at
  module scope, so loading GDP cannot pull the kernel graph, and every ported
  call site still exists in the tree with the parameters being passed;
* the SM120 fused decode step (``kernels/ops/attention/gdp_sm120_decode``): the
  geometry gate accepts the strided q/k/v + ``a``/``b`` packing decode actually
  hands over and refuses every other layout, an unavailable kernel (no build,
  no toolchain, a capture in progress) falls back to the FLA path and is cached,
  a launch error is never retried, decode's conv / track / output contract is
  unchanged either way, and the CUDA source still matches the wrapper that calls
  it. Its numbers are a device question: see
  ``test/manual/attention/test_mistral5_gdp_decode_replay.py``.

Every sglang stand-in is installed for exactly one import or call (``with
patched_modules(...)`` / ``addCleanup``), and the port is exec'd under a private
module name, so collection never leaves a fake in ``sys.modules`` nor pops a
canonical entry another component already imported --
``TestNoImportContamination`` holds that with sentinels taken immediately before
and after the loader, on the success and the failure path alike. The CI AST
collector sees ``register_cpu_ci`` at module scope.

Kernel launch/tiling behaviour, bf16 rounding inside the real FLA kernels and
CUDA-graph capture are device properties and are not claimed by this file.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


REPO = Path(__file__).resolve().parents[5]
SRT = REPO / "python" / "sglang" / "srt"
KERNELS = REPO / "python" / "sglang" / "kernels"
BACKEND_PATH = SRT / "layers" / "attention" / "mistral5_gdp_backend.py"

L2NORM_EPS = 1e-6
# GDP geometry for the checks: n=3 (Nano/Flash), small head count and dims to
# keep the sequential reference cheap; the TP1 numbers are checked separately
# against the documented 24 x 128 x 64 geometry.
N = 3
HEADS = 4
HEAD_K = 16
HEAD_V = 8
CONV_WIDTH = 4
VALUE_DIM = N * HEADS * HEAD_V
KEY_DIM = N * HEADS * HEAD_K
CONV_DIM = VALUE_DIM + KEY_DIM + HEADS * HEAD_K
CHUNK = 4
SCALE = HEAD_K**-0.5  # what the backend passes to both FLA kernels


# ==============================================================================
# Module loading: the backend's single eager import, faked.
# ==============================================================================


class FakeMambaAttnBackendBase:
    """The slice of ``MambaAttnBackendBase`` the GDP backend touches."""

    _recover_ssm = False
    needs_cpu_seq_lens = False

    pad_slot_id = -1  # kernels/ops/mamba/causal_conv1d_triton.PAD_SLOT_ID

    def __init__(self, runner):
        self.device = runner.device
        self.req_to_token_pool = runner.req_to_token_pool
        self.is_draft_worker = runner.is_draft_worker
        # The real base resolves this from get_spec().speculative_eagle_topk.
        self.topk = runner.topk
        self.forward_metadata = None
        self.base_metadata_calls = 0

    def init_forward_metadata(self, forward_batch):
        self.base_metadata_calls += 1
        self.forward_metadata = forward_batch.metadata

    def init_forward_metadata_out_graph(self, forward_batch, in_capture=False):
        self.base_metadata_calls += 1
        self.forward_metadata = forward_batch.metadata

    def _track_mamba_state_decode(
        self, forward_batch, conv_states, ssm_states, cache_indices, layer_id=None
    ):
        self.req_to_token_pool.tracked.append(ssm_states.shape)


def _fake_module(name, **attrs):
    module = types.ModuleType(name)
    module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


# Upstream's dim helpers, verbatim: the in_proj block table is checked against
# them, so a rename on either side fails the block / slice checks.
def _gdp_value_dim(config):
    return config.gdp_num_heads * config.gdp_head_dim


def _gdp_key_dim(config):
    return config.gdp_num_groups * config.gdp_key_head_dim


def _gdp_conv_dim(config):
    n = config.gdp_num_householder
    return n * _gdp_value_dim(config) + (n + 1) * _gdp_key_dim(config)


def config_fakes():
    """The Mistral 5 config module (owned by W1) as the dim math it must have."""
    return {
        "sglang.srt.configs.mistral5": _fake_module(
            "sglang.srt.configs.mistral5",
            mistral5_gdp_value_dim=_gdp_value_dim,
            mistral5_gdp_key_dim=_gdp_key_dim,
            mistral5_gdp_conv_dim=_gdp_conv_dim,
        )
    }


class _FakeLinear(torch.nn.Module):
    """ColumnParallelLinear / RowParallelLinear stand-in: shape bookkeeping only."""

    def __init__(self, input_size, output_size, tp_size=1, **kwargs):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.tp_size = tp_size
        self.weight = torch.nn.Parameter(
            torch.empty(output_size // tp_size, input_size), requires_grad=False
        )

    def forward(self, x, **kwargs):  # pragma: no cover - not exercised
        raise NotImplementedError


@contextlib.contextmanager
def patched_modules(modules):
    """Put ``modules`` in ``sys.modules`` for one import or call, then put back
    exactly what was there -- including on the exceptional path -- so no stand-in
    can leak into the rest of the suite's real sglang imports."""
    saved = {name: sys.modules.get(name) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def install_for_test(test, modules):
    """``patched_modules`` bound to a test's cleanup."""
    context = patched_modules(modules)
    context.__enter__()
    test.addCleanup(lambda: context.__exit__(None, None, None))


def _missing_package_fakes():
    """Namespace stubs for sglang packages this interpreter cannot import (no
    orjson / triton / ... on a CPU-only box); empty where the real ones load."""
    fakes = {}
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.attention",
        "sglang.srt.layers.attention.linear",
        "sglang.srt.configs",
        "sglang.srt.utils",
        "sglang.kernels",
        "sglang.kernels.ops",
        "sglang.kernels.ops.attention",
        "sglang.kernels.ops.attention.fla",
    ):
        try:
            importlib.import_module(name)
        except Exception:  # missing optional deps, or a stub-only checkout
            fakes[name] = _fake_module(name)
    return fakes


BACKEND_NAME = "sglang.srt.layers.attention.mistral5_gdp_backend"


def backend_fakes():
    """Modules the backend needs at import / construction time, faked so this
    file exercises GDP's own logic rather than the sglang import graph: the
    hybrid base class (whose real ``__init__`` wants a live ModelRunner and
    server args), the verify scratch-row table, and the Mistral 5 dim helpers."""
    fakes = _missing_package_fakes()
    fakes.update(config_fakes())
    fakes["sglang.srt.layers.attention.hybrid_linear_attn_backend"] = _fake_module(
        "sglang.srt.layers.attention.hybrid_linear_attn_backend",
        MambaAttnBackendBase=FakeMambaAttnBackendBase,
    )
    fakes["sglang.srt.layers.attention.linear.utils"] = _fake_module(
        "sglang.srt.layers.attention.linear.utils",
        build_verify_intermediate_state_indices=verify_intermediate_state_indices,
    )
    return fakes


def verify_intermediate_state_indices(pool_size, device, extra=8):
    """``linear/utils.build_verify_intermediate_state_indices``: positional rows,
    with rows past the pool clamped onto the pool's extra discard row."""
    padded = pool_size + extra
    return torch.arange(padded, dtype=torch.int32).clamp(max=pool_size)


def load_backend(path=BACKEND_PATH):
    """Exec the backend source under the fakes, under a PRIVATE module name.

    The module keeps its own reference to the faked base after the context
    closes; nothing this file installs is left in ``sys.modules``, and the
    canonical ``sglang.srt.layers.attention.mistral5_gdp_backend`` entry is never
    written or popped, so a process that already imported the real module (or
    imports it between collection and this run) is not disturbed. Every test that
    triggers one of the port's lazy imports reinstalls the same stand-ins for its
    own duration; TestNoImportContamination holds the loader to that.
    """
    with patched_modules(backend_fakes()):
        spec = importlib.util.spec_from_file_location(f"{__name__}.under_test", path)
        module = importlib.util.module_from_spec(spec)
        # Registered only while the module body runs: the port resolves relative
        # names through the import system, and the entry is removed either way.
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(spec.name, None)
    return module


def mixer_fakes(tp_size=1):
    """The layer modules Mistral5GDPMixer builds in its constructor."""
    return {
        "sglang.srt.layers.dp_attention": _fake_module(
            "sglang.srt.layers.dp_attention", is_dp_attention_enabled=lambda: False
        ),
        "sglang.srt.layers.linear": _fake_module(
            "sglang.srt.layers.linear",
            ColumnParallelLinear=_FakeLinear,
            RowParallelLinear=_FakeLinear,
        ),
        "sglang.srt.layers.radix_linear_attention": _fake_module(
            "sglang.srt.layers.radix_linear_attention",
            RadixLinearAttention=_FakeRadixLinearAttention,
        ),
        "sglang.srt.runtime_context": _fake_module(
            "sglang.srt.runtime_context",
            get_parallel=lambda: types.SimpleNamespace(
                attn_tp_size=tp_size, attn_tp_rank=0
            ),
        ),
        "sglang.srt.utils": _fake_module(
            "sglang.srt.utils", add_prefix=lambda name, prefix: f"{prefix}.{name}"
        ),
        "sglang.kernels.ops.attention.fla.layernorm_gated": _fake_module(
            "sglang.kernels.ops.attention.fla.layernorm_gated", RMSNorm=_FakeRMSNorm
        ),
    }


gdp = load_backend()


# ==============================================================================
# Kernel-seam stand-ins (see module docstring for what they transcribe)
# ==============================================================================


def _l2norm(x):
    return x / torch.sqrt((x * x).sum(-1, keepdim=True) + L2NORM_EPS)


def _delta_step(state, q, k, v, log_g, beta, scale):
    """One gated-delta-rule step: the recurrence both FLA kernels implement."""
    state = state * torch.exp(log_g).view(-1, 1, 1)
    k = _l2norm(k)
    v = v - (state @ k.unsqueeze(-1)).squeeze(-1)
    state = state + (beta.unsqueeze(-1) * v).unsqueeze(-1) * k.unsqueeze(-2)
    return state, (state @ (_l2norm(q) * scale).unsqueeze(-1)).squeeze(-1)


# What the mini kernels were handed, so the checks can assert on argument
# identity (the FLA index cache is keyed by object identity, see
# kernels/ops/attention/fla/utils.tensor_cache): cleared by every GDPTestCase.
KERNEL_CALLS: list[dict] = []


def _guard(tensors, names):
    """``fla/utils.input_guard``: every tensor argument is made contiguous.

    For a strided pool view that means the kernels' in-place state update lands
    in a copy the caller never sees -- the behaviour the backend guards against.
    """
    out = []
    for name in names:
        value = tensors[name]
        out.append(None if value is None else value.contiguous())
    return out


def mini_chunk_gated_delta_rule(
    *, q, k, v, g, beta, scale, initial_state, initial_state_indices, cu_seqlens, **kw
):
    (initial_state,) = _guard(locals(), ["initial_state"])
    assert q.shape[0] == 1 and k.shape == q.shape and v.shape[:2] == q.shape[:2]
    KERNEL_CALLS.append({"cu_seqlens": cu_seqlens})
    assert k.shape[2] == v.shape[2], "this check covers the no-GQA GDP layout"
    heads, head_v = v.shape[2], v.shape[-1]
    out = torch.zeros(1, q.shape[1], heads, head_v, dtype=v.dtype)
    bounds = [int(t) for t in cu_seqlens]
    if initial_state_indices.shape[0] != len(bounds) - 1:
        # Same contract as chunk_gated_delta_rule (chunk.py:238-245): one state
        # index per input sequence. A fixture that hands over an extra slot for a
        # row the offsets do not describe would silently skip it here.
        raise ValueError(
            f"{initial_state_indices.shape[0]} initial states for "
            f"{len(bounds) - 1} input sequences"
        )
    for seq in range(len(bounds) - 1):
        slot = int(initial_state_indices[seq])
        state = (
            initial_state[slot].float().clone()
            if slot >= 0
            else torch.zeros(heads, head_v, q.shape[-1], dtype=torch.float32)
        )
        for step in range(bounds[seq], bounds[seq + 1]):
            state, o = _delta_step(
                state,
                q[0, step].float(),
                k[0, step].float(),
                v[0, step].float(),
                g[0, step].float(),
                beta[0, step].float(),
                scale,
            )
            out[0, step] = o.to(v.dtype)
        if slot >= 0:
            initial_state[slot] = state.to(initial_state.dtype)
        # Negative slot: chunk_delta_h.py:121-131 computes
        # ``valid_state = index >= 0`` and skips BOTH the load and the in-place
        # store (fused_recurrent.py guards the same way), so the -1 sentinel must
        # not alias the pool's last row. TestPrefill poisons every uninvolved row,
        # the last one included, and checks it after every prefill and decode.
    return out, None, None


def mini_fused_recurrent_update(
    *, q, k, v, g, beta, scale, initial_state_source, initial_state_indices, **kw
):
    (initial_state_source,) = _guard(locals(), ["initial_state_source"])
    assert beta.ndim == 3 and v.ndim == 4, "scalar (per-head) beta only"
    rows, steps, heads, _ = k.shape
    out = torch.zeros(rows, steps, heads, v.shape[-1], dtype=v.dtype)
    assert initial_state_indices.shape[0] == rows, "one state index per input row"
    for row in range(rows):
        slot = int(initial_state_indices[row])
        if slot < 0:
            continue
        state = initial_state_source[slot].float().clone()
        for step in range(steps):
            state, o = _delta_step(
                state,
                q[row, step].float(),
                k[row, step].float(),
                v[row, step].float(),
                g[row, step].float(),
                beta[row, step].float(),
                scale,
            )
            out[row, step] = o.to(v.dtype)
        initial_state_source[slot] = state.to(initial_state_source.dtype)
    return out


def mini_causal_conv1d_fn(
    x,
    weight,
    bias,
    conv_states=None,
    has_initial_state=None,
    cache_indices=None,
    query_start_loc=None,
    seq_lens_cpu=None,
    activation="silu",
    **kw,
):
    """Depthwise causal conv over ``[dim, tokens]``, rolling raw window per slot."""
    assert (
        x.dim() == 2 and weight.dim() == 2
    ), "prefill conv: [dim, tokens], [dim, width]"
    dim = x.shape[0]
    width = weight.shape[-1]
    out = torch.zeros_like(x)
    bounds = [int(t) for t in query_start_loc]
    KERNEL_CALLS.append({"query_start_loc": query_start_loc})
    assert (
        cache_indices.shape[0] == len(bounds) - 1 == has_initial_state.shape[0]
    ), "one conv slot and one has-initial-state flag per input sequence"
    assert len(seq_lens_cpu) == len(bounds) - 1, "host lengths per input sequence"
    assert [int(t) for t in seq_lens_cpu] == [
        bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)
    ], "host lengths must agree with query_start_loc"
    for seq in range(len(bounds) - 1):
        start, stop = bounds[seq], bounds[seq + 1]
        slot = int(cache_indices[seq])
        window = (
            conv_states[slot].float().clone()
            if slot >= 0 and bool(has_initial_state[seq])
            else torch.zeros(dim, width - 1, dtype=torch.float32)
        )
        raw = x[:, start:stop].float()
        padded = torch.cat([window, raw], dim=-1)
        taps = weight.float()
        for step in range(stop - start):
            acc = (padded[:, step : step + width] * taps).sum(-1)
            if bias is not None:
                acc = acc + bias.float()
            out[:, start + step] = _activate(acc, activation)
        if slot >= 0:
            conv_states[slot] = padded[:, -(width - 1) :].to(conv_states.dtype)
    return out


def mini_fused_recurrent_final_state(
    *, q, k, v, g, beta, scale, initial_state, output_final_state, **kw
):
    """``fused_recurrent_gated_delta_rule``: same recurrence per row, but the
    final state comes back in a freshly allocated FP32 tensor and the pool (or
    the copy handed in) is left alone."""
    (initial_state,) = _guard(locals(), ["initial_state"])
    assert output_final_state
    rows, steps, heads, _ = k.shape
    out = torch.zeros(rows, steps, heads, v.shape[-1], dtype=v.dtype)
    state = initial_state.float().clone()
    for row in range(rows):
        for step in range(steps):
            state[row], o = _delta_step(
                state[row],
                q[row, step].float(),
                k[row, step].float(),
                v[row, step].float(),
                g[row, step].float(),
                beta[row, step].float(),
                scale,
            )
            out[row, step] = o.to(v.dtype)
    return out, state


def mini_causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    intermediate_conv_window=None,
    intermediate_state_indices=None,
    **kw,
):
    """Decode roll: ``x`` is ``[batch, dim]`` or ``[batch, dim, steps]``.

    Mirrors causal_conv1d_triton.py:1219-1221 -- a 2-D input (decode) comes back
    2-D; the 3-D verify batch keeps its step dimension.
    """
    assert weight.dim() == 2, "the conv wrappers take [conv_dim, kernel]"
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, steps = x.shape
    width = weight.shape[-1]
    out = torch.zeros_like(x)
    assert (
        conv_state_indices.shape[0] == batch
    ), "exactly one conv state index per input row"
    for row in range(batch):
        slot = int(conv_state_indices[row])
        if slot < 0:
            continue
        window = conv_state[slot].float().clone()
        for step in range(steps):
            raw = x[row, :, step].float()
            acc = (torch.cat([window, raw.unsqueeze(-1)], -1) * weight.float()).sum(-1)
            if bias is not None:
                acc = acc + bias.float()
            out[row, :, step] = _activate(acc, activation)
            window = torch.cat([window[:, 1:], raw.unsqueeze(-1)], -1)
            if intermediate_conv_window is not None:
                scratch = int(intermediate_state_indices[row])
                if scratch >= 0:
                    intermediate_conv_window[scratch, step] = window.to(
                        intermediate_conv_window.dtype
                    )
        conv_state[slot] = window.to(conv_state.dtype)
    returned = out.squeeze(-1) if unsqueeze else out
    KERNEL_CALLS.append({"conv_update_shape": tuple(returned.shape)})
    return returned


def _activate(x, activation):
    return F.silu(x) if activation in ("silu", "swish", True) else x


def patch_kernels(test):
    """Route the backend through the mini kernels for one test."""

    def restore(fla, conv):
        gdp._fla_kernels, gdp._conv_kernels = fla, conv

    before = (gdp._fla_kernels, gdp._conv_kernels)
    test.addCleanup(restore, *before)
    gdp._fla_kernels = lambda: (
        mini_chunk_gated_delta_rule,
        mini_fused_recurrent_update,
        mini_fused_recurrent_final_state,
    )
    gdp._conv_kernels = lambda: (mini_causal_conv1d_fn, mini_causal_conv1d_update)
    test.addCleanup(setattr, gdp, "_mamba_cache_chunk_size", _real_chunk_size)


_real_chunk_size = gdp._mamba_cache_chunk_size


# ==============================================================================
# Independent GDP reference (algebraic form, not the kernels' update form)
# ==============================================================================


def reference_gdp(state, query, key, value, log_alpha, beta, scale):
    """Advance ``state [H,V,K]`` over ``query [T,H,K]``, ``key [T,n,H,K]``,
    ``value [T,n,H,V]``, ``log_alpha [T,H]``, ``beta [T,n,H]``.

    Each token: one decay, then ``n`` Householder rewrites
    ``S <- S (I - b k k^T) + b v k^T`` with unit ``k``, read with the query after
    the last one. Written from that algebra -- an explicit identity-matrix
    product -- rather than the rank-1 form the kernels use.
    """
    tokens, heads, head_k = query.shape
    householder = key.shape[1]
    head_v = value.shape[-1]
    eye = torch.eye(head_k, dtype=torch.float32)
    state = state.clone()
    out = torch.zeros(tokens, heads, head_v, dtype=torch.float32)
    for step in range(tokens):
        state = state * torch.exp(log_alpha[step]).view(heads, 1, 1)
        for h in range(householder):
            k_hat = _l2norm(key[step, h].float())
            v_hat = value[step, h].float()
            b_hat = beta[step, h].float().view(heads, 1, 1)
            reflect = eye - b_hat * k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
            state = state @ reflect
            state = state + b_hat * v_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        out[step] = (
            state @ (_l2norm(query[step].float()) * scale).unsqueeze(-1)
        ).squeeze(-1)
    return state, out


def conv_outputs(raw, weight, window=None):
    """Post-conv activations ``[T, conv_dim]`` (FP32), independent of the kernel.

    ``weight`` is the rank-2 ``[conv_dim, kernel]`` view the layer actually hands
    the conv wrappers (``RadixLinearAttention(conv_weights=weight.view(dim, -1))``
    -> mistral5_gdp_backend.py:1038); both real wrappers do ``_, width =
    weight.shape`` (causal_conv1d_triton.py:453, :1053).
    """
    assert weight.dim() == 2, "the conv wrappers take [conv_dim, kernel]"
    width = weight.shape[-1]
    tail = (
        window.float()
        if window is not None
        else torch.zeros(weight.shape[0], width - 1, dtype=torch.float32)
    )
    padded = torch.cat([tail, raw.float().T], -1)
    taps = weight.float().squeeze(1)
    return torch.stack(
        [
            _activate((padded[:, step : step + width] * taps).sum(-1), "silu")
            for step in range(raw.shape[0])
        ]
    )


def gdp_terms(post_conv):
    """Split a ``[T, conv_dim]`` post-conv row set into the reference's q/k/v."""
    tokens = post_conv.shape[0]
    value = post_conv[:, :VALUE_DIM].view(tokens, N, HEADS, HEAD_V)
    key = post_conv[:, VALUE_DIM : VALUE_DIM + KEY_DIM].view(tokens, N, HEADS, HEAD_K)
    query = post_conv[:, VALUE_DIM + KEY_DIM :].view(tokens, HEADS, HEAD_K)
    return query, key, value


# ==============================================================================
# Fixtures
# ==============================================================================


class Fixture:
    """One GDP layer's inputs, the packed tensors handed to the backend, and the
    reference q/k/v/log-decay/beta those packed tensors imply.

    The mixer hands the backend BF16 projections, and the post-conv activations
    come back in the activation dtype too, so the reference reads the same
    rounded values the kernels do; what is left to compare is FP32 accumulation
    order, nothing else.
    """

    TOKEN_ATTRS = (
        "raw",
        "conv_in",
        "a",
        "b",
        "a_in",
        "b_in",
        "post",
        "q",
        "k",
        "v",
        "log_alpha",
        "beta",
    )

    def __init__(
        self,
        tokens,
        seed,
        window=None,
        dtype=torch.bfloat16,
        same_layer_as=None,
    ):
        """``same_layer_as=(conv_weight, A_log, dt_bias)`` shares one layer's
        parameters across the rows of a batch, as one GDP layer's forward does."""
        g = torch.Generator().manual_seed(seed)
        self.dtype = dtype
        self.raw = torch.randn(tokens, CONV_DIM, generator=g)
        self.a = torch.randn(tokens, HEADS, generator=g)
        self.b = torch.randn(tokens, N * HEADS, generator=g)
        if same_layer_as is None:
            self.weight = torch.randn(CONV_DIM, 1, CONV_WIDTH, generator=g)
            self.A_log, self.dt_bias = (
                torch.randn(HEADS, generator=g),
                torch.randn(HEADS, generator=g),
            )
        else:
            self.weight, self.A_log, self.dt_bias = (
                value.clone() for value in same_layer_as
            )
        self.window = window
        self._derive()

    def _derive(self):
        tokens = self.raw.shape[0]
        self.conv_in = self.raw.to(self.dtype)
        self.a_in = self.a.to(self.dtype)
        self.b_in = self.b.to(self.dtype)
        # What the causal conv writes for the window it leaves behind, and what
        # the recurrence consumes: the activation dtype's rounding of FP32 math.
        self.post = (
            conv_outputs(
                self.conv_in.float(), self.weight.view(CONV_DIM, -1), self.window
            )
            .to(self.dtype)
            .float()
        )
        self.q, self.k, self.v = gdp_terms(self.post)
        self.log_alpha = -self.A_log.exp() * F.softplus(
            self.a_in.float() + self.dt_bias
        )
        self.beta = self.b_in.float().sigmoid().view(tokens, N, HEADS)

    def with_weight(self, weight):
        """The same tokens through a different conv weight (packing checks)."""
        other = object.__new__(Fixture)
        for name, value in self.__dict__.items():
            setattr(other, name, value)
        other.weight = weight
        other._derive()
        return other

    def sliced(self, lo, hi):
        other = object.__new__(Fixture)
        for name, value in self.__dict__.items():
            setattr(other, name, value[lo:hi] if name in self.TOKEN_ATTRS else value)
        return other

    def layer_params(self):
        return (self.weight, self.A_log, self.dt_bias)

    def layer(self, layer_id=0):
        return types.SimpleNamespace(
            layer_id=layer_id,
            num_q_heads=HEADS,
            num_k_heads=HEADS,
            num_v_heads=HEADS,
            head_q_dim=HEAD_K,
            head_k_dim=HEAD_K,
            head_v_dim=HEAD_V,
            conv_weights=self.weight.view(CONV_DIM, -1),
            bias=None,
            activation="silu",
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=None,
        )

    def window_left(self):
        """The conv state row this extend leaves in its pool slot."""
        tail = (
            self.window
            if self.window is not None
            else torch.zeros(CONV_DIM, CONV_WIDTH - 1, dtype=torch.float32)
        )
        return torch.cat([tail, self.conv_in.float().T], -1)[:, -(CONV_WIDTH - 1) :]

    def reference(self, state=None):
        return reference_gdp(
            torch.zeros(HEADS, HEAD_V, HEAD_K) if state is None else state,
            self.q,
            self.k,
            self.v,
            self.log_alpha,
            self.beta,
            SCALE,
        )


def _appended(prefix, suffix_tokens, seed):
    """``prefix`` followed by a fresh suffix, as one sequence through one GDP layer.

    Only the raw projections are concatenated, then re-derived, so the prefix rows
    keep their values and the suffix is a different continuation of the SAME
    cached prefix; ``reference()`` of the result is the fresh prefix+suffix
    computation a continuation from a prefix checkpoint has to reproduce.
    """
    suffix = Fixture(suffix_tokens, seed, same_layer_as=prefix.layer_params())
    joined = object.__new__(Fixture)
    for name, value in prefix.__dict__.items():
        setattr(joined, name, value)
    for name in ("raw", "a", "b"):
        setattr(joined, name, torch.cat([getattr(prefix, name), getattr(suffix, name)]))
    joined.window = None
    joined._derive()
    return joined


class FakePool:
    """The pool rows a GDP layer sees: BF16 conv window, FP32 recurrent state
    (the real conv row is the activation dtype, the state row --mamba-ssm-dtype)."""

    def __init__(self, slots, intermediate_steps=0, envelope=False):
        # ``envelope`` mimics a page-major / unified-memory pool: every per-slot
        # pitch spans two rows, so the layer's conv and state views are strided.
        stride = 2 if envelope else 1
        conv = torch.zeros(
            slots * stride, CONV_DIM, CONV_WIDTH - 1, dtype=torch.bfloat16
        )[::stride]
        temporal = torch.zeros(
            slots * stride, HEADS, HEAD_V, HEAD_K, dtype=torch.float32
        )[::stride]
        intermediate = (
            torch.full(
                (slots + 1, intermediate_steps, HEADS, HEAD_V, HEAD_K),
                float("nan"),
                dtype=torch.float32,
            )
            if intermediate_steps
            else None
        )
        intermediate_conv = (
            torch.zeros(
                slots + 1,
                intermediate_steps,
                CONV_DIM,
                CONV_WIDTH - 1,
                dtype=torch.bfloat16,
            )
            if intermediate_steps
            else None
        )
        self.cache = types.SimpleNamespace(
            conv=[conv],
            temporal=temporal,
            intermediate_ssm=intermediate,
            intermediate_conv_window=[intermediate_conv],
        )
        self.mamba_cache = types.SimpleNamespace(conv=[conv])
        self.mamba_pool = self
        self.size = slots
        self.tracked = []

    def mamba2_layer_cache(self, layer_id):
        assert layer_id == 0
        return self.cache


class FakeRunner:
    def __init__(self, pool, topk=0, gdp_num_heads=HEADS):
        self.device = torch.device("cpu")
        self.req_to_token_pool = pool
        self.is_draft_worker = False
        self.topk = topk  # speculative_eagle_topk; 0 == no speculation
        self.model_config = types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(
                gdp_num_householder=N, gdp_num_heads=gdp_num_heads
            )
        )


def make_backend(
    slots, intermediate_steps=0, envelope=False, topk=0, gdp_num_heads=HEADS
):
    pool = FakePool(slots, intermediate_steps, envelope=envelope)
    runner = FakeRunner(pool, topk=topk, gdp_num_heads=gdp_num_heads)
    return gdp.Mistral5GDPAttnBackend(runner), pool


def batch_of(metadata, mode, **attrs):
    attrs.setdefault("mamba_track_mask", None)
    attrs.setdefault("mamba_track_seqlens", None)
    attrs.setdefault("mamba_track_indices", None)
    attrs.setdefault("req_pool_indices", torch.arange(8, dtype=torch.int64))
    attrs.setdefault("spec_info", None)
    batch = types.SimpleNamespace(metadata=metadata, **attrs)
    batch.forward_mode = types.SimpleNamespace(
        is_target_verify=lambda: mode == "verify",
        is_extend=lambda: mode in ("extend", "verify"),
        is_decode=lambda: mode == "decode",
    )
    return batch


def metadata_of(slots, bounds, retrieve_parent_token=None):
    meta = types.SimpleNamespace()
    meta.mamba_cache_indices = torch.tensor(slots, dtype=torch.int32)
    meta.query_start_loc = torch.tensor(bounds, dtype=torch.int32)
    meta.track_conv_indices = None
    meta.conv_states_mask_indices = None
    meta.has_mamba_track_mask = False
    meta.retrieve_parent_token = retrieve_parent_token
    return meta


class GDPTestCase(unittest.TestCase):
    """Runs the port under its module stand-ins and mini kernels.

    The backend resolves its kernel / config imports lazily, so the stand-ins are
    reinstalled for the duration of each test (and removed by its cleanup)
    instead of being left in ``sys.modules`` from collection onwards.
    """

    def setUp(self):
        install_for_test(self, backend_fakes())
        patch_kernels(self)
        KERNEL_CALLS.clear()
        self.addCleanup(KERNEL_CALLS.clear)
        gdp._mamba_cache_chunk_size = lambda: CHUNK


# ==============================================================================
# Checks
# ==============================================================================


class TestPrefill(GDPTestCase):
    """Every fixture here describes a batch the real kernels accept: one state
    slot, one conv slot, one has-initial-state flag and one host length per
    sequence the offsets describe (chunk.py:238-245, causal_conv1d_triton)."""

    def _sentinel_non_target_rows(self, pool, slots):
        """Poison EVERY pool row this batch must not write -- including the last
        one, which is what a Python ``-1`` slot would alias -- and return the
        poisoned copy to compare against afterwards."""
        written = {slot for slot in slots if slot >= 0}
        for row in range(len(pool.cache.temporal)):
            if row in written:
                continue
            pool.cache.temporal[row] = torch.full_like(pool.cache.temporal[row], 0.5)
            pool.cache.conv[0][row] = torch.full_like(pool.cache.conv[0][row], 0.25)
        return pool.cache.temporal.clone(), pool.cache.conv[0].clone()

    def _assert_non_target_rows_untouched(self, pool, before, slots):
        mask = torch.ones(len(pool.cache.temporal), dtype=torch.bool)
        mask[[row for row in slots if row >= 0]] = False
        torch.testing.assert_close(
            pool.cache.temporal[mask], before[0][mask], rtol=0, atol=0
        )
        torch.testing.assert_close(
            pool.cache.conv[0][mask], before[1][mask], rtol=0, atol=0
        )

    def test_varlen_prefill_matches_reference(self):
        """Split prompts, independent slots, a real padded row (zero tokens, slot
        -1), and a sequence arriving with a prefix already in the pool."""
        lens = [11, 5, 0]  # the third row is cuda-graph padding
        slots = [3, 1, -1]
        bounds = [0, 11, 16, 16]
        first = Fixture(lens[0], 101)
        # Sequence 1 is a continuation: its pool row already holds the state and
        # conv window of a 7-token prefix.
        # The prefix ran through the SAME GDP layer, so it shares its parameters.
        prior = Fixture(7, 102, same_layer_as=first.layer_params())
        prior_state, _ = prior.reference()
        second = Fixture(
            lens[1], 103, window=prior.window_left(), same_layer_as=first.layer_params()
        )
        # A zero-token row contributes no inputs at all; cat() of the empty slice
        # keeps the flattened batch at 16 rows for 3 sequences.
        dummy_conv_in = first.conv_in[:0]
        dummy_a_in = first.a_in[:0]
        dummy_b_in = first.b_in[:0]

        backend, pool = make_backend(6)
        pool.cache.temporal[1] = prior_state
        pool.cache.conv[0][1] = prior.window_left()
        before = self._sentinel_non_target_rows(pool, slots)
        meta = metadata_of(slots, bounds)
        backend.forward_metadata = meta
        forward_batch = batch_of(
            meta,
            "extend",
            extend_prefix_lens=torch.tensor([0, 7, 0]),
            extend_seq_lens_cpu=lens,
        )
        out = backend.forward_extend(
            first.layer(),
            forward_batch,
            torch.cat([first.conv_in, second.conv_in, dummy_conv_in]),
            torch.cat([first.a_in, second.a_in, dummy_a_in]),
            torch.cat([first.b_in, second.b_in, dummy_b_in]),
        )[0]

        for index, (data, start_state) in enumerate(
            ((first, None), (second, prior_state))
        ):
            lo = bounds[index]
            ref_state, ref_out = data.reference(start_state)
            torch.testing.assert_close(
                out[lo : lo + data.raw.shape[0]].float(),
                ref_out,
                rtol=1e-2,
                atol=1e-2,
                msg=f"prefill output, sequence {index}",
            )
            torch.testing.assert_close(
                pool.cache.temporal[slots[index]],
                ref_state,
                rtol=1e-2,
                atol=1e-2,
                msg=f"prefill state write-back, sequence {index}",
            )
            torch.testing.assert_close(
                pool.cache.conv[0][slots[index]],
                data.window_left().to(pool.cache.conv[0].dtype),
                rtol=0,
                atol=0,
                msg=f"conv window left by prefill, sequence {index}",
            )
        # The padded row is visited (zero tokens) and its -1 slot writes nothing,
        # in particular not the pool's last row.
        self._assert_non_target_rows_untouched(pool, before, slots)

    def test_chunked_continuation_matches_single_shot(self):
        """An extend, then a second extend carrying a prefix, lands on the same
        state and the same outputs as one prefill over the whole prompt. One
        sequence, one slot."""
        tokens, split = 14, 6
        whole = Fixture(tokens, 201)
        layer = whole.layer()

        backend, pool = make_backend(2)
        backend.forward_metadata = meta = metadata_of([0], [0, split])
        backend.forward_extend(
            layer,
            batch_of(
                meta,
                "extend",
                extend_prefix_lens=torch.tensor([0]),
                extend_seq_lens_cpu=[split],
            ),
            whole.conv_in[:split],
            whole.a_in[:split],
            whole.b_in[:split],
        )
        mid_state = pool.cache.temporal[0].clone()
        backend.forward_metadata = meta = metadata_of([0], [0, tokens - split])
        out2 = backend.forward_extend(
            layer,
            batch_of(
                meta,
                "extend",
                extend_prefix_lens=torch.tensor([split]),
                extend_seq_lens_cpu=[tokens - split],
            ),
            whole.conv_in[split:],
            whole.a_in[split:],
            whole.b_in[split:],
        )[0]

        single, single_pool = make_backend(2)
        single.forward_metadata = meta = metadata_of([0], [0, tokens])
        single.forward_extend(
            layer,
            batch_of(
                meta,
                "extend",
                extend_prefix_lens=torch.tensor([0]),
                extend_seq_lens_cpu=[tokens],
            ),
            whole.conv_in,
            whole.a_in,
            whole.b_in,
        )
        torch.testing.assert_close(
            pool.cache.temporal[0],
            single_pool.cache.temporal[0],
            rtol=1e-2,
            atol=1e-2,
            msg="chunked continuation must land on the one-shot state",
        )
        self.assertGreater(
            (mid_state - single_pool.cache.temporal[0]).abs().max().item(),
            1e-3,
            "the mid-prompt state must not already be the final one",
        )
        torch.testing.assert_close(
            out2.float(),
            whole.reference()[1][split:],
            rtol=1e-2,
            atol=1e-2,
            msg="second chunk output",
        )

    def test_decode_step_matches_reference(self):
        """One real decode token plus a dummy row on a -1 slot: the valid row is
        exact, and nothing of the padded row reaches another pool row (both the
        recurrent state and the conv window)."""
        prompt = Fixture(6, 301)
        backend, pool = make_backend(4)
        backend.forward_metadata = meta = metadata_of([2], [0, prompt.raw.shape[0]])
        backend.forward_extend(
            prompt.layer(),
            batch_of(
                meta,
                "extend",
                extend_prefix_lens=torch.tensor([0]),
                extend_seq_lens_cpu=[prompt.raw.shape[0]],
            ),
            prompt.conv_in,
            prompt.a_in,
            prompt.b_in,
        )
        state_after_prompt = pool.cache.temporal[2].clone()
        before = self._sentinel_non_target_rows(pool, [2, -1])

        # The decode token is convolved with the window the prompt left behind,
        # and both rows share the one GDP layer's parameters.
        step = Fixture(
            1, 302, window=prompt.window_left(), same_layer_as=prompt.layer_params()
        )
        dummy = Fixture(1, 303, same_layer_as=prompt.layer_params())
        decode_meta = metadata_of([2, -1], [0, 1, 2])
        backend.forward_metadata = decode_meta
        out = backend.forward_decode(
            step.layer(),
            batch_of(decode_meta, "decode"),
            torch.cat([step.conv_in, dummy.conv_in]),
            torch.cat([step.a_in, dummy.a_in]),
            torch.cat([step.b_in, dummy.b_in]),
        )[0]
        ref_state, ref_out = step.reference(state_after_prompt)
        torch.testing.assert_close(
            out[0].float(), ref_out[0], rtol=1e-2, atol=1e-2, msg="decode output"
        )
        # The live conv window must have rolled to this token too (the wrapper
        # returns [batch, dim] for a 2-D decode batch, so a rank slip here would
        # also mean the state write-back was dropped).
        self.assertEqual(
            [c["conv_update_shape"] for c in KERNEL_CALLS if "conv_update_shape" in c][
                -1
            ],
            (2, CONV_DIM),
            "a 2-D decode batch must come back [batch, conv_dim] (causal_conv1d_triton.py:1219-1221)",
        )
        torch.testing.assert_close(
            pool.cache.conv[0][2].float(),
            step.window_left().to(pool.cache.conv[0].dtype).float(),
            rtol=0,
            atol=0,
            msg="decode must write the rolled conv window back to the live slot",
        )
        torch.testing.assert_close(
            pool.cache.temporal[2], ref_state, rtol=1e-2, atol=1e-2, msg="decode state"
        )
        # Row 1 (slot -1) advanced nothing: neither its would-be last-row alias nor
        # any other uninvolved row, in either half of the pool.
        self._assert_non_target_rows_untouched(pool, before, [2])
        self.assertEqual(len(pool.tracked), 1, "decode runs the radix track hook")


class TestTrackPlan(GDPTestCase):
    """extra-buffer snapshots at the aligned track boundary."""

    def _run(self, fixtures, track_seqlens, prefix_lens, slots, track_dst):
        lens = [f.raw.shape[0] for f in fixtures]
        bounds = [0]
        for length in lens:
            bounds.append(bounds[-1] + length)
        backend, pool = make_backend(32)
        meta = metadata_of(slots, bounds)
        backend.forward_metadata = meta
        forward_batch = batch_of(
            meta,
            "extend",
            mamba_track_mask=torch.tensor([True] * len(lens), dtype=torch.bool),
            mamba_track_seqlens=torch.tensor(track_seqlens),
            mamba_track_indices=torch.tensor(track_dst, dtype=torch.int32),
            extend_prefix_lens=torch.tensor(prefix_lens),
            extend_prefix_lens_cpu=prefix_lens,
            extend_seq_lens_cpu=lens,
        )
        forward_batch.metadata.track_conv_indices = track_conv_indices(
            bounds, track_seqlens, prefix_lens, lens
        )
        # The real base resolves these two from the track mask / track indices.
        forward_batch.metadata.conv_states_mask_indices = torch.tensor(
            track_dst, dtype=torch.int32
        )
        forward_batch.metadata.has_mamba_track_mask = True
        backend.init_forward_metadata(forward_batch)
        self.assertIsNotNone(backend.track_plan)
        out = backend.forward_extend(
            fixtures[0].layer(),
            forward_batch,
            torch.cat([f.conv_in for f in fixtures]),
            torch.cat([f.a_in for f in fixtures]),
            torch.cat([f.b_in for f in fixtures]),
        )[0]

        for row, data in enumerate(fixtures):
            cut = ((track_seqlens[row] - prefix_lens[row]) // CHUNK) * CHUNK
            cut = max(0, min(cut, lens[row]))
            tracked = (
                torch.zeros(HEADS, HEAD_V, HEAD_K)
                if cut == 0
                else data.sliced(0, cut).reference()[0]
            )
            torch.testing.assert_close(
                pool.cache.temporal[track_dst[row]],
                tracked,
                rtol=1e-2,
                atol=1e-2,
                msg=f"tracked state snapshot at cut {cut}, row {row}",
            )
            expected_window = (
                data.sliced(0, cut).window_left()
                if cut
                else torch.zeros(CONV_DIM, CONV_WIDTH - 1)
            )
            torch.testing.assert_close(
                pool.cache.conv[0][track_dst[row]],
                expected_window.to(pool.cache.conv[0].dtype),
                rtol=0,
                atol=0,
                msg=f"tracked conv window at cut {cut}, row {row}",
            )
            torch.testing.assert_close(
                pool.cache.temporal[slots[row]],
                data.reference()[0],
                rtol=1e-2,
                atol=1e-2,
                msg=f"live slot after extend, row {row}",
            )
            torch.testing.assert_close(
                out[bounds[row] : bounds[row + 1]].float(),
                data.reference()[1],
                rtol=1e-2,
                atol=1e-2,
                msg=f"prefill output across a split, row {row}",
            )
        return backend

    def test_pre_split_and_post_cuts(self):
        """Row 0 snapshots the incoming state (cut 0), row 1 splits the prefill
        in two, row 2 snapshots the final state (cut == len)."""
        lens = [8, 10, 8]
        fixtures = [Fixture(lens[0], 400)]
        fixtures += [
            Fixture(length, 400 + row, same_layer_as=fixtures[0].layer_params())
            for row, length in enumerate(lens[1:], start=1)
        ]
        # cut = (track_seqlen - prefix_len) // CHUNK * CHUNK, CHUNK == 4.
        self._run(
            fixtures,
            track_seqlens=[4, 8, 8],
            prefix_lens=[4, 0, 0],
            slots=[1, 2, 3],
            track_dst=[9, 10, 11],
        )

    def test_split_plan_shape(self):
        """The plan's token / cu tables for a single split row."""
        backend = self._run(
            [Fixture(10, 500)],
            track_seqlens=[8],
            prefix_lens=[4],  # cut == 4, inside the extend
            slots=[1],
            track_dst=[9],
        )
        plan = backend.track_plan
        self.assertEqual(plan.first_tokens.tolist(), list(range(4)))
        self.assertEqual(plan.second_tokens.tolist(), list(range(4, 10)))
        # Kernel-ready: already scaled by n so every layer shares one tensor.
        self.assertEqual(plan.first_cu_seqlens.tolist(), [0, 4 * N])
        self.assertEqual(plan.second_cu_seqlens.tolist(), [0, 6 * N])
        self.assertEqual(plan.first_cu_seqlens.dtype, torch.int64)
        self.assertEqual(plan.split_src.tolist(), [1])
        self.assertEqual(plan.split_dst.tolist(), [9])
        self.assertIsNone(plan.pre_src)
        self.assertIsNone(plan.post_src)


class TestTrackedPrefixFork(GDPTestCase):
    """The extra-buffer snapshot is CONSUMED: a reused prefix keeps the exact
    continuation, for every child that forks off it.

    ``TestTrackPlan`` stops where storing ends. A radix hit is only worth
    anything if the pair the cache hands back -- recurrent state AND the conv
    window ending at the tracked seqlen -- continues exactly as one fresh prefill
    of prefix+suffix does. So one producer extend tracks an aligned boundary
    inside itself (the split pass copies the checkpoint out between its two
    prefill passes) and two children with DIFFERENT suffixes are then restored
    out of it into their own live slots: the slot copy a COW performs
    (we mirror the conv and temporal copies in ``MambaPool.copy_from`` here).
    The scheduler and slot allocation are outside this test.

    Rows and slots are deliberately unrelated to each other (producer row 0 in
    live slot 3, its checkpoint in 9, a sibling row 1 in live slot 5 checkpointing
    a SHORTER aligned prefix in 12, the children in 6 and 1, the first child's own
    checkpoint in 10, a valid-but-untracked track buffer at 11, the fresh runs in
    13 and 14) so one role's write cannot satisfy another's.
    """

    PREFIX = 8  # the tracked aligned boundary == the cached prefix length
    PRODUCER = 3
    SIBLING = 5
    CHECKPOINT = 9
    CHILDREN = [6, 1]
    CHILD_CHECKPOINT = 10
    UNTRACKED_BUFFER = 11  # a real track slot owned by a row this forward ignores
    STALE = 12  # checkpoint of a shorter aligned prefix
    FRESH = [13, 14]

    def _extend(self, backend, prompts, slots, prefix_lens, track=None):
        """One extend of ``prompts`` flattened over ``slots``; ``track`` is the
        ``(mamba_track_mask, mamba_track_seqlens, mamba_track_indices)`` triple
        (absolute aligned boundary per row, -1 where the row is not tracked)."""
        lens = [prompt.raw.shape[0] for prompt in prompts]
        bounds = [0]
        for length in lens:
            bounds.append(bounds[-1] + length)
        meta = metadata_of(slots, bounds)
        attrs = dict(
            extend_prefix_lens=torch.tensor(prefix_lens),
            extend_prefix_lens_cpu=list(prefix_lens),
            extend_seq_lens_cpu=lens,
        )
        if track is not None:
            mask, seqlens, dst = track
            rows = [row for row, tracked in enumerate(mask) if tracked]
            meta.has_mamba_track_mask = True
            # ONE row of flattened-extend positions per TRACKED row, as
            # _init_track_conv_indices keeps them (start_indices[
            # forward_batch.mamba_track_mask], hybrid_linear_attn_backend.py:324).
            meta.track_conv_indices = track_conv_indices(
                [bounds[row] for row in rows] + [bounds[-1]],
                [seqlens[row] for row in rows],
                [prefix_lens[row] for row in rows],
                [lens[row] for row in rows],
            )
            attrs.update(
                mamba_track_mask=torch.tensor(mask, dtype=torch.bool),
                mamba_track_seqlens=torch.tensor(seqlens),
                mamba_track_indices=torch.tensor(dst, dtype=torch.int32),
            )
        forward_batch = batch_of(meta, "extend", **attrs)
        backend.init_forward_metadata(forward_batch)
        out = backend.forward_extend(
            prompts[0].layer(),
            forward_batch,
            torch.cat([prompt.conv_in for prompt in prompts]),
            torch.cat([prompt.a_in for prompt in prompts]),
            torch.cat([prompt.b_in for prompt in prompts]),
        )[0]
        return out, bounds

    def _children(self, prompt):
        """Two continuations of the SAME tracked prefix, differing in length and
        in tokens, so neither can pass on the other's leftover state."""
        prefix = prompt.sliced(0, self.PREFIX)
        return _appended(prefix, 6, 7002), _appended(prefix, 3, 7003)

    def _track_checkpoints(self, backend, pool, prompt):
        """Track the aligned boundary inside the producer's extend (split pass)
        and the end of a shorter one (post pass), and return the whole pool as it
        stands once both checkpoints are stored."""
        sibling = prompt.sliced(0, 4)
        out, _ = self._extend(
            backend,
            [prompt, sibling],
            [self.PRODUCER, self.SIBLING],
            [0, 0],
            track=([True, True], [self.PREFIX, 4], [self.CHECKPOINT, self.STALE]),
        )
        torch.testing.assert_close(
            out.float(),
            torch.cat([prompt.reference()[1], sibling.reference()[1]]),
            rtol=1e-2,
            atol=1e-2,
            msg="a tracked extend still answers every token it was given",
        )
        # The premises of everything below, pinned so a failure here is not read
        # as a failure of the consumer.
        self.assertEqual(backend.track_plan.split_src.tolist(), [self.PRODUCER])
        self.assertEqual(backend.track_plan.post_src.tolist(), [self.SIBLING])
        for slot, boundary in (
            (self.CHECKPOINT, prompt.sliced(0, self.PREFIX)),
            (self.STALE, sibling),
        ):
            torch.testing.assert_close(
                pool.cache.temporal[slot],
                boundary.reference()[0],
                rtol=1e-2,
                atol=1e-2,
                msg=f"checkpoint {slot}: recurrent state at its own boundary",
            )
            torch.testing.assert_close(
                pool.cache.conv[0][slot],
                boundary.window_left().to(pool.cache.conv[0].dtype),
                rtol=0,
                atol=0,
                msg=f"checkpoint {slot}: conv window at its own boundary",
            )
        return {
            "temporal": pool.cache.temporal.clone(),
            "conv": pool.cache.conv[0].clone(),
        }

    def _restore(self, pool, src, dst, halves=("temporal", "conv")):
        """The slot copy a COW on a cache hit performs; ``halves`` hands back only
        part of a checkpoint, which is what a one-sided restore looks like."""
        if "temporal" in halves:
            pool.cache.temporal[dst] = pool.cache.temporal[src]
        if "conv" in halves:
            pool.cache.conv[0][dst] = pool.cache.conv[0][src]

    def _moved_rows(self, pool, before):
        return {
            row
            for row in range(len(pool.cache.temporal))
            if not torch.equal(pool.cache.temporal[row], before["temporal"][row])
            or not torch.equal(pool.cache.conv[0][row], before["conv"][row])
        }

    def test_two_children_fork_one_checkpoint_exactly(self):
        """Both children land on the algebraic reference of their whole prompt,
        the first one snapshots its own further boundary out of the state it
        reached, and the checkpoint they were copied out of is byte-identical."""
        prompt = Fixture(12, 7001)
        backend, pool = make_backend(16)
        # A track buffer this forward must leave alone: its row is untracked, so
        # neither half of any state may land in it.
        pool.cache.temporal[self.UNTRACKED_BUFFER] = 0.5
        pool.cache.conv[0][self.UNTRACKED_BUFFER] = 0.25
        before = self._track_checkpoints(backend, pool, prompt)
        long_child, short_child = self._children(prompt)
        self._restore(pool, self.CHECKPOINT, self.CHILDREN[0])
        self._restore(pool, self.CHECKPOINT, self.CHILDREN[1])

        forked, bounds = self._extend(
            backend,
            [long_child.sliced(self.PREFIX, 14), short_child.sliced(self.PREFIX, 11)],
            self.CHILDREN,
            [self.PREFIX, self.PREFIX],
            track=(
                [True, False],
                [12, -1],
                [self.CHILD_CHECKPOINT, self.UNTRACKED_BUFFER],
            ),
        )
        self.assertEqual(bounds, [0, 6, 9])
        # Row 0 splits at its own aligned boundary INSIDE the continuation, out of
        # the restored slot, and only row 0: the plan must ignore the untracked
        # row's track buffer entirely.
        plan = backend.track_plan
        self.assertEqual(plan.split_src.tolist(), [self.CHILDREN[0]])
        self.assertEqual(plan.split_dst.tolist(), [self.CHILD_CHECKPOINT])
        self.assertIsNone(plan.pre_src)
        self.assertIsNone(plan.post_src)
        self.assertEqual(plan.first_cu_seqlens.tolist(), [0, 4 * N, 7 * N])
        self.assertEqual(plan.second_cu_seqlens.tolist(), [0, 2 * N])
        for row, (child, slot) in enumerate(
            ((long_child, self.CHILDREN[0]), (short_child, self.CHILDREN[1]))
        ):
            ref_state, ref_out = child.reference()
            torch.testing.assert_close(
                forked[bounds[row] : bounds[row + 1]].float(),
                ref_out[self.PREFIX :],
                rtol=1e-2,
                atol=1e-2,
                msg=f"child {row}: continuing a reused prefix",
            )
            torch.testing.assert_close(
                pool.cache.temporal[slot],
                ref_state,
                rtol=1e-2,
                atol=1e-2,
                msg=f"child {row}: its live slot holds the continued state",
            )
        tracked = long_child.sliced(0, 12)
        torch.testing.assert_close(
            pool.cache.temporal[self.CHILD_CHECKPOINT],
            tracked.reference()[0],
            rtol=1e-2,
            atol=1e-2,
            msg="a fork's own checkpoint is the state it REACHED, not the one it"
            " arrived with",
        )
        torch.testing.assert_close(
            pool.cache.conv[0][self.CHILD_CHECKPOINT],
            tracked.window_left().to(pool.cache.conv[0].dtype),
            rtol=0,
            atol=0,
            msg="and it carries the conv window of the tokens it generated",
        )
        self.assertEqual(
            self._moved_rows(pool, before),
            set(self.CHILDREN) | {self.CHILD_CHECKPOINT},
            msg="the children moved their own rows and their checkpoint survived",
        )

    def test_reuse_matches_the_no_hit_path(self):
        """A forked continuation and a no-hit run of the same two prompts answer
        identically out of the same backend, so the reuse path is not merely
        self-consistent and the untracked path is unchanged."""
        prompt = Fixture(12, 7001)
        backend, pool = make_backend(16)
        before = self._track_checkpoints(backend, pool, prompt)
        long_child, short_child = self._children(prompt)
        for slot in self.CHILDREN:
            self._restore(pool, self.CHECKPOINT, slot)
        forked, bounds = self._extend(
            backend,
            [long_child.sliced(self.PREFIX, 14), short_child.sliced(self.PREFIX, 11)],
            self.CHILDREN,
            [self.PREFIX, self.PREFIX],
        )
        fresh, fresh_bounds = self._extend(
            backend, [long_child, short_child], self.FRESH, [0, 0]
        )
        self.assertEqual(fresh_bounds, [0, 14, 25])
        for row, child in enumerate((long_child, short_child)):
            torch.testing.assert_close(
                forked[bounds[row] : bounds[row + 1]].float(),
                fresh[fresh_bounds[row] + self.PREFIX : fresh_bounds[row + 1]].float(),
                rtol=1e-2,
                atol=1e-2,
                msg=f"child {row}: a reused prefix answers as one fresh prefill does",
            )
            torch.testing.assert_close(
                pool.cache.temporal[self.CHILDREN[row]],
                pool.cache.temporal[self.FRESH[row]],
                rtol=1e-2,
                atol=1e-2,
                msg=f"child {row}: and leaves the same state behind",
            )
        self.assertEqual(
            self._moved_rows(pool, before) - set(self.FRESH) - set(self.CHILDREN),
            set(),
            msg="neither the checkpoint nor any other row was touched",
        )

    def test_half_or_stale_checkpoint_is_not_the_prefix(self):
        """The checks above are not vacuous: each half of the checkpoint is load
        bearing, and a checkpoint of a different aligned prefix is not it either."""
        prompt = Fixture(12, 7001)
        backend, pool = make_backend(16)
        self._track_checkpoints(backend, pool, prompt)
        long_child, short_child = self._children(prompt)
        suffixes = [
            long_child.sliced(self.PREFIX, 14),
            short_child.sliced(self.PREFIX, 11),
        ]
        refs = [
            child.reference()[1][self.PREFIX :] for child in (long_child, short_child)
        ]
        # Child 0 arrives with the recurrent state but NO conv window (its pool row
        # is still zero, as an unrestored slot is); child 1 arrives with the window
        # and the checkpoint of the 4-token prefix in place of the 8-token one.
        self._restore(pool, self.CHECKPOINT, self.CHILDREN[0], halves=("temporal",))
        self._restore(pool, self.STALE, self.CHILDREN[1], halves=("temporal",))
        self._restore(pool, self.CHECKPOINT, self.CHILDREN[1], halves=("conv",))
        broken, bounds = self._extend(
            backend, suffixes, self.CHILDREN, [self.PREFIX, self.PREFIX]
        )
        for row, missing in enumerate(("conv window", "recurrent state")):
            gap = (
                (broken[bounds[row] : bounds[row + 1]].float() - refs[row])
                .abs()
                .max()
                .item()
            )
            self.assertGreater(
                gap,
                1e-2,
                msg=f"a one-sided checkpoint must not pass for the prefix "
                f"(no {missing}, gap {gap})",
            )
        # The same slots, handed the complete checkpoint, do match: the gap came
        # from the checkpoint and not from the fixture.
        for slot in self.CHILDREN:
            self._restore(pool, self.CHECKPOINT, slot)
        whole, _ = self._extend(
            backend, suffixes, self.CHILDREN, [self.PREFIX, self.PREFIX]
        )
        for row in range(2):
            torch.testing.assert_close(
                whole[bounds[row] : bounds[row + 1]].float(),
                refs[row],
                rtol=1e-2,
                atol=1e-2,
                msg=f"child {row} handed both halves",
            )


class TestVerify(GDPTestCase):
    """Target verify: positional per-token scratch for BOTH halves of the state,
    both live rows left intact, and the unsupported shapes refused before any
    mutation."""

    DRAFT = 3

    def _draft_fixtures(self, prompts, draft):
        """One fixture per (request, draft token) plus, for each of them, the conv
        window the kernel must snapshot. One GDP layer serves the batch, so every
        request shares its conv weight and gates; each request's own tokens chain
        through its own window."""
        layer_params = prompts[0].layer_params()
        fixtures, windows = [], [[] for _ in prompts]
        current = [prompt.window_left() for prompt in prompts]
        for row, prompt in enumerate(prompts):
            for step in range(draft):
                fixture = Fixture(
                    1,
                    900 + row * draft + step,
                    window=current[row],
                    same_layer_as=layer_params,
                )
                current[row] = fixture.window_left()
                windows[row].append(current[row].clone())
                fixtures.append(fixture)
        return fixtures, windows

    def _prompts(self):
        """Two real requests (Mamba slots 5 and 2) plus cuda-graph padding, with
        request-pool rows that do NOT match their batch positions."""
        prompts = [Fixture(4, 601)]
        prompts.append(Fixture(5, 602, same_layer_as=prompts[0].layer_params()))
        prompts.append(Fixture(3, 603, same_layer_as=prompts[0].layer_params()))
        return prompts

    def _run(
        self,
        fixtures,
        prompts,
        slots,
        req_pool_indices,
        envelope=False,
        tree_topk=None,
    ):
        draft = self.DRAFT
        batch = len(slots)
        backend, pool = make_backend(8, intermediate_steps=draft, envelope=envelope)
        for row, prompt in enumerate(prompts):
            if slots[row] >= 0:
                pool.cache.temporal[slots[row]] = prompt.reference()[0]
                pool.cache.conv[0][slots[row]] = prompt.window_left().to(
                    pool.cache.conv[0].dtype
                )
        live_before = (
            pool.cache.temporal.clone(),
            pool.cache.conv[0].clone(),
        )
        meta = metadata_of(slots, [i * draft for i in range(batch + 1)])
        backend.forward_metadata = meta
        spec_info = types.SimpleNamespace(
            draft_token_num=draft, ragged_verify_layout=None
        )
        if tree_topk is not None:
            spec_info.tree_topk = tree_topk
        out = backend.forward_extend(
            prompts[0].layer(),
            batch_of(
                meta,
                "verify",
                spec_info=spec_info,
                req_pool_indices=torch.tensor(req_pool_indices, dtype=torch.int64),
            ),
            torch.stack([f.conv_in[0] for f in fixtures]),
            torch.stack([f.a_in[0] for f in fixtures]),
            torch.stack([f.b_in[0] for f in fixtures]),
        )[0]
        return backend, pool, out, live_before

    def _reference_chain(self, fixtures, prompts):
        """(states, outs) per (request, draft token): the reference state and
        output after each accepted prefix of each request's draft."""
        states, outs = [], []
        for row, prompt in enumerate(prompts):
            state, row_states, row_outs = prompt.reference()[0], [], []
            for step in range(self.DRAFT):
                state, out = fixtures[row * self.DRAFT + step].reference(state)
                row_states.append(state.clone())
                row_outs.append(out[0].clone())
            states.append(row_states)
            outs.append(row_outs)
        return states, outs

    def test_snapshots_are_keyed_by_batch_position(self):
        """Requests live in Mamba slots 5/2 under request-pool rows 6/3/7: both
        scratch buffers must follow the compact batch row, and neither live row
        may move."""
        prompts = self._prompts()
        slots = [5, 2, -1]
        fixtures, windows = self._draft_fixtures(prompts, self.DRAFT)
        _, pool, out, live_before = self._run(
            fixtures, prompts, slots, [6, 3, 7], tree_topk=1
        )
        states, outs = self._reference_chain(fixtures, prompts[:2])

        for row in range(2):  # rows with a live slot; row 2 is padding
            for step in range(self.DRAFT):
                torch.testing.assert_close(
                    out[row * self.DRAFT + step].float(),
                    outs[row][step],
                    rtol=1e-2,
                    atol=1e-2,
                    msg=f"verify output, request {row} token {step}",
                )
                torch.testing.assert_close(
                    pool.cache.intermediate_ssm[row, step],
                    states[row][step],
                    rtol=1e-2,
                    atol=1e-2,
                    msg=f"state snapshot at batch row {row}, step {step}",
                )
                torch.testing.assert_close(
                    pool.cache.intermediate_conv_window[0][row, step].float(),
                    windows[row][step].to(torch.bfloat16).float(),
                    rtol=0,
                    atol=0,
                    msg=f"conv snapshot at batch row {row}, step {step}",
                )
        # The padded row owns its batch row in the state scratch (garbage the
        # commit never reads) and writes no conv window at all, because the conv
        # kernel takes its PAD_SLOT_ID early return before either store.
        self.assertFalse(bool(torch.isnan(pool.cache.intermediate_ssm[2]).any()))
        self.assertTrue(
            torch.equal(
                pool.cache.intermediate_conv_window[0][2],
                torch.zeros_like(pool.cache.intermediate_conv_window[0][2]),
            )
        )
        # Request-pool rows 3/6/7 and the discard row stayed untouched: the only
        # written scratch rows are the batch positions.
        for row in (3, 6, 7):
            self.assertTrue(bool(torch.isnan(pool.cache.intermediate_ssm[row]).all()))
            self.assertTrue(
                torch.equal(
                    pool.cache.intermediate_conv_window[0][row],
                    torch.zeros_like(pool.cache.intermediate_conv_window[0][row]),
                )
            )
        # Nothing of the live state moved: verify is a pure snapshot pass until
        # the commit says what to keep.
        torch.testing.assert_close(pool.cache.temporal, live_before[0], rtol=0, atol=0)
        torch.testing.assert_close(pool.cache.conv[0], live_before[1], rtol=0, atol=0)

    def test_commit_of_a_rejected_suffix(self):
        """The shared commit rule (both fused scatters read
        ``src = intermediate[pid, step[pid]]``, and skip ``step < 0``) must land
        each request on the state of the prefix it accepted -- both the recurrent
        state and the conv window -- and on nothing at all when it accepted none."""
        prompts = self._prompts()[:2]
        slots = [5, 2]
        fixtures, windows = self._draft_fixtures(prompts, self.DRAFT)
        _, pool, _, _ = self._run(fixtures, prompts, slots, [6, 3])
        states, _ = self._reference_chain(fixtures, prompts)
        before = [prompt.reference()[0] for prompt in prompts]
        before_windows = [prompt.window_left() for prompt in prompts]

        # request 0 accepted 2 of 3 draft tokens, request 1 accepted none.
        last_correct = [1, -1]
        for pid, step in enumerate(last_correct):
            if step < 0:
                continue
            pool.cache.temporal[slots[pid]] = pool.cache.intermediate_ssm[pid, step]
            pool.cache.conv[0][slots[pid]] = pool.cache.intermediate_conv_window[0][
                pid, step
            ]

        torch.testing.assert_close(
            pool.cache.temporal[5],
            states[0][1],
            rtol=1e-2,
            atol=1e-2,
            msg="request 0 keeps the recurrent state of its accepted prefix",
        )
        torch.testing.assert_close(
            pool.cache.conv[0][5].float(),
            windows[0][1].to(torch.bfloat16).float(),
            rtol=0,
            atol=0,
            msg="request 0 keeps the conv window of its accepted prefix",
        )
        torch.testing.assert_close(
            pool.cache.temporal[2],
            before[1],
            rtol=0,
            atol=0,
            msg="request 1 committed nothing: recurrent state intact",
        )
        torch.testing.assert_close(
            pool.cache.conv[0][2].float(),
            before_windows[1].to(torch.bfloat16).float(),
            rtol=0,
            atol=0,
            msg="request 1 committed nothing: conv window must be intact too",
        )

    def test_irregular_ngram_verify_is_refused_before_mutating(self):
        """NGRAM's irregular marker is refused with a uniform fixed-width batch."""
        prompts = self._prompts()[:2]
        fixtures, _ = self._draft_fixtures(prompts, self.DRAFT)
        slots = [5, 2]
        width = self.DRAFT
        requests = len(prompts)
        # NGRAM's exact irregular marker; no topk is invented.
        spec = types.SimpleNamespace(
            draft_token_num=width, ragged_verify_layout=None, tree_topk=-1
        )

        # Keep the legacy chain signals clear: topk=1 and no parent-link marker.
        backend, pool = make_backend(8, intermediate_steps=width, topk=1)
        for row, prompt in enumerate(prompts):
            pool.cache.temporal[slots[row]] = prompt.reference()[0]
            pool.cache.conv[0][slots[row]] = prompt.window_left().to(
                pool.cache.conv[0].dtype
            )
        live_before = (pool.cache.temporal.clone(), pool.cache.conv[0].clone())
        meta = metadata_of(slots, [0, width, requests * width])
        backend.forward_metadata = meta
        with self.assertRaisesRegex(
            NotImplementedError, "fixed chain drafts only.*tree_topk=-1"
        ):
            backend.forward_extend(
                prompts[0].layer(),
                batch_of(
                    meta,
                    "verify",
                    spec_info=spec,
                    req_pool_indices=torch.tensor([6, 3], dtype=torch.int64),
                ),
                torch.stack([f.conv_in[0] for f in fixtures]),
                torch.stack([f.a_in[0] for f in fixtures]),
                torch.stack([f.b_in[0] for f in fixtures]),
            )

        # The NaN scratch sentinels and both live state halves must be untouched.
        self.assertTrue(bool(torch.isnan(pool.cache.intermediate_ssm).all()))
        self.assertTrue(
            torch.equal(
                pool.cache.intermediate_conv_window[0],
                torch.zeros_like(pool.cache.intermediate_conv_window[0]),
            )
        )
        torch.testing.assert_close(pool.cache.temporal, live_before[0], rtol=0, atol=0)
        torch.testing.assert_close(pool.cache.conv[0], live_before[1], rtol=0, atol=0)

    def test_tree_draft_config_refuses_before_mutating(self):
        """topk > 1 is a tree draft even when the parent-link buffer is still None
        (the base only fills it once the draft produced links, and leaves it None
        on a dummy warmup -- hybrid_linear_attn_backend.py:214-221)."""
        prompts = [self._prompts()[0]]
        fixtures, _ = self._draft_fixtures(prompts, self.DRAFT)
        args = (
            torch.stack([f.conv_in[0] for f in fixtures]),
            torch.stack([f.a_in[0] for f in fixtures]),
            torch.stack([f.b_in[0] for f in fixtures]),
        )
        meta = metadata_of([5], [0, self.DRAFT])
        chain, chain_pool = make_backend(8, intermediate_steps=self.DRAFT, topk=1)
        chain.forward_metadata = meta
        out = chain.forward_extend(
            prompts[0].layer(),
            batch_of(
                meta,
                "verify",
                spec_info=types.SimpleNamespace(
                    draft_token_num=self.DRAFT, ragged_verify_layout=None
                ),
                req_pool_indices=torch.tensor([6]),
            ),
            *args,
        )
        self.assertEqual(tuple(out.shape), (1, self.DRAFT, HEADS, HEAD_V))
        self.assertFalse(bool(torch.isnan(chain_pool.cache.intermediate_ssm[0]).any()))

        tree, tree_pool = make_backend(8, intermediate_steps=self.DRAFT, topk=2)
        tree.forward_metadata = meta
        with self.assertRaises(NotImplementedError):
            tree.forward_extend(
                prompts[0].layer(),
                batch_of(
                    meta,
                    "verify",
                    spec_info=types.SimpleNamespace(
                        draft_token_num=self.DRAFT, ragged_verify_layout=None
                    ),
                    req_pool_indices=torch.tensor([6]),
                ),
                *args,
            )
        self.assertTrue(bool(torch.isnan(tree_pool.cache.intermediate_ssm).all()))
        self.assertTrue(
            torch.equal(
                tree_pool.cache.intermediate_conv_window[0],
                torch.zeros_like(tree_pool.cache.intermediate_conv_window[0]),
            )
        )
        self.assertTrue(
            torch.equal(
                tree_pool.cache.conv[0], torch.zeros_like(tree_pool.cache.conv[0])
            )
        )

    def test_envelope_pool_verify_matches_contiguous(self):
        """Verify gathers state and conv windows instead of updating the pool in
        place, so a page-major / unified-memory envelope gives identical results."""
        prompts = [self._prompts()[0]]
        runs = {}
        for kind in ("contiguous", "envelope"):
            fixtures, _ = self._draft_fixtures(prompts, self.DRAFT)
            _, pool, out, _ = self._run(
                fixtures, prompts, [1], [6], envelope=(kind == "envelope")
            )
            runs[kind] = (
                out.clone(),
                pool.cache.intermediate_ssm.clone(),
                pool.cache.intermediate_conv_window[0].clone(),
            )
        torch.testing.assert_close(runs["contiguous"][0], runs["envelope"][0])
        for index in (1, 2):
            written_a, written_b = runs["contiguous"][index], runs["envelope"][index]
            if index == 1:  # the state scratch is NaN-initialised
                self.assertTrue(
                    torch.equal(torch.isnan(written_a), torch.isnan(written_b))
                )
                written_a, written_b = (
                    written_a[~torch.isnan(written_a)],
                    written_b[~torch.isnan(written_b)],
                )
            torch.testing.assert_close(written_a, written_b, rtol=0, atol=0)

    def test_unsupported_verify_shapes_refuse_before_mutating(self):
        prompts = [self._prompts()[0]]
        fixtures, _ = self._draft_fixtures(prompts, self.DRAFT)
        cases = {
            "tree draft": dict(
                meta=dict(retrieve_parent_token=torch.zeros(1, self.DRAFT)),
                spec={},
            ),
            "ragged layout": dict(
                meta={},
                spec=dict(
                    ragged_verify_layout=types.SimpleNamespace(qo_indptr_device=None)
                ),
            ),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                meta = metadata_of([5], [0, self.DRAFT], **case["meta"])
                backend, pool = make_backend(8, intermediate_steps=self.DRAFT)
                backend.forward_metadata = meta
                with self.assertRaises(NotImplementedError):
                    backend.forward_extend(
                        prompts[0].layer(),
                        batch_of(
                            meta,
                            "verify",
                            spec_info=types.SimpleNamespace(
                                draft_token_num=self.DRAFT, **case["spec"]
                            ),
                            req_pool_indices=torch.tensor([6]),
                        ),
                        torch.stack([f.conv_in[0] for f in fixtures]),
                        torch.stack([f.a_in[0] for f in fixtures]),
                        torch.stack([f.b_in[0] for f in fixtures]),
                    )
                self.assertTrue(bool(torch.isnan(pool.cache.intermediate_ssm).all()))
                self.assertTrue(
                    torch.equal(
                        pool.cache.conv[0], torch.zeros_like(pool.cache.conv[0])
                    )
                )
        # No per-draft snapshot buffer at all (none-mode / ReplaySSM).
        meta = metadata_of([5], [0, self.DRAFT])
        backend, pool = make_backend(8)
        backend.forward_metadata = meta
        with self.assertRaises(NotImplementedError):
            backend.forward_extend(
                prompts[0].layer(),
                batch_of(
                    meta,
                    "verify",
                    spec_info=types.SimpleNamespace(
                        draft_token_num=self.DRAFT, ragged_verify_layout=None
                    ),
                    req_pool_indices=torch.tensor([6]),
                ),
                torch.stack([f.conv_in[0] for f in fixtures]),
                torch.stack([f.a_in[0] for f in fixtures]),
                torch.stack([f.b_in[0] for f in fixtures]),
            )
        self.assertTrue(
            torch.equal(pool.cache.conv[0], torch.zeros_like(pool.cache.conv[0]))
        )


class TestExpandedOffsets(unittest.TestCase):
    def test_expansion_is_out_of_place_and_repeatable(self):
        for dtype in (torch.int32, torch.int64):
            source = torch.tensor([0, 2, 5], dtype=dtype)
            first = gdp.gdp_expand_cu_seqlens(source, N)
            second = gdp.gdp_expand_cu_seqlens(source, N)
            self.assertEqual(source.tolist(), [0, 2, 5], f"{dtype} source mutated")
            self.assertEqual(first.tolist(), [0, 2 * N, 5 * N])
            self.assertEqual(second.tolist(), [0, 2 * N, 5 * N])
            self.assertIsNot(first, second)
            self.assertIsNot(first, source)
            self.assertEqual(first.dtype, torch.int64)
            first += 1  # touching one result must not move the other or the input
            self.assertEqual(second.tolist(), [0, 2 * N, 5 * N])
            self.assertEqual(source.tolist(), [0, 2, 5])


class TestPrefillOffsets(GDPTestCase):
    """The expanded varlen offsets are per-batch state, not per-layer work.

    FLA's ``prepare_chunk_indices`` is ``@tensor_cache``-wrapped with identity
    comparison and ``.tolist()``s its argument, so re-deriving
    ``query_start_loc * n`` inside every GDP layer's prefill costs one device sync
    per layer; the backend builds the offsets when the forward's metadata is
    installed, so a batch pays it once and a replay cannot serve stale offsets.
    """

    def _extend(self, backend, slots, bounds, prompt, prefix=0, init=True):
        """One GDP layer's prefill. ``init=False`` replays the batch's already
        installed metadata, which is what every further layer of the batch does."""
        meta = metadata_of(slots, bounds)
        forward_batch = batch_of(
            meta,
            "extend",
            extend_prefix_lens=torch.tensor([prefix]),
            extend_seq_lens_cpu=[bounds[-1] - bounds[0]],
        )
        if init:
            backend.init_forward_metadata(forward_batch)
        else:
            backend.forward_metadata = meta
        out = backend.forward_extend(
            prompt.layer(),
            forward_batch,
            prompt.conv_in,
            prompt.a_in,
            prompt.b_in,
        )
        self.assertEqual(out.shape[1], bounds[-1] - bounds[0])
        return meta

    def test_reused_within_a_batch_refreshed_between_batches(self):
        prompt = Fixture(7, 1301)
        backend, _ = make_backend(4)

        meta = self._extend(backend, [1], [0, 7], prompt)
        conv_calls = [c for c in KERNEL_CALLS if "query_start_loc" in c]
        chunk_calls = [c for c in KERNEL_CALLS if "cu_seqlens" in c]
        self.assertEqual(len(conv_calls), 1)
        self.assertEqual(len(chunk_calls), 1)
        # The conv keeps the unexpanded ForwardBatch offsets (identity + values).
        self.assertIs(conv_calls[0]["query_start_loc"], meta.query_start_loc)
        first_offsets = chunk_calls[0]["cu_seqlens"]
        self.assertEqual(first_offsets.tolist(), [0, 7 * N])
        self.assertIs(first_offsets, backend.prefill_cu)

        # A second GDP layer of the SAME batch (metadata installed once): same
        # offsets object, so the FLA index cache hits and no second sync happens.
        self._extend(backend, [1], [0, 7], prompt, init=False)
        chunk_calls = [c for c in KERNEL_CALLS if "cu_seqlens" in c]
        self.assertEqual(len(chunk_calls), 2)
        self.assertIs(chunk_calls[1]["cu_seqlens"], first_offsets)

        # A new batch rebuilds them (a cuda-graph replay refreshes the static
        # query_start_loc in place, so the value must be re-read, not cached).
        longer = Fixture(9, 1302)
        self._extend(backend, [1], [0, 9], longer)
        chunk_calls = [c for c in KERNEL_CALLS if "cu_seqlens" in c]
        rebuilt = chunk_calls[-1]["cu_seqlens"]
        self.assertIsNot(rebuilt, first_offsets)
        self.assertEqual(rebuilt.tolist(), [0, 9 * N])
        self.assertEqual(rebuilt.dtype, torch.int64)

    def test_split_passes_carry_their_own_expanded_offsets(self):
        """A split extend builds one tensor per pass, not one per layer."""
        prompt = Fixture(10, 1303)
        backend, pool = make_backend(16)
        meta = metadata_of([1], [0, 10])
        forward_batch = batch_of(
            meta,
            "extend",
            mamba_track_mask=torch.tensor([True]),
            mamba_track_seqlens=torch.tensor([8]),
            mamba_track_indices=torch.tensor([9], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([4]),
            extend_prefix_lens_cpu=[4],
            extend_seq_lens_cpu=[10],
        )
        forward_batch.metadata.track_conv_indices = track_conv_indices(
            [0, 10], [8], [4], [10]
        )
        forward_batch.metadata.conv_states_mask_indices = torch.tensor(
            [9], dtype=torch.int32
        )
        forward_batch.metadata.has_mamba_track_mask = True
        backend.init_forward_metadata(forward_batch)
        plan = backend.track_plan
        self.assertEqual(plan.first_cu_seqlens.tolist(), [0, 4 * N])
        self.assertEqual(plan.second_cu_seqlens.tolist(), [0, 6 * N])
        backend.forward_extend(
            prompt.layer(),
            forward_batch,
            prompt.conv_in,
            prompt.a_in,
            prompt.b_in,
        )
        offsets = [c["cu_seqlens"] for c in KERNEL_CALLS if "cu_seqlens" in c]
        self.assertEqual(len(offsets), 2)  # two passes, not two layers
        self.assertIs(offsets[0], plan.first_cu_seqlens)
        self.assertIs(offsets[1], plan.second_cu_seqlens)
        torch.testing.assert_close(
            pool.cache.temporal[9],
            prompt.sliced(0, 4).reference()[0],
            rtol=1e-2,
            atol=1e-2,
        )

    def test_decode_and_verify_carry_no_expandable_offsets(self):
        step = Fixture(1, 1304)
        backend, _ = make_backend(4)
        meta = metadata_of([1], list(range(2)))
        backend.init_forward_metadata(batch_of(meta, "decode"))
        self.assertIsNone(backend.prefill_cu)
        self.assertIsNone(backend.track_plan)
        backend.forward_decode(
            step.layer(), batch_of(meta, "decode"), step.conv_in, step.a_in, step.b_in
        )
        self.assertFalse([c for c in KERNEL_CALLS if "cu_seqlens" in c])


class TestStateLayout(GDPTestCase):
    """The pool layouts prefill/decode may update in place (see the docstring)."""

    def test_envelope_pool_is_refused_before_mutation(self):
        step = Fixture(1, 1102)
        strided_backend, strided_pool = make_backend(4, envelope=True)
        self.assertFalse(strided_pool.cache.temporal.is_contiguous())
        strided_backend.forward_metadata = metadata_of([1], [0, 1])
        with self.assertRaises(NotImplementedError):
            strided_backend.forward_decode(
                step.layer(),
                batch_of(strided_backend.forward_metadata, "decode"),
                step.conv_in,
                step.a_in,
                step.b_in,
            )
        self.assertTrue(
            torch.equal(
                strided_pool.cache.temporal,
                torch.zeros_like(strided_pool.cache.temporal),
            )
        )
        self.assertTrue(
            torch.equal(
                strided_pool.cache.conv[0],
                torch.zeros_like(strided_pool.cache.conv[0]),
            )
        )
        strided_backend.forward_metadata = metadata_of([1], [0, 6])
        with self.assertRaises(NotImplementedError):
            strided_backend.forward_extend(
                Fixture(6, 1101).layer(),
                batch_of(
                    strided_backend.forward_metadata,
                    "extend",
                    extend_prefix_lens=torch.tensor([0]),
                    extend_seq_lens_cpu=[6],
                ),
                Fixture(6, 1101).conv_in,
                Fixture(6, 1101).a_in,
                Fixture(6, 1101).b_in,
            )
        self.assertTrue(
            torch.equal(
                strided_pool.cache.temporal,
                torch.zeros_like(strided_pool.cache.temporal),
            )
        )


# ==============================================================================
# Packing / loader tables
# ==============================================================================


class TestPacking(GDPTestCase):
    def test_conv_row_is_v_then_k_then_q(self):
        """Zeroing the Q block of the conv weight must move only the read, and
        zeroing the V block only the state's value error term."""
        data = Fixture(4, 801)
        base_state, base_out = data.reference()

        def run(weight):
            fixture = data.with_weight(weight)
            backend, pool = make_backend(2)
            meta = metadata_of([0], [0, 4])
            backend.forward_metadata = meta
            out = backend.forward_extend(
                fixture.layer(),
                batch_of(
                    meta,
                    "extend",
                    extend_prefix_lens=torch.tensor([0]),
                    extend_seq_lens_cpu=[4],
                ),
                fixture.conv_in,
                fixture.a_in,
                fixture.b_in,
            )[0]
            return out, pool.cache.temporal[0].clone()

        no_query = data.weight.clone()
        no_query[VALUE_DIM + KEY_DIM :] = 0.0
        no_value = data.weight.clone()
        no_value[:VALUE_DIM] = 0.0

        out_no_query, state_no_query = run(no_query)
        out_no_value, state_no_value = run(no_value)
        # The read cannot reach the state: with the Q block gone the state is
        # the plain decay + Householder accumulation, and nothing is read out.
        # FP32 accumulation order differs (matrix form vs rank-1 form) only in
        # the last bits, which is the point of the two formulations.
        torch.testing.assert_close(state_no_query, base_state, rtol=1e-4, atol=1e-5)
        self.assertEqual(float(out_no_query.abs().max()), 0.0)
        self.assertGreater(
            (state_no_value - base_state).abs().max().item(),
            0.0,
            "the V block reaches the state through the value error term",
        )
        self.assertLess(
            float(out_no_value.abs().max()),
            float(base_out.abs().max()),
            "zeroing V must change the read too",
        )
        self.assertGreater(float(base_state.abs().max()), 0.0)

    def test_head_major_slice(self):
        # Checkpoint layout: [H * n * d, *tail], i.e. head-major (H, n, d, tail).
        head_major = torch.arange(HEADS * N * 8, dtype=torch.float32).view(
            HEADS, N, 1, 8
        )
        loaded = head_major.reshape(HEADS * N, 8)
        full = gdp._slice_gdp_head_major(
            loaded, global_heads=HEADS, num_householder=N, tp_rank=0, tp_size=1
        )
        self.assertEqual(tuple(full.shape), (N * HEADS, 8))
        self.assertTrue(
            torch.equal(full.view(N, HEADS, 1, 8), head_major.transpose(0, 1))
        )
        half = gdp._slice_gdp_head_major(
            loaded, global_heads=HEADS, num_householder=N, tp_rank=1, tp_size=2
        )
        self.assertTrue(
            torch.equal(
                half.view(N, HEADS // 2, 1, 8),
                head_major[HEADS // 2 :].transpose(0, 1),
            )
        )
        single = gdp._slice_gdp_head_major(
            head_major.reshape(HEADS, N * 8),
            global_heads=HEADS,
            num_householder=1,
            tp_rank=0,
            tp_size=1,
        )
        self.assertTrue(torch.equal(single, head_major.reshape(HEADS, N * 8)))
        already = gdp._slice_gdp_head_major(
            head_major.transpose(0, 1).reshape(N * HEADS, 8),
            global_heads=HEADS,
            num_householder=N,
            tp_rank=0,
            tp_size=1,
            checkpoint_is_head_major=False,
        )
        self.assertTrue(
            torch.equal(already.view(N, HEADS, 1, 8), head_major.transpose(0, 1))
        )

    def test_in_proj_blocks_at_documented_tp1_sizes(self):
        config = types.SimpleNamespace(
            gdp_num_householder=N,
            gdp_num_heads=24,
            gdp_num_groups=24,
            gdp_key_head_dim=128,
            gdp_head_dim=64,
            gdp_conv_kernel=4,
        )
        value_dim, key_dim = 24 * 64, 24 * 128
        conv_dim = N * value_dim + (N + 1) * key_dim
        self.assertEqual(conv_dim, 16896, "the conv_dim the module docstring states")
        self.assertEqual(
            gdp.gdp_in_proj_blocks(config),
            [
                (value_dim, 1),
                (N * value_dim, N),
                (N * key_dim, N),
                (key_dim, 1),
                (N * 24, N),
                (24, 1),
            ],
        )
        in_proj = value_dim + conv_dim + N * 24 + 24
        self.assertEqual(in_proj, 18528)
        self.assertEqual(((in_proj + 31) // 32) * 32, 18528)
        self.assertEqual(24 * 64 * 128 * 4, 786_432, "FP32 [H,V,K] state bytes/slot")


class TestMixerTables(GDPTestCase):
    """The loader contract W1 uses: local row blocks and slice tables."""

    def _mixer(
        self, tp_size=1, lower_bound=None, heads=24, key_head_dim=128, head_dim=64
    ):
        install_for_test(self, mixer_fakes(tp_size))
        config = types.SimpleNamespace(
            gdp_num_householder=N,
            gdp_num_heads=heads,
            gdp_num_groups=heads,
            gdp_key_head_dim=key_head_dim,
            gdp_head_dim=head_dim,
            gdp_conv_kernel=4,
            gdp_decay_lower_bound=lower_bound,
            gdp_norm_eps=1e-5,
            hidden_size=3072,
        )
        return gdp.Mistral5GDPMixer(config, 0, None, "model.layers.0.gdp")

    def test_forward_sp_needs_the_sp_collectives(self):
        """First boot is TP1 serial: the SP path refuses rather than half-working."""
        mixer = self._mixer()
        with self.assertRaises(NotImplementedError):
            mixer.forward_sp(
                torch.zeros(2, 3072),
                batch_of(metadata_of([0], [0, 2]), "extend"),
                num_tokens=2,
                padded_tokens=2,
                tp_group=None,
            )

    def test_tp1_row_blocks(self):
        mixer = self._mixer()
        value_dim, key_dim, conv_dim = 1536, 3072, 16896
        self.assertEqual(mixer.split_sizes, [value_dim, conv_dim, N * 24, 24])
        self.assertEqual(mixer._in_proj_local_size, 18528)
        self.assertEqual(mixer.in_proj.output_size, 18528)
        self.assertEqual(mixer.conv_dim, conv_dim)
        v_all, k_all, b_all = N * value_dim, N * key_dim, N * 24
        self.assertEqual(
            mixer._in_proj_slices,
            {
                "wo_gate": (0, value_dim, 1),
                "wv": (value_dim, value_dim + v_all, N),
                "wk": (
                    value_dim + v_all,
                    value_dim + v_all + k_all,
                    N,
                ),
                "wq": (
                    value_dim + v_all + k_all,
                    value_dim + v_all + k_all + key_dim,
                    1,
                ),
                "w_beta": (
                    value_dim + v_all + k_all + key_dim,
                    value_dim + v_all + k_all + key_dim + b_all,
                    N,
                ),
                "w_decay": (
                    value_dim + v_all + k_all + key_dim + b_all,
                    value_dim + v_all + k_all + key_dim + b_all + 24,
                    1,
                ),
            },
        )
        self.assertEqual(
            mixer._conv_slices,
            {
                "v_conv1d": (0, v_all, N),
                "k_conv1d": (v_all, v_all + k_all, N),
                "q_conv1d": (v_all + k_all, v_all + k_all + key_dim, 1),
            },
        )
        # The blocks tile the in_proj exactly once, in the documented order.
        rows = 0
        for name, (lo, hi, _n) in mixer._in_proj_slices.items():
            self.assertEqual(lo, rows, name)
            rows = hi
        self.assertEqual(rows, mixer._in_proj_local_size)
        self.assertEqual(
            sum(hi - lo for lo, hi, _ in mixer._conv_slices.values()), conv_dim
        )
        self.assertIsNone(mixer.attn.lower_bound)
        self.assertIsNone(mixer.decay_lower_bound)

    def test_tp2_and_bounded_decay(self):
        mixer = self._mixer(tp_size=2, lower_bound=-5.0)
        value_dim, key_dim, conv_dim = 1536 // 2, 3072 // 2, 16896 // 2
        self.assertEqual(mixer.num_heads, 12)
        self.assertEqual(mixer.split_sizes, [value_dim, conv_dim, N * 12, 12])
        self.assertEqual(
            mixer.in_proj.output_size, ((sum(mixer.split_sizes) + 31) // 32) * 32 * 2
        )
        self.assertEqual(mixer.attn.lower_bound, -5.0)
        mixer.A_log.data.fill_(-2.0)
        mixer.dt_bias.data.zero_()
        # lower_bound == -5: g >= -5  <=>  a <= log(expm1(5 * exp(-A_log))) - dt_bias
        upper = mixer._get_a_upper()
        expected = torch.log(
            torch.expm1(5.0 * torch.exp(torch.tensor(2.0))).clamp_min(1e-45)
        ).expand(12)
        torch.testing.assert_close(upper, expected, rtol=1e-5, atol=1e-5)

    def test_bounded_decay_is_clamped_before_the_backend(self):
        """With a lower bound and no fused kernel, the mixer clamps `a` itself."""
        patch_kernels(self)
        gdp._mamba_cache_chunk_size = lambda: CHUNK
        mixer = self._mixer(
            tp_size=1,
            lower_bound=-5.0,
            heads=HEADS,
            key_head_dim=HEAD_K,
            head_dim=HEAD_V,
        )
        mixer.A_log.data.fill_(-2.0)
        mixer.dt_bias.data.zero_()
        data = Fixture(4, 901)
        layer = data.layer()
        backend, pool = make_backend(2)
        meta = metadata_of([0], [0, 4])
        backend.forward_metadata = meta
        seen = {}

        class Spy(torch.nn.Module):
            def __init__(self):
                super().__init__()

            def __call__(self, forward_batch, mixed_qkv, a, b):
                seen["a"] = a
                seen["mixed_qkv"] = mixed_qkv
                return torch.zeros(1, 4, HEADS, HEAD_V, dtype=mixed_qkv.dtype)

        mixer.attn = Spy()
        for name, value in layer.__dict__.items():
            setattr(mixer.attn, name, value)
        mixer.norm = _GateIdentity()
        mixer.out_proj = _IdentityPair()
        # Gates scaled up so an unclamped `a` would exceed the upper bound.
        projected = torch.cat(
            [
                data.post.new_zeros(4, mixer.split_sizes[0]),
                data.post,
                (data.b * 10).float(),
                (data.a * 10).float(),
            ],
            -1,
        )
        mixer._forward_projected(projected, batch_of(meta, "extend"))
        self.assertLessEqual(
            float(seen["a"].float().max()), float(mixer._get_a_upper().max())
        )
        self.assertTrue(seen["mixed_qkv"].is_contiguous())


class TestNoImportContamination(unittest.TestCase):
    """The loader must leave ``sys.modules`` exactly as it found it.

    Checked with sentinels installed immediately before / after the call, not
    against a collection-time snapshot: other tests (or the runner) may import
    the real modules legitimately in between, and a pre-existing entry under the
    canonical dotted name must survive the loader rather than be popped.
    """

    def _sentinels(self, names):
        """Install a distinguishable module under every faked name (including the
        canonical one) and remember what was there before."""
        markers = {name: _fake_module(f"{name}.sentinel") for name in names}
        original = {name: sys.modules.get(name) for name in names}
        sys.modules.update(markers)

        def restore():  # runs even when an assertion below fails
            for name, previous in original.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

        self.addCleanup(restore)
        return markers

    def _assert_untouched(self, names, markers):
        for name in names:
            self.assertIs(sys.modules.get(name), markers[name], f"{name} not restored")

    def test_loader_restores_every_fake_and_the_canonical_name(self):
        names = [*backend_fakes(), BACKEND_NAME]
        markers = self._sentinels(names)
        module = load_backend()
        self.assertTrue(hasattr(module, "Mistral5GDPAttnBackend"))
        # A pre-existing entry under the canonical dotted name (as if the real
        # module had already been imported) must not have been popped.
        self._assert_untouched(names, markers)

    def test_loader_restores_on_a_failed_import(self):
        # tempfile, not the cwd: the suite runs from read-only working trees too.
        with tempfile.TemporaryDirectory() as tmp:
            broken = Path(tmp) / "gdp_broken_source.py"
            broken.write_text("raise RuntimeError('boom while importing')\n")
            names = [*backend_fakes(), BACKEND_NAME]
            markers = self._sentinels(names)
            with self.assertRaises(RuntimeError):
                load_backend(path=broken)
            self._assert_untouched(names, markers)


# ==============================================================================
# SM120 fused decode step (kernels/ops/attention/gdp_sm120_decode)
# ==============================================================================

FUSED_WRAPPER = KERNELS / "ops" / "attention" / "gdp_sm120_decode.py"
FUSED_HEADER = KERNELS / "jit" / "csrc" / "attention" / "gdp_sm120_decode.cuh"

# The single geometry the kernel is compiled for: Nano/Flash GDP at TP1 -- the
# same numbers test_tp1_row_blocks and
# test_pool_shape_math_matches_the_documented_conv_dim hold.
F_HEADS, F_K, F_V, F_N = 24, 128, 64, 3
F_VALUE_DIM = F_HEADS * F_V
F_CONV_DIM = F_N * F_HEADS * F_V + (F_N + 1) * F_HEADS * F_K  # 16896
F_SPLIT = [F_VALUE_DIM, F_CONV_DIM, F_N * F_HEADS, F_HEADS]  # the mixer's split_sizes
F_IN_PROJ = sum(F_SPLIT)  # 18528


def fused_jit_fakes():
    """The kernel wrapper's JIT seam: no tvm-ffi, no nvcc, no build here."""
    fakes = _missing_package_fakes()
    fakes["sglang.kernels.jit"] = _fake_module("sglang.kernels.jit")
    fakes["sglang.kernels.jit.utils"] = _fake_module(
        "sglang.kernels.jit.utils",
        cache_once=lambda fn: fn,
        load_jit=lambda *args, **kwargs: (_ for _ in ()).throw(
            RuntimeError("the CPU checks never build a kernel")
        ),
        make_cpp_args=lambda *args: [str(a) for a in args],
    )
    return fakes


def load_fused_wrapper():
    """Exec ``kernels/ops/attention/gdp_sm120_decode.py`` from its source under the
    faked JIT seam, under a private module name (as ``load_backend`` does)."""
    with patched_modules(fused_jit_fakes()):
        spec = importlib.util.spec_from_file_location(
            f"{__name__}.gdp_sm120_decode", FUSED_WRAPPER
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            sys.modules.pop(spec.name, None)
    return module


def fused_inputs(
    rows=3,
    slots=(2, 5, -1),
    pool_slots=6,
    seed=7,
    indices_dtype=torch.int32,
    conv_row=F_CONV_DIM,
):
    """The tensors ``forward_decode`` hands the fused step, in the layouts decode
    actually produces: q/k/v as views of a post-conv row (through the backend's
    own ``gdp_split_conv_output``), ``a`` / ``b`` as slices of one in_proj row
    (the mixer's split), and an FP32 ``[slots, 24, 64, 128]`` state pool.

    Everything but the pool is strided, so a check here cannot pass by accident
    on a ``.contiguous()`` copy of a dense tensor.
    """
    g = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return (torch.randn(*shape, generator=g) * 2 - 1).to(torch.bfloat16)

    # ``conv_row`` wider than the packing = the conv output is a slice of a
    # padded buffer, which is what moves the q rows off the 8-byte grid.
    query, key, value = gdp.gdp_split_conv_output(
        rand(rows, conv_row)[:, :F_CONV_DIM],
        num_householder=F_N,
        num_heads=F_HEADS,
        head_k_dim=F_K,
        head_v_dim=F_V,
    )
    _z, _vkq, beta_logits, a = rand(rows, F_IN_PROJ).split(F_SPLIT, -1)
    return dict(
        query=query,
        key=key,
        value=value,
        a=a,
        beta_logits=beta_logits,
        A_log=(torch.randn(F_HEADS, generator=g) - 3.0).float(),
        dt_bias=torch.randn(F_HEADS, generator=g).float(),
        ssm_states=torch.zeros(pool_slots, F_HEADS, F_V, F_K, dtype=torch.float32),
        cache_indices=torch.tensor(list(slots), dtype=indices_dtype),
    )


class _ClaimsCuda:
    """Wrap a CPU tensor so the wrapper believes it lives on the device: it reads
    only ``.is_cuda`` / ``.device`` / ``.shape`` before the launch, and the gate
    still runs on the real strides underneath."""

    is_cuda = True
    device = torch.device("cpu")

    def __init__(self, tensor):
        self._tensor = tensor

    @property
    def shape(self):
        return self._tensor.shape

    def __getattr__(self, name):
        return getattr(self._tensor, name)


_NO_ATTRIBUTE = object()


def install_fused_kernel_fake(test, fused_decode, *, sm120=True):
    """Put the fused kernel module and the SM120 arch probe in place for one test.

    The backend reaches the kernel through ``from sglang.kernels.ops.attention
    import gdp_sm120_decode``, and that resolves the name as an ATTRIBUTE OF THE
    PARENT PACKAGE: in an environment that has already imported the real package,
    a ``sys.modules`` entry alone is ignored and the real module -- which refuses
    CPU tensors -- answers instead. So the attribute is set on the parent too, and
    both the parent attribute and every module entry are put back afterwards,
    whether the parent here is the real package or a stub for absent deps.
    """
    child = "sglang.kernels.ops.attention.gdp_sm120_decode"
    fakes = _missing_package_fakes()  # the real modules, where this box has them
    fakes[child] = _fake_module(
        child, fused_decode=fused_decode, is_gdp_sm120_fake=True
    )
    fakes["sglang.srt.utils.common"] = _fake_module(
        "sglang.srt.utils.common", is_sm120=lambda: sm120
    )
    install_for_test(test, fakes)
    parent = sys.modules["sglang.kernels.ops.attention"]
    previous = getattr(parent, "gdp_sm120_decode", _NO_ATTRIBUTE)
    setattr(parent, "gdp_sm120_decode", fakes[child])

    def restore():  # runs first (addCleanup is LIFO), before the fakes come out
        if previous is _NO_ATTRIBUTE:
            try:
                delattr(parent, "gdp_sm120_decode")
            except AttributeError:
                pass
        else:
            setattr(parent, "gdp_sm120_decode", previous)

    test.addCleanup(restore)
    return fakes[child]


class _FakeRun:
    """The tvm-ffi entry point, recording what the wrapper handed the kernel."""

    error = None

    def __init__(self):
        self.calls = []

    def __call__(self, *args):
        if self.error is not None:
            raise self.error
        self.calls.append(args)


class TestSM120FusedDecode(unittest.TestCase):
    """The fused step's GPU-free half: the geometry gate, the availability cache,
    and the marshalling. What the recurrence is worth numerically is a device
    question -- see ``test/manual/attention/test_mistral5_gdp_decode_replay.py``."""

    @classmethod
    def setUpClass(cls):
        cls.fused = load_fused_wrapper()

    def setUp(self):
        self.addCleanup(setattr, self.fused, "_kernel_run", self.fused._kernel_run)
        self.addCleanup(
            setattr,
            self.fused,
            "_jit_gdp_sm120_decode_module",
            self.fused._jit_gdp_sm120_decode_module,
        )
        self.fused._kernel_run = None
        # Not a capture, and no CUDA on this box to ask.
        real_capturing = torch.cuda.is_current_stream_capturing
        torch.cuda.is_current_stream_capturing = lambda: False
        self.addCleanup(
            setattr, torch.cuda, "is_current_stream_capturing", real_capturing
        )

    def _pretend_cuda(self, data):
        """The same tensors with a query that claims to be on the device, so the
        launch path is reachable without a GPU (and the gate still has to pass)."""
        return {**data, "query": _ClaimsCuda(data["query"])}

    # -- the gate -------------------------------------------------------------

    def test_the_packing_decode_actually_hands_over_is_covered(self):
        data = fused_inputs(rows=3, slots=(2, 5, -1))
        self.assertTrue(self.fused.covered(**data))
        for name in ("query", "key", "value", "a", "beta_logits"):
            self.assertFalse(data[name].is_contiguous(), f"{name} is not strided")
        # An envelope-strided pool is fine: the kernel reads the real slot pitch.
        wide = torch.zeros(12, F_HEADS, F_V, F_K, dtype=torch.float32)
        self.assertTrue(self.fused.covered(**{**data, "ssm_states": wide[::2]}))

    def test_everything_the_kernel_was_not_compiled_for_is_refused(self):
        data = fused_inputs()
        query, key, state = data["query"], data["key"], data["ssm_states"]
        misaligned = torch.zeros(state.numel() + 1, dtype=torch.float32)[1:].view_as(
            state
        )
        cases = {
            # 12 local heads: the kernel wants all 24, i.e. an unsharded TP1.
            "tp2": {**data, "query": query[:, :12], "key": key[:, :, :12]},
            # One extra conv row moves every q row off the 8-byte grid.
            "odd_conv_row": fused_inputs(conv_row=F_CONV_DIM + 2),
            # Slots that are not 16 bytes apart break the float4 state loads.
            "misaligned_pool": {**data, "ssm_states": misaligned},
            # The n=1 (plain gated-delta-rule) beta block.
            "rank_1": {**data, "beta_logits": data["beta_logits"][:, :F_HEADS]},
            # --mamba-ssm-dtype=bf16 is not the FP32 pool the kernel updates.
            "bf16_pool": {**data, "ssm_states": state.to(torch.bfloat16)},
            # A slot table with no entry for a row.
            "short_indices": {**data, "cache_indices": data["cache_indices"][:1]},
            # A strided slot table would have to be gathered first (three entries,
            # so it is the stride doing the refusing, not the length).
            "strided_indices": {
                **data,
                "cache_indices": torch.arange(1, 6, dtype=torch.int32)[::2],
            },
            # A checkpoint that stored A_log in FP16.
            "fp16_A_log": {**data, "A_log": data["A_log"].to(torch.float16)},
            # A slot table that will not narrow to int32 exactly.
            "int16_indices": {
                **data,
                "cache_indices": data["cache_indices"].to(torch.int16),
            },
            # An int64 table would have to be narrowed, which truncates pool ids
            # before the device can bounds-check them; every table decode can hand
            # this path is int32 (memory_pool.req_index_to_mamba_index_mapping and
            # both cuda-graph state_indices_list buffers), so it is refused.
            "int64_indices": {
                **data,
                "cache_indices": data["cache_indices"].to(torch.int64),
            },
        }
        for label, case in cases.items():
            with self.subTest(case=label):
                self.assertFalse(self.fused.covered(**case))

    def test_only_the_compiled_geometry_reaches_the_gate(self):
        """Rank != 3 or a sharded head count must not import, probe or build."""
        tensors = tuple(torch.zeros(9))
        for householder, heads_are_local in ((2, True), (4, True), (3, False)):
            gdp._fused_decode_module = None
            self.addCleanup(setattr, gdp, "_fused_decode_module", None)
            self.assertIsNone(
                gdp._fused_gdp_decode(householder, heads_are_local, *tensors)
            )
            self.assertIsNone(
                gdp._fused_decode_module,
                "availability was probed for a geometry the kernel was never "
                "compiled for",
            )

    def test_a_machine_the_kernel_was_not_built_for_refuses_once(self):
        """The arch probe is simulated off, so the case does not depend on whether
        this box can import the real modules or has an SM120 card."""
        gdp._fused_decode_module = None
        self.addCleanup(setattr, gdp, "_fused_decode_module", None)
        calls = []
        install_fused_kernel_fake(self, lambda *args: calls.append(args), sm120=False)
        self.assertIsNone(gdp._fused_gdp_decode(3, True, *tuple(torch.zeros(9))))
        self.assertIs(gdp._fused_decode_module, False)  # cached, per process
        self.assertEqual(calls, [])

    # -- the launch -----------------------------------------------------------

    def test_the_kernel_gets_the_caller_storage(self):
        run = _FakeRun()
        self.fused._kernel_run = run
        data = self._pretend_cuda(fused_inputs(rows=3, slots=(2, 5, -1)))
        out = self.fused.fused_decode(**data)
        self.assertEqual(len(run.calls), 1)
        q, k, v, a, beta, _a_log, _dt, state, indices, passed_out = run.calls[0]
        self.assertIs(q, data["query"])  # the caller's object, not a copy
        for passed, name in (
            (k, "key"),
            (v, "value"),
            (a, "a"),
            (beta, "beta_logits"),
            (state, "ssm_states"),
        ):
            self.assertIs(passed, data[name], f"{name} was copied before the launch")
        self.assertIs(indices, data["cache_indices"])  # int32 already: no copy
        self.assertEqual(out.shape, (3, F_HEADS, F_V))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertIs(out, passed_out)

    def test_an_int64_slot_table_refuses_rather_than_truncates(self):
        """Narrowing an int64 slot table is not a free normalisation: 2**32 + 1 is
        slot 1 to the truncated kernel and -1 to no one. The gate has to refuse, so
        nothing is launched and the FLA path (which casts under its own rules) keeps
        the step."""
        run = _FakeRun()
        self.fused._kernel_run = run
        ids = [4294967297, -4294967295, -1]  # truncates to [1, 1, -1]
        data = fused_inputs(slots=ids, indices_dtype=torch.int64)
        self.assertEqual(
            data["cache_indices"].to(torch.int32).tolist(), [1, 1, -1]
        )  # the hazard, spelled out
        self.assertIsNone(self.fused.fused_decode(**self._pretend_cuda(data)))
        self.assertEqual(run.calls, [], "an int64 slot table reached the kernel")
        self.assertIsNot(self.fused._kernel_run, False)  # refused, not unavailable
        # What that table would have become is exactly what an int32 table means
        # here, and an int32 table is launched untouched (no cast, no copy).
        accepted = self._pretend_cuda(
            fused_inputs(slots=(1, 1, -1), indices_dtype=torch.int32)
        )
        self.assertIsNotNone(self.fused.fused_decode(**accepted))
        self.assertIs(run.calls[0][8], accepted["cache_indices"])
        self.assertEqual(run.calls[0][8].tolist(), [1, 1, -1])

    def test_a_launch_error_is_not_retried_on_the_fla_path(self):
        """The kernel may already have advanced the pool, so the recurrence must
        not run a second time underneath a swallowed error."""
        run = _FakeRun()
        run.error = RuntimeError("launch failed")
        self.fused._kernel_run = run
        with self.assertRaises(RuntimeError):
            self.fused.fused_decode(**self._pretend_cuda(fused_inputs()))
        self.assertIs(self.fused._kernel_run, run)  # not demoted to "unavailable"

    def test_a_failed_build_refuses_once_and_is_cached(self):
        builds = []

        def boom():
            builds.append(1)
            raise RuntimeError("no nvcc on this box")

        self.fused._jit_gdp_sm120_decode_module = boom
        data = self._pretend_cuda(fused_inputs())
        self.assertIsNone(self.fused.fused_decode(**data))
        self.assertIs(self.fused._kernel_run, False)
        self.assertIsNone(self.fused.fused_decode(**data))
        self.assertEqual(builds, [1])  # not retried per layer, per step

    def test_a_first_build_is_never_recorded_in_a_graph(self):
        builds = []

        def builder():
            builds.append(1)
            return types.SimpleNamespace(run=_FakeRun())

        self.fused._jit_gdp_sm120_decode_module = builder
        data = self._pretend_cuda(fused_inputs())
        try:
            torch.cuda.is_current_stream_capturing = lambda: True
            self.assertIsNone(self.fused.fused_decode(**data))
            self.assertEqual(builds, [], "a compile was attempted inside a capture")
            torch.cuda.is_current_stream_capturing = lambda: False
            self.assertIsNotNone(self.fused.fused_decode(**data))
        finally:
            torch.cuda.is_current_stream_capturing = lambda: False
        self.assertEqual(builds, [1])


class TestSM120FusedDecodeSeam(GDPTestCase):
    """``forward_decode`` from the backend's side: the fused step replaces the
    gates and the recurrence, the FLA path takes it back on any refusal, and the
    convolution, the track hook and the output shape are the same either way."""

    KERNEL_ARGS = (
        "query",
        "key",
        "value",
        "a",
        "beta_logits",
        "A_log",
        "dt_bias",
        "ssm_states",
        "cache_indices",
    )

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, gdp, "_fused_decode_module", gdp._fused_decode_module)
        self.recurrent = []
        real = gdp.gdp_recurrent_step

        def spy(**kwargs):
            self.recurrent.append(kwargs)
            return real(**kwargs)

        gdp.gdp_recurrent_step = spy
        self.addCleanup(setattr, gdp, "gdp_recurrent_step", real)
        gdp._fused_decode_module = None

    def _decode(self, backend, layer, slots):
        data = Fixture(len(slots), 701)
        meta = metadata_of(list(slots), list(range(len(slots) + 1)))
        backend.forward_metadata = meta
        out = backend.forward_decode(
            layer, batch_of(meta, "decode"), data.conv_in, data.a_in, data.b_in
        )
        return data, out

    def _faked_kernel(self, fused_decode, *, sm120=True):
        return install_fused_kernel_fake(self, fused_decode, sm120=sm120)

    def test_the_fused_step_replaces_gates_and_recurrence_only(self):
        sentinel = torch.zeros(2, HEADS, HEAD_V, dtype=torch.bfloat16)
        seen = {}

        def fused_decode(*args):
            seen.update(zip(self.KERNEL_ARGS, args))
            return sentinel

        fake = self._faked_kernel(fused_decode)
        backend, pool = make_backend(4, gdp_num_heads=F_HEADS)  # 24 == local: TP1
        self.assertTrue(backend.fused_decode_heads_are_local)
        _data, out = self._decode(backend, Fixture(2, 702).layer(), slots=(2, -1))
        self.assertEqual(out.shape, (1, 2, HEADS, HEAD_V))
        # The stub answered (out IS its tensor unsqueezed), not the real module:
        # ``from sglang.kernels.ops.attention import gdp_sm120_decode`` resolves
        # the parent's attribute, which the installer patched for this test.
        self.assertIs(fake.fused_decode, fused_decode)
        self.assertEqual(out.data_ptr(), sentinel.data_ptr())
        self.assertEqual(self.recurrent, [], "FLA ran beside the kernel")
        self.assertTrue(
            any("conv_update_shape" in c for c in KERNEL_CALLS),
            "the convolution was skipped, so the fused step read no conv output",
        )
        self.assertEqual(len(pool.tracked), 1, "decode must still run the track hook")
        # It is handed this step's post-conv split, not the raw conv input.
        self.assertEqual(tuple(seen["query"].shape), (2, HEADS, HEAD_K))
        self.assertEqual(tuple(seen["key"].shape), (2, N, HEADS, HEAD_K))
        self.assertEqual(tuple(seen["value"].shape), (2, N, HEADS, HEAD_V))
        self.assertEqual(tuple(seen["a"].shape), (2, HEADS))
        self.assertEqual(tuple(seen["beta_logits"].shape), (2, N * HEADS))
        self.assertFalse(seen["query"].is_contiguous())  # the real packing
        self.assertEqual(seen["cache_indices"].tolist(), [2, -1])
        self.assertIs(seen["ssm_states"], pool.cache.temporal)
        self.assertEqual(tuple(seen["A_log"].shape), (HEADS,))
        self.assertEqual(seen["A_log"].dtype, torch.float32)  # FP32 gate math
        self.assertEqual(tuple(seen["dt_bias"].shape), (HEADS,))

    def test_the_installer_leaves_no_stub_wired_to_the_parent(self):
        """Runs last in this class: no installer above may leave its stub as an
        attribute of ``sglang.kernels.ops.attention``, or a later import of the real
        module in this process would keep seeing the fake."""
        parent = sys.modules.get("sglang.kernels.ops.attention")
        wired = getattr(parent, "gdp_sm120_decode", None) if parent else None
        self.assertFalse(
            getattr(wired, "is_gdp_sm120_fake", False),
            "a fused-kernel stub leaked onto the parent package",
        )

    def test_a_sharded_geometry_never_probes_for_the_kernel(self):
        """12 local heads (TP2) is not the compiled geometry, and asking for the
        kernel would mean importing the arch probe and the kernel module."""
        backend, _pool = make_backend(4, gdp_num_heads=2 * HEADS)
        self.assertFalse(backend.fused_decode_heads_are_local)
        _data, out = self._decode(backend, Fixture(2, 703).layer(), slots=(2, -1))
        self.assertEqual(out.shape, (1, 2, HEADS, HEAD_V))
        self.assertEqual(len(self.recurrent), 1, "the FLA path did not run")
        self.assertIsNone(gdp._fused_decode_module, "availability was probed anyway")

    def test_a_refusal_is_cached_and_never_retried(self):
        """``is_sm120() == False`` is simulated rather than hoped for, so this says
        the same thing with the real modules preloaded or the deps absent, and on
        any host GPU. The refusal is then remembered: a kernel that shows up later
        in the same process is not asked again, because the probe already cost it
        once, and the FLA path keeps decode whole."""
        backend, _pool = make_backend(4, gdp_num_heads=F_HEADS)
        early = []
        self._faked_kernel(lambda *args: early.append(args), sm120=False)
        _data, out = self._decode(backend, Fixture(2, 704).layer(), slots=(2, -1))
        self.assertEqual(out.shape, (1, 2, HEADS, HEAD_V))
        self.assertEqual(len(self.recurrent), 1, "the FLA path did not run")
        self.assertEqual(early, [], "the kernel was called on a refused arch")
        self.assertIs(gdp._fused_decode_module, False)
        late = []
        self._faked_kernel(lambda *args: late.append(args), sm120=True)
        _data, out = self._decode(backend, Fixture(2, 705).layer(), slots=(2, -1))
        self.assertEqual(len(self.recurrent), 2, "the refusal was retried")
        self.assertEqual(late, [], "a cached refusal asked the kernel again")


class TestFusedKernelSource(unittest.TestCase):
    """Static guards on the CUDA part: provenance, and the contracts the two
    sides cannot check at runtime before somebody pays for a build."""

    @classmethod
    def setUpClass(cls):
        cls.source = FUSED_HEADER.read_text()
        # Prose may quote the donor's rules; the code may not follow them.
        cls.code = "\n".join(
            line
            for line in cls.source.splitlines()
            if not line.lstrip().startswith("//")
        )

    def test_provenance_credit_and_pinned_revision(self):
        self.assertIn("SPDX-License-Identifier: Apache-2.0", self.source)
        self.assertIn("kacper-daftcode/vLLM-Moet", self.source)
        self.assertIn("6a0ab177934ef2ac3577a4ebe6f3d8c15473aa7f", self.source)
        self.assertIn("Modifications vs. the donor kernel", self.source)
        self.assertIn("gdp_decode_fp32_kernel", self.source)  # the adapted donor

    def test_the_slot_rule_is_this_repo_s_not_the_donor_s(self):
        self.assertIn("slot >= 0", self.code)
        self.assertNotIn("slot <= 0", self.code)
        self.assertIn("kDecayFloor = 1e-38f", self.code)
        self.assertIn("kL2NormEps = 1e-6f", self.code)
        self.assertIn("fmaxf(expf(log_g), kDecayFloor)", self.code)

    def test_both_slot_bounds_are_enforced_on_device(self):
        """The slot table is a device tensor and no sync is allowed, so the bounds
        have to be checked in the kernel against the pool's own size -- and the
        state pointer must not be formed outside the pool for a slot that will not
        be used at all."""
        self.assertIn("slot >= 0 && slot < st_num_slots", self.code)
        self.assertIn("int64_t st_num_slots", self.code)
        self.assertIn("Slots_.unwrap()", self.code)
        self.assertRegex(self.code, r"float4\* state_row = nullptr;")
        self.assertIn("if (live) {", self.code)  # read and write behind one guard

    def test_the_compiled_geometry_is_the_one_the_wrapper_asks_for(self):
        fused = load_fused_wrapper()
        for name, value in (
            ("kHeads", fused.HEADS),
            ("kK", fused.HEAD_K),
            ("kV", fused.HEAD_V),
            ("kRank", fused.RANK),
        ):
            self.assertRegex(
                self.code,
                rf"constexpr int {name} = {value};",
                f"the two sides disagree about {name}",
            )
        self.assertRegex(self.code, r"__launch_bounds__\(kThreads\)")
        # And the backend's own gate asks for that same head count.
        self.assertEqual(gdp._FUSED_DECODE_HEADS, fused.HEADS)

    def test_the_exported_name_is_reachable_from_the_generated_binding(self):
        """``load_jit`` emits the tvm-ffi export inside ``namespace sglang``, so the
        wrapper name must be qualified by the header's own namespace -- or the
        build fails on a name nobody wrote down."""
        self.assertIn("namespace gdp_sm120 {", self.code)
        self.assertIn("struct GdpSm120DecodeKernel {", self.code)
        self.assertIn(
            '"gdp_sm120::GdpSm120DecodeKernel::run"', FUSED_WRAPPER.read_text()
        )

    def test_the_ffi_signature_matches_the_launch_call_site(self):
        """An argument-count slip costs a build cycle to find; find it here."""
        exported = self.code.count("const tvm::ffi::TensorView")
        tree = ast.parse(FUSED_WRAPPER.read_text())
        launch = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_kernel_run"
        )
        self.assertFalse(launch.keywords)
        self.assertEqual(len(launch.args), exported)
        self.assertEqual(exported, 10)  # q k v a beta a_log dt_bias state indices out


class TestSourceContract(unittest.TestCase):
    """Static guards: lazy imports, and every ported call site still exists."""

    @classmethod
    def setUpClass(cls):
        cls.source = BACKEND_PATH.read_text()
        cls.tree = ast.parse(cls.source)

    def _module_level_imports(self):
        out = []
        for node in self.tree.body:
            if isinstance(node, ast.Import):
                out += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                out.append(node.module or "")
        return out

    def test_only_torch_and_the_hybrid_base_are_eager(self):
        allowed = {
            "__future__",
            "torch",
            "torch.nn.functional",
            "logging",
            "dataclasses",
            "typing",
        }
        base = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
        for name in self._module_level_imports():
            self.assertTrue(
                name in allowed or name == base,
                f"{name} is imported at module scope; keep kernel/config imports "
                "inside functions so loading GDP cannot pull the kernel graph",
            )

    def test_exported_names(self):
        for name in (
            "Mistral5GDPAttnBackend",
            "Mistral5GDPMixer",
            "gdp_in_proj_blocks",
            "_slice_gdp_head_major",
        ):
            self.assertTrue(hasattr(gdp, name), name)

    def test_no_vendor_gdp_kernel_is_imported(self):
        for bad in ("flashinfer", "cudnn", "cake"):
            self.assertNotIn(
                f"import {bad}", self.source, f"{bad} must stay out of the SM120 path"
            )

    def _signature(self, path, name):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                args = node.args
                return {a.arg for a in list(args.args) + list(args.kwonlyargs)} | (
                    {"**kwargs"} if args.kwarg else set()
                )
        raise AssertionError(f"{path}: no def {name}")

    def test_kernel_and_base_call_sites_resolve(self):
        chunk = self._signature(
            KERNELS / "ops" / "attention" / "fla" / "chunk.py", "chunk_gated_delta_rule"
        )
        recurrent = self._signature(
            KERNELS / "ops" / "attention" / "fla" / "fused_recurrent.py",
            "fused_recurrent_gated_delta_rule_update",
        )
        conv = self._signature(
            KERNELS / "ops" / "mamba" / "causal_conv1d_triton.py", "causal_conv1d_fn"
        )
        conv_update = self._signature(
            KERNELS / "ops" / "mamba" / "causal_conv1d_triton.py",
            "causal_conv1d_update",
        )
        for name in (
            "q",
            "k",
            "v",
            "g",
            "beta",
            "scale",
            "initial_state",
            "initial_state_indices",
            "cu_seqlens",
            "head_first",
            "use_qk_l2norm_in_kernel",
        ):
            self.assertIn(name, chunk, f"chunk_gated_delta_rule lost {name}")
        for name in (
            "q",
            "k",
            "v",
            "g",
            "beta",
            "scale",
            "initial_state_source",
            "initial_state_indices",
            "use_qk_l2norm_in_kernel",
        ):
            self.assertIn(name, recurrent, f"fused_recurrent update lost {name}")
        recurrent_state = self._signature(
            KERNELS / "ops" / "attention" / "fla" / "fused_recurrent.py",
            "fused_recurrent_gated_delta_rule",
        )
        for name in (
            "q",
            "k",
            "v",
            "g",
            "beta",
            "scale",
            "initial_state",
            "output_final_state",
            "use_qk_l2norm_in_kernel",
        ):
            self.assertIn(name, recurrent_state, f"fused_recurrent lost {name}")
        for name in ("conv_states", "has_initial_state", "seq_lens_cpu", "activation"):
            self.assertIn(name, conv, f"causal_conv1d_fn lost {name}")
        for name in ("conv_state_indices", "intermediate_conv_window"):
            self.assertIn(name, conv_update, f"causal_conv1d_update lost {name}")

    def test_verify_hands_the_conv_kernel_a_private_window_batch(self):
        """_causal_conv1d_update_kernel stores the rolled window unconditionally,
        so verify must never be handed the live pool rows."""
        for node in ast.walk(self.tree):
            if (
                isinstance(node, ast.FunctionDef)
                and node.name == "_forward_target_verify"
            ):
                break
        else:
            self.fail("_forward_target_verify is gone")
        calls = [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call)
            and getattr(call.func, "id", None) == "causal_conv1d_update"
        ]
        self.assertEqual(len(calls), 1)
        self.assertEqual(
            [ast.unparse(a) for a in calls[0].args][1],
            "conv_windows",
            "verify must roll a gathered private conv-window batch",
        )
        keywords = {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}
        self.assertEqual(keywords["conv_state_indices"], "conv_local")
        self.assertIn("self.pad_slot_id", self.source)

        hybrid = self._signature(
            SRT / "layers" / "attention" / "hybrid_linear_attn_backend.py",
            "_track_mamba_state_decode",
        )
        for name in ("forward_batch", "conv_states", "ssm_states", "cache_indices"):
            self.assertIn(name, hybrid, f"base tracking lost {name}")

        utils = self._signature(
            SRT / "layers" / "attention" / "linear" / "utils.py",
            "build_verify_intermediate_state_indices",
        )
        self.assertEqual(utils, {"pool_size", "device"})

    def test_hybrid_wrapper_can_call_the_backends(self):
        """HybridLinearAttnBackend.forward_* passes q/k/v/layer/forward_batch/
        save_kv_cache/mixed_qkv/a/b by keyword; the backend must accept them."""
        tree = self.tree
        for cls in ast.walk(tree):
            if isinstance(cls, ast.ClassDef) and cls.name == "Mistral5GDPAttnBackend":
                methods = {
                    node.name: {a.arg for a in node.args.args}
                    | ({"**kwargs"} if node.args.kwarg else set())
                    for node in cls.body
                    if isinstance(node, ast.FunctionDef)
                }
        for name in ("forward_decode", "forward_extend"):
            args = methods[name]
            for required in ("layer", "forward_batch", "mixed_qkv", "a", "b"):
                self.assertIn(required, args, f"{name} must take {required}")
            self.assertIn("**kwargs", args, f"{name} must swallow wrapper extras")

    def test_the_kernel_contracts_the_minis_mirror_are_unchanged(self):
        """The mini kernels re-raise production's own argument validation, so pin
        the two rules they copy: one state index per sequence (which is what makes
        a padded row real work rather than get silently skipped) and the -1 slot
        guard that keeps a padded row off the pool's last row."""
        chunk = (KERNELS / "ops" / "attention" / "fla" / "chunk.py").read_text()
        self.assertIn("initial_state_indices.shape[0] != len(cu_seqlens) - 1", chunk)
        delta_h = (
            KERNELS / "ops" / "attention" / "fla" / "chunk_delta_h.py"
        ).read_text()
        self.assertIn("valid_state = index >= 0", delta_h)
        conv = (KERNELS / "ops" / "mamba" / "causal_conv1d_triton.py").read_text()
        self.assertIn("if conv_state_batch_coord == pad_slot_id:", conv)
        # The wrappers unpack a rank-2 [conv_dim, kernel] weight (causal_conv1d_triton.py
        # :453 and :1053) and return a 2-D batch for 2-D input (:1219-1221); the
        # minis now require and mirror exactly that.
        self.assertIn("_, width = weight.shape", conv)
        self.assertIn("out = out.squeeze(-1)", conv)
        recurrent = (
            KERNELS / "ops" / "attention" / "fla" / "fused_recurrent.py"
        ).read_text()
        self.assertIn("if idx >= 0:", recurrent)

    def test_metadata_fields_the_port_reads_exist(self):
        hybrid = (
            SRT / "layers" / "attention" / "hybrid_linear_attn_backend.py"
        ).read_text()
        for field in ("mamba_cache_indices", "track_conv_indices", "query_start_loc"):
            self.assertIn(field, hybrid)
        pool = (SRT / "mem_cache" / "memory_pool.py").read_text()
        for field in ("intermediate_ssm", "intermediate_conv_window"):
            self.assertIn(field, pool)

    def test_pool_shape_math_matches_the_documented_conv_dim(self):
        """W1 builds the pool with Mamba2StateShape.create; the conv split here
        must line up with the conv_dim that formula yields for the GDP params."""
        utils = (SRT / "configs" / "mamba_utils.py").read_text()
        self.assertIn("conv_dim = intermediate_size + 2 * n_groups * state_size", utils)
        intermediate, n_groups, state_size = N * (24 * 64), (N + 1) * 24 // 2, 128
        self.assertEqual(intermediate + 2 * n_groups * state_size, 16896)


class _GateIdentity(torch.nn.Module):
    """norm(core, z) -> core, so the check sees exactly what the backend got."""

    def forward(self, x, z=None):
        return x


class _IdentityPair(torch.nn.Module):
    def forward(self, x, skip_all_reduce=False):
        return x, None


class _FakeRMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, **kwargs):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(hidden_size), requires_grad=False)

    def forward(self, x, z=None):  # pragma: no cover - not exercised
        return x


class _FakeRadixLinearAttention(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        for key, value in kwargs.items():
            setattr(self, key, value)
        self.lower_bound = None


def track_conv_indices(bounds, track_seqlens, prefix_lens, lens):
    """The base's `_init_track_conv_indices` shape for this batch: one row of
    flattened-extend positions per tracked row, CONV_WIDTH - 1 wide."""
    out = []
    for row, length in enumerate(track_seqlens):
        aligned = ((length - prefix_lens[row]) // CHUNK) * CHUNK
        aligned = min(aligned, lens[row])
        start = bounds[row] + aligned - (CONV_WIDTH - 1)
        out.append(torch.arange(start, start + CONV_WIDTH - 1).clamp(0, bounds[-1] - 1))
    # 2-D, [tracked rows, conv_state_len], as the base's helper returns.
    return torch.stack(out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
