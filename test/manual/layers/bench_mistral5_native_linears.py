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
"""Do the released native paired-MXFP8 projections compute, and how long do they take?

An opt-in, no-server, one-projection-at-a-time check of the dense linears that
``Mistral5ForCausalLM`` packs out of a Mistral 5 Nano (95B) checkpoint. The BF16
weight and the shipped F32 power-of-two ``qscale_weight`` go through the real
post-load packer (``Mistral5Mxfp8LinearMethod.process_weights_after_loading``) and
every production call -- eager, warmup, captured, timed and the CPU-side calls
alike -- goes through serving dispatch,
``layer.quant_method.apply(layer, x, bias=None)``, so the check exercises whatever
``Mistral5Mxfp8LinearMethod.apply`` selects (activation quantization included) at
the decode batch sizes M=1 and M=2. The FP8 policy is initialized the way the
scheduler initializes it (``fp8_utils.initialize_fp8_gemm_config()``) under the
server context. The header separates the *configured* policy the paired path
actually reads from the generic FP8 GEMM runner the shared initializer resolved --
on SM120 with ``auto`` those two differ -- and each row names the path the layer
recorded for itself: ``cpu``, ``triton``, ``b12x``, ``b12x+native`` or
``sm100-native`` (the SM100 handoff is outside this check's scope, SM120 is the
target). ``--require-b12x`` demands exactly ``b12x``, so a b12x layer that also
took the native handoff still fails.

Tensors are addressed by their *native* checkpoint subkeys and routed through the
model's own mapping (``_load_linear_tensor`` with ``_expected_native_shape``) under
the real serving module prefixes, so a renamed pair, a BF16-only weight or a
mis-scaled block fails here instead of silently serving. QKV arrives as three
checkpoint tensors and is compared shard-by-shard inside the fused parameter in
production order (``q``, ``k``, ``v``). The two ``[3072, 4096]`` modules
(``layers.5.shared_experts.w2`` and ``layers.5.attention.wo``) share a shape and
are still verified and timed separately, under their own keys. MTP and vision
tensors are not reached.

Correctness never depends on a dequantized approximation. The packed payload and
scales are compared byte-for-byte against the E4M3 and UE8M0 bytes the checkpoint
pair itself implies (row-major, which is what both the Triton and b12x paths keep),
and that independently packed CPU pair is the reference. The checkpoint tensors, the
reference and every real output are required to be finite before any comparison --
NaN against a tolerance compares false and would otherwise pass -- and replay
against eager on the same backend must match bit-for-bit: both sides are held to the
same shape and dtype and compared as BF16 integer bit patterns, because
``torch.equal`` calls +0.0 and -0.0 the same number.

Run on the SM120 box, TP1, against the four-shard consolidated checkpoint:

    python test/manual/layers/bench_mistral5_native_linears.py \\
        --model-path /path/to/NemoChonk-Nano-95B-A7B-Preview

Offline and device-free -- same keys, same Nano shapes, seeded synthetic pairs in
place of checkpoint tensors (load / pack / reference only, no graph, no timings):

    python test/manual/layers/bench_mistral5_native_linears.py --device cpu

``--device cuda`` with no device is an error rather than a silent fallback, and a
timed run requires the real ``--model-path`` checkpoint; the CPU-only run labels
whether its pairs came from the checkpoint or from the seeded generator. A supplied
checkpoint that pairs no ``qscale_weight`` is an error, not a skip.

Timings are CUDA-event microseconds per call over a bounded number of repeats after
an untimed warmup, so kernel compilation and host transfers stay outside the
measured region; eager and graph are timed on the same input buffer, which the
in-place-change check has left holding the new activation, and the captured output
stays referenced through the timing so the graph pool cannot be recycled. Nothing is
extrapolated to tok/s, and no timing is printed unless every comparison passed.
"""

from __future__ import annotations

import argparse
import json
import unittest
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from safetensors import safe_open

from sglang.srt.configs.mistral5 import Mistral5TextConfig
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.mistral5_quant import (
    FP8_E4M3_MAX,
    Mistral5Mxfp8LinearMethod,
    Mistral5QuantConfig,
    dequant_mxfp8_weight,
    mxfp8_group_quantize_torch,
    ue8m0_to_f32,
)
from sglang.srt.models.mistral5 import _expected_native_shape, _load_linear_tensor
from sglang.srt.runtime_context import get_context, get_exec, get_parallel
from sglang.srt.utils.hf_transformers.mistral_utils import load_mistral_config

# Every comparison is between two BF16 stores of the same exact products (e4m3
# payload times an exact power-of-two scale is exact in FP32), so only the FP32
# accumulation order can differ. BF16 keeps 7 explicit mantissa bits, so the
# spacing at 1.0 is 2**-7 and one rounding decision can move a value by that
# much; RTOL allows two ULPs, and ATOL_ULP floors the check at half a ULP of the
# largest reference entry so outputs that cancel toward zero are not graded on
# relative error alone.
RTOL = 2.0**-6
ATOL_ULP = 2.0**-8
# A scale may not sit more than this many powers of two below what its block amax
# needs: at 2**3 the payload loses 3 of its 4 usable exponent bits and the packed
# layer is no longer the pair the checkpoint shipped.
PACK_LOOSEST_POW2 = 3

# Fixed inputs from a seeded generator: identical activations every run, CPU or CUDA.
_SEED = 20261220
_GEN = torch.Generator().manual_seed(_SEED)


@dataclass
class Run:
    model_path: str = ""
    device: str = "auto"
    m: tuple = (1, 2)
    iters: int = 100
    warmup: int = 25
    only: str = ""
    require_b12x: bool = False


_RUN = Run()


# ---------------------------------------------------------------------------
# tensor sources, addressed by native checkpoint subkey
# ---------------------------------------------------------------------------


class CheckpointSource:
    """Random access into a sharded ``*.safetensors.index.json`` checkpoint.

    Only the two tensors of the projection being checked are read, so a four-shard
    95B checkpoint costs no more here than one small shard.
    """

    def __init__(self, model_path: str):
        self.root = Path(model_path)
        name = "consolidated.safetensors.index.json"
        if not (self.root / name).is_file():
            found = sorted(self.root.glob("*.safetensors.index.json"))
            if not found:
                raise FileNotFoundError(f"no safetensors index under {self.root}")
            name = found[0].name
        self.index = name
        self._map = json.loads((self.root / name).read_text())["weight_map"]
        self._handles: dict[str, object] = {}

    def get(self, key: str) -> torch.Tensor:
        shard = self._map.get(key)
        if shard is None:
            raise KeyError(f"{key} is not listed in {self.index}")
        handle = self._handles.get(shard)
        if handle is None:
            handle = safe_open(self.root / shard, framework="pt")
            self._handles[shard] = handle
        return handle.get_tensor(key)

    def config(self) -> Mistral5TextConfig:
        return load_mistral_config(str(self.root)).get_text_config()

    def label(self) -> str:
        return "checkpoint"


class SyntheticSource:
    """Seeded BF16 weight + power-of-two F32 scale pairs at the config shapes.

    The scale is the block amax ceil'd to a power of two across the e4m3 range:
    the contract ``qscale_weight`` has in the checkpoint, where no payload may
    need clamping and no scale may be anything other than ``2**e``.
    """

    def __init__(self, config: Mistral5TextConfig):
        self._cfg = config
        self._pairs: dict[str, tuple] = {}

    def get(self, key: str) -> torch.Tensor:
        base, _, suffix = key.rpartition(".")
        pair = self._pairs.get(base)
        if pair is None:
            # _expected_native_shape wants the subkey relative to its block.
            rows, cols = _expected_native_shape(
                self._cfg, f"{base.split('.', 2)[-1]}.weight"
            )
            w = torch.randn((rows, cols), generator=_GEN) * 0.05
            w = w.to(torch.bfloat16).float()
            amax = w.view(rows, cols // 32, 32).abs().amax(dim=-1).clamp_(min=2e-30)
            e = torch.ceil(torch.log2(amax / FP8_E4M3_MAX)).to(torch.int32)
            pair = (w.to(torch.bfloat16), torch.ldexp(torch.ones_like(e), e))
            self._pairs[base] = pair
        return pair[0] if suffix == "weight" else pair[1]

    def config(self) -> Mistral5TextConfig:
        return self._cfg

    def label(self) -> str:
        return "synthetic"


def nano_config() -> Mistral5TextConfig:
    """Released Nano text geometry (hidden 3072, FFN 12288, shared expert 4096,
    16x256 MQA, 4x128 indexer) for the device-free path."""
    return Mistral5TextConfig(
        hybrid_layer_pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        quantization_config={
            "quant_method": "mistral5_mxfp4",
            "has_mxfp8_linears": True,
        },
    )


# ---------------------------------------------------------------------------
# the paired dense projections of the released 95B text path
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Projection:
    layer: int  # checkpoint layer id
    subkeys: tuple  # native subkeys, in production concat order, with shard ids
    module: str  # the SGLang module they map into
    build: Callable  # the same module the model builds


def projections(cfg: Mistral5TextConfig, quant) -> list[Projection]:
    hidden, inter = int(cfg.hidden_size), int(cfg.intermediate_size)
    shared = int(cfg.moe_shared_expert_intermediate_size)
    qkv_dim = int(cfg.num_attention_heads) * int(cfg.head_dim)
    p = "model.language_model.layers"

    def col(module, rows):
        return lambda: ColumnParallelLinear(
            input_size=hidden,
            output_size=rows,
            bias=False,
            quant_config=quant,
            params_dtype=torch.bfloat16,
            prefix=module,
            tp_rank=0,
            tp_size=1,
        )

    def row(module, cols):
        return lambda: RowParallelLinear(
            input_size=cols,
            output_size=hidden,
            bias=False,
            quant_config=quant,
            params_dtype=torch.bfloat16,
            prefix=module,
            tp_rank=0,
            tp_size=1,
        )

    return [
        Projection(
            1,
            (("ffn.ffn.w1", None),),
            f"{p}.1.mlp.up_proj",
            col(f"{p}.1.mlp.up_proj", inter),
        ),
        Projection(
            1,
            (("ffn.ffn.w2", None),),
            f"{p}.1.mlp.down_proj",
            row(f"{p}.1.mlp.down_proj", inter),
        ),
        Projection(
            5,
            (("shared_experts.w1", None),),
            f"{p}.5.moe.shared_experts.up_proj",
            col(f"{p}.5.moe.shared_experts.up_proj", shared),
        ),
        Projection(
            5,
            (("shared_experts.w2", None),),
            f"{p}.5.moe.shared_experts.down_proj",
            row(f"{p}.5.moe.shared_experts.down_proj", shared),
        ),
        Projection(
            5,
            (("attention.wq", "q"), ("attention.wk", "k"), ("attention.wv", "v")),
            f"{p}.5.self_attn.qkv_proj",
            lambda: QKVParallelLinear(
                hidden_size=hidden,
                head_size=int(cfg.head_dim),
                total_num_heads=int(cfg.num_attention_heads),
                total_num_kv_heads=int(cfg.num_key_value_heads),
                bias=False,
                quant_config=quant,
                params_dtype=torch.bfloat16,
                prefix=f"{p}.5.self_attn.qkv_proj",
                tp_rank=0,
                tp_size=1,
            ),
        ),
        Projection(
            5,
            (("attention.wo", None),),
            f"{p}.5.self_attn.o_proj",
            row(f"{p}.5.self_attn.o_proj", qkv_dim),
        ),
        Projection(
            5,
            (("attention.indexer.wq_b", None),),
            f"{p}.5.self_attn.indexer.wq_b",
            lambda: ReplicatedLinear(
                hidden,
                int(cfg.index_n_heads) * int(cfg.index_head_dim),
                bias=False,
                quant_config=quant,
                params_dtype=torch.bfloat16,
                prefix=f"{p}.5.self_attn.indexer.wq_b",
            ),
        ),
    ]


def _keys(proj: Projection) -> str:
    return "+".join(f"layers.{proj.layer}.{s}" for s, _ in proj.subkeys)


# ---------------------------------------------------------------------------
# the reference: the packed pair the checkpoint itself implies
# ---------------------------------------------------------------------------


def expected_packed_pair(w: torch.Tensor, s: torch.Tensor) -> tuple:
    """E4M3 payload + UE8M0 bytes the shipped BF16/F32 pair must pack into.

    Deliberately independent of the packer's own encoders: the scale byte is the
    biased exponent read straight out of the validated F32 power-of-two bits (zero
    blocks keep the packer's zero sentinel), and the payload is the shipped BF16
    block divided by that same shipped F32 scale, clamped and cast. Sharing
    ``f32_pow2_to_ue8m0``/``ue8m0_to_f32`` here would let one wrong encoder bless
    both sides of the comparison and pass, which is exactly the false pass seen
    against a live checkpoint.
    """
    bits = s.to(torch.float32).contiguous().view(torch.int32)
    positive = s > 0
    scale_u8 = torch.where(positive, (bits >> 23) & 0xFF, torch.zeros_like(bits))
    scale_u8 = scale_u8.to(torch.uint8)
    safe = torch.where(positive, s, torch.ones_like(s))
    blocks = w.float().view(w.shape[0], -1, 32) / safe.unsqueeze(-1)
    payload = torch.where(
        positive.unsqueeze(-1), blocks, torch.zeros_like(blocks)
    ).clamp_(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    return payload.to(torch.float8_e4m3fn).view(w.shape), scale_u8


def reference_output(x: torch.Tensor, payload: torch.Tensor, scale_u8: torch.Tensor):
    """CPU packed reference over ``expected_packed_pair``, rounded at the BF16
    store boundary exactly as ``mistral5_mxfp8_linear``'s CPU branch does."""
    q, xs = mxfp8_group_quantize_torch(x.contiguous().cpu().to(torch.bfloat16))
    a = q.to(torch.float32) * ue8m0_to_f32(xs).repeat_interleave(32, dim=1)
    deq = dequant_mxfp8_weight(payload.cpu(), scale_u8.cpu())
    return (a @ deq.t()).to(torch.bfloat16)


def _backend(layer, dev: torch.device) -> str:
    """Which execution path the packed layer says it will take, per its own flags."""
    if dev.type == "cpu":
        return "cpu"
    native = bool(getattr(layer, "_mistral5_mxfp8_native", False))
    b12x = bool(getattr(layer, "_mistral5_mxfp8_b12x", False))
    if native and b12x:
        return "b12x+native"
    return "b12x" if b12x else ("sm100-native" if native else "triton")


def _time(fn, iters: int, warmup: int) -> float:
    """CUDA-event microseconds per call, with the warmup outside the events."""
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(warmup):
        fn()
    # Pre-record both events and drain them so lazy event initialization and the
    # warmup's own queueing never land inside the measured window.
    start.record()
    end.record()
    torch.cuda.synchronize()
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return 1000.0 * start.elapsed_time(end) / iters


def _bits(t: torch.Tensor) -> torch.Tensor:
    """Raw storage of a BF16 tensor: +0.0 and -0.0 are different results."""
    t = t.detach().cpu().contiguous()
    return t.view(torch.int16).to(torch.int32) if t.dtype == torch.bfloat16 else t


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float().cpu() - b.float().cpu()).abs().amax().item()


class TestNativeNanoMXFP8Projections(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = (
            CheckpointSource(_RUN.model_path)
            if _RUN.model_path
            else SyntheticSource(nano_config())
        )
        cls.cfg = cls.src.config()
        # A paired checkpoint says so in its own quantization block. A supplied
        # checkpoint that is not paired is an error, not a skip: this check only
        # covers the paired dense projections.
        shipped = getattr(cls.cfg, "quantization_config", None) or {}
        cls.quant = Mistral5QuantConfig.from_config(shipped)
        if not cls.quant.use_mxfp8_linears:
            raise RuntimeError(
                f"{_RUN.model_path or 'synthetic config'} pairs no qscale_weight "
                f"(quantization_config={shipped}); nothing to check here"
            )
        want_cuda = _RUN.device == "cuda" or (
            _RUN.device == "auto" and torch.cuda.is_available()
        )
        if want_cuda and not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda was requested and this host has no CUDA device"
            )
        cls.cuda = want_cuda
        cls.dev = torch.device("cuda" if cls.cuda else "cpu")
        if cls.cuda and not isinstance(cls.src, CheckpointSource):
            raise RuntimeError("timed runs need the real --model-path checkpoint")
        if _RUN.require_b12x and not cls.cuda:
            raise RuntimeError("--require-b12x needs --device cuda")

    def setUp(self):
        self.context = get_context().override_server_args(model_path="dummy", tp_size=1)
        self.context.install()
        self.parallel = get_parallel().override(
            tp_size=1,
            tp_rank=0,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_size=1,
            moe_dp_size=1,
            moe_ep_size=1,
            world_size=1,
            world_rank=0,
        )
        self.parallel.__enter__()
        # The FP8 policy the scheduler installs, so the method is constructed
        # against the same backend selection a serving process would see.
        # Configured policy, which is what the paired path reads; the resolved
        # generic FP8 GEMM runner is a different thing and is reported apart.
        self.configured_policy = get_exec().kernel.fp8_gemm_runner_backend
        self.saved_backend = fp8_utils.FP8_GEMM_RUNNER_BACKEND
        fp8_utils.initialize_fp8_gemm_config()
        self.generic_runner = fp8_utils.get_fp8_gemm_runner_backend().value

    def tearDown(self):
        fp8_utils.FP8_GEMM_RUNNER_BACKEND = self.saved_backend
        self.parallel.__exit__(None, None, None)
        self.context.restore()

    def test_native_paired_linears(self):
        rows = [
            self._projection(proj)
            for proj in projections(self.cfg, self.quant)
            if _RUN.only in _keys(proj)
        ]
        self.assertTrue(rows, f"no projection matched --only={_RUN.only!r}")
        # Every comparison above passed, so the timings can be reported.
        print(
            f"\n# native paired-MXFP8 linears, device={self.dev.type}"
            f"/{self.src.label()}, "
            f"fp8_policy={self.configured_policy}, "
            f"generic_fp8_gemm_runner={self.generic_runner}, M={list(_RUN.m)}, "
            f"iters={_RUN.iters}, warmup={_RUN.warmup}, rtol={RTOL:g}, "
            f"atol={ATOL_ULP:g}*max|ref|"
        )
        print("\n".join(rows))

    @torch.no_grad()
    def _projection(self, proj: Projection) -> str:
        # Check the blocks the assignment names: checkpoint layer 1 is a dense FFN
        # and checkpoint layer 5 is the attention block with shared experts and the
        # DSA indexer. A different layout means a different checkpoint.
        block = self.cfg.ckpt_layer_ids.index(proj.layer)
        want = "mlp" if proj.subkeys[0][0].startswith("ffn.") else "shortcut_moe_attn"
        self.assertEqual(
            self.cfg.layer_types[block],
            want,
            f"layers.{proj.layer} is a {self.cfg.layer_types[block]} block, not {want}",
        )
        layer = proj.build()
        self.assertIsInstance(
            layer.quant_method,
            Mistral5Mxfp8LinearMethod,
            f"{_keys(proj)}: the prefix did not select the paired MXFP8 method",
        )
        params = {f"{proj.module}.{name}": p for name, p in layer.named_parameters()}
        loaded: set = set()

        weights, scales, offset = [], [], 0
        for subkey, shard_id in proj.subkeys:
            prefix = f"layers.{proj.layer}.{subkey}"
            w = self.src.get(f"{prefix}.weight")
            s = self.src.get(f"{prefix}.qscale_weight")
            self.assertIs(w.dtype, torch.bfloat16, f"{prefix}.weight must ship BF16")
            self.assertIs(
                s.dtype, torch.float32, f"{prefix}.qscale_weight must ship F32"
            )
            self._assert_finite(w, f"{prefix}.weight")
            self._assert_finite(s, f"{prefix}.qscale_weight")
            for tensor, suffix in ((w, "weight"), (s, "qscale_weight")):
                self.assertEqual(
                    tuple(tensor.shape),
                    tuple(_expected_native_shape(self.cfg, f"{subkey}.{suffix}")),
                    f"{prefix}.{suffix} is not the shape this config implies",
                )
                _load_linear_tensor(
                    params, loaded, proj.module, suffix, tensor, shard_id=shard_id
                )
            # Production concat order, checked before packing rewrites the storage.
            self.assertTrue(
                torch.equal(layer.weight.data[offset : offset + w.shape[0]], w),
                f"{_keys(proj)}: {subkey} did not land at fused row {offset}",
            )
            self.assertTrue(
                torch.equal(
                    layer.weight_scale_inv.data[offset : offset + s.shape[0]], s
                ),
                f"{_keys(proj)}: {subkey}.qscale_weight did not land at scale row "
                f"{offset}",
            )
            weights.append(w)
            scales.append(s)
            offset += w.shape[0]
        w_full = torch.cat(weights) if len(weights) > 1 else weights[0]
        s_full = torch.cat(scales) if len(scales) > 1 else scales[0]
        n, k = w_full.shape
        self.assertEqual(
            loaded, {f"{proj.module}.weight", f"{proj.module}.weight_scale_inv"}
        )

        # The pair must stand on its own before anything packs it: exact powers of
        # two, none zero on a live block, none looser than the amax needs. A
        # uniformly rescaled pair multiplies out to the same answer, so the scale is
        # graded against the amax it covers, not against the packed product.
        amax = w_full.float().abs().view(n, k // 32, 32).amax(dim=-1)
        live = amax > 0
        self.assertTrue(
            bool(live.any()), f"{_keys(proj)}: the checkpoint weight is all zero"
        )
        self.assertTrue(
            bool(
                (
                    ((s_full.view(torch.int32) & 0x7FFFFF) == 0) | (s_full == 0)
                ).all()
            ),
            f"{_keys(proj)}: qscale_weight is not a power of two",
        )
        self.assertTrue(
            bool((s_full[live] > 0).all()),
            f"{_keys(proj)}: a non-zero block carries a zero scale",
        )
        use = (amax / s_full.clamp(min=2.0**-126))[live]
        self.assertTrue(
            bool((amax[live] <= FP8_E4M3_MAX * s_full[live]).all()),
            f"{_keys(proj)}: payload overflows the e4m3 range for the shipped scale, "
            f"worst block reaches {float(use.max()):.1f} of {FP8_E4M3_MAX:g}",
        )
        loose = (amax > 0) & (amax < FP8_E4M3_MAX * s_full / 2**PACK_LOOSEST_POW2)
        self.assertFalse(
            bool(loose.any()),
            f"{_keys(proj)}: {int(loose.sum())} blocks are scaled more than "
            f"2**{PACK_LOOSEST_POW2} looser than their amax (max use "
            f"{float(use.max()):.1f} of {FP8_E4M3_MAX:g})",
        )
        use_lo, use_hi = float(use.min()), float(use.max())
        want_payload, want_scale = expected_packed_pair(w_full, s_full)

        # Pack on the run device, where the model loader packs it, and require the
        # result to be exactly the pair the checkpoint implies.
        layer.to(self.dev)
        layer.quant_method.process_weights_after_loading(layer)
        self.assertTrue(layer._mistral5_mxfp8_packed)
        self.assertIs(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertIs(layer.weight_scale_inv.dtype, torch.uint8)
        self.assertEqual(tuple(layer.weight.shape), (n, k))
        self.assertEqual(tuple(layer.weight_scale_inv.shape), (n, k // 32))
        self.assertTrue(
            torch.equal(
                layer.weight.data.view(torch.uint8).cpu(),
                want_payload.view(torch.uint8),
            ),
            f"{_keys(proj)}: packed E4M3 payload differs from the checkpoint pair",
        )
        self.assertTrue(
            torch.equal(layer.weight_scale_inv.data.cpu(), want_scale),
            f"{_keys(proj)}: packed UE8M0 bytes differ from the shipped scales",
        )
        packed = layer.weight.data.view(torch.uint8).clone()
        layer.quant_method.process_weights_after_loading(layer)  # startup-only
        self.assertTrue(torch.equal(layer.weight.data.view(torch.uint8), packed))

        backend = _backend(layer, self.dev)
        if self.cuda:
            major = torch.cuda.get_device_capability()[0]
            self.assertGreaterEqual(
                major,
                12,
                f"{_keys(proj)}: sm_120+ is the target; sm_{major}0 takes the SM100 "
                "native handoff, which this check does not time",
            )
        if _RUN.require_b12x:
            self.assertEqual(
                backend,
                "b12x",
                f"{_keys(proj)}: --require-b12x but the {backend} path was selected",
            )

        return "  ".join(
            [
                f"{_keys(proj)} -> {proj.module} [{n},{k}]".ljust(78),
                f"backend={backend}",
                f"e4m3_use=[{use_lo:.0f},{use_hi:.0f}]",
                *[
                    self._batch(layer, proj, m, want_payload, want_scale, backend)
                    for m in _RUN.m
                ],
            ]
        )

    def _batch(self, layer, proj, m, want_payload, want_scale, backend) -> str:
        x = (torch.randn((m, layer.weight.shape[1]), generator=_GEN) * 2.0).to(
            torch.bfloat16
        )
        ref = reference_output(x, want_payload, want_scale)
        self._assert_finite(ref, f"{_keys(proj)} M={m} reference")
        x_dev = x.to(self.dev)
        apply = lambda inp: layer.quant_method.apply(layer, inp, None)

        out = apply(x_dev)
        self.assertEqual(out.shape, (m, layer.weight.shape[0]))
        self.assertIs(out.dtype, torch.bfloat16)
        self._assert_finite(out, f"{_keys(proj)} M={m} eager")
        self.assertGreater(
            out.float().abs().amax().item(),
            0.0,
            f"{_keys(proj)} M={m}: all-zero output",
        )
        if m > 1:
            self.assertFalse(
                torch.equal(out[0], out[1]), f"{_keys(proj)} M={m}: rows are identical"
            )
        self._assert_close(out, ref, f"{_keys(proj)} eager vs reference M={m}")
        eager_diff = _maxdiff(out, ref)
        if not self.cuda:
            return f"M={m} eager_vs_ref={eager_diff:.1e}"

        (graph, captured), replay_diff = self._recorded_replay(
            apply, x_dev, layer, proj, m, want_payload, want_scale
        )
        # Both paths are timed on this same buffer, now holding the new activation.
        # `captured` (the tensor the graph wrote) stays bound so the capture's memory
        # pool cannot be recycled out from under the graph while it is timed.
        eager_us = _time(lambda: apply(x_dev), _RUN.iters, _RUN.warmup)
        graph_us = _time(graph.replay, _RUN.iters, _RUN.warmup)
        self._assert_finite(
            captured, f"{_keys(proj)} M={m} captured buffer after timing"
        )
        return (
            f"M={m} eager={eager_us:8.2f}us graph={graph_us:8.2f}us "
            f"eager_vs_ref={eager_diff:.1e} replay_vs_ref={replay_diff:.1e} "
            f"backend={backend}"
        )

    def _recorded_replay(self, apply, x_dev, layer, proj, m, want_payload, want_scale):
        """Record the call, change the input in place, require a fresh result.

        Returns the graph and the tensor the capture wrote, so the caller keeps the
        capture's output buffer alive across the timing loop.
        """
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):  # kernels loaded, one-time setup paid pre-capture
                apply(x_dev)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph):
            out = apply(x_dev)
        graph.replay()
        torch.cuda.synchronize()
        self._assert_finite(out, f"{_keys(proj)} M={m} first replay")
        self._assert_same(
            out, apply(x_dev), f"{_keys(proj)} M={m} first replay vs eager"
        )
        held = out.clone()

        x2 = (torch.randn((m, layer.weight.shape[1]), generator=_GEN) * 2.0).to(
            torch.bfloat16
        )
        x_dev.copy_(x2.to(self.dev))  # in place: the recorded read address is unchanged
        graph.replay()
        torch.cuda.synchronize()
        self.assertFalse(
            torch.equal(out, held),
            f"{_keys(proj)} M={m}: replay kept the pre-change output",
        )
        self._assert_finite(out, f"{_keys(proj)} M={m} replay after input change")
        self._assert_same(
            out, apply(x_dev), f"{_keys(proj)} M={m} replay vs eager after input change"
        )
        ref2 = reference_output(x2, want_payload, want_scale)
        self._assert_finite(ref2, f"{_keys(proj)} M={m} reference after input change")
        self._assert_close(out, ref2, f"{_keys(proj)} M={m} replay vs reference")
        return (graph, out), _maxdiff(out, ref2)

    def _assert_finite(self, t: torch.Tensor, what: str) -> None:
        self.assertTrue(
            bool(torch.isfinite(t.float()).all()), f"{what}: non-finite output"
        )

    def _assert_same(self, got: torch.Tensor, eager: torch.Tensor, what: str) -> None:
        """Same device, same kernels: no tolerance, and no signed-zero loophole.

        ``torch.equal`` calls +0.0 and -0.0 the same value, so the comparison is
        done on the BF16 bit patterns after both sides are held to the same
        shape and dtype.
        """
        self.assertEqual(got.shape, eager.shape, f"{what}: shape differs")
        self.assertEqual(got.dtype, eager.dtype, f"{what}: dtype differs")
        self.assertTrue(
            torch.equal(_bits(got), _bits(eager)),
            f"{what}: recorded replay is not bit-identical to eager "
            f"(max|d|={_maxdiff(got, eager):.3e}, "
            f"{int((_bits(got) != _bits(eager)).sum())} differing bits)",
        )

    def _assert_close(self, got: torch.Tensor, ref: torch.Tensor, what: str) -> None:
        got, ref = got.float().cpu(), ref.float().cpu()
        atol = ATOL_ULP * max(ref.abs().amax().item(), 1e-30)
        off = (got - ref).abs() > (RTOL * ref.abs() + atol)
        self.assertFalse(
            bool(off.any()),
            f"{what}: {int(off.sum())} of {off.numel()} outputs exceed rtol={RTOL:g} "
            f"atol={atol:.2e} (max|d|={_maxdiff(got, ref):.3e})",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model-path", default="", help="native consolidated checkpoint directory"
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--m", default="1,2", help="comma-separated decode batch sizes")
    parser.add_argument(
        "--iters", type=int, default=100, help="timed calls per row (bounded)"
    )
    parser.add_argument(
        "--warmup", type=int, default=25, help="untimed calls before each timing"
    )
    parser.add_argument(
        "--only", default="", help="keep projections whose key contains this text"
    )
    parser.add_argument(
        "--require-b12x",
        action="store_true",
        help="fail if the b12x path was not selected instead of the fallback",
    )
    args, rest = parser.parse_known_args()
    assert 1 <= args.iters <= 10000, "--iters must be a bounded repeat count"
    assert 1 <= args.warmup <= 1000, "--warmup must be a bounded repeat count"
    _RUN.model_path = args.model_path
    _RUN.device = args.device
    _RUN.m = tuple(int(v) for v in args.m.split(","))
    _RUN.iters, _RUN.warmup, _RUN.only = args.iters, args.warmup, args.only
    _RUN.require_b12x = args.require_b12x
    unittest.main(argv=[__file__, *rest])
