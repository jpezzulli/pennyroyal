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
"""LeChonk native Mistral5 FlashInfer draft backends (donor f645ce58)."""

from __future__ import annotations

import torch

from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferAttnBackend as _FlashInferAttnBackend,
)
from sglang.srt.layers.attention.flashinfer_backend import (
    FlashInferMultiStepDraftBackend as _FlashInferMultiStepDraftBackend,
)


def _fa2_plan_workspace_bytes(bs, rows, updater, device):
    kv_heads = updater.num_kv_heads
    group_size = updater.num_qo_heads // kv_heads
    num_sm = torch.cuda.get_device_properties(device).multi_processor_count
    padded_tiles = max(
        (2 * num_sm) // kv_heads,
        (rows * group_size + 15) // 16 + bs - 1,
    )
    # FlashInfer 0.7.5.post1 scheduler.cuh PrefillPlanImpl: with wrapper
    # page_size=1 and FA2 tensor-core tiles (T>=16), 13*P covers three
    # int32 tile arrays plus the byte mask; the remaining terms cover
    # offsets/scalars and seven 16-byte allocations' alignment slack.
    # P bounds uniform/ragged rows using actual B/R/K/G/S and is independent
    # of KV context at this fixed graph bucket.
    required = 13 * padded_tiles + 4 * (bs + 1) + 4 * (rows + 1) + 8 + 7 * 15
    quantum = 64 * 1024
    return (required + quantum - 1) // quantum * quantum


def _reset_fa2_int_workspaces(wrappers, workspace_bytes, *, require_tensor_cores=False):
    for wrapper in wrappers:
        if (
            not wrapper.is_cuda_graph_enabled
            or getattr(wrapper, "_backend", None) != "fa2"
            or (require_tensor_cores and not wrapper.use_tensor_cores)
            or getattr(wrapper, "_batch_invariant", None) is not None
            or workspace_bytes >= wrapper._int_workspace_buffer.numel()
        ):
            continue
        int_workspace = torch.empty(
            workspace_bytes, dtype=torch.uint8, device=wrapper.device
        )
        wrapper.reset_workspace_buffer(wrapper._float_workspace_buffer, int_workspace)


class Mistral5FlashInferAttnBackend(_FlashInferAttnBackend):
    """Size the native MTP draft-extend graph for its actual KV consumers."""

    def init_cuda_graph_state(self, max_bs, max_num_tokens, kv_indices_buf=None):
        self._graph_max_num_tokens = max_num_tokens
        self._draft_extend_graph_shape = None
        if kv_indices_buf is None:
            table_width = self.req_to_token_pool.req_to_token.shape[1]
            # The padded graph has at most max_bs request rows and
            # max_num_tokens append/query positions.  Use the actual token
            # table width, including its headroom, rather than the logical
            # model context length.
            kv_indices_buf = torch.zeros(
                (max_bs * table_width + max_num_tokens,),
                dtype=torch.int32,
                device="cuda",
            )

        # These storage objects are captured by the wrappers and must not be
        # replaced during replay.  The optional caller buffer retains the
        # base-class ownership contract.
        self.cuda_graph_kv_indices = [kv_indices_buf] + [
            kv_indices_buf.clone() for _ in range(self.num_wrappers - 1)
        ]
        self.cuda_graph_swa_out_cache_loc = (
            torch.zeros(max_num_tokens, dtype=torch.int64, device="cuda")
            if self.use_sliding_window_kv_pool
            else None
        )
        for i in range(self.num_wrappers):
            if len(self.cuda_graph_kv_indices[i]) > 0:
                self.cuda_graph_kv_indices[i][0] = 0

        if not self.skip_prefill:
            # DRAFT_EXTEND_V2 is causal paged attention with no custom mask.
            # Keep the indptr metadata used by the other inherited paths.
            self.cuda_graph_custom_mask = None
            self.cuda_graph_qk_indptr = [x.clone() for x in self.kv_indptr]
            self.cuda_graph_qo_indptr = [x.clone() for x in self.kv_indptr]

    def _prepare_cuda_graph_metadata(self, bs, num_tokens, forward_mode, spec_info):
        self._draft_extend_graph_shape = (
            (bs, num_tokens) if forward_mode.is_draft_extend_v2() else None
        )
        try:
            return super()._prepare_cuda_graph_metadata(
                bs, num_tokens, forward_mode, spec_info
            )
        finally:
            self._draft_extend_graph_shape = None

    def _create_prefill_wrappers(self, bs, use_custom_mask=False):
        if use_custom_mask and self.cuda_graph_custom_mask is None:
            # A later target-verify capture may still need the legacy mask.
            # Allocate it once at that capture, not on draft-extend replay.
            self.cuda_graph_custom_mask = torch.zeros(
                (self._graph_max_num_tokens * self.max_context_len,),
                dtype=torch.uint8,
                device="cuda",
            )
        wrappers = super()._create_prefill_wrappers(bs, use_custom_mask)
        shape = self._draft_extend_graph_shape
        if (
            shape is None
            or use_custom_mask
            or self.prefill_backend != "fa2"
            or self.dispatch_reason is not None
            or self.num_wrappers != 1
            or self.use_sliding_window_kv_pool
        ):
            return wrappers

        bs, rows = shape
        workspace_bytes = _fa2_plan_workspace_bytes(
            bs, rows, self.indices_updater_prefill, self.workspace_buffer.device
        )
        _reset_fa2_int_workspaces(wrappers, workspace_bytes)
        return wrappers


class _Mistral5FlashInferDecodeBackend(_FlashInferAttnBackend):
    def _create_decode_wrappers(self, bs, num_tokens):
        wrappers = super()._create_decode_wrappers(bs, num_tokens)
        if (
            self.decode_backend != "fa2"
            or not self.decode_use_tensor_cores
            or self.decode_uses_dequant_workspace
            or self.dispatch_reason is not None
            or self.num_wrappers != 1
            or self.use_sliding_window_kv_pool
        ):
            return wrappers

        workspace_bytes = _fa2_plan_workspace_bytes(
            bs, num_tokens, self.indices_updater_decode, self.workspace_buffer.device
        )
        _reset_fa2_int_workspaces(wrappers, workspace_bytes, require_tensor_cores=True)
        return wrappers


class Mistral5FlashInferMultiStepDraftBackend(_FlashInferMultiStepDraftBackend):
    draft_backend_cls = _Mistral5FlashInferDecodeBackend
    gather_consumed_rows = True
