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


class Mistral5FlashInferMultiStepDraftBackend(_FlashInferMultiStepDraftBackend):
    """Retain the shared three-row decode gather.

    Only two inner backends read the rows, but ``common_template`` launches
    three rows in both the one-block and tiled launches.  Removing the third
    row therefore needs a shared launch-interface change; until then the
    stock graph storage and eager behavior remain intact.
    """


class Mistral5FlashInferAttnBackend(_FlashInferAttnBackend):
    """Size the native MTP draft-extend graph for its actual KV consumers."""

    def init_cuda_graph_state(self, max_bs, max_num_tokens, kv_indices_buf=None):
        self._graph_max_num_tokens = max_num_tokens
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

    def _create_prefill_wrappers(self, bs, use_custom_mask=False):
        if use_custom_mask and self.cuda_graph_custom_mask is None:
            # A later target-verify capture may still need the legacy mask.
            # Allocate it once at that capture, not on draft-extend replay.
            self.cuda_graph_custom_mask = torch.zeros(
                (self._graph_max_num_tokens * self.max_context_len,),
                dtype=torch.uint8,
                device="cuda",
            )
        return super()._create_prefill_wrappers(bs, use_custom_mask)
