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
"""LeChonk's FP8 DSA indexer, with the kernels in this tree.

:func:`create_indexer` returns a :class:`B12XIndexer` -- the pinned selection
adapter in ``mistral5_b12x_index`` -- wired to the FP8 paged indexer kernels
carried under this package instead of to an external ``b12x`` DSA tree. Selecting
it uses the existing FlashInfer installation. The kernels arrive with Penny, and
no second environment, ``PYTHONPATH`` entry or site-packages patch is involved.

Everything below the factory is a vendored copy of the donor's low-level planar
FP8 code, kept numerically as it is upstream. See ``SOURCES.md`` for the
file-by-file mapping, the revisions and every adaptation:

Attribution: Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, tree
``flashinfer/experimental/b12x/`` @ b4ac8a4e121a5f024e8d817473a8315b0f656867
(Apache-2.0), covering PR #599 (compact packed prefill plus fused/tiled decode),
PR #606 (fused FP8 prefill) and PR #610 (paged grouped decode). Stock FlashInfer
0.7.5.post1 (flashinfer-ai/flashinfer @
61f84d72101563f78f51598dc4d9d82c24197055) is the reference for the launch and
intrinsic helpers the kernels call into rather than copy; ``_stock.REQUIRED`` is
the ABI it must expose.

Unlike ``mistral5_b12x_index.create_indexer``, which returns ``None`` so a caller
keeps the eager selection it already had, this factory raises. It is reached only
when the operator asked for this indexer by name, so a device it cannot serve, an
unusable FlashInfer or a missing kernel is that request failing, not a reason to
quietly run something else.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Sequence

import torch

from sglang.srt.layers.attention.mistral5_b12x import _stock
from sglang.srt.layers.attention.mistral5_b12x_index import (
    INDEX_TOPK,
    B12XIndexer,
    _Donor,
)

__all__ = [
    "B12XIndexerUnavailable",
    "create_indexer",
    "donor_bundle",
    "missing_prerequisites",
]

logger = logging.getLogger(__name__)

# This integration targets SM120. On SM121 the donor drops the
# fused decode row limit and gates fused prefill behind a tuning variable, and
# both changes need separate validation.
_SM120 = (12, 0)

# The carried planner's own name for each route the adapter can choose. The
# adapter looks these up by key in ``_Donor.routes``, so it never has to know
# where the strings came from.
_ROUTE_CONSTANTS = (
    ("packed_contiguous", "INDEXER_PAGED_ROUTE_PACKED_CONTIGUOUS"),
    ("prefill_fused", "INDEXER_PAGED_ROUTE_PREFILL_FUSED"),
    ("paged_fused", "INDEXER_PAGED_ROUTE_FUSED"),
    ("paged_tiled", "INDEXER_PAGED_ROUTE_TILED"),
    ("paged_grouped", "INDEXER_PAGED_ROUTE_GROUPED"),
)


class B12XIndexerUnavailable(RuntimeError):
    """This indexer was asked for and cannot be provided."""


def missing_prerequisites() -> Sequence[str]:
    """What the installed FlashInfer lacks, or ``()`` when it has it all."""
    return _stock.missing_prerequisites()


def _capability(device: torch.device) -> tuple[int, int]:
    """``(major, minor)`` of ``device``, as one call so a test can pin it."""
    props = torch.cuda.get_device_properties(device)
    return (int(props.major), int(props.minor))


def _resolved_device(device: Any) -> torch.device:
    """Check that the requested CUDA device supports this SM120 integration."""
    device = torch.device(device)
    if device.type != "cuda":
        raise B12XIndexerUnavailable(
            "the in-tree b12x indexer is a CUDA kernel set; it cannot serve "
            f"{device}. Not selecting it keeps the eager indexer."
        )
    try:
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        capability = _capability(device)
    except Exception as error:  # no driver, no such ordinal, a masked device
        raise B12XIndexerUnavailable(
            f"{device} is not a usable CUDA device: {error}"
        ) from error
    if capability != _SM120:
        raise B12XIndexerUnavailable(
            f"the in-tree b12x indexer is measured on SM120 only, and {device} is "
            f"SM{capability[0]}{capability[1]}"
        )
    return device


def donor_bundle() -> _Donor:
    """The low-level callables and route map, taken from this package.

    Importing the kernels happens here rather than at module import, so that a
    tree without a usable FlashInfer still imports and still answers
    :func:`missing_prerequisites`; it fails only when someone asks for the
    indexer itself.
    """
    paged = importlib.import_module(
        "sglang.srt.layers.attention.mistral5_b12x.dsa_indexer.paged"
    )
    scratch = importlib.import_module(
        "sglang.srt.layers.attention.mistral5_b12x.dsa_indexer.scratch"
    )
    prefill = importlib.import_module(
        "sglang.srt.layers.attention.mistral5_b12x.dsa_indexer.fp8_prefill_fused"
    )
    grouped = importlib.import_module(
        "sglang.srt.layers.attention.mistral5_b12x.dsa_indexer.fp8_grouped_decode"
    )
    fused = importlib.import_module(
        "sglang.srt.layers.attention.mistral5_b12x.dsa_indexer.fused_indexer"
    )
    known = getattr(scratch, "_INDEXER_PAGED_ROUTES", frozenset())
    routes = {}
    for name, constant in _ROUTE_CONSTANTS:
        route = getattr(scratch, constant, None)
        if route is None or route not in known:
            raise B12XIndexerUnavailable(
                f"the in-tree b12x scratch planner does not offer route {name!r}"
            )
        routes[name] = route
    return _Donor(
        index_topk_fp8=paged.index_topk_fp8,
        plan_scratch=scratch.plan_indexer_paged_scratch,
        caps=scratch.B12XIndexerPagedScratchCaps,
        prefill_k_rows=scratch.resolve_paged_prefill_k_rows,
        supports_prefill_fused=prefill.supports_fp8_prefill_fused,
        grouped_eligible=grouped.validate_fp8_grouped_decode_eligibility,
        fused_path=fused.resolve_fused_indexer_path,
        routes=routes,
        two_level_fold=paged._plan_two_level_fold,
    )


def create_indexer(device: Any) -> B12XIndexer:
    """Return an indexer for ``device`` whose kernels live in this package.

    Raises :class:`B12XIndexerUnavailable` for a device that is not SM120, for a
    FlashInfer whose ``b12x`` cannot be imported, and for one that is missing a
    launch or intrinsic helper the vendored kernels call into. Nothing here
    imports, aliases or repoints ``b12x`` beyond reading the attributes named in
    ``_stock.REQUIRED``; the vendored kernels are reached under their own
    ``sglang.srt.layers.attention.mistral5_b12x`` namespace.
    """
    resolved = _resolved_device(device)
    missing = missing_prerequisites()
    if missing:
        raise B12XIndexerUnavailable(
            "the in-tree b12x indexer launches through the installed FlashInfer "
            "and it is missing: " + ", ".join(missing)
        )
    indexer = B12XIndexer(donor_bundle(), resolved, _SM120)
    logger.info(
        "in-tree b12x indexer enabled on %s (SM120, top-%d, routes=%s)",
        resolved,
        INDEX_TOPK,
        ",".join(sorted(name for name, _ in _ROUTE_CONSTANTS)),
    )
    return indexer
