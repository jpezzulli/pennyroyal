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
"""Pinned ``b12x`` FP8 DSA indexer selection for LeChonk (Mistral 5 Nano, SM120).

Wraps the ``b12x`` paged FP8 indexer for the one shape this tree serves --
Nano's 4 x 128 learned indexer making a top-2048 causal selection over 64-token
index pages -- so a captured step scores its live lengths in the kernels that
``mistral5_lechonk_index.py`` scores in Triton. :func:`create_indexer` returns
``None`` on a non-SM120 device, with no ``b12x`` installed, and with a
``b12x`` older than the routes below; the caller then keeps the eager selection
it already has. Nothing here fails quietly, so nothing here reroutes on error.

Attribution: Local Inference Lab ``flashinfer`` @
84fa0d615efcf8432e3884a4983c3f2909bc15b6, ``flashinfer/experimental/b12x/
attention/dsa_indexer/`` (PRs #599, #606, #610, Apache-2.0). The pinned tree's
``tests/experimental/b12x/attention/test_fp8_prefill_fused_indexer.py`` and
``test_fp8_grouped_decode.py`` are the call shapes and parity rules used here.
The packed ``[pages, 64 * (128 + 4)]`` cache is the donor's own layout, which
this tree's ``mistral5_dsa_kernels.index_key_views`` already writes, so it is
handed over with no copy and no repack.

Capabilities, not a version: stock FlashInfer 0.7.5.post1 also exports
``b12x``, so the probe asks for the five paged route constants and every
entrypoint below. A donor missing any of them is treated as too old, and stock
never activates in part.

Routing, decided by :meth:`B12XIndexer.route_for` from host metadata only --
row and page extents, operand alignment and strides, compute capability, never
a live length and never a readback, so a replay routes as it was captured:
``prefill`` takes ``prefill_fused`` (PR #606) at 512 query rows by 32768 planned
tokens and ``packed_contiguous`` (PR #599) below that or on an ABI the donor
rejects; ``decode`` takes ``paged_fused`` while the donor's row gate holds -- 16
rows for this shape on SM120 -- and ``paged_tiled`` past it; ``grouped`` takes
``paged_grouped`` (PR #610), the only route that reads request ids. No tuning
environment variable has to be set: the route and the streamed supertile are
both passed explicitly, so ``route="auto"``, ``B12X_FUSED_FP8_PREFILL`` and
``B12X_PAGED_INDEX_SUPERTILE_K`` never apply. The donor's global kill switch
``B12X_FUSED_INDEXER=0`` does apply, as an error rather than a silent reroute.
Every route returns the full causal top-2048 with ``-1`` past
``min(length, 2048)``, so short rows keep all their causal tokens and no
candidate is pruned; nothing caps the scoreable context but the page table.

Workspace: default and direct indexers keep one caller-owned arena per route
and chunk-width bucket, grown only on a new high-water extent and reused across
layers. The explicit bundled LeChonk serving instance instead keeps a bounded
cache of lightweight eager-prefill plans sharing one aligned byte allocation
per device and stream; captured and nonprefill arenas remain private. The chunk
width is bounded by the page extent the arena can actually show, because the
donor's capacity clamp does not apply to an explicit supertile and a 32768-token
window costs 4 bytes per query row
per token of it. Binding -- carving views, no device work, no compilation --
rebinds the live page table, lengths and request ids per call. During a capture
an arena is never created or grown (the eager warmup on the same shapes has to
have done that) and an arena a capture bound is held here for as long as this
indexer lives, because the graph recorded its address rather than a reference
and a later, bigger arena must not let it be freed under the replay.

Assumptions the caller owns: ``lengths`` are the raw causal token counts,
trusted as the donor's binding path trusts them, and must not exceed
``page_table.shape[1] * 64``; ``packed`` is contiguous, because the cache row
stride is declared once into the plan a whole route then runs on; one indexer
per rank, called from that rank's forward, where the layers run one after
another on one stream.
"""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import torch

__all__ = [
    "INDEX_HEAD_DIM",
    "INDEX_NUM_HEADS",
    "INDEX_PAGE",
    "INDEX_TOPK",
    "B12XIndexer",
    "create_indexer",
]

logger = logging.getLogger(__name__)

# Nano's indexer geometry, pinned: ``text_config`` asks for 4 heads of 128 over
# a top-2048 selection, and the paged donor kernels hardcode 128-wide keys in
# 64-token pages.
INDEX_NUM_HEADS = 4
INDEX_HEAD_DIM = 128
INDEX_PAGE = 64
INDEX_TOPK = 2048
_INDEX_SCALE_BYTES = 4
_INDEX_PAGE_BYTES = INDEX_PAGE * (INDEX_HEAD_DIM + _INDEX_SCALE_BYTES)

# The only device this adapter will claim. On SM121 the donor drops the fused
# decode row limit to 12 and gates fused prefill behind a tuning env var, and
# neither is what was measured for LeChonk.
_SM120 = (12, 0)

# K-window (supertile) the tiled and packed-contiguous routes stream, in
# tokens, as a floor and a ceiling. Both are passed explicitly because an
# explicit argument also switches off the donor's own capacity clamp, and 0
# would make it read B12X_PAGED_INDEX_SUPERTILE_K, putting the workspace at the
# mercy of the environment the server started in. The floor is one selection so
# a narrow table is not chopped into single-page chunks; the ceiling is the
# donor's default and nothing above it is measured.
_SUPERTILE_MIN_TOKENS = INDEX_TOPK
_SUPERTILE_TOKENS = 32768

# PR #606's measured floor for the fused FP8 prefill kernel, mirrored from the
# donor's ``_FP8_PREFILL_FUSED_AUTO_MIN_{Q_ROWS,WIDTH}`` so the route can be
# taken directly instead of through ``B12X_FUSED_FP8_PREFILL``, which exists to
# move ``route="auto"`` on SM121.
_PREFILL_FUSED_MIN_ROWS = 512
_PREFILL_FUSED_MIN_WIDTH = 32768

# Both long-context routes issue vector loads out of the operands.
_OPERAND_ALIGNMENT = 16

_MODES = ("prefill", "decode", "grouped")
_ROUTES = (
    "packed_contiguous",
    "prefill_fused",
    "paged_fused",
    "paged_tiled",
    "paged_grouped",
)
# The donor's public name for each route it must know about.
_ROUTE_CONSTANTS = (
    ("packed_contiguous", "PACKED_CONTIGUOUS"),
    ("prefill_fused", "PREFILL_FUSED"),
    ("paged_fused", "FUSED"),
    ("paged_tiled", "TILED"),
    ("paged_grouped", "GROUPED"),
)


@dataclass(frozen=True)
class _Donor:
    """Donor callables :class:`B12XIndexer` needs, resolved once by the probe.

    A plain bundle of functions so the routing and arena logic below can be
    exercised on CPU with stand-ins, while production always reaches the real
    ``b12x.attention.dsa_indexer.paged.index_topk_fp8`` and its scratch planner.
    """

    index_topk_fp8: Callable[..., torch.Tensor]
    plan_scratch: Callable[[Any], Any]
    caps: Callable[..., Any]
    prefill_k_rows: Callable[..., int]
    supports_prefill_fused: Callable[..., bool]
    grouped_eligible: Callable[..., bool]
    fused_path: Callable[..., bool]
    routes: Mapping[str, str]
    # The bundled donor supplies its fold planner; external/direct donors do not.
    two_level_fold: Optional[Callable[..., Any]] = None


@dataclass
class _Arena:
    """One planned scratch arena and the extents it was sized for.

    Optional backing and stream fields are used only by shared eager-prefill
    plans; legacy arenas leave them unset.
    """

    plan: Any
    storage: torch.Tensor
    q_rows: int
    pages: int
    nbytes: int
    backing: Optional[torch.Tensor] = None
    stream: Any = None


def _load_donor() -> Optional[_Donor]:
    """Resolve and capability-check ``b12x``, or return ``None``.

    A missing package and a package predating PRs #606/#610 are the same answer
    to the caller -- do not activate -- but both are distinct from an error
    raised *inside* a package that is present and current, which propagates.
    """
    try:
        paged = importlib.import_module("b12x.attention.dsa_indexer.paged")
        scratch = importlib.import_module("b12x.attention.dsa_indexer.scratch")
        prefill = importlib.import_module(
            "b12x.attention.dsa_indexer.fp8_prefill_fused"
        )
        grouped = importlib.import_module(
            "b12x.attention.dsa_indexer.fp8_grouped_decode"
        )
        fused = importlib.import_module("b12x.attention.dsa_indexer.fused_indexer")
    except ImportError:
        return None
    # Route names and entrypoints rather than a version string: stock FlashInfer
    # 0.7.5.post1 exports ``b12x`` too, and would activate with the long-context
    # routes missing.
    known = getattr(scratch, "_INDEXER_PAGED_ROUTES", ())
    routes = {
        name: getattr(scratch, "INDEXER_PAGED_ROUTE_" + suffix, None)
        for name, suffix in _ROUTE_CONSTANTS
    }
    missing = [
        name for name in _ROUTES if routes[name] is None or routes[name] not in known
    ]
    resolved = {}
    for name, module, attr in (
        ("index_topk_fp8", paged, "index_topk_fp8"),
        ("plan_scratch", scratch, "plan_indexer_paged_scratch"),
        ("caps", scratch, "B12XIndexerPagedScratchCaps"),
        ("prefill_k_rows", scratch, "resolve_paged_prefill_k_rows"),
        ("supports_prefill_fused", prefill, "supports_fp8_prefill_fused"),
        ("grouped_eligible", grouped, "validate_fp8_grouped_decode_eligibility"),
        ("fused_path", fused, "resolve_fused_indexer_path"),
    ):
        value = getattr(module, attr, None)
        if value is None:
            missing.append(name)
        else:
            resolved[name] = value
    if missing:
        logger.info(
            "b12x indexer too old or incomplete, missing %s", ", ".join(missing)
        )
        return None
    return _Donor(routes=routes, **resolved)


def create_indexer(device: Any) -> Optional[B12XIndexer]:
    """Return the ``b12x`` indexer for ``device``, or ``None``.

    ``None`` means "keep the selection path you already have": a non-CUDA or
    non-SM120 device, or a ``b12x`` that is absent or predates the indexer
    routes below. Called once at backend setup, so every check that can be made
    once is made here rather than in :meth:`B12XIndexer.select`.
    """
    device = torch.device(device)
    if device.type != "cuda":
        return None
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    capability = (int(props.major), int(props.minor))
    if capability != _SM120:
        return None
    donor = _load_donor()
    if donor is None:
        logger.info("b12x indexer unavailable on %s; keeping eager selection", device)
        return None
    logger.info(
        "b12x indexer enabled on %s (SM%u%u, top-%d, %d heads)",
        device,
        capability[0],
        capability[1],
        INDEX_TOPK,
        INDEX_NUM_HEADS,
    )
    return B12XIndexer(donor, device, capability)


class B12XIndexer:
    """Paged FP8 index selection over one pinned donor.

    Built by :func:`create_indexer`, which is what proved the donor and the
    device. Not thread safe: a serving rank owns its indexer and calls it from
    that rank's forward, where layers run one after another on one stream.
    """

    def __init__(self, donor: _Donor, device: torch.device, capability: Any) -> None:
        self._donor = donor
        self._device = device
        self._capability = tuple(capability)
        self._arenas: dict[tuple[str, int], _Arena] = {}
        # Explicit bundled serving opts into this bounded, lightweight plan
        # cache. Default/direct indexers and every capture keep _arenas.
        self._shared_prefill_arenas: dict[tuple[Any, ...], _Arena] = {}
        self._prefill_workspaces: dict[tuple[Any, Any], torch.Tensor] = {}
        self._share_eager_prefill = False
        self._shared_prefill_plan_limit = 16
        # Storages a CUDA graph recorded, by address. A capture writes the arena's
        # address into its commands and no reference to the tensor, so an arena
        # that a later, bigger one replaced still has to be held or the replay
        # lands in memory the allocator gave away.
        self._pinned: dict[int, tuple[torch.Tensor, int]] = {}
        # Routes whose scratch carries a chunk of streamed FP32 logits; the rest
        # never reads a supertile, so they plan the minimum chunk.
        self._streamed = (
            donor.routes["packed_contiguous"],
            donor.routes["paged_tiled"],
        )
        #: ``route`` or ``route@chunk-width`` -> the selected plan's extents
        #: and bytes actually required by that plan.
        self.routing: dict[str, dict[str, int]] = {}

    @staticmethod
    def _storage_key(storage: torch.Tensor) -> int:
        return storage.untyped_storage().data_ptr()

    @staticmethod
    def _storage_bytes(storage: torch.Tensor) -> int:
        return storage.untyped_storage().nbytes()

    @property
    def scratch_bytes(self) -> int:
        """Scratch held now, counting each live allocation once."""
        if not self._share_eager_prefill:
            live = {
                arena.storage.data_ptr(): arena.nbytes
                for arena in self._arenas.values()
            }
            return sum(live.values()) + sum(
                nbytes
                for pointer, (_, nbytes) in self._pinned.items()
                if pointer not in live
            )
        live: dict[int, int] = {}

        def add(storage: torch.Tensor, nbytes: Optional[int] = None) -> None:
            pointer = self._storage_key(storage)
            capacity = self._storage_bytes(storage) if nbytes is None else nbytes
            live[pointer] = max(live.get(pointer, 0), capacity)

        for arena in self._arenas.values():
            add(arena.storage, arena.nbytes)
        for arena in self._shared_prefill_arenas.values():
            add(arena.backing if arena.backing is not None else arena.storage)
        for storage in self._prefill_workspaces.values():
            add(storage)
        for storage, nbytes in self._pinned.values():
            add(storage, nbytes)
        return sum(live.values())

    @property
    def pinned_bytes(self) -> int:
        """Bytes of scratch held because a captured graph points at them."""
        return sum(nbytes for _, nbytes in self._pinned.values())

    # ------------------------------------------------------------------ routing

    def route_for(
        self,
        mode: str,
        *,
        q_rows: int,
        pages: int,
        cache_row_stride: int = _INDEX_PAGE_BYTES,
        operands_aligned: bool = True,
        stable_ties: bool = False,
    ) -> tuple[str, str]:
        """Return ``(donor route, why)`` for one call, from host facts only.

        ``pages`` is the planned page-table width in 64-token pages and
        ``q_rows`` the call's query rows; live sequence lengths never enter, so
        a captured graph routes as it was captured and this costs no readback.
        The reason is the measured floor or donor gate that decided it.

        A decode route is gated on the larger of ``q_rows`` and the row capacity
        this instance already planned, because that is the number the donor's
        planner checks the fused gate against: a batch that once reached past
        the fused limit keeps its long decode on ``paged_tiled`` instead of
        leaving the plan it just built unloadable.
        """
        if mode not in _MODES:
            raise ValueError(f"unknown indexer mode {mode!r}")
        if stable_ties and mode not in ("grouped", "prefill"):
            raise ValueError("stable_ties=True requires grouped decode or prefill")
        routes = self._donor.routes
        width = int(pages) * INDEX_PAGE
        if mode == "grouped":
            return routes["paged_grouped"], "grouped mode consumes real request ids"
        if mode == "prefill":
            if not self._donor.supports_prefill_fused(
                num_heads=INDEX_NUM_HEADS,
                head_dim=INDEX_HEAD_DIM,
                page_size=INDEX_PAGE,
                topk=INDEX_TOPK,
                shared_page_table=True,
                k_cache_row_stride=int(cache_row_stride),
                k_cache_alignment=_OPERAND_ALIGNMENT if operands_aligned else 4,
                q_fp8_alignment=_OPERAND_ALIGNMENT if operands_aligned else 4,
            ):
                if stable_ties:
                    raise RuntimeError(
                        "stable_ties=True cannot use packed-contiguous prefill; "
                        "the donor rejected the fused FP8 ABI"
                    )
                return routes["packed_contiguous"], "donor rejects the fused ABI"
            if stable_ties:
                return (
                    routes["prefill_fused"],
                    "stable ties require the fused FP8 prefill route",
                )
            if q_rows < _PREFILL_FUSED_MIN_ROWS:
                return (
                    routes["packed_contiguous"],
                    f"{q_rows} query rows below the fused-prefill floor of "
                    f"{_PREFILL_FUSED_MIN_ROWS}",
                )
            if width < _PREFILL_FUSED_MIN_WIDTH:
                return (
                    routes["packed_contiguous"],
                    f"{width} planned tokens below the fused-prefill floor of "
                    f"{_PREFILL_FUSED_MIN_WIDTH}",
                )
            return routes["prefill_fused"], f"{q_rows}x{width} meets the fused floor"
        # The fused kernel's scratch is sized for the plan's row capacity, and
        # the donor checks its row gate against that rather than against the
        # call, so route on the same number the arena is about to be planned at.
        planned_rows = max(int(q_rows), self._planned_rows(routes["paged_fused"], 0))
        if not self._donor.fused_path(
            topk=INDEX_TOPK,
            num_rows=planned_rows,
            width=width,
            num_heads=INDEX_NUM_HEADS,
            compute_capability=self._capability,
        ):
            return (
                routes["paged_tiled"],
                f"{planned_rows} rows past the fused decode gate",
            )
        # ``paged_fused`` additionally requires the indexer heads to fit the
        # donor's head tiles; Nano's 4 fit one tile, so a donor that disagrees
        # is an error to surface rather than a reason to route elsewhere.
        return routes["paged_fused"], f"{q_rows} rows within the fused decode gate"

    def _planned_rows(self, route: str, bucket: int) -> int:
        """Rows the arena for ``route`` at ``bucket`` can hold: 0 if there is none."""
        arena = self._arenas.get((route, bucket))
        return 0 if arena is None else arena.q_rows

    # ---------------------------------------------------------------- workspace

    def _tile_bucket(self, route: str, pages: int) -> int:
        """Arena key part: the power-of-two chunk-width bucket, in tokens.

        A route that streams logits sizes them as rows x chunk, so one arena
        shared by a wide-table batch and a narrow-table one pays the product of
        the two separate maxima. Buckets on the width the call actually needs
        keep those apart at a handful of sizes rather than one per page count,
        and every route that never streams logits shares the zero bucket.
        """
        if route not in self._streamed:
            return 0
        tokens = max(_SUPERTILE_MIN_TOKENS, int(pages) * INDEX_PAGE)
        if tokens >= _SUPERTILE_TOKENS:
            return _SUPERTILE_TOKENS
        return 1 << (tokens - 1).bit_length()

    def _supertile_k(self, route: str, pages: int) -> int:
        """Chunk width to plan for: what this arena can show, clamped both ways.

        An explicit supertile disables the donor's clamp to the cache width, so
        the bound is computed here -- otherwise a 128-page table would still pay
        the 32768-token window, which is 4 bytes per query row per token of it.
        The donor helper is still what rounds to its own kernel granularity.
        """
        if route not in self._streamed:
            return _SUPERTILE_MIN_TOKENS
        return self._donor.prefill_k_rows(
            max_page_table_width=max(1, int(pages)),
            page_size=INDEX_PAGE,
            supertile_k=min(
                _SUPERTILE_TOKENS, max(_SUPERTILE_MIN_TOKENS, int(pages) * INDEX_PAGE)
            ),
        )

    # ----------------------------------------------------------------- lifetimes

    def _arena_for(
        self,
        route: str,
        mode: str,
        *,
        q_rows: int,
        pages: int,
        cache_row_stride: int,
        operands_aligned: bool,
        capturing: bool,
    ) -> _Arena:
        """The arena serving this route and width, replanned if the call outgrew it.

        One arena per ``(route, chunk-width bucket)``, replanned at most once per
        increase of its high-water extents, so walking a batch through every
        decode bucket leaves a fixed footprint rather than a workspace per shape.
        A capture may only rebind, so one that would need a new or bigger arena
        raises: the eager warmup on that shape is what creates the arena.
        """
        if self._share_eager_prefill and mode == "prefill" and not capturing:
            return self._shared_prefill_arena_for(
                route,
                q_rows=q_rows,
                pages=pages,
                cache_row_stride=cache_row_stride,
                operands_aligned=operands_aligned,
            )
        donor = self._donor
        bucket = self._tile_bucket(route, pages)
        key = (route, bucket)
        arena = self._arenas.get(key)
        if arena is not None and arena.q_rows >= q_rows and arena.pages >= pages:
            if capturing:
                self._pin(arena)
            return arena
        if capturing:
            raise RuntimeError(
                f"b12x indexer would plan {route} scratch for {q_rows} rows x "
                f"{pages} pages during CUDA graph capture; run the eager warmup "
                "on this shape first"
            )
        rows = max(int(q_rows), arena.q_rows if arena is not None else 0)
        width = max(int(pages), arena.pages if arena is not None else 0)
        grouped = mode == "grouped"
        prefill = mode == "prefill"
        alignment = _OPERAND_ALIGNMENT if operands_aligned else None
        plan = donor.plan_scratch(
            donor.caps(
                device=self._device,
                num_q_heads=INDEX_NUM_HEADS,
                max_q_rows=rows,
                max_page_table_width=width,
                topk=INDEX_TOPK,
                page_size=INDEX_PAGE,
                mode="prefill" if prefill else "decode",
                shared_page_table=prefill,
                route=route,
                # Only a grouped plan may carry request ids, and it has to say
                # so before the first bind can hand them over.
                has_request_ids=grouped,
                paged_tile_logits_k_rows=self._supertile_k(route, width),
                index_k_cache_row_stride=int(cache_row_stride),
                index_k_cache_alignment=alignment,
                q_fp8_alignment=alignment,
            )
        )
        if str(plan.layout.route) != route:
            raise RuntimeError(
                f"b12x planned indexer route {plan.layout.route!r} instead of "
                f"{route!r}"
            )
        # The spec carries the device the caps were planned for, which is this
        # indexer's; allocating from it keeps one source of truth.
        spec = plan.scratch_specs()[0]
        nbytes = int(spec.shape[0])
        storage = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        arena = _Arena(plan, storage, rows, width, nbytes)
        self._arenas[key] = arena
        name = route if bucket == 0 else f"{route}@{bucket}"
        self.routing[name] = {"q_rows": rows, "pages": width, "scratch_bytes": nbytes}
        logger.info(
            "b12x indexer allocated private %s for %d rows x %d pages (%d bytes)",
            name,
            rows,
            width,
            self._storage_bytes(storage),
        )
        return arena

    def _shared_prefill_arena_for(
        self,
        route: str,
        *,
        q_rows: int,
        pages: int,
        cache_row_stride: int,
        operands_aligned: bool,
    ) -> _Arena:
        """Return a bounded geometry-specific plan on this stream's workspace."""
        q_rows, pages = int(q_rows), int(pages)
        bucket = self._tile_bucket(route, pages)
        device = torch.device(self._device)
        stream = self._stream_for(device)
        base_key = (
            route,
            bucket,
            int(cache_row_stride),
            bool(operands_aligned),
            device,
            stream,
        )
        cache_key = base_key + (q_rows, pages)
        arena = self._shared_prefill_arenas.get(cache_key)
        if arena is None:
            for key, candidate in self._shared_prefill_arenas.items():
                if (
                    key[:-2] == base_key
                    and candidate.q_rows >= q_rows
                    and candidate.pages >= pages
                ):
                    arena = candidate
                    cache_key = key
                    break
        if arena is not None:
            self._shared_prefill_arenas[cache_key] = self._shared_prefill_arenas.pop(
                cache_key
            )
            name = route if bucket == 0 else f"{route}@{bucket}"
            self.routing[name] = {
                "q_rows": arena.q_rows,
                "pages": arena.pages,
                "scratch_bytes": arena.nbytes,
            }
            return arena

        donor = self._donor
        alignment = _OPERAND_ALIGNMENT if operands_aligned else None
        plan = donor.plan_scratch(
            donor.caps(
                device=self._device,
                num_q_heads=INDEX_NUM_HEADS,
                max_q_rows=q_rows,
                max_page_table_width=pages,
                topk=INDEX_TOPK,
                page_size=INDEX_PAGE,
                mode="prefill",
                shared_page_table=True,
                route=route,
                has_request_ids=False,
                paged_tile_logits_k_rows=self._supertile_k(route, pages),
                index_k_cache_row_stride=int(cache_row_stride),
                index_k_cache_alignment=alignment,
                q_fp8_alignment=alignment,
            )
        )
        if str(plan.layout.route) != route:
            raise RuntimeError(
                f"b12x planned indexer route {plan.layout.route!r} instead of "
                f"{route!r}"
            )
        spec = plan.scratch_specs()[0]
        nbytes = int(spec.shape[0]) * spec.dtype.itemsize
        old_capacity = None
        workspace_key = (device, stream)
        if spec.dtype is torch.uint8:
            if workspace_key in self._prefill_workspaces:
                old_capacity = self._storage_bytes(
                    self._prefill_workspaces[workspace_key]
                )
            backing = self._prefill_storage(device, nbytes, stream)
            storage = backing[:nbytes]
        else:
            # Preserve non-byte donor plans as private, stream-specific storage.
            backing = None
            storage = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        arena = _Arena(
            plan,
            storage,
            q_rows,
            pages,
            nbytes,
            backing=backing,
            stream=stream,
        )
        self._shared_prefill_arenas[cache_key] = arena
        # C16 bounds lightweight plans, not their shared backing allocation.
        while len(self._shared_prefill_arenas) > self._shared_prefill_plan_limit:
            oldest = next(iter(self._shared_prefill_arenas))
            old_arena = self._shared_prefill_arenas.pop(oldest)
            old_name = oldest[0] if oldest[1] == 0 else f"{oldest[0]}@{oldest[1]}"
            if self.routing.get(old_name) == {
                "q_rows": old_arena.q_rows,
                "pages": old_arena.pages,
                "scratch_bytes": old_arena.nbytes,
            }:
                del self.routing[old_name]
        name = route if bucket == 0 else f"{route}@{bucket}"
        self.routing[name] = {
            "q_rows": q_rows,
            "pages": pages,
            "scratch_bytes": nbytes,
        }
        if backing is not None:
            new_capacity = self._storage_bytes(backing)
            if old_capacity is None or new_capacity > old_capacity:
                workspace = list(self._prefill_workspaces).index(workspace_key) + 1
                if old_capacity is None:
                    logger.info(
                        "b12x indexer allocated prefill backing on %s workspace %d: "
                        "0 -> %d bytes",
                        device,
                        workspace,
                        new_capacity,
                    )
                else:
                    logger.info(
                        "b12x indexer grew prefill backing on %s workspace %d: "
                        "%d -> %d bytes (+%d bytes)",
                        device,
                        workspace,
                        old_capacity,
                        new_capacity,
                        new_capacity - old_capacity,
                    )
        else:
            logger.info(
                "b12x indexer allocated private prefill %s for %d rows x %d pages "
                "(%d bytes)",
                route,
                q_rows,
                pages,
                self._storage_bytes(storage),
            )
        logger.debug(
            "b12x indexer planned prefill %s for %d rows x %d pages (%.1f MiB)",
            name,
            q_rows,
            pages,
            nbytes / 2**20,
        )
        return arena

    @staticmethod
    def _stream_for(device: torch.device) -> Any:
        """The stable stream id owning a workspace; CPU stand-ins have none."""
        if device.type != "cuda" or not torch.cuda.is_available():
            return None
        # current_stream returns a new Python wrapper on every call.
        return torch.cuda.current_stream(device).cuda_stream

    def _prefill_storage(
        self, device: torch.device, nbytes: int, stream: Any
    ) -> torch.Tensor:
        """Return this stream's byte workspace, growing it without plan churn."""
        device = torch.device(device)
        nbytes = max(int(nbytes), 1)
        key = (device, stream)
        old = self._prefill_workspaces.get(key)
        if old is not None and self._storage_bytes(old) >= nbytes:
            return old
        storage = torch.empty((nbytes,), dtype=torch.uint8, device=device)
        self._prefill_workspaces[key] = storage
        if old is not None:
            for arena in self._shared_prefill_arenas.values():
                # Shared eager plans are never capture bindings, so all can move.
                if arena.backing is old and arena.stream == stream:
                    arena.backing = storage
                    arena.storage = storage[: arena.nbytes]
        return storage

    def _pin(self, arena: _Arena) -> None:
        """Hold the arena a capture is recording, once, for this indexer's life."""
        pointer = arena.storage.data_ptr()
        if pointer not in self._pinned:
            self._pinned[pointer] = (arena.storage, arena.nbytes)

    def _physical_output_for(
        self,
        *,
        requested: bool,
        mode: str,
        route: str,
        rows: int,
        pages: int,
        arena: _Arena,
        capturing: bool,
    ) -> bool:
        """Whether an opt-in may return physical slots without changing the fold."""
        if not requested or mode != "prefill" or capturing:
            return False
        planner = getattr(self._donor, "two_level_fold", None)
        if planner is None:
            return False
        routes = self._donor.routes
        if route == routes["prefill_fused"]:
            return True
        if route != routes["packed_contiguous"]:
            return False
        layout = getattr(arena.plan, "layout", None)
        supertile_tokens = getattr(layout, "supertile_tokens", None)
        if supertile_tokens is None:
            supertile_tokens = self._supertile_k(route, pages)
        fold = planner(
            q_rows=rows,
            topk=INDEX_TOPK,
            page_size=INDEX_PAGE,
            page_table_width=pages,
            supertile_pages=max(1, int(supertile_tokens) // INDEX_PAGE),
            output_physical_slots=False,
        )
        # Physical output makes the bundled paged entrypoint choose streaming
        # carry. Keep the original two-level fold logical when that is what the
        # logical call would have done.
        return not bool(fold.slices)

    # -------------------------------------------------------------------- select

    def select(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        packed: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        mode: str,
        request_ids: Optional[torch.Tensor] = None,
        prefer_physical_slots: bool = False,
        stable_ties: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, bool]:
        """Logical token positions of each query row's causal index top-k.

        Returns ``[R, 2048]`` int32 on this indexer's device, valid positions
        first and ``-1`` past ``min(lengths[r], 2048)`` -- the rule
        ``causal_topk`` applies, so a request shorter than the selection width
        keeps all of its causal tokens and pads the rest, and a row of length 0
        or a request id outside the table is all ``-1``. By default, positions
        are logical (token offsets into the request), so the caller maps them
        through ``req_to_token``; an opt-in physical result carries an explicit
        flag. The buffer is freshly allocated rather than a slice of reused
        scratch, so it survives the next layer's call.

        ``mode`` is ``"prefill"`` (``page_table`` is ``[1, N]``, the one request
        every row belongs to), ``"decode"`` (``[R, N]``, a request per row) or
        ``"grouped"`` (``[B, N]`` plus ``request_ids``, contiguous int32 ``[R]``
        indexing those ``B`` rows, out-of-range ids giving an all-``-1`` row).

        ``lengths`` are trusted, as the donor's binding path trusts them: they
        must not exceed ``page_table.shape[1] * 64``, and reading them back to
        find that out would cost the host synchronization this API avoids.
        No ``active_width`` cap is sent either, so no per-row candidate set gets
        clipped by a host-side guess about the batch's longest request.

        ``prefer_physical_slots=True`` always returns ``(indices, is_physical)``.
        Physical output is limited to eager, non-captured bundled prefill. A
        direct decode, grouped or captured call, an external/direct donor, or
        a packed call whose logical fold would use two-level folding returns
        logical indices with ``False``. Default calls return the logical
        indices tensor alone.
        """
        donor = self._donor
        if stable_ties and getattr(donor, "two_level_fold", None) is None:
            raise ValueError(
                "stable_ties=True requires the bundled donor; external donors "
                "keep their existing call contract"
            )
        table, rows = self._validate(
            q_fp8=q_fp8,
            weights=weights,
            packed=packed,
            page_table=page_table,
            lengths=lengths,
            mode=mode,
            request_ids=request_ids,
        )
        stride = int(packed.stride(0))
        aligned = (
            packed.data_ptr() % _OPERAND_ALIGNMENT == 0
            and q_fp8.data_ptr() % _OPERAND_ALIGNMENT == 0
        )
        # A capture-state query, not a donor probe: it is what decides whether
        # this call's arena has to be held against a later, bigger one.
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        route, _why = self.route_for(
            mode,
            q_rows=rows,
            pages=int(table.shape[1]),
            cache_row_stride=stride,
            operands_aligned=aligned,
            stable_ties=stable_ties,
        )
        if mode == "grouped":
            # Ask the donor rather than plan blind: a donor that cannot group
            # raises here, naming the caps it disagreed with, instead of failing
            # later inside a kernel launch.
            donor.grouped_eligible(
                route=route,
                mode="decode",
                shared_page_table=False,
                has_request_ids=True,
                num_heads=INDEX_NUM_HEADS,
                head_dim=INDEX_HEAD_DIM,
                page_size=INDEX_PAGE,
                topk=INDEX_TOPK,
                k_cache_row_stride=stride,
                k_cache_alignment=_OPERAND_ALIGNMENT if aligned else 4,
                q_fp8_alignment=_OPERAND_ALIGNMENT if aligned else 4,
            )
        arena = self._arena_for(
            route,
            mode,
            q_rows=rows,
            pages=int(table.shape[1]),
            cache_row_stride=stride,
            operands_aligned=aligned,
            capturing=capturing,
        )
        physical = False
        if prefer_physical_slots:
            physical = self._physical_output_for(
                requested=True,
                mode=mode,
                route=route,
                rows=rows,
                pages=int(table.shape[1]),
                arena=arena,
                capturing=capturing,
            )
        bind_kwargs = dict(
            scratch=arena.storage,
            real_page_table=table,
            cache_seqlens_int32=lengths,
            shared_page_table=mode == "prefill",
            expected_num_q_heads=INDEX_NUM_HEADS,
            request_ids=request_ids,
        )
        if physical:
            bind_kwargs["output_physical_slots"] = True
        binding = arena.plan.bind(**bind_kwargs)
        out = torch.empty((rows, INDEX_TOPK), dtype=torch.int32, device=self._device)
        stable = {"stable_ties": True} if stable_ties else {}
        result = donor.index_topk_fp8(
            q_fp8=q_fp8,
            weights=weights,
            index_k_cache=packed,
            binding=binding,
            topk=INDEX_TOPK,
            expected_num_q_heads=INDEX_NUM_HEADS,
            out_indices=out,
            **stable,
        )
        if prefer_physical_slots:
            return result, physical
        return result

    def _validate(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        packed: torch.Tensor,
        page_table: torch.Tensor,
        lengths: torch.Tensor,
        mode: str,
        request_ids: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, int]:
        """Check the call contract, returning the table to bind and its row count.

        Reads host metadata only. A violation is a caller bug, so it raises
        naming what it disliked rather than routing around it.
        """
        if mode not in _MODES:
            raise ValueError(f"unknown indexer mode {mode!r}")
        if q_fp8.shape[1:] != (INDEX_NUM_HEADS, INDEX_HEAD_DIM):
            raise ValueError(
                f"q_fp8 must be [R, {INDEX_NUM_HEADS}, {INDEX_HEAD_DIM}], got "
                f"{tuple(q_fp8.shape)}"
            )
        if q_fp8.dtype is not torch.float8_e4m3fn or not q_fp8.is_contiguous():
            raise ValueError(
                "q_fp8 must be contiguous torch.float8_e4m3fn, got "
                f"{q_fp8.dtype}{tuple(q_fp8.shape)}"
            )
        rows = int(q_fp8.shape[0])
        if weights.dtype is not torch.float32 or not weights.is_contiguous():
            raise ValueError(
                f"weights must be contiguous torch.float32, got {weights.dtype}"
                f"{tuple(weights.shape)}"
            )
        if tuple(weights.shape) != (rows, INDEX_NUM_HEADS):
            raise ValueError(
                f"weights must be [{rows}, {INDEX_NUM_HEADS}], got "
                f"{tuple(weights.shape)}"
            )
        if (
            packed.ndim != 2
            or packed.dtype is not torch.uint8
            or not packed.is_contiguous()
            or int(packed.shape[1]) != _INDEX_PAGE_BYTES
        ):
            raise ValueError(
                f"packed index cache must be contiguous [pages, {_INDEX_PAGE_BYTES}] "
                f"uint8, got {packed.dtype}{tuple(packed.shape)}"
            )
        if (
            page_table.dtype is not torch.int32
            or page_table.ndim != 2
            or page_table.stride(1) != 1
        ):
            raise ValueError(
                "page_table must be rank-2 torch.int32 with one contiguous run of "
                f"pages per row, got {page_table.dtype}{tuple(page_table.shape)} "
                f"stride {page_table.stride()}"
            )
        if lengths.dtype is not torch.int32 or not lengths.is_contiguous():
            raise ValueError(
                f"lengths must be contiguous torch.int32 [{rows}], got "
                f"{lengths.dtype}{tuple(lengths.shape)}"
            )
        if tuple(lengths.shape) != (rows,):
            raise ValueError(
                f"lengths must have one entry per query row, got "
                f"{tuple(lengths.shape)} for {rows} rows"
            )
        for name, tensor in (
            ("q_fp8", q_fp8),
            ("weights", weights),
            ("packed", packed),
            ("page_table", page_table),
            ("lengths", lengths),
        ):
            if tensor.device != self._device:
                raise ValueError(
                    f"{name} is on {tensor.device}, this indexer serves "
                    f"{self._device}"
                )
        if mode == "prefill" and request_ids is not None:
            raise ValueError("request_ids are only used in grouped mode")
        if mode == "grouped":
            if request_ids is None:
                raise ValueError("grouped mode needs the request id of each row")
            if request_ids.dtype is not torch.int32 or not request_ids.is_contiguous():
                raise ValueError(
                    f"request_ids must be contiguous torch.int32, got "
                    f"{request_ids.dtype}{tuple(request_ids.shape)}"
                )
            if tuple(request_ids.shape) != (rows,):
                raise ValueError(
                    f"request_ids must be [{rows}], got {tuple(request_ids.shape)}"
                )
            if request_ids.device != self._device:
                raise ValueError(
                    f"request_ids is on {request_ids.device}, this indexer serves "
                    f"{self._device}"
                )
            table = page_table
        elif request_ids is not None:
            raise ValueError("request_ids are only used in grouped mode")
        elif mode == "prefill":
            if int(page_table.shape[0]) != 1:
                raise ValueError(
                    "a prefill page table covers one request, got shape "
                    f"{tuple(page_table.shape)}"
                )
            # The donor's shared-table path wants the single row *seen* R times,
            # which is what an expand is: stride 0 on the row axis, with no copy
            # of a megabyte-wide table per layer to get it.
            table = page_table.expand(rows, int(page_table.shape[1]))
        elif not page_table.is_contiguous():
            # Both unshared routes validate the table as a plain contiguous
            # i32 matrix, so a strided view is rejected here rather than by the
            # kernel that would read it.
            raise ValueError("a per-request page_table must be contiguous")
        else:
            if int(page_table.shape[0]) != rows:
                raise ValueError(
                    f"page_table rows {int(page_table.shape[0])} do not match "
                    f"{rows} query rows"
                )
            table = page_table
        return table, rows
