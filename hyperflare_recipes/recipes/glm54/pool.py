# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-rank GLM-5.4 continuation rows, paged full-MLA/indexer banks, and cycle-1 SWA pools."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ignition.components.state import StateStorage
from ignition.preparation.persistent import persistent_zeros

from .contract import mla_history_regions
from .indexer import IndexState
from .model import Glm54Config, Glm54TextConfig, is_full_indexer_layer
from .state import (
    DEFAULT_PAGE_TOKENS,
    INDEX_RECORD_BYTES,
    LATENT_RECORD_BYTES,
    LOOP_SWA_WINDOW,
    MROPE_DELTA_REGION,
    PAGE_RECORDS,
    DecoderState,
    LoopMLAState,
    MLAState,
    _resolve_text_config,
    continuation_layout,
    resolve_page_geometry,
)


def page_bytes(
    config: Glm54Config | Glm54TextConfig | None = None,
    *,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    mtp: bool = False,
    paged_swa: bool = False,
    context_ranks: int = 1,
) -> int:
    """Return per-rank KV-page byte footprint of one logical ``page_tokens`` page."""
    text = _resolve_text_config(config)
    blocks_per_page, _, _ = resolve_page_geometry(
        page_tokens,
        loop_swa_window=text.loop_swa_window,
        context_ranks=context_ranks,
    )
    latent_planes = text.num_hidden_layers
    if paged_swa:
        latent_planes += text.loop_layers
    index_planes = len(text.full_indexer_layers)
    if mtp:
        latent_planes += 1
        index_planes += 1
    latent_page = blocks_per_page * PAGE_RECORDS * LATENT_RECORD_BYTES
    index_page = blocks_per_page * PAGE_RECORDS * INDEX_RECORD_BYTES
    return latent_planes * latent_page + index_planes * index_page


def swa_slot_bytes(
    config: Glm54Config | Glm54TextConfig | None = None,
    *,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    context_ranks: int = 1,
) -> int:
    """Return fixed per-slot byte footprint of the 28 cycle-1 SWA=128 ring banks."""
    text = _resolve_text_config(config)
    _, _, swa_blocks_per_slot = resolve_page_geometry(
        page_tokens,
        loop_swa_window=text.loop_swa_window,
        context_ranks=context_ranks,
    )
    return text.loop_layers * swa_blocks_per_slot * PAGE_RECORDS * LATENT_RECORD_BYTES


@dataclass(frozen=True)
class ContinuationPool(StateStorage):
    """Per-rank continuation rows paired with full-MLA, cycle-1 SWA, full-indexer, and MTP caches.

    Allocates:
      - 78 full-context MLA ``(pages * blocks_per_page, 64, 656)`` uint8 banks.
      - 28 cycle-1 ``SWA=128`` ``(swa_pages * blocks_per_page, 64, 656)`` uint8
        banks for physical loop layers 26..53.
      - 21 full-indexer ``(pages * blocks_per_page, 64, 132)`` uint8 banks for
        the full-indexer layers only (pinned on device under ``KV_PAGES``).
      - Optional MTP layer-78 latent ``(pages * blocks_per_page, 64, 656)`` and
        index ``(pages * blocks_per_page, 64, 132)`` banks when ``mtp=True``.
    """

    decoder: DecoderState
    consumed_tokens: torch.Tensor
    last_hidden: torch.Tensor
    mrope_delta: torch.Tensor
    page_tokens: int
    blocks_per_page: int
    paged_swa: bool
    swa_pages_per_slot: int
    draft: MLAState | None = None
    reserved_backing: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config: Glm54Config | Glm54TextConfig | None,
        slots: int,
        pages: int,
        device,
        *,
        page_tokens: int = DEFAULT_PAGE_TOKENS,
        mtp: bool = False,
        swa_pages: int | None = None,
        paged_swa: bool = False,
        storage=None,
        maximum_pages: int | None = None,
        maximum_rows: int | None = None,
        backed_slots: int | None = None,
        context_ranks: int = 1,
        virtual=None,
    ) -> ContinuationPool:
        """Allocate continuation rows and all GLM-5.4 KV/index/SWA cache banks.

        ``storage`` places continuation rows, ``KV_PAGES`` planes, and fixed SWA
        ring banks into a Helios core storage arena. ``virtual`` places only
        ``KV_PAGES`` planes into an in-process virtual storage arena.
        """
        text = _resolve_text_config(config)
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 continuation pool requires positive page capacity, got {pages!r}")
        blocks_per_page, swa_pages_per_slot, _ = resolve_page_geometry(
            page_tokens,
            loop_swa_window=text.loop_swa_window,
            context_ranks=context_ranks,
        )
        if paged_swa:
            resolved_swa_pages = pages if swa_pages is None else swa_pages
            if resolved_swa_pages != pages:
                raise ValueError("paged SWA requires swa_pages to match full-bank pages")
            ring_capacity = 0
        else:
            resolved_swa_pages = slots * swa_pages_per_slot if swa_pages is None else swa_pages
            if type(resolved_swa_pages) is not int or resolved_swa_pages <= 0:
                raise ValueError(f"GLM-5.4 SWA bank requires positive swa_pages, got {resolved_swa_pages!r}")
            ring_capacity = text.loop_swa_window

        core_storage = storage
        layout = continuation_layout(
            text,
            page_tokens=page_tokens,
            mtp=mtp,
            paged_swa=paged_swa,
            context_ranks=context_ranks,
        )
        state_storage = StateStorage.allocate(
            layout,
            slots,
            device,
            storage=core_storage,
            maximum_slots=maximum_rows,
            backed_slots=backed_slots,
        )
        reserved_backing = state_storage.backing
        if core_storage is not None:
            from ignition.preparation.storage_views import tensor_from_pointer as _tensor_from_pointer

            region = next(
                r for r in core_storage.dynamic_regions if r.address == state_storage.backing.data_ptr()
            )
            reserved_backing = _tensor_from_pointer(
                region.address,
                shape=(region.maximum, layout.row_bytes),
                dtype=torch.uint8,
                device=state_storage.backing.device,
                nbytes=region.maximum * layout.row_bytes,
            )

        page_storage = core_storage if core_storage is not None else virtual
        maximum = pages if page_storage is None else maximum_pages
        if type(maximum) is not int or maximum < pages:
            raise ValueError("GLM-5.4 virtual page capacity must cover prepared pages on every rank")

        def page_tensor(name: str, shape: tuple[int, ...], *, pin_in_device: bool = False) -> torch.Tensor:
            if page_storage is None:
                return torch.zeros((pages, *shape), dtype=torch.uint8, device=device)
            return page_storage.device_allocate(
                name,
                (maximum, *shape),
                torch.uint8,
                group="KV_PAGES",
                maximum=maximum,
                units=pages,
                pin_in_device=pin_in_device,
            )

        def swa_tensor(shape: tuple[int, ...]) -> torch.Tensor:
            if core_storage is not None:
                return persistent_zeros((resolved_swa_pages, *shape), dtype=torch.uint8, device=device)
            return torch.zeros((resolved_swa_pages, *shape), dtype=torch.uint8, device=device)

        latent_page_shape = (blocks_per_page, PAGE_RECORDS, LATENT_RECORD_BYTES)
        index_page_shape = (blocks_per_page, PAGE_RECORDS, INDEX_RECORD_BYTES)
        layers: list[MLAState] = []
        for index in range(text.num_hidden_layers):
            cache = page_tensor(f"kv-{index}-latent", latent_page_shape).view(-1, PAGE_RECORDS, LATENT_RECORD_BYTES)
            idx_state = (
                IndexState(
                    page_tensor(f"kv-{index}-index", index_page_shape, pin_in_device=True).view(
                        -1, PAGE_RECORDS, INDEX_RECORD_BYTES
                    )
                )
                if is_full_indexer_layer(text, index)
                else None
            )
            loop_state = None
            if text.loop_start_layer <= index < text.loop_end_layer:
                loop_raw = (
                    page_tensor(f"kv-{index}-loop1-latent", latent_page_shape)
                    if paged_swa
                    else swa_tensor(latent_page_shape)
                )
                loop_state = LoopMLAState(
                    cache=loop_raw.view(-1, PAGE_RECORDS, LATENT_RECORD_BYTES),
                    window_tokens=text.loop_swa_window,
                    pages_per_slot=swa_pages_per_slot,
                    ring_capacity=ring_capacity,
                )
            peers = (
                torch.full((context_ranks,), cache.data_ptr(), dtype=torch.int64, device=device)
                if context_ranks > 1
                else None
            )
            layers.append(MLAState(cache=cache, index=idx_state, loop=loop_state, peers=peers))

        draft = None
        if mtp:
            draft = MLAState(
                cache=page_tensor("kv-draft-latent", latent_page_shape).view(
                    -1, PAGE_RECORDS, LATENT_RECORD_BYTES
                ),
                index=IndexState(
                    page_tensor("kv-draft-index", index_page_shape, pin_in_device=True).view(
                        -1, PAGE_RECORDS, INDEX_RECORD_BYTES
                    )
                ),
                loop=None,
                peers=None,
            )

        state_storage.memory_capacity[1] = pages
        decoder = DecoderState(
            layers=tuple(layers),
            loop_start=text.loop_start_layer,
            loop_end=text.loop_end_layer,
        )
        return cls(
            backing=state_storage.backing,
            layout=state_storage.layout,
            memory_capacity=state_storage.memory_capacity,
            decoder=decoder,
            consumed_tokens=state_storage.region("consumed_tokens"),
            last_hidden=state_storage.region("last_hidden"),
            mrope_delta=state_storage.region(MROPE_DELTA_REGION),
            page_tokens=page_tokens,
            blocks_per_page=blocks_per_page,
            paged_swa=bool(paged_swa),
            swa_pages_per_slot=swa_pages_per_slot,
            draft=draft,
            reserved_backing=reserved_backing,
        )

    def reserved_region(self, name: str) -> torch.Tensor:
        """Expose a continuation region across the full reserved ``STATE_ROWS`` address range."""
        region = self.layout.region(name)
        backing = self.backing if self.reserved_backing is None else self.reserved_backing
        return (
            backing[:, region.offset : region.offset + region.nbytes]
            .view(region.dtype)
            .view(backing.shape[0], *region.shape)
        )

    def layer(self, index: int) -> MLAState:
        return self.decoder.layers[index]

    def loop_layer(self, index: int) -> LoopMLAState:
        state = self.decoder.layers[index].loop
        if state is None:
            raise ValueError(f"GLM-5.4 layer {index} is outside the cycle-1 SWA loop range")
        return state

    def share_pages(self, storage, group) -> None:
        """Bind peer full-context MLA cache addresses after dynamic prefix allocation."""
        regions = {region.address: region for region in storage.dynamic_regions}
        addresses = storage.peer_storage.share_regions(
            group, [regions[layer.cache.data_ptr()] for layer in self.decoder.layers]
        )
        for layer, pointers in zip(self.decoder.layers, addresses, strict=True):
            layer.peers.copy_(torch.tensor(pointers, dtype=torch.int64, device=self.backing.device))

    def replace_pages(
        self,
        pages: int,
        *,
        swa_pages: int | None = None,
        metadata_mode=None,
        ranks: int = 1,
        share=None,
    ):
        """Replace physical KV/index (and optional SWA) page allocations in place.

        Holders of ``MLAState``, ``LoopMLAState``, and ``IndexState`` observe the
        updated tensors immediately; operators that bound prior caches must call
        ``rebind_cache`` / ``rebind_pages`` before CUDA graph capture.
        """
        if type(pages) is not int or pages <= 0:
            raise ValueError(f"GLM-5.4 continuation pool requires positive page capacity, got {pages!r}")
        if swa_pages is not None and (type(swa_pages) is not int or swa_pages <= 0):
            raise ValueError(f"GLM-5.4 swa_pages must be a positive integer, got {swa_pages!r}")
        if self.paged_swa and swa_pages is not None and swa_pages != pages:
            raise ValueError("paged SWA requires swa_pages to match full-bank pages")
        device = self.backing.device
        blocks_per_page = self.blocks_per_page

        def empty(shape: tuple[int, ...], dtype: torch.dtype = torch.uint8) -> torch.Tensor:
            if metadata_mode is not None:
                from ignition.preparation.deferred import deferred_tensor

                return deferred_tensor(shape, dtype=dtype, device=device, mode=metadata_mode)
            return torch.zeros(shape, dtype=dtype, device=device)

        shared = []
        full_blocks = pages * blocks_per_page
        target_swa_pages = pages if self.paged_swa else swa_pages
        for state in (*self.decoder.layers, *((self.draft,) if self.draft is not None else ())):
            object.__setattr__(state, "cache", None)
            if state.index is not None:
                object.__setattr__(state.index, "cache", None)
            if state.loop is not None and target_swa_pages is not None:
                object.__setattr__(state.loop, "cache", None)

            latent_shape = (full_blocks, PAGE_RECORDS, LATENT_RECORD_BYTES)
            peers = None
            if ranks > 1 and state is not self.draft and metadata_mode is None and share is not None:
                pool = share(full_blocks * PAGE_RECORDS * LATENT_RECORD_BYTES)
                shared.append(pool)
                cache, peers = pool.tensor.view(latent_shape), pool.addresses
            else:
                cache = empty(latent_shape)
                if ranks > 1 and state is not self.draft:
                    peers = empty((ranks,), torch.int64)
                    if metadata_mode is None:
                        peers.fill_(cache.data_ptr())
            object.__setattr__(state, "cache", cache)
            object.__setattr__(state, "peers", peers)
            if state.index is not None:
                object.__setattr__(
                    state.index,
                    "cache",
                    empty((full_blocks, PAGE_RECORDS, INDEX_RECORD_BYTES)),
                )
            if state.loop is not None and target_swa_pages is not None:
                object.__setattr__(
                    state.loop,
                    "cache",
                    empty((target_swa_pages * blocks_per_page, PAGE_RECORDS, LATENT_RECORD_BYTES)),
                )
        if metadata_mode is None:
            self.memory_capacity[1] = pages
        return shared

    def clear_for_preparation(self) -> None:
        """Zero backed continuation rows and active KV/index/SWA cache pages."""
        backed_rows = int(self.memory_capacity[0].item())
        self.backing[:backed_rows].zero_()
        active_blocks = int(self.memory_capacity[1].item()) * self.blocks_per_page
        for layer in (*self.decoder.layers, *((self.draft,) if self.draft is not None else ())):
            layer.cache[:active_blocks].zero_()
            if layer.index is not None:
                layer.index.cache[:active_blocks].zero_()
            if layer.loop is not None:
                if self.paged_swa:
                    layer.loop.cache[:active_blocks].zero_()
                else:
                    layer.loop.cache.zero_()

    def partial_pages(self):
        """Pair each paged continuation region with its live ``[pages, page_bytes]`` uint8 plane."""
        pages = self.decoder.layers[0].cache.shape[0] // self.blocks_per_page
        for index, layer in enumerate(self.decoder.layers):
            yield f"layer{index}.latent_page", layer.cache.view(pages, -1)
            if layer.index is not None:
                yield f"layer{index}.index_page", layer.index.cache.view(pages, -1)
            if self.paged_swa and layer.loop is not None:
                yield f"layer{index}.loop1.latent_page", layer.loop.cache.view(pages, -1)

    def draft_pages(self):
        """Pair each MTP draft continuation region with its live ``[pages, page_bytes]`` uint8 plane."""
        if self.draft is not None:
            pages = self.draft.cache.shape[0] // self.blocks_per_page
            yield "draft.latent_page", self.draft.cache.view(pages, -1)
            if self.draft.index is not None:
                yield "draft.index_page", self.draft.index.cache.view(pages, -1)

    def history_regions(
        self,
        buffers: dict[str, torch.Tensor],
        *,
        replicated: bool,
        context_ranks: int = 1,
    ) -> list[dict]:
        """Register full-MLA, cycle-1 SWA, full-indexer, and MTP history regions via ``contract.py``."""
        return mla_history_regions(
            buffers,
            self.decoder.layers,
            page_tokens=self.page_tokens,
            replicated=replicated,
            mtp_layer=self.draft,
            loop_start=self.decoder.loop_start,
            loop_swa_window=LOOP_SWA_WINDOW,
            paged_swa=self.paged_swa,
            context_ranks=context_ranks,
        )


__all__ = [
    "ContinuationPool",
    "DecoderState",
    "IndexState",
    "LoopMLAState",
    "MLAState",
    "continuation_layout",
    "page_bytes",
    "swa_slot_bytes",
]
