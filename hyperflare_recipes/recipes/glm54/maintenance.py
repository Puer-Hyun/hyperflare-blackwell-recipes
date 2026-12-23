# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 continuation maintenance, cycle-1 SWA ring transfers, and request resets."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.maintenance import PreparedMaintenance as StateMaintenance
from ignition.components.sampling import DeviceRequestState, _check_tensor, _compile
from ignition.components.state import scatter_rows
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.preparation.persistent import persistent_empty

from .contract import LATENT_RECORD_BYTES, PAGE_RECORDS
from .pool import ContinuationPool
from .state import MROPE_DELTA_REGION

_RING_BLOCK = 1024


def _pointer_table(values: list[tuple[int, int]], device: torch.device) -> torch.Tensor:
    table = persistent_empty((len(values), 2), torch.int64, device)
    return table.copy_(torch.tensor(values, dtype=torch.int64, device="cpu"))


@triton.jit
def _validate_swa_rings(
    Sources,
    Destinations,
    Operations,
    Count,
    Errors,
    RequestSlots,
    StateRows,
    swa_slots,
    LIVE: tl.constexpr = 4,
):
    row = tl.program_id(0)
    count = tl.load(Count)
    error = tl.load(Errors + row)
    active = (row < count) & (error == 0)
    slot = tl.load(RequestSlots + row)
    valid_slot = (slot >= 0) & (slot < LIVE)
    state = tl.load(StateRows + slot * 8, valid_slot, other=0)
    source = tl.load(Sources + row)
    destination = tl.load(Destinations + row)
    operation = tl.load(Operations + row)
    snapshot = (operation == 0) & (source == state)
    swa_slot = tl.where(snapshot, source, destination)
    bad_swa = active & ((swa_slot <= 0) | (swa_slot >= swa_slots))
    tl.store(Errors + row, tl.where(bad_swa, 2, error))


@triton.jit
def _transfer_swa_rings(
    Pointers,
    Backing,
    Sources,
    Destinations,
    Operations,
    Count,
    Errors,
    RequestSlots,
    StateRows,
    ROW_BYTES: tl.constexpr,
    RING_BYTES: tl.constexpr,
    BLOCK: tl.constexpr,
    LIVE: tl.constexpr = 4,
):
    row = tl.program_id(0)
    region = tl.program_id(1)
    tile = tl.program_id(2).to(tl.int64)
    active = (row < tl.load(Count)) & (tl.load(Errors + row) == 0)
    if not active:
        return
    operation = tl.load(Operations + row)
    source = tl.load(Sources + row).to(tl.int64)
    destination = tl.load(Destinations + row).to(tl.int64)
    slot = tl.load(RequestSlots + row)
    state = tl.load(StateRows + slot * 8, (slot >= 0) & (slot < LIVE), other=0).to(tl.int64)
    reset = operation == 1
    snapshot = (operation == 0) & (source == state)
    swa_slot = tl.where(snapshot, source, destination)
    saved_slot = tl.where(snapshot, destination, source)
    cache = tl.load(Pointers + region * 2).to(tl.pointer_type(tl.uint8))
    offset = tl.load(Pointers + region * 2 + 1).to(tl.int64)
    index = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = index < RING_BYTES
    external = cache + swa_slot * RING_BYTES + index
    if reset:
        tl.store(external, tl.zeros((BLOCK,), dtype=tl.uint8), mask)
    else:
        saved = Backing + saved_slot * ROW_BYTES + offset + index
        if snapshot:
            value = tl.load(external, mask, other=0)
            tl.store(saved, value, mask)
        else:
            value = tl.load(saved, mask, other=0)
            tl.store(external, value, mask)


@triton.jit
def _clear_request_state_kernel(
    PoolConsumed,
    MropeDelta,
    ReqConsumed,
    StateSlots,
    ReqSlots,
    Active,
    MemoryCapacity,
    PCS: tl.constexpr,
    MDS: tl.constexpr,
    RCS: tl.constexpr,
    REQ_CAP: tl.constexpr,
    HAS_REQUESTS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    is_active = tl.load(Active + row) != 0
    state_slot = tl.load(StateSlots + row).to(tl.int64)
    state_limit = tl.load(MemoryCapacity).to(tl.int64)
    valid_state = is_active & (state_slot > 0) & (state_slot < state_limit)
    zero = tl.full((), 0, tl.int64)
    tl.store(PoolConsumed + state_slot * PCS, zero, valid_state)
    tl.store(MropeDelta + state_slot * MDS, zero, valid_state)
    if HAS_REQUESTS:
        req_slot = tl.load(ReqSlots + row).to(tl.int64)
        valid_req = is_active & (req_slot >= 0) & (req_slot < REQ_CAP)
        tl.store(ReqConsumed + req_slot * RCS, zero, valid_req)


@triton.jit
def _zero_swa_ring_slot_kernel(
    Cache,
    StateSlots,
    Active,
    RING_BYTES: tl.constexpr,
    SWA_SLOTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    state_slot = tl.load(StateSlots + row).to(tl.int64)
    active = (tl.load(Active + row) != 0) & (state_slot > 0) & (state_slot < SWA_SLOTS)
    index = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = active & (index < RING_BYTES)
    tl.store(Cache + state_slot * RING_BYTES + index, tl.zeros((BLOCK,), dtype=tl.uint8), mask)


def clear_request_state(
    pool: ContinuationPool,
    state_slots: torch.Tensor,
    active: torch.Tensor,
    *,
    requests: DeviceRequestState | None = None,
    request_slots: torch.Tensor | None = None,
    clear_last_hidden: bool = False,
    clear_swa_rings: bool = False,
) -> None:
    """Reset ``consumed_tokens`` and ``mrope_delta`` for active requests without touching inactive rows.

    Preserves reserved null slot 0 and honors ``pool.memory_capacity[0]`` for
    dynamically grown continuation storage. When ``requests`` and
    ``request_slots`` are supplied, also resets ``requests.consumed_tokens`` for
    active in-bounds request slots. Optionally clears ``last_hidden`` and
    ring-mode ``LoopMLAState.cache`` slots.
    """
    if (requests is None) != (request_slots is None):
        raise ValueError("clear_request_state requires both requests and request_slots when resetting request state")
    if state_slots.ndim != 1 or active.shape != state_slots.shape:
        raise ValueError("clear_request_state requires matching 1D state_slots and active tensors")
    rows = int(state_slots.numel())
    if rows == 0:
        return
    device = pool.backing.device
    if state_slots.device != device or active.device != device:
        raise ValueError("clear_request_state operands must reside on the pool device")
    if requests is not None:
        assert request_slots is not None
        if request_slots.shape != state_slots.shape or request_slots.device != device:
            raise ValueError("request_slots must match state_slots shape and pool device")
        if requests.consumed_tokens.device != device:
            raise ValueError("requests must reside on the pool device")

    state_i64 = state_slots.to(torch.int64).contiguous()
    active_i32 = active.to(torch.int32).contiguous()
    pool_consumed = pool.reserved_region("consumed_tokens")
    mrope_delta = pool.reserved_region(MROPE_DELTA_REGION)

    if pool.backing.is_cuda:
        has_requests = requests is not None
        req_consumed = requests.consumed_tokens if has_requests else pool_consumed.view(-1)
        req_slots_i64 = (
            request_slots.to(torch.int64).contiguous() if has_requests else state_i64
        )
        req_cap = requests.capacity if has_requests else 0
        torch.library.wrap_triton(_clear_request_state_kernel)[(rows,)](
            pool_consumed,
            mrope_delta,
            req_consumed,
            state_i64,
            req_slots_i64,
            active_i32,
            pool.memory_capacity,
            pool_consumed.stride(0),
            mrope_delta.stride(0),
            req_consumed.stride(0),
            req_cap,
            has_requests,
        )
    else:
        limit = int(pool.memory_capacity[0].item())
        active_bool = active_i32 != 0
        valid_state = active_bool & (state_i64 > 0) & (state_i64 < limit)
        if valid_state.any():
            selected = state_i64[valid_state]
            pool_consumed[selected] = 0
            mrope_delta[selected] = 0
        if requests is not None:
            assert request_slots is not None
            req_i64 = request_slots.to(torch.int64)
            valid_req = active_bool & (req_i64 >= 0) & (req_i64 < requests.capacity)
            if valid_req.any():
                requests.consumed_tokens[req_i64[valid_req]] = 0

    if clear_last_hidden:
        last_hidden = pool.reserved_region("last_hidden")
        zeros = torch.zeros((rows, last_hidden.shape[1]), dtype=last_hidden.dtype, device=device)
        scatter_rows(
            zeros,
            state_i64,
            last_hidden,
            active_i32,
            memory_capacity=pool.memory_capacity,
        )

    if clear_swa_rings and not pool.paged_swa:
        loop_layers = pool.decoder.loop_layers
        if loop_layers:
            for layer_idx, loop_state in sorted(loop_layers.items()):
                region = pool.layout.region(f"layer{layer_idx}.loop1.latent")
                ring_bytes = region.nbytes
                swa_slots = loop_state.cache.numel() // ring_bytes
                flat = loop_state.cache.view(swa_slots, ring_bytes)
                if flat.is_cuda:
                    tiles = triton.cdiv(ring_bytes, _RING_BLOCK)
                    torch.library.wrap_triton(_zero_swa_ring_slot_kernel)[(rows, tiles)](
                        flat,
                        state_i64,
                        active_i32,
                        ring_bytes,
                        swa_slots,
                        _RING_BLOCK,
                    )
                else:
                    valid_swa = (active_i32 != 0) & (state_i64 > 0) & (state_i64 < swa_slots)
                    if valid_swa.any():
                        flat[state_i64[valid_swa]] = 0


class PreparedSwaRingTransfer:
    """Validate and transfer cycle-1 SWA=128 ring caches between ``LoopMLAState.cache`` and ``state_pool``.

    Active only when ``pool.paged_swa`` is False. Copies all loop layers'
    complete ring windows on every valid snapshot or restore regardless of
    logical page alignment, and zeroes the target live ring on init/reset.
    Nonzero command errors suppress every write.
    """

    def __init__(
        self,
        pool: ContinuationPool,
        commands: StateCommands,
        *,
        state_rows: torch.Tensor,
    ):
        if pool.paged_swa:
            raise ValueError("PreparedSwaRingTransfer applies only to ring-mode SWA pools (paged_swa=False)")
        device = pool.backing.device
        self.capacity = commands.source_slots.numel()
        if device.type != "cuda" or pool.backing.shape[0] < self.capacity + 2:
            raise ValueError("SWA ring transfers require CUDA null/live/snapshot storage")
        for name in commands.__dataclass_fields__:
            dtype = torch.int32 if name in ("operation", "num_ops", "errors") else torch.int64
            _check_tensor(
                getattr(commands, name),
                (1,) if name == "num_ops" else (self.capacity,),
                dtype,
                device,
                name,
            )
        _check_tensor(state_rows, (self.capacity, 8), torch.int64, device, "request_state_rows")

        loop_items = sorted(pool.decoder.loop_layers.items())
        if not loop_items:
            raise ValueError("SWA ring transfers require at least one loop layer in pool.decoder")

        pointer_entries: list[tuple[int, int]] = []
        ring_bytes: int | None = None
        swa_slots: int | None = None
        layer_indices: list[int] = []
        for layer_idx, loop_state in loop_items:
            region_name = f"layer{layer_idx}.loop1.latent"
            region = pool.layout.region(region_name)
            cache = loop_state.cache
            if (
                region.dtype != torch.uint8
                or region.nbytes <= 0
                or cache.ndim != 3
                or tuple(cache.shape[1:]) != (PAGE_RECORDS, LATENT_RECORD_BYTES)
            ):
                raise ValueError(f"{region_name} must be a uint8 ({PAGE_RECORDS}, {LATENT_RECORD_BYTES}) ring bank")
            _check_tensor(cache, cache.shape, torch.uint8, device, region_name)
            if cache.numel() % region.nbytes != 0:
                raise ValueError(f"{region_name} cache byte size is not a multiple of ring size {region.nbytes}")
            slots_for_layer = cache.numel() // region.nbytes
            if slots_for_layer < 2:
                raise ValueError(f"{region_name} requires at least two ring slots, got {slots_for_layer}")
            if ring_bytes is None:
                ring_bytes = region.nbytes
                swa_slots = slots_for_layer
            elif ring_bytes != region.nbytes or swa_slots != slots_for_layer:
                raise ValueError("all cycle-1 loop SWA layers must share identical ring size and slot capacity")
            pointer_entries.append((cache.data_ptr(), region.offset))
            layer_indices.append(layer_idx)

        assert ring_bytes is not None and swa_slots is not None
        self.pool = pool
        self.commands = commands
        self.state_rows = state_rows
        self.layer_indices = tuple(layer_indices)
        self.ring_bytes = ring_bytes
        self.swa_slots = swa_slots
        self.pointers = _pointer_table(pointer_entries, device)
        c = commands
        self._validate_args = (
            c.source_slots,
            c.destination_slots,
            c.operation,
            c.num_ops,
            c.errors,
            c.request_slots,
            state_rows,
            swa_slots,
            self.capacity,
        )
        self._transfer_args = (
            self.pointers,
            pool.backing,
            c.source_slots,
            c.destination_slots,
            c.operation,
            c.num_ops,
            c.errors,
            c.request_slots,
            state_rows,
            pool.layout.row_bytes,
            ring_bytes,
            _RING_BLOCK,
            self.capacity,
        )
        self._validate = None
        self._transfer = None

    def prepare(self) -> None:
        if self.commands.num_ops.item() != 0:
            raise ValueError("SWA ring transfer preparation requires zero live commands")
        self._validate = _compile(_validate_swa_rings, self._validate_args, (self.capacity, 1, 1))
        tiles = triton.cdiv(self.ring_bytes, _RING_BLOCK)
        self._transfer = _compile(
            _transfer_swa_rings,
            self._transfer_args,
            (self.capacity, len(self.layer_indices), tiles),
        )

    def validate(self) -> None:
        if self._validate is None:
            raise RuntimeError("SWA ring transfer prepare() must complete before capture")
        self._validate()

    def apply(self) -> None:
        if self._transfer is None:
            raise RuntimeError("SWA ring transfer prepare() must complete before capture")
        self._transfer()


class PreparedGlm54StateTransfer:
    """Compose partial-page continuation transfers with cycle-1 SWA ring transfers."""

    def __init__(
        self,
        pool: ContinuationPool,
        commands: StateCommands,
        tables: torch.Tensor,
        *,
        state_rows: torch.Tensor,
        requests: DeviceRequestState,
        page_tokens: int | None = None,
        draft_tables: torch.Tensor | None = None,
    ):
        resolved_page_tokens = pool.page_tokens if page_tokens is None else page_tokens
        if resolved_page_tokens != pool.page_tokens:
            raise ValueError(
                f"GLM-5.4 state transfer page_tokens ({resolved_page_tokens}) disagrees with pool ({pool.page_tokens})"
            )
        excluded_regions = tuple(
            region.name
            for region in pool.layout.regions
            if draft_tables is None and region.name.startswith("draft.")
        )
        self.pool = pool
        self.commands = commands
        self.state_rows = state_rows
        self.paged = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=pool.partial_pages(),
            page_tokens=resolved_page_tokens,
            state_rows=state_rows,
            requests=requests,
            trailing_pages=() if draft_tables is None else pool.draft_pages(),
            trailing_tables=draft_tables,
            excluded_regions=excluded_regions,
        )
        self.swa_rings = (
            PreparedSwaRingTransfer(pool, commands, state_rows=state_rows)
            if (not pool.paged_swa and pool.decoder.loop_layers)
            else None
        )

    def prepare(self) -> None:
        self.paged.prepare()
        if self.swa_rings is not None:
            self.swa_rings.prepare()

    def validate(self) -> None:
        self.paged.validate()
        if self.swa_rings is not None:
            self.swa_rings.validate()

    def apply(self) -> None:
        self.paged.apply()
        if self.swa_rings is not None:
            self.swa_rings.apply()


class PreparedMaintenance:
    """GLM-5.4 continuation init, restore, and snapshot transitions with rank agreement."""

    def __init__(
        self,
        mode: str,
        requests: DeviceRequestState,
        pool: ContinuationPool,
        commands: StateCommands,
        inputs,
        records,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        *,
        runtime,
        coordinator,
        session,
        name: str,
        capacity: int = 4,
        admission_buffers=None,
        draft_tables: torch.Tensor | None = None,
        page_tokens: int | None = None,
    ):
        self.pool = pool
        self.commands = commands
        self.tables = inputs.page_tables
        self.draft_tables = draft_tables
        self.requests = requests
        self.state_rows = inputs.request_state_rows
        self.page_tokens = pool.page_tokens if page_tokens is None else page_tokens
        transfer = self._transfer()
        if mode == "snapshot":
            slots, epochs, count = inputs.row_slot_ids, inputs.row_generations, inputs.live_rows
        elif admission_buffers is not None:
            slots, epochs, count = (
                admission_buffers.admission_slots,
                admission_buffers.admission_generations,
                admission_buffers.admission_count,
            )
        else:
            raise ValueError("GLM-5.4 init and restore require request admission buffers")
        self.state = StateMaintenance(
            mode,
            requests,
            transfer,
            slots,
            epochs,
            count,
            records,
            frame,
            sequence,
            world_size=1 if runtime is None else runtime.world_size,
            capacity=capacity,
            admission_buffers=admission_buffers,
        )
        self.state.prepare()
        self.validation = PreparedAllReduce(
            self.state.validation_input,
            self.state.validation_sum,
            runtime=runtime,
            coordinator=coordinator,
            session=session,
            name=f"{name}.validation",
        )
        self.state.functional()
        self.validation.functional(session=session)

    def _transfer(self) -> PreparedGlm54StateTransfer:
        return PreparedGlm54StateTransfer(
            self.pool,
            self.commands,
            self.tables,
            state_rows=self.state_rows,
            requests=self.requests,
            page_tokens=self.page_tokens,
            draft_tables=self.draft_tables,
        )

    def rebind_pages(self, pages=None) -> None:
        """Rebuild partial-page and SWA-ring transfers after KV pool replacement."""
        del pages
        self.state.transfer = self._transfer()
        self.state.transfer.prepare()

    def __call__(self) -> None:
        validation, admission_errors = self.state.validate()
        self.state.apply(self.validation(validation), admission_errors=admission_errors)


__all__ = [
    "PreparedGlm54StateTransfer",
    "PreparedMaintenance",
    "PreparedSwaRingTransfer",
    "clear_request_state",
]
