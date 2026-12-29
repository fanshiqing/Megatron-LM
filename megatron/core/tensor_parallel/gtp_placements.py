# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Placement-specific transport behind the shared GTP gather/reduce-scatter lifecycle."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MethodType

import torch

try:
    from transformer_engine.pytorch.distributed import (
        _NVFP4AllGatherAsyncHandle,
        gather_along_first_dim,
        reduce_scatter_along_first_dim,
    )
    from transformer_engine.pytorch.tensor import NVFP4TensorStorage
except (ImportError, ModuleNotFoundError):
    from unittest.mock import MagicMock

    _NVFP4AllGatherAsyncHandle = MagicMock()
    gather_along_first_dim = MagicMock()
    reduce_scatter_along_first_dim = MagicMock()
    NVFP4TensorStorage = MagicMock()

from megatron.core.utils import get_pg_rank, get_pg_size

# ---------------------------------------------------------------------------
# Placement contract and collective result types
# ---------------------------------------------------------------------------


@dataclass
class GTPCollectiveResult:
    """Placement-agnostic result of a GTP all-gather or reduce-scatter collective.

    Attributes:
        outputs: Materialized weight tensors (all-gather) or reduced gradient shards
            (reduce-scatter), index-aligned with the input weights.
        handle: Optional completion handle for deferred work (e.g., FP32-accumulating
            reduce-scatter). ``None`` means the collective and any unpacking are already
            enqueued on the issuing CUDA stream (not that GPU execution has finished);
            otherwise ``handle.wait()`` must order all remaining work onto the waiting stream.
        scratch_buffers: Optional temporary workspace buffers (e.g., all-to-all receive
            buffers from the wgrad pool for FP32-accumulating reduce-scatter) held alive
            until collective completion and
            retired by the GTP scheduler once the completion event is recorded.
    """

    outputs: list
    handle: object = None
    scratch_buffers: list[torch.Tensor] = field(default_factory=list)


class GTPCompositeWorkHandle:
    """Waits on several collective handles as one, so GTPShardHandle still sees one handle."""

    def __init__(self, handles):
        self.handles = [h for h in handles if h is not None]

    def wait(self):
        """Wait on every underlying handle, in issue order."""
        for handle in self.handles:
            handle.wait()


@dataclass(frozen=True)
class GTPPlacement(ABC):
    """Transport, geometry, and storage contract for a GTP parameter placement."""

    name: str = ""
    shards_param_dim0: bool = True
    has_local_shard: bool = True
    uses_direct_symm_ag: bool = True
    uses_per_weight_symm_wgrad: bool = True

    def unsharded_shape_padded(self, param) -> tuple[int, ...]:
        """Full unsharded shape including any GTP padding rows."""
        out_shape = list(param.size())
        out_shape[0] = out_shape[0] * param.group.size()
        return tuple(out_shape)

    def apply_checkpoint_offsets(
        self,
        param,
        new_offsets: list,
        *,
        tp_axis: int,
        tp_rank: int,
        tp_size: int,
        prepend_axis_num: int,
    ) -> None:
        """Apply placement-specific GTP sharding offsets to checkpoint ``new_offsets``."""
        if not self.shards_param_dim0:
            return
        gtp_rank = get_pg_rank(param.group)
        gtp_remat_size = get_pg_size(param.group)
        if tp_axis == 0:
            # same axis as TP → one composite axis-0 offset
            new_offsets[0] = (
                prepend_axis_num,
                tp_rank * gtp_remat_size + gtp_rank,
                tp_size * gtp_remat_size,
            )
        else:
            # GTP shards axis 0, TP shards a different axis → add a separate axis-0 offset
            new_offsets.append((prepend_axis_num, gtp_rank, gtp_remat_size))

    def initialize_module(self, module) -> None:
        """Optional post-attach storage redistribution for a module."""

    @abstractmethod
    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full weight matrices from their placement-specific shards."""

    @abstractmethod
    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce full weight gradients into their placement-specific shards."""


# ---------------------------------------------------------------------------
# Row-shard placement (default)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowShardPlacement(GTPPlacement):
    """Assemble each matrix from row shards; reduce gradients back into those shards."""

    name: str = "row_shard"

    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """Materialize full matrices on the caller stream without a deferred handle."""
        quantizers = [getattr(weight, "_gtp_gather_quantizer", None) for weight in weights]
        if getattr(weights[0], "_gtp_native_fp8", False):
            for quantizer in quantizers:
                quantizer.set_usage(rowwise=fwd, columnwise=not fwd)
            inputs = [weight.quantized for weight in weights]
        else:
            inputs = [weight.get_padded_shard() for weight in weights]
        if len(weights) > 1:
            gathered = grouped_gather_along_first_dim(
                inputs, weights[0].group, quantizers=quantizers, output_tensors=outputs
            )
        else:
            gathered, _ = gather_along_first_dim(
                inputs[0],
                weights[0].group,
                async_op=False,
                quantizer=quantizers[0],
                output_tensor=outputs[0] if outputs is not None else None,
            )
            gathered = [gathered]
        return GTPCollectiveResult(gathered)

    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Enqueue gradient reductions and return any deferred completion to the scheduler."""
        group = weights[0].group
        if fp32_accumulation:
            return self._reduce_scatter_fp32(grads, outputs, group, alloc_scratch=alloc_scratch)
        if len(grads) == 1:
            output, _ = reduce_scatter_along_first_dim(
                grads[0], group, async_op=False, output=outputs[0]
            )
            return GTPCollectiveResult([output])

        reduced = []
        with torch.distributed._coalescing_manager(group=group, async_ops=False):
            for grad, output in zip(grads, outputs):
                value, _ = reduce_scatter_along_first_dim(grad, group, output=output)
                reduced.append(value)
        return GTPCollectiveResult(reduced)

    @staticmethod
    def _reduce_scatter_fp32(grads, outputs, group, *, alloc_scratch=None) -> GTPCollectiveResult:
        """Keep the grouped all-to-all and deferred FP32 sums under one completion handle."""
        from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
            reduce_scatter_with_fp32_accumulation,
        )

        reduced, sum_handles, scratch_buffers = [], [], []

        def issue(grad, output):
            grad = grad.contiguous()
            if output is None:
                shape = (grad.shape[0] // group.size(), *grad.shape[1:])
                output = torch.empty(shape, dtype=torch.float32, device=grad.device)
            elif output.dtype != torch.float32:
                raise RuntimeError(
                    "[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer"
                )
            if alloc_scratch is not None:
                buffer = alloc_scratch(tuple(grad.shape), grad.dtype, grad.device)
            else:
                buffer = torch.empty(tuple(grad.shape), dtype=grad.dtype, device=grad.device)
            handle = reduce_scatter_with_fp32_accumulation(
                output,
                grad,
                op=torch.distributed.ReduceOp.SUM,
                group=group,
                async_op=True,
                all_to_all_output_tensor=buffer,
            )
            reduced.append(output)
            sum_handles.append(handle)
            scratch_buffers.append(buffer)

        if len(grads) > 1:
            with torch.distributed._coalescing_manager(
                group=group, device=grads[0].device, async_ops=True
            ) as manager:
                for grad, output in zip(grads, outputs):
                    issue(grad, output)
            # Only the coalescing manager owns real collective completion. Sums run afterward.
            for handle in sum_handles:
                handle.all_to_all_handle = None
            handle = GTPCompositeWorkHandle([manager, *sum_handles])
        else:
            issue(grads[0], outputs[0])
            handle = sum_handles[0]
        return GTPCollectiveResult(reduced, handle, scratch_buffers)


def grouped_gather_along_first_dim(
    weights: list, process_group, quantizers: list = None, output_tensors: list = None
):
    """All-gather multiple weights directly on the active stream in one coalesced op."""
    # Determine device from first weight.
    inp = weights[0]
    if isinstance(inp, NVFP4TensorStorage):
        device = (
            inp._rowwise_data.device
            if inp._rowwise_data is not None
            else inp._columnwise_data.device
        )
    else:
        device = inp.device

    weights_all = []
    weight_handles = []
    with torch.distributed._coalescing_manager(group=process_group, device=device, async_ops=False):
        for i, weight in enumerate(weights):
            weight_all, weight_handle = gather_along_first_dim(
                weight,
                process_group,
                quantizer=quantizers[i],
                output_tensor=output_tensors[i] if output_tensors is not None else None,
                external_coalescing=True,
            )
            weights_all.append(weight_all)
            weight_handles.append(weight_handle)

    for wh in weight_handles:
        if isinstance(wh, _NVFP4AllGatherAsyncHandle):
            wh.wait()

    return weights_all


# ---------------------------------------------------------------------------
# Whole-matrix placement
# ---------------------------------------------------------------------------


_WHOLE_MATRIX_INIT_COUNT: dict[int, int] = {}


@dataclass(frozen=True)
class WholeMatrixPlacement(GTPPlacement):
    """Assemble expert matrices from owners; reduce complete gradients onto those owners."""

    matrix_shape: tuple[int, int] | None = None
    owner_offset: int = 0
    name: str = "whole_matrix"
    shards_param_dim0: bool = False
    uses_direct_symm_ag: bool = False
    uses_per_weight_symm_wgrad: bool = False

    def unsharded_shape_padded(self, param) -> tuple[int, ...]:
        """Return the logical full matrix shape for both full and empty local shards."""
        del param
        if self.matrix_shape is None:
            raise ValueError("WholeMatrixPlacement requires matrix_shape for unsharded shape")
        return self.matrix_shape

    @torch.no_grad()
    def initialize_module(self, module) -> None:
        """Redistribute initialized row shards into BF16 or native MXFP8 owner storage.

        Run once after TE initialization, preserving the row-shard initializer and RNG ordering.
        Only parameter construction depends on the storage representation.
        """
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import _GTP_PARAMS

        old_weights = list(module.weight0.weight_list)
        group = old_weights[0].group
        group_key = id(group)
        init_idx = _WHOLE_MATRIX_INIT_COUNT.get(group_key, 0)
        _WHOLE_MATRIX_INIT_COUNT[group_key] = init_idx + 1
        owner_offset = (
            (init_idx // 2) % group.size() if len(old_weights) % group.size() else 0
        )
        owned_values = self._gather_initial_owned_matrices(old_weights, owner_offset=owner_offset)

        old_ids = {id(weight) for weight in old_weights}
        _GTP_PARAMS[:] = [param for param in _GTP_PARAMS if id(param) not in old_ids]

        new_weights = [
            self._make_storage_parameter(
                old, owned_values.get(idx), expert_idx=idx, owner_offset=owner_offset
            )
            for idx, old in enumerate(old_weights)
        ]
        for idx, param in enumerate(new_weights):
            module._parameters[f"weight{idx}"] = param
        new_weights[0].weight_list = new_weights
        module.register_load_state_dict_pre_hook(self._fill_empty_local_shards_on_load)

    def all_gather(self, weights, outputs, *, fwd) -> GTPCollectiveResult:
        """All-gather the expert stack into per-expert consumer views, in stream order.

        Dense tensors contribute their values; native MXFP8 contributes data and scales for
        one direction. Packing, collective and unpacking are ordered on the caller's GTP stream.
        """
        group = weights[0].group
        slices = self._owner_slices(len(weights), group.size(), self.owner_offset)
        owned = slices[group.rank()]
        max_owned = max(s.stop - s.start for s in slices)
        unit_sizes = [t.numel() for t in self._gather_components(outputs[0], fwd=fwd)]
        unit_bytes = sum(unit_sizes)
        slot_bytes = max_owned * unit_bytes
        # Match row_shard's ordinary AG outputs; registering the packed AG buffer slows it down.
        packed = torch.empty(
            (slot_bytes * group.size(),), dtype=torch.uint8, device=weights[0].device
        )
        slot = packed[group.rank() * slot_bytes : (group.rank() + 1) * slot_bytes]
        sources = [
            part
            for weight in weights[owned]
            for part in self._gather_components(weight, fwd=fwd)
        ]
        if sources:
            n_owned = owned.stop - owned.start
            torch.cat(sources, out=slot[: n_owned * unit_bytes])
        torch.distributed.all_gather_into_tensor(packed, slot, group=group)
        targets = [part for out in outputs for part in self._gather_components(out, fwd=fwd)]
        if len(weights) == group.size() * max_owned:
            pieces = packed.split([t.numel() for t in targets])
        else:
            pieces = []
            for rank, s in enumerate(slices):
                n_r = s.stop - s.start
                if n_r:
                    rank_buf = packed[rank * slot_bytes : rank * slot_bytes + n_r * unit_bytes]
                    pieces.extend(rank_buf.split(unit_sizes * n_r))
        torch._foreach_copy_(targets, pieces)
        return GTPCollectiveResult(outputs)

    def reduce_scatter(
        self, weights, grads, outputs, *, fp32_accumulation, alloc_scratch=None
    ) -> GTPCollectiveResult:
        """Reduce-scatter the expert wgrad stack so each owner receives complete matrices.

        ``outputs`` are the per-expert result buffers (``None`` to allocate); nonowners'
        results have zero rows, matching their empty local shard parameters. With
        ``fp32_accumulation`` the stack is exchanged with one all-to-all and summed locally in
        FP32 (the one-shot path ``row_shard`` uses), and the owners' results are FP32.
        """
        del alloc_scratch
        group = weights[0].group
        slices = self._owner_slices(len(weights), group.size(), self.owner_offset)
        owned = slices[group.rank()]
        n_owned = owned.stop - owned.start
        max_owned = max(s.stop - s.start for s in slices)
        if fp32_accumulation and any(
            out is not None and out.dtype != torch.float32 for out in outputs[owned]
        ):
            raise RuntimeError("[GTP] fp32-accumulating reduce-scatter needs an FP32 output buffer")
        device = grads[0].device
        padded_len = group.size() * max_owned
        stacked = self._rs_buffer((padded_len, *grads[0].shape), grads[0].dtype, device, group)
        if len(grads) == padded_len:
            torch.stack(grads, out=stacked)
        else:
            dst_views = [
                stacked[rank * max_owned + j]
                for rank, s in enumerate(slices)
                for j in range(s.stop - s.start)
            ]
            torch._foreach_copy_(dst_views, grads)
        shape = (max_owned, *stacked.shape[1:])
        if fp32_accumulation:
            from megatron.core.distributed.reduce_scatter_with_fp32_accumulation import (
                reduce_scatter_with_fp32_accumulation,
            )

            reduced = torch.empty(shape, dtype=torch.float32, device=stacked.device)
            reduce_scatter_with_fp32_accumulation(
                reduced, stacked, op=torch.distributed.ReduceOp.SUM, group=group, async_op=False
            )
        else:
            reduced = self._rs_buffer(shape, stacked.dtype, device, group)
            torch.distributed.reduce_scatter_tensor(reduced, stacked, group=group)
        outputs = [
            torch.empty(w.shape, dtype=reduced.dtype, device=stacked.device) if out is None else out
            for w, out in zip(weights, outputs)
        ]
        if n_owned:
            torch._foreach_copy_(outputs[owned], list(reduced[:n_owned].unbind(0)))
        self._release(stacked, reduced)
        return GTPCollectiveResult(outputs)

    @staticmethod
    def _owner_slices(num_weights: int, group_size: int, owner_offset: int = 0) -> list[slice]:
        """Contiguous owner-major slices per EGTP rank, rotating extras when uneven."""
        base, rem = divmod(num_weights, group_size)
        slices = []
        start = 0
        for rank in range(group_size):
            count = base + (1 if ((rank - owner_offset) % group_size) < rem else 0)
            slices.append(slice(start, start + count))
            start += count
        return slices

    def _owned(self, weights) -> slice:
        """Experts whose complete matrices this rank stores."""
        group = weights[0].group
        return self._owner_slices(len(weights), group.size(), self.owner_offset)[group.rank()]

    @classmethod
    def _gather_initial_owned_matrices(
        cls, old_weights, *, owner_offset: int = 0
    ) -> dict[int, torch.Tensor]:
        """All-to-all row-sharded init weights into ``{expert_idx: matrix}`` for owned experts."""
        group = old_weights[0].group
        rows = old_weights[0]._unsharded_shape[0]
        slices = cls._owner_slices(len(old_weights), group.size(), owner_offset)
        owned = slices[group.rank()]
        n_owned = owned.stop - owned.start
        send_splits = [s.stop - s.start for s in slices]
        recv_splits = [n_owned] * group.size()
        # Experts are owner-major, so chunk r of the stack is exactly what rank r owns.
        send = torch.stack([cls._initial_value(weight) for weight in old_weights])
        received = send.new_empty((n_owned * group.size(), *send.shape[1:]))
        torch.distributed.all_to_all_single(
            received,
            send,
            output_split_sizes=recv_splits,
            input_split_sizes=send_splits,
            group=group,
        )
        if not n_owned:
            return {}
        # received[source, j] holds the source rank's rows of owned expert j.
        complete = received.unflatten(0, (group.size(), n_owned)).transpose(0, 1).flatten(1, 2)[
            :, :rows
        ]
        return {
            idx: matrix.contiguous()
            for idx, matrix in zip(range(owned.start, owned.stop), complete)
        }

    @staticmethod
    def _initial_value(weight):
        """Read dense initial values without dequantizing an already rounded MXFP8 shard."""
        if not getattr(weight, "_gtp_native_fp8", False):
            return weight.detach()
        if getattr(weight, "_gtp_gather_quantizer", None) is None:
            raise ValueError("whole_matrix requires a gather quantizer for native MXFP8 parameters")
        value = weight.get_high_precision_init_val()
        if value is None:
            raise ValueError("whole_matrix requires preserved high-precision initial values")
        return value.to(device=weight.device)

    @staticmethod
    def _make_storage_parameter(old, value, *, expert_idx: int, owner_offset: int = 0):
        """Construct one full or empty local shard parameter and attach GTP/TP metadata."""
        from megatron.core.tensor_parallel.generalized_tensor_parallelism import (
            GTPShardedParam,
            _gtp_attach_attrs,
            _gtp_reclass_native_fp8_shard,
        )
        from megatron.core.tensor_parallel.layers import copy_tensor_model_parallel_attributes

        shape = (0, old.shape[1])
        if not getattr(old, "_gtp_native_fp8", False):
            tensor = old.new_empty(shape) if value is None else value
            param = GTPShardedParam(tensor, requires_grad=old.requires_grad)
        else:
            def _get_high_precision_init_val(self):
                return getattr(self, "_high_precision_init_val", None)

            def _clear_high_precision_init_val(self):
                self._high_precision_init_val = None

            # Consumer views need compact scales, while owners retain both GEMM orientations.
            quantizer = old._gtp_gather_quantizer.copy()
            quantizer.set_usage(rowwise=True, columnwise=True)
            tensor = (
                quantizer.make_empty(shape, dtype=old.dtype, device=old.device)
                if value is None
                else quantizer(value)
            )
            param = _gtp_reclass_native_fp8_shard(
                torch.nn.Parameter(tensor, requires_grad=old.requires_grad)
            )
            if value is not None:
                param._high_precision_init_val = value.cpu()
                param.get_high_precision_init_val = MethodType(_get_high_precision_init_val, param)
                param.clear_high_precision_init_val = MethodType(
                    _clear_high_precision_init_val, param
                )

        copy_tensor_model_parallel_attributes(param, old)
        param.pad_length = 0
        param.gtp_placement = WholeMatrixPlacement(
            has_local_shard=value is not None,
            matrix_shape=tuple(old._unsharded_shape),
            owner_offset=owner_offset,
        )
        _gtp_attach_attrs(
            param,
            old.group,
            is_grouped=True,
            expert_idx=expert_idx,
            replica_group=old.gtp_replica_group,
        )
        return param

    @staticmethod
    def _fill_empty_local_shards_on_load(
        module,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        """Supply omitted empty local shards so strict checkpoint load validates real shards."""
        from megatron.core.tensor_parallel.gtp_api import is_gtp_empty_local_shard

        for name, param in module.named_parameters(recurse=False):
            if is_gtp_empty_local_shard(param):
                state_dict.setdefault(prefix + name, param.detach())

    @staticmethod
    def _rs_buffer(shape, dtype, device, group):
        """Recycle registered RS buffers via symmetric_wgrad_pool when enabled."""
        from megatron.core.tensor_parallel.gtp_symmetric_memory import (
            is_gtp_symm_pool_registered,
            symmetric_wgrad_pool,
        )

        if not is_gtp_symm_pool_registered(group) or torch.cuda.is_current_stream_capturing():
            return torch.empty(shape, dtype=dtype, device=device)
        return symmetric_wgrad_pool.alloc(shape, dtype, device, group)

    @staticmethod
    def _release(*buffers):
        """Return registered RS buffers to symmetric_wgrad_pool with a completion event."""
        from megatron.core.tensor_parallel.gtp_symmetric_memory import symmetric_wgrad_pool

        event = None
        for buf in buffers:
            if getattr(buf, "_gtp_symm_group", None) is not None:
                if event is None:
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(buf.device))
                symmetric_wgrad_pool.free(buf, ready_event=event)

    @staticmethod
    def _gather_components(tensor, *, fwd):
        """Expose dense storage or one MXFP8 orientation as contiguous byte views."""
        if hasattr(tensor, "get_metadata"):
            usage = "rowwise" if fwd else "columnwise"
            metadata = tensor.get_metadata()
            tensors = [metadata[f"{usage}_data"], metadata[f"{usage}_scale_inv"]]
        else:
            tensors = [tensor]
        return [part.view(torch.uint8).view(-1) for part in tensors]


# ---------------------------------------------------------------------------
# Placement registry
# ---------------------------------------------------------------------------


_ROW_SHARD_PLACEMENT = RowShardPlacement()
_WHOLE_MATRIX_PLACEMENT = WholeMatrixPlacement()
_PLACEMENTS: dict[str, GTPPlacement] = {
    _ROW_SHARD_PLACEMENT.name: _ROW_SHARD_PLACEMENT,
    _WHOLE_MATRIX_PLACEMENT.name: _WHOLE_MATRIX_PLACEMENT,
}


def get_gtp_placement(storage_placement: str | GTPPlacement) -> GTPPlacement:
    """Resolve a GTP storage placement name or descriptor to a ``GTPPlacement`` instance."""
    if isinstance(storage_placement, GTPPlacement):
        return storage_placement
    placement = _PLACEMENTS.get(storage_placement)
    if placement is None:
        raise ValueError(f"Unknown GTP storage placement: {storage_placement!r}")
    return placement
