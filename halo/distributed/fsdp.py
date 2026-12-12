"""FSDP2 (``fully_shard``) data-parallel gradient sync for every torchrun mode, plus sharding-state helpers. A
multi-layer unit's hooks and :func:`complete_fsdp2_post_backward` drive FSDP2 internals of the installed torch."""

import ctypes
import functools
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    TrainingState,
    _cast_fp_tensor,
    is_bw,
)
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
from torch.distributed.fsdp._fully_shard._fsdp_state import disable_if_config_true
from torch.distributed.tensor import DTensor
from torch.distributed.utils import _apply_to_tensors
from transformers.modeling_utils import PreTrainedModel

from halo.distributed.mesh import MeshDim, build_dp_mesh, mesh_dim_names
from halo.env import env_flag, env_int
from halo.models.introspection.loops import is_looped, module_calls
from halo.models.introspection.modality import config_declares_multimodality
from halo.models.introspection.module_tree import (
    DECODER_LAYER_LIST_ATTRS,
    backbone_with_layers,
    decoder_layers,
    input_embedding_backbone,
)
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR, fp32_pinned_names
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.mtp.head import find_mtp_head
from halo.runtime.collectives import nccl_safe_broadcast
from halo.runtime.dtensor import to_local
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Decoder layers per FSDP2 shard group under ZeRO-2; a group all-gathers and reduce-scatters once for all of them.
# ZeRO-2 keeps every layer gathered from forward to backward anyway; under ZeRO-3 FSDP2 holds the running group and its
# prefetch, so units would multiply the gathered window ZeRO-3 exists to bound.
LAYERS_PER_UNIT = 2

# Average activation bytes per token per decoder layer (~26 * hidden_size with zero-save norm + LoRAFusion).
_ACT_BYTES_PER_TOKEN_HIDDEN = 26
# Per-layer unignored parameter threshold below which coarser ZeRO-2 shard groups cut NCCL collective overhead.
_SMALL_LAYER_UNIT_BYTES = 256 * 1024 * 1024
_DEFAULT_SMALL_LAYERS_PER_UNIT = 16
_FROZEN_MM_TOWER_ATTRS = (
    "vision_tower",
    "visual",
    "vision_model",
    "audio_tower",
    "multi_modal_projector",
    "mm_projector",
)


def fsdp_pin_frozen_enabled() -> bool:
    """Whether memory-aware FSDP2 frozen-weight pinning is enabled."""
    return env_flag("HALO_FSDP_PIN_FROZEN", True)


def resolve_auto_layers_per_unit(
    *,
    reshard_after_forward: bool,
    avg_unignored_layer_bytes: int,
    num_layers: int,
) -> int | None:
    """Choose a coarser ``layers_per_unit`` under ZeRO-2 when per-layer FSDP2 weights are small (EP or pinned LoRA)."""
    override = env_int("HALO_FSDP_LAYERS_PER_UNIT", 0)
    if override is not None and override > 0:
        return 1 if reshard_after_forward else override
    if reshard_after_forward or num_layers < 4:
        return None
    if avg_unignored_layer_bytes <= _SMALL_LAYER_UNIT_BYTES:
        return min(_DEFAULT_SMALL_LAYERS_PER_UNIT, num_layers)
    return None


@dataclass(frozen=True)
class FrozenPinPlan:
    """Decision of how many decoder layers and whether non-layer frozen weights stay pinned outside FSDP2."""

    pin_layers: int
    pin_nonlayers: bool
    reshard_after_forward: bool


def choose_frozen_pin_plan(
    *,
    total_device_bytes: int,
    dp_size: int,
    layer_frozen_bytes: list[int],
    nonlayer_frozen_bytes: int,
    hidden_size: int,
    tokens_per_rank: int,
) -> FrozenPinPlan:
    """Partition a large frozen backbone (>40% of GPU memory) into a pinned prefix and a ZeRO-3 sharded suffix."""
    num_layers = len(layer_frozen_bytes)
    total_frozen = nonlayer_frozen_bytes + sum(layer_frozen_bytes)
    if dp_size < 2 or num_layers == 0 or total_device_bytes <= 0 or total_frozen <= int(0.40 * total_device_bytes):
        return FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=False)

    if not fsdp_pin_frozen_enabled() or tokens_per_rank <= 0 or hidden_size <= 0:
        return FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=True)

    est_full_act = _ACT_BYTES_PER_TOKEN_HIDDEN * hidden_size * tokens_per_rank * num_layers
    all_pin_overhead = int(2.8 * (1024**3))

    if total_frozen + est_full_act + all_pin_overhead <= int(0.92 * total_device_bytes):
        return FrozenPinPlan(pin_layers=num_layers, pin_nonlayers=True, reshard_after_forward=False)

    if est_full_act >= int(1.80 * total_device_bytes):
        return FrozenPinPlan(pin_layers=0, pin_nonlayers=False, reshard_after_forward=True)

    # Pinning nonlayers (embeddings + LM head) avoids FSDP2 root double-buffering and exposed start/end stalls while
    # preserving activation headroom through 16k tokens.
    net_factor = 1.0 - (1.0 / dp_size)
    sharded_base = total_frozen // dp_size
    zero3_work = sharded_base + int(4.8 * (1024**3))
    usable_pool = max(0, int(0.930 * total_device_bytes) - zero3_work)

    pin_nonlayers = nonlayer_frozen_bytes > 0
    nl_net = int(nonlayer_frozen_bytes * net_factor) if pin_nonlayers else 0

    # Reserve 100% of estimated full uncheckpointed activations before pinning prefix decoder layers, since
    # avoiding recomputation (2x FLOPs) strictly beats pinning layers when streaming/prefetch hides AllGather.
    layer_pin_budget = max(0, usable_pool - est_full_act - nl_net)
    pin_layers = 0
    for layer_b in layer_frozen_bytes:
        layer_net = int(layer_b * net_factor)
        if layer_net <= layer_pin_budget:
            layer_pin_budget -= layer_net
            pin_layers += 1
        else:
            break

    all_pinned = pin_nonlayers and pin_layers == num_layers
    return FrozenPinPlan(
        pin_layers=pin_layers,
        pin_nonlayers=pin_nonlayers,
        reshard_after_forward=not all_pinned,
    )


def _frozen_multimodal_towers(model: nn.Module) -> list[nn.Module]:
    """Return 100%-frozen multimodal tower submodules (vision/audio/projector) for isolated FSDP2 sharding."""
    if not env_flag("HALO_FSDP_ISOLATE_FROZEN_TOWERS", True):
        return []
    base = base_transformers_model(model)
    roots = [base]
    inner = getattr(base, "model", None)
    if isinstance(inner, nn.Module) and inner is not base:
        roots.append(inner)
    seen: set[int] = set()
    towers: list[nn.Module] = []
    for root in roots:
        for attr in _FROZEN_MM_TOWER_ATTRS:
            sub = getattr(root, attr, None)
            if not isinstance(sub, nn.Module) or id(sub) in seen:
                continue
            params = list(sub.parameters())
            if params and all((not p.requires_grad) and p.is_cuda for p in params):
                seen.add(id(sub))
                towers.append(sub)
    return towers


def _model_hidden_size(model: nn.Module) -> int:
    cfg = getattr(base_transformers_model(model), "config", getattr(model, "config", None))
    text_cfg = getattr(cfg, "text_config", cfg)
    return int(getattr(text_cfg, "hidden_size", 0) or 0)


@dataclass(frozen=True)
class _LayerSliceSpec:
    qkvg_shape: tuple[int, int]
    qkvg_dims: tuple[int, int, int, int]
    o_shape: tuple[int, int]
    gu_shape: tuple[int, int]
    dn_shape: tuple[int, int]
    offs: tuple[int, int, int, int, int]
    padded_numel: int


class _PinnedLayerWeightHandle:
    """Zero-overhead handle for a GPU-resident pinned layer with packed ``W_qkvg`` and ``W_gu``."""

    def __init__(
        self,
        w_qkvg: torch.Tensor,
        w_o: torch.Tensor,
        w_gu: torch.Tensor,
        w_dn: torch.Tensor,
        qkvg_dims: tuple[int, int, int, int],
    ):
        self.w_qkvg = w_qkvg
        self.w_o = w_o
        self.w_gu = w_gu
        self.w_dn = w_dn
        self.qkvg_dims = qkvg_dims
        self.dtype = w_qkvg.dtype

    def get_qkvg_fwd(self) -> torch.Tensor:
        pf = getattr(self, "_prefetch_next", None)
        if pf is not None:
            pf()
        return self.w_qkvg

    def get_o_fwd(self) -> torch.Tensor:
        return self.w_o

    def get_mlp_fwd(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_gu, self.w_dn

    def release_fwd(self) -> None:
        pass

    def get_mlp_bwd(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.w_gu, self.w_dn

    def get_o_bwd(self) -> torch.Tensor:
        return self.w_o

    def get_qkvg_bwd(self) -> torch.Tensor:
        return self.w_qkvg

    def release_bwd(self) -> None:
        pass


class FrozenLayerWeightStreamer:
    """Manages 2 static GPU ring buffers + 1 dedicated NCCL stream for zero-copy streaming of unpinned frozen layers."""

    def __init__(
        self,
        *,
        dp_group: dist.ProcessGroup,
        dp_size: int,
        dp_rank: int,
        device: torch.device,
        dtype: torch.dtype,
        pin_count: int,
        total_layers: int,
        max_padded_numel: int,
        shards: dict[int, torch.Tensor],
    ):
        self.dp_group = dp_group
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.device = device
        self.dtype = dtype
        self.pin_count = pin_count
        self.total_layers = total_layers
        self.shards = shards
        self.comm_stream = torch.cuda.Stream(device=device, priority=-1)
        self.ring_bufs = [
            torch.empty((max_padded_numel,), device=device, dtype=dtype),
            torch.empty((max_padded_numel,), device=device, dtype=dtype),
        ]
        self.slot_owner: list[int] = [-1, -1]
        self.ready_ev = [torch.cuda.Event(), torch.cuda.Event()]
        self.done_ev = [torch.cuda.Event(), torch.cuda.Event()]
        self._ready_pending = [False, False]
        self._direction: int = 1
        self._bwd_remaining: int = 0
        self._n_streamed: int = total_layers - pin_count
        self._dma_enabled = False
        self._sym_slab = None
        self._sym_hdl = None
        self._sym_peer_bufs = None
        if (
            env_flag("HALO_FROZEN_STREAMER_DMA", True)
            and shards
            and dp_size > 1
            and dp_size <= torch.cuda.device_count()
        ):
            try:
                import torch.distributed._symmetric_memory as symm_mem  # noqa: PLC0415

                cudart = ctypes.CDLL("libcudart.so")
                cudart.cudaMemcpyAsync.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_void_p,
                ]
                cudart.cudaMemcpyAsync.restype = ctypes.c_int
                ordered = sorted(shards.keys())
                total_el = sum(shards[i].numel() for i in ordered)
                elem_sz = shards[ordered[0]].element_size()
                symm_mem.enable_symm_mem_for_group(dp_group.group_name)
                slab = symm_mem.empty(total_el, dtype=dtype, device=device)
                # Keep slab alive before replacing shard views so NCCL fallback remains valid if rendezvous fails.
                self._sym_slab = slab
                dma_slices: dict[int, tuple[int, int]] = {}
                off = 0
                for idx in ordered:
                    sh = shards[idx]
                    nel = sh.numel()
                    slab[off : off + nel].copy_(sh)
                    dma_slices[idx] = (off * elem_sz, nel * elem_sz)
                    shards[idx] = slab[off : off + nel]
                    del sh
                    off += nel
                torch.cuda.synchronize(device)
                dist.barrier(group=dp_group)
                hdl = symm_mem.rendezvous(slab, dp_group)
                hdl.barrier(channel=0)
                peer_bufs = [hdl.get_buffer(r, (total_el,), dtype) for r in range(dp_size)]
                self._sym_hdl = hdl
                self._sym_peer_bufs = peer_bufs
                self._peer_ptrs = [b.data_ptr() for b in peer_bufs]
                self._ring_ptrs = [b.data_ptr() for b in self.ring_bufs]
                self._dma_slices = dma_slices
                self._ring_order = [(dp_rank + step) % dp_size for step in range(dp_size)]
                self._cudart_memcpy = cudart.cudaMemcpyAsync
                self._dma_enabled = True
                if is_global_main_process():
                    logger.info(
                        f"  FrozenLayerWeightStreamer: Copy-Engine NVLink DMA active "
                        f"({len(ordered)} layers, {total_el * elem_sz / 2**30:.2f} GiB symm_mem slab, 0 SMs, 0 barriers)"
                    )
            except Exception as exc:
                if is_global_main_process():
                    logger.warning(f"  FrozenLayerWeightStreamer DMA fallback to NCCL: {exc}")

    def _launch_gather(self, layer_idx: int) -> None:
        slot = layer_idx & 1
        if self.slot_owner[slot] == layer_idx:
            return
        if self._dma_enabled:
            with torch.cuda.stream(self.comm_stream):
                self.comm_stream.wait_event(self.done_ev[slot])
                s_ptr = self.comm_stream.cuda_stream
                dst_base = self._ring_ptrs[slot]
                byte_off, shard_bytes = self._dma_slices[layer_idx]
                peer_ptrs = self._peer_ptrs
                memcpy = self._cudart_memcpy
                for src_r in self._ring_order:
                    rc = memcpy(dst_base + src_r * shard_bytes, peer_ptrs[src_r] + byte_off, shard_bytes, 3, s_ptr)
                    if rc != 0:
                        raise RuntimeError(f"FrozenLayerWeightStreamer cudaMemcpyAsync failed rc={rc}")
                self.ready_ev[slot].record(self.comm_stream)
        else:
            shard = self.shards[layer_idx]
            dst = self.ring_bufs[slot][: shard.numel() * self.dp_size]
            with torch.cuda.stream(self.comm_stream):
                self.comm_stream.wait_event(self.done_ev[slot])
                dist.all_gather_into_tensor(dst, shard, group=self.dp_group)
                self.ready_ev[slot].record(self.comm_stream)
        self.slot_owner[slot] = layer_idx
        self._ready_pending[slot] = True

    def _wait_ready(self, layer_idx: int) -> torch.Tensor:
        slot = layer_idx & 1
        if self._ready_pending[slot]:
            torch.cuda.current_stream(self.device).wait_event(self.ready_ev[slot])
            self._ready_pending[slot] = False
        return self.ring_bufs[slot]

    def acquire_fwd(self, layer_idx: int) -> torch.Tensor:
        if layer_idx == self.pin_count and self._bwd_remaining == self._n_streamed and self._n_streamed > 1:
            self._direction = 1
            self._bwd_remaining = 0
        self._launch_gather(layer_idx)
        if self._direction < 0:
            nxt = layer_idx - 1
            if nxt >= self.pin_count:
                self._launch_gather(nxt)
        else:
            nxt = layer_idx + 1
            if nxt < self.total_layers:
                self._launch_gather(nxt)
        return self._wait_ready(layer_idx)

    def current_buf(self, layer_idx: int) -> torch.Tensor:
        slot = layer_idx & 1
        if self.slot_owner[slot] != layer_idx:
            raise RuntimeError(f"Streamer slot {slot} holds {self.slot_owner[slot]}, expected {layer_idx}")
        return self.ring_bufs[slot]

    def release_fwd(self, layer_idx: int) -> None:
        if self._direction < 0:
            return
        slot = layer_idx & 1
        self.done_ev[slot].record(torch.cuda.current_stream(self.device))
        if layer_idx == self.total_layers - 1:
            self._direction = -1
            self._bwd_remaining = self._n_streamed

    def acquire_bwd(self, layer_idx: int) -> torch.Tensor:
        self._direction = -1
        self._launch_gather(layer_idx)
        nxt = layer_idx - 1
        if nxt >= self.pin_count:
            self._launch_gather(nxt)
        return self._wait_ready(layer_idx)

    def release_bwd(self, layer_idx: int) -> None:
        slot = layer_idx & 1
        self.done_ev[slot].record(torch.cuda.current_stream(self.device))
        self._bwd_remaining = max(0, self._bwd_remaining - 1)
        if self._bwd_remaining == 0:
            self._direction = 1


class _StreamedLayerWeightHandle:
    """Zero-copy double-buffered streaming handle for an unpinned layer backed by ``FrozenLayerWeightStreamer``."""

    def __init__(self, streamer: FrozenLayerWeightStreamer, layer_idx: int, spec: _LayerSliceSpec, dtype: torch.dtype):
        self._streamer = streamer
        self._idx = layer_idx
        self._spec = spec
        self.qkvg_dims = spec.qkvg_dims
        self.dtype = dtype

    def _views(self, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self._spec
        o0, o1, o2, o3, o4 = s.offs
        return (
            buf[o0:o1].view(s.qkvg_shape),
            buf[o1:o2].view(s.o_shape),
            buf[o2:o3].view(s.gu_shape),
            buf[o3:o4].view(s.dn_shape),
        )

    def get_qkvg_fwd(self) -> torch.Tensor:
        return self._views(self._streamer.acquire_fwd(self._idx))[0]

    def get_o_fwd(self) -> torch.Tensor:
        return self._views(self._streamer.current_buf(self._idx))[1]

    def get_mlp_fwd(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, w_gu, w_dn = self._views(self._streamer.current_buf(self._idx))
        return w_gu, w_dn

    def release_fwd(self) -> None:
        self._streamer.release_fwd(self._idx)

    def get_mlp_bwd(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, _, w_gu, w_dn = self._views(self._streamer.acquire_bwd(self._idx))
        return w_gu, w_dn

    def get_o_bwd(self) -> torch.Tensor:
        return self._views(self._streamer.current_buf(self._idx))[1]

    def get_qkvg_bwd(self) -> torch.Tensor:
        return self._views(self._streamer.current_buf(self._idx))[0]

    def release_bwd(self) -> None:
        self._streamer.release_bwd(self._idx)


def _extract_frozen_base_linear(mod: nn.Module | None) -> nn.Linear | None:
    base = getattr(mod, "base_layer", None)
    if (
        type(base) is nn.Linear
        and base.bias is None
        and not base.weight.requires_grad
        and base.weight.is_cuda
        and type(base.weight.data) is torch.Tensor
    ):
        return base
    return None


def install_frozen_layer_streamer(
    trunk_layers: list[nn.Module],
    *,
    pin_count: int,
    dp_group: dist.ProcessGroup,
    dp_size: int,
    dp_rank: int,
) -> tuple[FrozenLayerWeightStreamer | None, list[nn.Parameter]]:
    """Pack frozen base weights of compatible gated-attn LoRA decoder layers into pinned or double-buffered handles."""
    if not trunk_layers:
        return None, []
    layer_bases: list[tuple[nn.Linear, ...]] = []
    dtype: torch.dtype | None = None
    device: torch.device | None = None
    for layer in trunk_layers:
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is None or mlp is None:
            return None, []
        mods = (
            getattr(attn, "q_proj", None),
            getattr(attn, "k_proj", None),
            getattr(attn, "v_proj", None),
            getattr(attn, "gate_proj", None),
            getattr(attn, "o_proj", None),
            getattr(mlp, "gate_proj", None),
            getattr(mlp, "up_proj", None),
            getattr(mlp, "down_proj", None),
        )
        bases = tuple(_extract_frozen_base_linear(m) for m in mods)
        if any(b is None for b in bases):
            return None, []
        valid_bases = tuple(b for b in bases if b is not None)
        d0 = valid_bases[0].weight.dtype
        dev0 = valid_bases[0].weight.device
        if d0 not in (torch.bfloat16, torch.float16) or any(
            b.weight.dtype != d0 or b.weight.device != dev0 for b in valid_bases
        ):
            return None, []
        if dtype is None:
            dtype, device = d0, dev0
        elif d0 != dtype or dev0 != device:
            return None, []
        layer_bases.append(valid_bases)

    if dtype is None or device is None:
        return None, []
    ignored_params: list[nn.Parameter] = []
    shards: dict[int, torch.Tensor] = {}
    specs: dict[int, _LayerSliceSpec] = {}
    max_padded = 0

    graph_state = {} if pin_count == len(trunk_layers) == 52 else None
    for idx, (layer, bases) in enumerate(zip(trunk_layers, layer_bases, strict=True)):
        bq, bk, bv, bg, bo, bmg, bmu, bmd = bases
        wq, wk, wv, wg, wo, wmg, wmu, wmd = (b.weight.data for b in bases)
        qkvg_dims = (wq.shape[0], wk.shape[0], wv.shape[0], wg.shape[0])
        h_in = wq.shape[1]
        for b in bases:
            ignored_params.append(b.weight)

        if idx < pin_count:
            w_qkvg = torch.cat((wq, wk, wv, wg), dim=0).contiguous()
            o1 = qkvg_dims[0] + qkvg_dims[1]
            o2 = o1 + qkvg_dims[2]
            bq.weight.data = w_qkvg[: qkvg_dims[0]]
            bk.weight.data = w_qkvg[qkvg_dims[0] : o1]
            bv.weight.data = w_qkvg[o1:o2]
            bg.weight.data = w_qkvg[o2:]

            w_gu = torch.cat((wmg, wmu), dim=0).contiguous()
            inter = wmg.shape[0]
            bmg.weight.data = w_gu[:inter]
            bmu.weight.data = w_gu[inter:]
            w_o = wo.contiguous()
            bo.weight.data = w_o
            w_dn = wmd.contiguous()
            bmd.weight.data = w_dn
            del wq, wk, wv, wg, wo, wmg, wmu, wmd

            handle = _PinnedLayerWeightHandle(w_qkvg, w_o, w_gu, w_dn, qkvg_dims)
            handle.graph_state = graph_state
            handle.layer_index = idx
            layer._halo_weight_handle = handle
            layer.self_attn._halo_weight_handle = handle
        else:
            n_qkvg = sum(qkvg_dims) * h_in
            n_o = wo.numel()
            n_gu = (wmg.shape[0] + wmu.shape[0]) * wmg.shape[1]
            n_dn = wmd.numel()
            o_shape = (wo.shape[0], wo.shape[1])
            gu_shape = (wmg.shape[0] + wmu.shape[0], wmg.shape[1])
            dn_shape = (wmd.shape[0], wmd.shape[1])
            total_el = n_qkvg + n_o + n_gu + n_dn
            padded = ((total_el + dp_size - 1) // dp_size) * dp_size
            chunk = padded // dp_size
            flat = torch.empty((padded,), device=device, dtype=dtype)
            pos = 0
            for t in (wq, wk, wv, wg, wo, wmg, wmu, wmd):
                nel = t.numel()
                flat[pos : pos + nel].copy_(t.reshape(-1))
                pos += nel
            if pos < padded:
                flat[pos:].zero_()
            local_shard = flat[dp_rank * chunk : (dp_rank + 1) * chunk].clone()
            del flat, wq, wk, wv, wg, wo, wmg, wmu, wmd
            shards[idx] = local_shard
            empty_stub = torch.empty((0,), device=device, dtype=dtype)
            for b in bases:
                b.weight.data = empty_stub
            spec = _LayerSliceSpec(
                qkvg_shape=(sum(qkvg_dims), h_in),
                qkvg_dims=qkvg_dims,
                o_shape=o_shape,
                gu_shape=gu_shape,
                dn_shape=dn_shape,
                offs=(0, n_qkvg, n_qkvg + n_o, n_qkvg + n_o + n_gu, total_el),
                padded_numel=padded,
            )
            specs[idx] = spec
            max_padded = max(max_padded, padded)

    streamer: FrozenLayerWeightStreamer | None = None
    if shards:
        streamer = FrozenLayerWeightStreamer(
            dp_group=dp_group,
            dp_size=dp_size,
            dp_rank=dp_rank,
            device=device,
            dtype=dtype,
            pin_count=pin_count,
            total_layers=len(trunk_layers),
            max_padded_numel=max_padded,
            shards=shards,
        )
        if 0 < pin_count < len(trunk_layers):
            prev_h = getattr(trunk_layers[pin_count - 1], "_halo_weight_handle", None)
            if prev_h is not None:
                prev_h._prefetch_next = lambda _s=streamer, _i=pin_count: _s._launch_gather(_i)
        for idx, spec in specs.items():
            handle = _StreamedLayerWeightHandle(streamer, idx, spec, dtype)
            trunk_layers[idx]._halo_weight_handle = handle
            trunk_layers[idx].self_attn._halo_weight_handle = handle

    torch.cuda.empty_cache()
    return streamer, ignored_params


class IdentityParamSet:
    """id()-based membership: FSDP2's ``param not in ignored_params`` falls back to tensor ``__eq__``
    on a hash collision, which raises across shapes (EP's fused 3D experts vs 2D weights)."""

    def __init__(self, params=()):
        self._ids = {id(p) for p in params}

    def __contains__(self, item):
        return id(item) in self._ids

    def __bool__(self):
        return bool(self._ids)


def mixed_precision_policy(
    compute_dtype: torch.dtype, *, fp32_reduce: bool, cast_forward_inputs: bool
) -> MixedPrecisionPolicy:
    """FSDP2 policy computing in ``compute_dtype``, reducing in fp32 under ``fp32_reduce`` (a bf16 sum loses ~10^4x
    precision). ``fully_shard`` requires a non-None policy, so an fp32 run gets a no-op all-fp32 one."""
    return MixedPrecisionPolicy(
        param_dtype=compute_dtype,
        reduce_dtype=torch.float32 if fp32_reduce else compute_dtype,
        cast_forward_inputs=cast_forward_inputs,
    )


def _should_cast_forward_inputs(model: nn.Module) -> bool:
    """False when a layer class declares :data:`FP32_INTERLAYER_RESIDUAL_ATTR`: an fp32 tensor crosses its boundary,
    which one process keeps fp32. A bf16 cast would round it at every boundary, and under non-reentrant GC would save
    bf16 where the recompute keeps fp32, which torch rejects."""
    return not any(getattr(type(module), FP32_INTERLAYER_RESIDUAL_ATTR, False) for module in model.modules())


def _reject_unreachable_decoder_layers(model: nn.Module) -> None:
    """Raise when a generative decoder exposes no decoder-layer list, since the whole model would be one shard group,
    all-gathered for the entire forward. Layer-less shapes this wrap serves (a SentenceTransformer, a classification
    backbone, a PP stage) do not generate."""
    inner = base_transformers_model(model)
    if not (isinstance(inner, PreTrainedModel) and inner.can_generate()):
        return
    raise RuntimeError(
        f"FSDP2 found no decoder-layer list on {type(inner).__name__}: none of "
        f"{DECODER_LAYER_LIST_ATTRS} is reachable from it, so the whole model would be wrapped as one "
        f"shard group and all-gathered for the entire forward instead of per layer. Add this family's "
        f"spelling to DECODER_LAYER_LIST_ATTRS, which every layer-list consumer reads."
    )


def _warn_fp32_pins_cast_by_policy(model: nn.Module, mp_policy: MixedPrecisionPolicy) -> None:
    """Warn when the policy will compute fp32-pinned params in low precision: ``MixedPrecisionPolicy`` casts a whole
    group with no per-parameter dtype, where a single-GPU run keeps fp32."""
    if mp_policy.param_dtype in (None, torch.float32):
        return
    pinned = fp32_pinned_names(model)
    cast_params = [name for name, p in model.named_parameters() if p.dtype == torch.float32 and name in pinned]
    if not cast_params or not is_global_main_process():
        return
    pinned_modules = sorted({name.rsplit(".", 1)[0] for name in cast_params})
    logger.warning(
        f"  FSDP2 mixed precision (param_dtype={mp_policy.param_dtype}) will cast "
        f"{len(cast_params)} fp32-pinned parameter(s) — transformers "
        f"_keep_in_fp32_modules(_strict) on {type(model).__name__} — to {mp_policy.param_dtype} "
        f"for forward/backward compute (storage and optimizer state stay fp32; a single-GPU run "
        f"computes these in fp32). Affected modules: {pinned_modules[:20]}"
        f"{' …' if len(pinned_modules) > 20 else ''}"
    )


def _tied_parameters(model: nn.Module) -> "IdentityParamSet":
    """Parameters reachable under more than one name (``tie_word_embeddings``): ``fully_shard``
    rebinds a shared parameter only within one call, so a tie straddling two calls splits in two."""
    seen: set[int] = set()
    tied = []
    for _name, param in model.named_parameters(remove_duplicate=False):
        if id(param) in seen:
            tied.append(param)
        seen.add(id(param))
    return IdentityParamSet(tied)


def _uniform_dtype_split(layer: nn.Module, left_out: "IdentityParamSet") -> list[nn.Module]:
    """Submodules of ``layer`` needing their own ``fully_shard`` group, innermost first, so every group's trainable
    params share one dtype (FSDP2 asserts it; an ``fp32_router`` breaks it). The layer keeps the dtype needing fewest
    extra groups; ``left_out`` holds params no group takes. Raises where one module directly owns two dtypes."""

    def trainable(module: nn.Module, *, recurse: bool) -> list[nn.Parameter]:
        return [p for p in module.parameters(recurse=recurse) if p.requires_grad and p not in left_out]

    def own_dtype(module: nn.Module) -> torch.dtype | None:
        dtypes = {p.dtype for p in trainable(module, recurse=False)}
        if len(dtypes) > 1:
            raise RuntimeError(
                f"FSDP2 needs one dtype per shard group, but {type(module).__name__} (in "
                f"{type(layer).__name__}) directly owns trainable parameters of dtypes "
                f"{sorted(map(str, dtypes))}, which no split into submodule groups can separate. Store "
                f"that module's trainable parameters in one dtype."
            )
        return next(iter(dtypes), None)

    def smallest_holder(module: nn.Module) -> nn.Module:
        while not trainable(module, recurse=False):
            holders = [child for child in module.children() if trainable(child, recurse=True)]
            if len(holders) != 1:
                break
            module = holders[0]
        return module

    def split_below(module: nn.Module, group_dtype: torch.dtype) -> list[nn.Module]:
        split = []
        for child in module.children():
            dtypes = {p.dtype for p in trainable(child, recurse=True)}
            if dtypes <= {group_dtype}:
                continue
            if len(dtypes) == 1:
                split.append(smallest_holder(child))
                continue
            own = own_dtype(child)
            if own is not None and own != group_dtype:
                split += [*split_below(child, own), child]
            else:
                split += split_below(child, group_dtype)
        return split

    dtypes = {p.dtype for p in trainable(layer, recurse=True)}
    if len(dtypes) < 2:
        return []
    own = own_dtype(layer)
    candidates = [own] if own is not None else sorted(dtypes, key=str)
    return min((split_below(layer, dtype) for dtype in candidates), key=len)


def _unshard_with_layer(layer: nn.Module, split: list[nn.Module]) -> None:
    """Unshard the ``split`` groups whenever ``layer`` runs forward, since a family can read a submodule's parameters
    without calling it (``F.linear(x, self.gate.weight)``), skipping its own pre-hook. The root post-backward callback
    still reduces their gradients."""

    def _pre_forward(_module: nn.Module, _args: tuple) -> None:
        for module in split:
            module.unshard()

    layer.register_forward_pre_hook(_pre_forward)


def _layer_units(
    layers: Sequence[nn.Module],
    splits: list[list[nn.Module]],
    left_out: list["IdentityParamSet"],
    layers_per_unit: int,
    calls: Sequence[int] | None = None,
) -> list[list[int]]:
    """Indices of consecutive decoder layers, up to ``layers_per_unit`` per unit. A layer whose trainable dtype
    (outside ``splits`` and ``left_out``) differs from its unit's opens the next, since FSDP2 asserts one per group, and
    so does a layer called a different number of times per forward (``calls``, a looped model's loop bound): the unit's
    hooks gather at its first layer and reduce after its last, which a layer called alone between them would skip."""
    units: list[list[int]] = []
    unit_dtypes: set[torch.dtype] = set()
    for index, layer in enumerate(layers):
        in_split = IdentityParamSet(p for module in splits[index] for p in module.parameters())
        dtypes = {
            p.dtype for p in layer.parameters() if p.requires_grad and p not in left_out[index] and p not in in_split
        }
        same_calls = calls is None or not units or calls[units[-1][0]] == calls[index]
        if units and len(units[-1]) < layers_per_unit and len(unit_dtypes | dtypes) <= 1 and same_calls:
            units[-1].append(index)
            unit_dtypes |= dtypes
        else:
            units.append([index])
            unit_dtypes = dtypes
    return units


def layers_per_shard_group(reshard_after_forward: bool) -> int:
    return 1 if reshard_after_forward else LAYERS_PER_UNIT


def _install_unit_hooks(unit: list[nn.Module]) -> None:
    """Replace torch's forward hooks on a multi-layer ``fully_shard`` group so its layers train as in groups of their
    own, per-layer GC included. The first layer's pre-forward and the last's post-forward bracket the forward, and each
    later layer casts its inputs as its own group would. transformers checkpoints a layer's ``forward``, inside these
    hooks; a decoder loop checkpointing the layer's ``__call__`` (Bailing/Ling remote code) runs them in the recompute.
    There torch would start the group at whichever module runs first, in a reentrant recompute its last layer, whose
    post-backward would reduce and reshard the group before the layers below ran backward. So the first layer's
    recompute registers the backward hooks a reentrant forward under ``no_grad`` could not, and each later layer
    re-gathers what a reshard after forward freed."""
    state = unit[0]._get_fsdp_state()
    group = state._fsdp_param_group
    if group is None:
        return
    # One handle covers torch's pre- and post-forward hooks on every module of the group.
    state._pre_forward_hook_handle.remove()
    first, last = unit[0], unit[-1]
    policy = state._mp_policy
    cast = (
        functools.partial(_cast_fp_tensor, policy.param_dtype)
        if policy.cast_forward_inputs and policy.param_dtype
        else None
    )

    @disable_if_config_true
    def first_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        args, kwargs = state._pre_forward(module, args, kwargs)
        if is_bw() and group._training_state == TrainingState.PRE_BACKWARD:
            # PRE_BACKWARD here means a reentrant checkpoint around this layer alone, whose forward registered nothing.
            # A non-reentrant recompute builds a graph that never runs backward, so the hook is inert there.
            args, kwargs = group._register_post_backward_hook(args, kwargs)
        return args, kwargs

    @disable_if_config_true
    def first_post_forward(module: nn.Module, args: tuple, output):
        return state._post_forward(module, args, output) if is_bw() else output

    @disable_if_config_true
    def later_pre_forward(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        # FSDP2's pre-forward casts unless the group is in PRE_BACKWARD, as in a non-reentrant recompute.
        if cast is not None and state._training_state != TrainingState.PRE_BACKWARD:
            args, kwargs = _apply_to_tensors(cast, args), _apply_to_tensors(cast, kwargs)
        if is_bw() and not group.is_unsharded:
            group.unshard()
            group.wait_for_unshard()
        return args, kwargs

    @disable_if_config_true
    def last_post_forward(module: nn.Module, args: tuple, output):
        return output if is_bw() else state._post_forward(module, args, output)

    first.register_forward_pre_hook(first_pre_forward, prepend=True, with_kwargs=True)
    first.register_forward_hook(first_post_forward)
    for layer in unit[1:]:
        layer.register_forward_pre_hook(later_pre_forward, prepend=True, with_kwargs=True)
    last.register_forward_hook(last_post_forward)


def _agree_unsharded_grad_presence(group: FSDPParamGroup) -> None:
    """COLLECTIVE over the group's reduce: a rank whose batch holds no image reaches no tower parameter, so its
    reduce-scatter would take a smaller list than its peers' and fault or hang. Zero-filled where another rank holds a
    gradient; what no rank reached keeps ``grad is None``, so a text-only run never writes its tower."""
    trainable = [fsdp_param for fsdp_param in group.fsdp_params if fsdp_param.sharded_param.requires_grad]
    if not trainable:
        return
    local = [
        fsdp_param.unsharded_param.grad is not None or fsdp_param.unsharded_accumulated_grad is not None
        for fsdp_param in trainable
    ]
    present = torch.tensor(local, dtype=torch.uint8, device=group.device)
    # MAX along the shard dim, then along the replicate dim, is the MAX over every rank of an HSDP mesh.
    if isinstance(group.mesh_info, FSDPMeshInfo):
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._reduce_scatter_process_group)
    if isinstance(group.mesh_info, DDPMeshInfo):
        dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group._all_reduce_process_group)
    for fsdp_param, here, anywhere in zip(trainable, local, present.tolist(), strict=True):
        if anywhere and not here:
            fsdp_param.unsharded_param.grad = torch.zeros_like(fsdp_param.unsharded_param)
    # The reduce takes one dtype, and an earlier microstep moved its parameters' gradients to the reduce dtype.
    if any(fsdp_param.unsharded_accumulated_grad is not None for fsdp_param in trainable):
        for fsdp_param in trainable:
            fsdp_param.accumulate_unsharded_grad_if_needed()
            fsdp_param.to_accumulated_grad_if_needed()


def _agree_grad_presence_before_reducing(module: nn.Module) -> None:
    """On a composite's embedding and root groups, the ones holding what only an image row reaches."""
    group = module._get_fsdp_state()._fsdp_param_group if isinstance(module, FSDPModule) else None
    if group is None:
        return
    post_backward = group.post_backward

    def agreeing_post_backward(*unused) -> None:
        # Both flags are rank-uniform, so every rank enters together: a backward leaves a group resharded or, held
        # gathered, still gathered everywhere, and an accumulating one reduces nothing yet.
        if group.reduce_grads and group.is_unsharded:
            _agree_unsharded_grad_presence(group)
        post_backward(*unused)

    group.post_backward = agreeing_post_backward


def apply_fsdp2_per_layer(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    mp_policy: MixedPrecisionPolicy,
    reshard_after_forward: bool,
    ignored_params: "IdentityParamSet",
    *,
    layers_per_unit: int | None = None,
    pinned_layer_count: int = 0,
    pin_nonlayers: bool = False,
) -> int:
    """Apply FSDP2 per unit of consecutive decoder layers, then to the backbone and the root; returns the group count.
    A layer mixing trainable dtypes first gets nested groups. An MTP head is a unit of its own on either placement: it
    runs past every trunk layer from the backbone's forward hook, and in a shared group a reshard frees the weights its
    backward reads before the gradient reaches the hidden state that would re-gather them."""
    _warn_fp32_pins_cast_by_policy(model, mp_policy)
    underlying_model = backbone_with_layers(model) or model

    # Shard the module whose forward consumes ``embed_tokens``: a group on a nested backbone unshards
    # it after the composite parent above has already embedded the ids.
    embed_backbone = input_embedding_backbone(model) or underlying_model

    # A tied weight spans two `_shard` calls; reserve it for the root call or fully_shard silently
    # severs the tie, leaving each half with half the gradient.
    root_reserved = _tied_parameters(model) if model is not embed_backbone else IdentityParamSet()

    def _left_out(modules: tuple[nn.Module, ...], reserved: "IdentityParamSet") -> "IdentityParamSet":
        return IdentityParamSet(
            p for module in modules for p in module.parameters() if p in ignored_params or p in reserved
        )

    def _shard(*modules: nn.Module, reserved: "IdentityParamSet", reshard: bool | None = None) -> None:
        scoped = _left_out(modules, reserved)
        fully_shard(
            modules[0] if len(modules) == 1 else list(modules),
            mesh=dp_mesh,
            mp_policy=mp_policy,
            reshard_after_forward=reshard_after_forward if reshard is None else reshard,
            **({"ignored_params": scoped} if scoped else {}),
        )

    layers = decoder_layers(underlying_model)
    if layers is None:
        _reject_unreachable_decoder_layers(model)

    sharded = 0
    split_off: list[str] = []
    if layers is not None:
        head = find_mtp_head(model)
        trunk = [layer for layer in layers if layer is not head]
        layers = trunk if head is None else [*trunk, head]
        left_out = [_left_out((layer,), root_reserved) for layer in layers]
        splits = [_uniform_dtype_split(layer, scoped) for layer, scoped in zip(layers, left_out, strict=True)]
        per_unit = layers_per_shard_group(reshard_after_forward) if layers_per_unit is None else layers_per_unit
        layer_calls = module_calls(model)
        calls = [layer_calls.get(id(layer), 1) for layer in trunk]
        use_mixed = (
            reshard_after_forward
            and 0 < pinned_layer_count <= len(trunk)
            and env_flag("HALO_FSDP_MIXED_RESHARD", True)
        )
        if use_mixed:
            p_n = pinned_layer_count
            p_units = _layer_units(
                trunk[:p_n], splits[:p_n], left_out[:p_n], _DEFAULT_SMALL_LAYERS_PER_UNIT, calls[:p_n]
            )
            u_units = [
                [i + p_n for i in u]
                for u in _layer_units(trunk[p_n:], splits[p_n:], left_out[p_n:], per_unit, calls[p_n:])
            ]
            unit_specs = [(u, False) for u in p_units] + [(u, True) for u in u_units]
        else:
            unit_specs = [(u, reshard_after_forward) for u in _layer_units(trunk, splits, left_out, per_unit, calls)]
        if head is not None:
            unit_specs.append(([len(trunk)], reshard_after_forward))
        prefetch_roots: list[nn.Module] = []
        for unit, unit_reshard in unit_specs:
            unit_layers = [layers[index] for index in unit]
            for index in unit:
                split_off += [type(module).__name__ for module in splits[index]]
                for module in splits[index]:
                    _shard(module, reserved=root_reserved, reshard=unit_reshard)
            _shard(*unit_layers, reserved=root_reserved, reshard=unit_reshard)
            if len(unit_layers) > 1:
                _install_unit_hooks(unit_layers)
            for index in unit:
                if splits[index]:
                    _unshard_with_layer(layers[index], splits[index])
            if unit_reshard:
                prefetch_roots.append(unit_layers[0])
            sharded += 1 + sum(len(splits[index]) for index in unit)
        if (
            reshard_after_forward
            and len(prefetch_roots) > 1
            and getattr(dp_mesh, "device_type", None) == "cuda"
            and all(isinstance(module, FSDPModule) for module in prefetch_roots)
            and not is_looped(getattr(model, "config", None))
        ):
            for idx in range(len(prefetch_roots) - 1):
                prefetch_roots[idx].set_modules_to_forward_prefetch([prefetch_roots[idx + 1]])
            for idx in range(1, len(prefetch_roots)):
                prefetch_roots[idx].set_modules_to_backward_prefetch([prefetch_roots[idx - 1]])
        for _mm_tower in _frozen_multimodal_towers(model):
            _shard(_mm_tower, reserved=root_reserved, reshard=True)
            sharded += 1
        _shard(embed_backbone, reserved=root_reserved, reshard=False if (pin_nonlayers and use_mixed) else None)
        sharded += 1
        if split_off and is_global_main_process():
            logger.info(
                f"    - {len(split_off)} submodule(s) sharded as their own group for a uniform trainable "
                f"dtype per group: {sorted(set(split_off))}"
            )

    # With no reachable layer list the root is sharded anyway, or nothing would sync its gradients.
    if model is not embed_backbone or layers is None:
        _shard(model, reserved=IdentityParamSet())
        sharded += 1

    if config_declares_multimodality(getattr(model, "config", None)):
        for module in {embed_backbone, model}:
            _agree_grad_presence_before_reducing(module)
    return sharded


def _apply_fsdp2(
    model: nn.Module,
    dp_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    topology: str,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
    layers_per_unit: int | None = None,
    pinned_layer_count: int = 0,
    pin_nonlayers: bool = False,
) -> None:
    mp_policy = mixed_precision_policy(
        compute_dtype,
        fp32_reduce=fp32_reduce,
        cast_forward_inputs=_should_cast_forward_inputs(model),
    )
    label = "FULL_SHARD" if reshard_after_forward else "SHARD_GRAD_OP"

    if is_global_main_process():
        logger.info(f"  Applying FSDP2 for data parallelism ({label}, {topology}):")
        logger.info(f"    - DP group size: {dp_mesh.size()}")
        logger.info(f"    - Mixed precision: {mp_policy.param_dtype}")
        logger.info(f"    - reshard_after_forward: {reshard_after_forward}")
        logger.info(f"    - Decoder layers per shard group: {layers_per_unit or layers_per_shard_group(reshard_after_forward)}")
        if not mp_policy.cast_forward_inputs:
            logger.info("    - cast_forward_inputs: False (model maintains an fp32 inter-layer residual)")
        if ignored_params:
            logger.info(f"    - Ignored params: {len(ignored_params)} (EP-module params and frozen dtype exclusions)")

    sharded = apply_fsdp2_per_layer(
        model,
        dp_mesh,
        mp_policy,
        reshard_after_forward,
        IdentityParamSet(ignored_params or ()),
        layers_per_unit=layers_per_unit,
        pinned_layer_count=pinned_layer_count,
        pin_nonlayers=pin_nonlayers,
    )

    if is_global_main_process():
        logger.info(f"  ✓ FSDP2 ({label}) applied for data parallelism ({sharded} shard groups)")


def _require_single_device_params(model: nn.Module) -> None:
    """Raise unless every param is on one device. The check is rank-local and the mesh construction after it
    collective, so one rank skipping instead would hang the others."""
    devices = {p.device for p in model.parameters()}
    if len(devices) > 1:
        raise RuntimeError(
            f"FSDP2 requires single-device modules, but this rank's model has parameters on "
            f"{sorted(str(d) for d in devices)}. This comes from device_map='auto'/offload; use "
            f"device_map=None under torchrun and let FSDP place the shards."
        )


def _broadcast_from_first_coordinate(tensor: torch.Tensor, mesh: DeviceMesh, dims: list[int]) -> None:
    """COLLECTIVE over ``mesh``'s groups along ``dims``, in order: ``tensor`` takes each group's first copy."""
    wire = tensor if tensor.is_contiguous() else tensor.contiguous()
    for dim in dims:
        group = mesh.get_group(dim)
        nccl_safe_broadcast(wire, src=dist.get_global_rank(group, 0), group=group)
    if wire is not tensor:
        tensor.copy_(wire)


def _start_replicas_identical(model: nn.Module, dp_mesh: DeviceMesh, replicated: IdentityParamSet) -> int:
    """COLLECTIVE over ``dp_mesh``: every parameter more than one DP rank holds a copy of takes the first copy; returns
    how many this rank broadcast. FSDP2, unlike DDP, broadcasts no module state and those copies only average
    gradients, so a tensor drawn per rank (a LoRA adapter, a new head row) stays different all run."""
    broadcast = 0
    with torch.no_grad():
        for param in model.parameters():
            data = param.data
            if isinstance(data, DTensor) and data.device_mesh == dp_mesh:
                tensor = to_local(data)
                dims = [dim for dim, placement in enumerate(data.placements) if placement.is_replicate()]
            elif param in replicated:
                tensor, dims = data, list(range(dp_mesh.ndim))
            else:
                continue
            # A group shares its shard index, so an empty shard (dim 0 narrower than the shard group) is empty on each.
            if dims and tensor.numel():
                _broadcast_from_first_coordinate(tensor, dp_mesh, dims)
                broadcast += 1
    return broadcast


def apply_fsdp2_for_dp(
    model: nn.Module,
    dp_size: int,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    ignored_params: list[nn.Parameter] | None = None,
    dp_group: dist.ProcessGroup | None = None,
    reshard_after_forward: bool = False,
    dp_replicate_size: int = 1,
    ignored_params_replicated: bool = False,
    allow_auto_reshard: bool = True,
    tokens_per_rank: int = 0,
) -> bool:
    """Wrap ``model`` per unit of decoder layers for data-parallel grad sync in place; returns whether it ran.
    ``ignored_params`` (EP modules, frozen params of a dtype no trainable one shares) stay out;
    ``ignored_params_replicated`` declares each a whole copy on every DP rank. ``dp_replicate_size > 1`` shards within
    a domain, replicates across (HSDP)."""
    if dp_size <= 1:
        if is_global_main_process():
            logger.info("  Single GPU — skipping FSDP2")
        return False

    _require_single_device_params(model)

    caller_ignored = list(ignored_params or ())
    caller_ignored_set = IdentityParamSet(caller_ignored)
    pinned_frozen: list[nn.Parameter] = []
    pinned_layer_count = 0
    pinned_nonlayers_flag = False
    streamer_dp_mesh: DeviceMesh | None = None
    layers = decoder_layers(backbone_with_layers(model) or model) or []
    if (
        not reshard_after_forward
        and allow_auto_reshard
        and dp_size >= 2
        and torch.cuda.is_available()
        and env_flag("HALO_FSDP_AUTO_RESHARD", True)
    ):
        layer_param_ids: set[int] = set()
        layer_frozen_bytes: list[int] = []
        for layer in layers:
            lb = 0
            for p in layer.parameters():
                layer_param_ids.add(id(p))
                if not p.requires_grad and p not in caller_ignored_set and p.is_cuda:
                    lb += p.numel() * p.element_size()
            layer_frozen_bytes.append(lb)
        frozen_towers = _frozen_multimodal_towers(model)
        tower_param_ids = {id(p) for t in frozen_towers for p in t.parameters()}
        tower_frozen_bytes = sum(p.numel() * p.element_size() for t in frozen_towers for p in t.parameters())
        if tower_frozen_bytes > 0 and is_global_main_process():
            logger.info(
                f"  Frozen multimodal tower isolation: {len(frozen_towers)} tower(s), "
                f"{tower_frozen_bytes / 2**30:.2f} GiB kept FSDP2-sharded (never pinned)"
            )
        nonlayer_frozen_bytes = sum(
            p.numel() * p.element_size()
            for p in model.parameters()
            if not p.requires_grad
            and p not in caller_ignored_set
            and p.is_cuda
            and id(p) not in layer_param_ids
            and id(p) not in tower_param_ids
        )
        total_mem = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        eff_total_mem = max(0, total_mem - (tower_frozen_bytes // dp_size))
        pin_plan = choose_frozen_pin_plan(
            total_device_bytes=eff_total_mem,
            dp_size=dp_size,
            layer_frozen_bytes=layer_frozen_bytes,
            nonlayer_frozen_bytes=nonlayer_frozen_bytes,
            hidden_size=_model_hidden_size(model),
            tokens_per_rank=tokens_per_rank,
        )
        streamed_active = False
        if (
            (pin_plan.pin_layers > 0 or pin_plan.pin_nonlayers or pin_plan.reshard_after_forward)
            and dp_replicate_size == 1
            and env_flag("HALO_FROZEN_STREAMER", True)
        ):
            streamer_dp_mesh = build_dp_mesh(dp_size, dp_replicate_size=dp_replicate_size, dp_group=dp_group)
            _streamer, streamed_ignored = install_frozen_layer_streamer(
                list(layers),
                pin_count=pin_plan.pin_layers,
                dp_group=streamer_dp_mesh.get_group(),
                dp_size=dp_size,
                dp_rank=streamer_dp_mesh.get_local_rank(),
            )
            if streamed_ignored:
                streamed_active = True
                seen_ids: set[int] = set()
                for p in streamed_ignored:
                    if p not in caller_ignored_set and id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        pinned_frozen.append(p)
                for layer in layers:
                    for p in layer.parameters():
                        if not p.requires_grad and p not in caller_ignored_set and p.is_cuda and id(p) not in seen_ids:
                            seen_ids.add(id(p))
                            pinned_frozen.append(p)
                if pin_plan.pin_nonlayers:
                    for p in model.parameters():
                        if (
                            not p.requires_grad
                            and p not in caller_ignored_set
                            and p.is_cuda
                            and id(p) not in layer_param_ids
                            and id(p) not in tower_param_ids
                            and id(p) not in seen_ids
                        ):
                            seen_ids.add(id(p))
                            pinned_frozen.append(p)
                    reshard_after_forward = False
                    pinned_layer_count = len(layers)
                    pinned_nonlayers_flag = True
                else:
                    reshard_after_forward = True
                    pinned_layer_count = len(layers)
                    pinned_nonlayers_flag = False
                if is_global_main_process():
                    logger.info(
                        f"  FrozenLayerWeightStreamer active: {pin_plan.pin_layers}/{len(layers)} pinned + "
                        f"{len(layers) - pin_plan.pin_layers} double-buffered streamed "
                        f"(pin_nonlayers={pin_plan.pin_nonlayers}, root_reshard={reshard_after_forward}, "
                        f"tokens/rank={tokens_per_rank})"
                    )
        if not streamed_active:
            if pin_plan.pin_layers > 0 or pin_plan.pin_nonlayers:
                for li in range(pin_plan.pin_layers):
                    for p in layers[li].parameters():
                        if not p.requires_grad and p not in caller_ignored_set and p.is_cuda:
                            pinned_frozen.append(p)
                if pin_plan.pin_nonlayers:
                    for p in model.parameters():
                        if (
                            not p.requires_grad
                            and p not in caller_ignored_set
                            and p.is_cuda
                            and id(p) not in layer_param_ids
                            and id(p) not in tower_param_ids
                        ):
                            pinned_frozen.append(p)
                reshard_after_forward = pin_plan.reshard_after_forward
                pinned_layer_count = pin_plan.pin_layers
                pinned_nonlayers_flag = pin_plan.pin_nonlayers
                if is_global_main_process():
                    pin_gib = sum(p.numel() * p.element_size() for p in pinned_frozen) / (1024**3)
                    logger.info(
                        f"  Memory-aware FSDP2 frozen pinning: pinned {pin_plan.pin_layers}/{len(layers)} "
                        f"layers + nonlayers={pin_plan.pin_nonlayers} ({pin_gib:.2f} GiB), "
                        f"reshard_after_forward={reshard_after_forward} (tokens/rank={tokens_per_rank})"
                    )
            elif pin_plan.reshard_after_forward:
                reshard_after_forward = True
                if is_global_main_process():
                    frozen_gib = (nonlayer_frozen_bytes + sum(layer_frozen_bytes)) / (1024**3)
                    logger.info(
                        f"  Auto-enabling FSDP2 reshard_after_forward=True with explicit layer prefetch "
                        f"(frozen FSDP base {frozen_gib:.1f} GiB > 40% of {total_mem / 2**30:.1f} GiB GPU)"
                    )
    if (
        not pinned_frozen
        and not reshard_after_forward
        and dp_size >= 2
        and torch.cuda.is_available()
        and fsdp_pin_frozen_enabled()
    ):
        total_mem = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        cand = [
            p for p in model.parameters() if not p.requires_grad and p not in caller_ignored_set and p.is_cuda
        ]
        cand_bytes = sum(p.numel() * p.element_size() for p in cand)
        if 0 < cand_bytes <= int(0.15 * total_mem):
            pinned_frozen = cand
            if is_global_main_process():
                logger.info(
                    f"  Memory-aware FSDP2 frozen pinning: pinned {len(cand)} compact frozen params "
                    f"({cand_bytes / 2**30:.2f} GiB)"
                )
    effective_ignored = caller_ignored + pinned_frozen
    auto_lpu: int | None = None
    if not reshard_after_forward and dp_size >= 2 and torch.cuda.is_available() and layers:
        eff_set = IdentityParamSet(effective_ignored)
        unignored_layer_bytes = sum(
            p.numel() * p.element_size()
            for layer in layers
            for p in layer.parameters()
            if p not in eff_set
        )
        auto_lpu = resolve_auto_layers_per_unit(
            reshard_after_forward=reshard_after_forward,
            avg_unignored_layer_bytes=unignored_layer_bytes // len(layers),
            num_layers=len(layers),
        )
    dp_mesh = (
        streamer_dp_mesh
        if streamer_dp_mesh is not None
        else build_dp_mesh(dp_size, dp_replicate_size=dp_replicate_size, dp_group=dp_group)
    )
    _apply_fsdp2(
        model,
        dp_mesh,
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=(
            f"HSDP {dp_replicate_size}×{dp_size // dp_replicate_size} (replicate×shard)"
            if dp_replicate_size > 1
            else "1D full-shard"
        ),
        ignored_params=effective_ignored or None,
        reshard_after_forward=reshard_after_forward,
        layers_per_unit=auto_lpu,
        pinned_layer_count=pinned_layer_count,
        pin_nonlayers=pinned_nonlayers_flag,
    )
    # Only broadcast caller-provided replicated params (not immutable pretrained frozen weights we pinned).
    replicated = IdentityParamSet(caller_ignored if ignored_params_replicated else ())
    broadcast = _start_replicas_identical(model, dp_mesh, replicated)
    if broadcast and is_global_main_process():
        logger.info(f"  ✓ {broadcast} replicated parameters start from their first copy")
    return True


def apply_fsdp2_for_tp(
    model: nn.Module,
    device_mesh: DeviceMesh,
    *,
    compute_dtype: torch.dtype,
    fp32_reduce: bool,
    dp_size: int,
    ignored_params: list[nn.Parameter] | None = None,
    reshard_after_forward: bool = False,
) -> bool:
    """Wrap the DP dimension of a TP run over ``device_mesh``, the one its params are sharded on; returns whether it
    ran. ``dp_size`` is the caller's ``data_parallel_size``, never ``world // tp_size``. ``ignored_params`` are EP
    modules, which sync themselves."""
    if dp_size <= 1:
        logger.info("  DP=1 under TP: no FSDP2 wrap (DTensor and EP sync carry the gradients)")
        return False

    _require_single_device_params(model)

    if MeshDim.DP not in mesh_dim_names(device_mesh):
        raise RuntimeError(
            f"TP+DP (dp_size={dp_size}) requires a device mesh with a {MeshDim.DP!r} dimension, but the "
            f"model's mesh has {mesh_dim_names(device_mesh)}. Rebuild the mesh via "
            f"build_dp_tp_mesh — training without DP grad sync silently diverges."
        )

    _apply_fsdp2(
        model,
        device_mesh[MeshDim.DP],
        compute_dtype=compute_dtype,
        fp32_reduce=fp32_reduce,
        topology=f"DP×TP {dp_size}×{device_mesh[MeshDim.TP].size()}",
        ignored_params=ignored_params,
        reshard_after_forward=reshard_after_forward,
    )
    return True


def fsdp2_modules(model: nn.Module) -> list[FSDPModule]:
    """Every ``fully_shard``-wrapped module under ``model``, as a list so the per-window toggle can cache it."""
    return [module for module in model.modules() if isinstance(module, FSDPModule)]


def reshard_fsdp2_modules(model: nn.Module) -> None:
    """Re-register every FSDP2 module's sharded DTensor params before a state-dict API call (per-rank). An eval forward
    leaves the transient unsharded params registered: ``get_optimizer_state_dict`` maps params by identity
    (``KeyError: 0``) and ``set_model_state_dict`` would write into buffers the next unshard discards."""
    for module in fsdp2_modules(model):
        module.reshard()


def fsdp2_param_groups(model: nn.Module) -> list[FSDPParamGroup]:
    """Each ``fully_shard`` module's parameter group, once each (a multi-layer unit's layers share one)."""
    groups = (module._get_fsdp_state()._fsdp_param_group for module in fsdp2_modules(model))
    return list({id(group): group for group in groups if group is not None}.values())


def _holds_unsharded_grad(group: FSDPParamGroup) -> bool:
    """Whether a parameter of ``group`` holds a gradient FSDP2 has not reduce-scattered onto its shard: autograd's
    on the unsharded parameter, or the accumulator a ``set_requires_gradient_sync(False)`` microstep keeps."""
    return any(
        hasattr(fsdp_param, "_unsharded_param")
        and (fsdp_param.unsharded_param.grad is not None or fsdp_param.unsharded_accumulated_grad is not None)
        for fsdp_param in group.fsdp_params
    )


def complete_fsdp2_post_backward(groups: list[FSDPParamGroup]) -> int:
    """COLLECTIVE where a group reduces: run FSDP2's post-backward on every group a finished backward left gathered or
    holding an unsharded gradient, then make the current stream wait on the reductions; returns how many
    reduce-scattered. Which groups reduce follows rank-local gradient state, so every rank must run each layer equally
    often per backward. A one-module group whose hooks run inside a reentrant checkpoint (a nested group inside a
    checkpointed layer, or a module whose call the checkpoint wraps) and which runs K>1 times in one backward gets
    FSDP2's post-backward hook in only one recompute. The others find it PRE_BACKWARD, re-gather it and accumulate into
    the unsharded gradient, and the root's final callback skips it as POST_BACKWARD: K-1 contributions never reach the
    sharded gradient, and the gathered params outlive the optimizer step. transformers' ``GradientCheckpointingLayer``
    checkpoints ``forward``, inside its own group's hooks, so each of its forwards is hooked. A multi-layer unit's group
    is finished by the callback's later visit. Since ``post_backward`` is idempotent and honours the window flags, this
    is a no-op wherever every forward was hooked."""
    pending = [group for group in groups if group.is_unsharded or _holds_unsharded_grad(group)]
    busy = [
        f"{group!r}: {group._training_state.name}" for group in pending if group._training_state != TrainingState.IDLE
    ]
    if busy:
        raise RuntimeError(
            f"complete_fsdp2_post_backward ran while FSDP2 groups were mid-pass ({busy[:4]}): it finishes a "
            f"backward whose root final callback has already run, never one in flight."
        )
    reducing = [group for group in pending if group.reduce_grads and _holds_unsharded_grad(group)]
    for group in pending:
        with group.use_training_state(TrainingState.IDLE):
            group.post_backward()
    # The root final callback's tail: each group's reduce and HSDP all-reduce, then the last reduce-scatter,
    # whose input buffer stays referenced until the stream has consumed it.
    for group in pending:
        group.finalize_backward()
    for comm_ctx in {id(group.comm_ctx): group.comm_ctx for group in pending}.values():
        reduce_scatter = comm_ctx.reduce_scatter_state
        if reduce_scatter is None:
            continue
        if reduce_scatter.event is not None:
            comm_ctx.device_handle.current_stream().wait_event(reduce_scatter.event)
        comm_ctx.reduce_scatter_state = None
    return len(reducing)


def reject_unfinished_fsdp2_backward(groups: list[FSDPParamGroup]) -> None:
    """Raise if a group's post-backward is undone after :func:`complete_fsdp2_post_backward`: an unreduced gradient is
    missing from what the clip and optimizer read, and a group left gathered feeds the next forward params the step
    never reached. Rank-local, so a leftover on some ranks raises there while peers wait in the next collective."""
    unreduced = [repr(group) for group in groups if group.reduce_grads and _holds_unsharded_grad(group)]
    gathered = [repr(group) for group in groups if group.reshard_after_backward and group.is_unsharded]
    if not unreduced and not gathered:
        return
    raise RuntimeError(
        f"FSDP2 post-backward left undone after complete_fsdp2_post_backward: {len(unreduced)} group(s) still "
        f"hold an unreduced gradient {unreduced[:4]} and {len(gathered)} armed to reshard are still gathered "
        f"{gathered[:4]}. Training on would step sharded gradients missing those contributions. Either a "
        f"backward ran outside the trainer's training_step, or the FSDP2 internals the completion drives "
        f"(FSDPParamGroup.post_backward and the unsharded gradients it reduces) changed in torch "
        f"{torch.__version__}."
    )
