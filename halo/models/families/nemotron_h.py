"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document (running on the fused Triton SSD scan on CUDA), fused grouped gated RMSNorm and relu2 activations, and the
two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream signature fails loud.
The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
import weakref
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.env import env_flag
from halo.kernels.fused_gated_rmsnorm_linear import _FusedGatedRMSNormFrozenLoRA, _FusedGatedRMSNormLinear
from halo.kernels.fused_lora import (
    _extract_frozen_lora_with_drop,
    _graph_seeds,
    recompute_elision_enabled,
    skip_forward_linear_module,
)
from halo.kernels.grouped_gated_rmsnorm import (
    grouped_gated_rmsnorm,
    grouped_gated_rmsnorm_enabled,
    supports_grouped_gated_rmsnorm,
    warm_grouped_gated_rmsnorm_kernel,
)
from halo.kernels.mamba2_ssd import (
    mamba2_kernel_enabled,
    mamba2_ssd_chunk_scan,
    supports_mamba2_ssd,
    warm_mamba2_ssd_kernels,
)
from halo.kernels.relu2 import fused_relu2, fused_relu2_enabled, is_relu2_activation, warm_relu2_kernel
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)
_ACTIVE_MAMBA_MIXER = None
_MAMBA2_CUDAGRAPH_MAX_TOKENS = 2048
_SSD_GRAPHS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_SSD_SEEN: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


class _BlockBody(nn.Module):
    """Call the unwrapped forward, leaving FSDP hooks and gradient reduction outside graph capture."""

    def __init__(self, block, forward):
        super().__init__()
        self.block = block
        self.original = forward

    def forward(self, x, **kwargs):
        return self.original(self.block, x, **kwargs)


def _capture_block(block, forward, kwargs, names, inputs):
    body = _BlockBody(block, forward)
    keys = tuple(k for k, v in kwargs.items() if isinstance(v, torch.Tensor))
    constants = {k: v for k, v in kwargs.items() if k not in keys}
    device = inputs[0].device
    samples = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inputs)
    seeds = torch.zeros(2, device=device, dtype=torch.int64)
    draws = 0

    def run(x, *args):
        nonlocal draws
        values = args[: len(keys)]
        state = dict(zip(names, args[len(keys) :], strict=True))
        dynamic = dict(zip(keys, values, strict=True))
        slots = iter(seeds.unbind())
        token = _graph_seeds.set(slots)
        try:
            y = torch.func.functional_call(body, state, (x,), constants | dynamic)
            draws = len(seeds) - len(tuple(slots))
            return y
        finally:
            _graph_seeds.reset(token)

    # Share scratch only within a forward/backward pair. Across layers capture order is F0,B0,F1,B1
    # but replay order is F0,F1,B1,B0; cross-layer sharing can overwrite live backward state.
    pool = torch.cuda.graph_pool_handle()
    with (
        torch.random.fork_rng(devices=[device.index]),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.is_autocast_enabled("cuda"), cache_enabled=False),
    ):
        graphed = torch.cuda.make_graphed_callables(
            run, samples, num_warmup_iters=2, allow_unused_input=True, pool=pool
        )
    return graphed, seeds, draws


def _block_graph(block, forward, x, kwargs):
    if (
        not block.training
        or not x.is_cuda
        or not x.requires_grad
        or x.dtype != torch.bfloat16
        # At 4096, staging FSDP weights costs more than the saved launches on H100.
        or not 1024 <= x.shape[0] * x.shape[1] <= 2048
        or not torch.is_grad_enabled()
        or active_recompute_scope() is not None
        or torch.cuda.is_current_stream_capturing()
        or getattr(block, "_halo_graph_busy", False)
        or not env_flag("HALO_MAMBA2_CUDAGRAPH", True)
        or not mamba2_kernel_enabled()
        or kwargs.get("cache") is not None
        or kwargs.get("past_key_values") is not None
        or kwargs.get("use_cache")
    ):
        return None
    if any(v is not None and not isinstance(v, torch.Tensor | bool | int | float | str) for v in kwargs.values()):
        return None
    # FSDP can replace its unsharded views on each forward. Explicit graph inputs refresh both trainable
    # and frozen parameters at replay, while returning gradients to this iteration's autograd leaves.
    state = list(block.named_parameters()) + list(block.named_buffers())
    names = tuple("block." + name for name, _ in state)
    dynamic = tuple(v for v in kwargs.values() if isinstance(v, torch.Tensor))
    inputs = (x, *dynamic, *(v for _, v in state))
    if any(t.device != x.device or type(t.data) is not torch.Tensor for t in inputs):
        return None
    signature = (
        x.device,
        torch.cuda.current_stream(x.device).cuda_stream,
        torch.is_autocast_enabled("cuda"),
        tuple((k, None if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()),
        tuple(k for k, v in kwargs.items() if isinstance(v, torch.Tensor)),
        tuple((t.shape, t.dtype, t.requires_grad) for t in inputs),
        names,
        tuple((m.training, m.p) for m in block.modules() if isinstance(m, nn.Dropout)),
        tuple((tuple(m.active_adapters), m.disable_adapters, m.merged) for m in block.modules() if hasattr(m, "lora_A")),
    )
    if getattr(block, "_halo_graph_signature", None) != signature:
        block._halo_graph_signature = signature
        block._halo_graph_data = None
        return None
    if block._halo_graph_data is None:
        block._halo_graph_data = _capture_block(block, forward, kwargs, names, inputs)
    graph, seeds, draws = block._halo_graph_data
    if draws:
        # Same CPU stream and draw count as eager PEFT; captured Triton kernels dereference device seeds.
        fresh = torch.randint(0, (1 << 62) - 1, (draws,), dtype=torch.int64, device="cpu")
        seeds[:draws].copy_(fresh, non_blocking=True)
    result = graph(*inputs)
    block._halo_block_replays = getattr(block, "_halo_block_replays", 0) + 1
    block._halo_graph_busy = True

    def released(grad):
        block._halo_graph_busy = False
        return grad

    result.register_hook(released)
    return result.clone()


class _GraphedSSDModule(nn.Module):
    """Stateless wrapper captured per-mixer by ``torch.cuda.make_graphed_callables`` for small-token SSD scans."""

    def __init__(
        self,
        *,
        chunk_size: int,
        dt_softplus: bool,
        dt_limit: tuple[float, float],
        has_d: bool,
        has_dt_bias: bool,
        has_seq_idx: bool,
    ):
        super().__init__()
        self._chunk_size = chunk_size
        self._dt_softplus = dt_softplus
        self._dt_limit = dt_limit
        self._has_d = has_d
        self._has_dt_bias = has_dt_bias
        self._has_seq_idx = has_seq_idx

    def forward(self, *ts: torch.Tensor) -> torch.Tensor:
        x_, dt_, a_, b_, c_ = ts[:5]
        idx_ = 5
        d_ = ts[idx_] if self._has_d else None
        if self._has_d:
            idx_ += 1
        dtb_ = ts[idx_] if self._has_dt_bias else None
        if self._has_dt_bias:
            idx_ += 1
        sq_ = ts[idx_] if self._has_seq_idx else None
        with torch.autocast("cuda", enabled=False):
            y_, _ = mamba2_ssd_chunk_scan(
                x_,
                dt_,
                a_,
                b_,
                c_,
                chunk_size=self._chunk_size,
                D=d_,
                dt_bias=dtb_,
                initial_states=None,
                dt_softplus=self._dt_softplus,
                dt_limit=self._dt_limit,
                seq_idx=sq_,
            )
        return y_

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25
_GATED_NORM_PATCHED_ATTR = "_halo_grouped_gated_rmsnorm"
_QUACK_NORM_PATCHED_ATTR = "_halo_quack_rmsnorm"
_MLP_RELU2_PATCHED_ATTR = "_halo_mlp_relu2"


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16. On CUDA takes the fused
    Triton SSD kernel natively (with device-side ``seq_idx`` resets and no host sync on training rows)."""
    if mamba2_kernel_enabled() and supports_mamba2_ssd(hidden_states, B, chunk_size):
        if seq_idx is not None and (initial_states is not None or return_final_states):
            layout = _row_layout(seq_idx)
            if sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
        mixer = _ACTIVE_MAMBA_MIXER
        if (
            env_flag("HALO_MAMBA2_CUDAGRAPH", True)
            and mixer is not None
            and initial_states is None
            and not return_final_states
            and hidden_states.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and _graph_seeds.get() is None
            and torch.is_grad_enabled()
            and not active_recompute_scope()
            and (hidden_states.shape[0] * hidden_states.shape[1]) <= _MAMBA2_CUDAGRAPH_MAX_TOKENS
        ):
            args_list = [hidden_states, dt, A, B, C]
            has_d = D is not None
            has_dtb = dt_bias is not None
            has_seq = seq_idx is not None
            if has_d:
                args_list.append(D)
            if has_dtb:
                args_list.append(dt_bias)
            if has_seq:
                args_list.append(seq_idx)
            gkey = (
                tuple(t.shape for t in args_list),
                tuple(t.dtype for t in args_list),
                tuple(bool(t.requires_grad) for t in args_list),
                int(chunk_size),
                bool(dt_softplus),
                tuple(dt_limit),
                has_d,
                has_dtb,
                has_seq,
            )
            gcache = _SSD_GRAPHS.get(mixer)
            if gcache is None:
                gcache = {}
                _SSD_GRAPHS[mixer] = gcache
            seen_d = _SSD_SEEN.get(mixer)
            if seen_d is None:
                seen_d = {}
                _SSD_SEEN[mixer] = seen_d
            graphed = gcache.get(gkey)
            if graphed is None:
                cnt = seen_d.get(gkey, 0) + 1
                seen_d[gkey] = cnt
                if cnt >= 2:
                    wrap = _GraphedSSDModule(
                        chunk_size=int(chunk_size),
                        dt_softplus=bool(dt_softplus),
                        dt_limit=tuple(dt_limit),
                        has_d=has_d,
                        has_dt_bias=has_dtb,
                        has_seq_idx=has_seq,
                    ).to(hidden_states.device)
                    samples = tuple(
                        t.detach().contiguous().clone().requires_grad_(True)
                        if t.requires_grad
                        else t.detach().contiguous().clone()
                        for t in args_list
                    )
                    torch.cuda.current_stream(hidden_states.device).synchronize()
                    graphed = torch.cuda.make_graphed_callables(wrap, samples, num_warmup_iters=3)
                    gcache[gkey] = graphed
            if graphed is not None:
                return graphed(*args_list)
        with torch.autocast(hidden_states.device.type, enabled=False):
            output, final_state = mamba2_ssd_chunk_scan(
                hidden_states,
                dt,
                A,
                B,
                C,
                chunk_size=chunk_size,
                D=D,
                dt_bias=dt_bias,
                initial_states=initial_states,
                dt_softplus=dt_softplus,
                dt_limit=dt_limit,
                seq_idx=seq_idx,
            )
        return (output, final_state) if return_final_states else output

    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        global _ACTIVE_MAMBA_MIXER
        prev = _ACTIVE_MAMBA_MIXER
        _ACTIVE_MAMBA_MIXER = self
        try:
            return original_forward(self, *args, **kwargs)
        finally:
            _ACTIVE_MAMBA_MIXER = prev

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


@functools.lru_cache(maxsize=1)
def _quack_rmsnorm():
    try:
        from quack.rmsnorm import rmsnorm  # noqa: PLC0415 — optional Hopper kernel dep
    except Exception:
        return None
    return rmsnorm


def _patch_nemotron_rmsnorm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNorm
    if getattr(norm_cls.forward, _QUACK_NORM_PATCHED_ATTR, False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states):
        if (
            env_flag("HALO_QUACK_RMSNORM", True)
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16)
            and self.weight.is_cuda
            and self.weight.dtype == hidden_states.dtype
            and type(self.weight.data) is torch.Tensor
            and torch.cuda.get_device_capability(hidden_states.device)[0] >= 9
        ):
            fn = _quack_rmsnorm()
            if fn is not None:
                orig_shape = hidden_states.shape
                x_2d = hidden_states.reshape(-1, orig_shape[-1])
                if not x_2d.is_contiguous():
                    x_2d = x_2d.contiguous()
                return fn(x_2d, self.weight, eps=float(self.variance_epsilon)).view(orig_shape)
        return original_forward(self, hidden_states)

    setattr(forward, _QUACK_NORM_PATCHED_ATTR, True)
    patch_layer_forward(norm_cls, forward)


def _patch_gated_rmsnorm() -> None:
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    if getattr(norm_cls.forward, _GATED_NORM_PATCHED_ATTR, False):
        return
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if (
            grouped_gated_rmsnorm_enabled()
            and not getattr(self, "norm_before_gate", False)
            and supports_grouped_gated_rmsnorm(hidden_states, self.group_size)
            and self.weight.is_cuda
            and type(self.weight.data) is torch.Tensor
        ):
            if (
                env_flag("HALO_FUSED_GATED_NORM_LINEAR", True)
                and getattr(self, "_halo_fused_out_proj", None) is not None
                and torch.is_grad_enabled()
                and gate is not None
                and (hidden_states.numel() // max(1, hidden_states.shape[-1])) >= 4096
            ):
                self._halo_pending_norm_in = (hidden_states, gate)
                return hidden_states
            return grouped_gated_rmsnorm(hidden_states, gate, self.weight, self.group_size, self.variance_epsilon)
        return original_forward(self, hidden_states, gate=gate)

    setattr(forward, _GATED_NORM_PATCHED_ATTR, True)
    patch_layer_forward(norm_cls, forward)


def _patch_mlp_relu2() -> None:
    mlp_cls = nemotron_modeling.NemotronHMLP
    if getattr(mlp_cls.forward, _MLP_RELU2_PATCHED_ATTR, False):
        return
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        use_fused = getattr(self, "_halo_is_relu2", None)
        if use_fused is None:
            use_fused = is_relu2_activation(self.act_fn)
            self._halo_is_relu2 = use_fused
        if use_fused and x.is_cuda and fused_relu2_enabled():
            return self.down_proj(fused_relu2(self.up_proj(x)))
        return original_forward(self, x)

    setattr(forward, _MLP_RELU2_PATCHED_ATTR, True)
    patch_layer_forward(mlp_cls, forward)


def warm_nemotron_mamba_kernels(model: nn.Module) -> None:
    """Compile the Mamba-2 SSD, grouped gated RMSNorm and relu2 Triton kernels at load so no step compiles one."""
    if not torch.cuda.is_available():
        return
    ssd_layouts: set[tuple] = set()
    norm_layouts: set[tuple] = set()
    relu2_layouts: set[tuple] = set()
    for module in model.modules():
        if isinstance(module, nemotron_modeling.NemotronHMamba2Mixer):
            w = module.in_proj.weight
            if w.is_cuda and type(w.data) is torch.Tensor:
                ssd_layouts.add(
                    (
                        w.device,
                        w.dtype,
                        module.num_heads,
                        module.n_groups,
                        module.head_dim,
                        module.ssm_state_size,
                        module.chunk_size,
                    )
                )
        elif isinstance(module, nemotron_modeling.NemotronHRMSNormGated):
            w = module.weight
            if w.is_cuda and type(w.data) is torch.Tensor:
                norm_layouts.add((w.device, w.dtype, w.dtype, w.shape[0], module.group_size, module.variance_epsilon))
                if w.dtype != torch.float32:
                    norm_layouts.add(
                        (w.device, torch.float32, w.dtype, w.shape[0], module.group_size, module.variance_epsilon)
                    )
        elif isinstance(module, nemotron_modeling.NemotronHMLP) and is_relu2_activation(module.act_fn):
            w = module.up_proj.weight
            if w.is_cuda and type(w.data) is torch.Tensor:
                relu2_layouts.add((w.device, w.dtype))

    if mamba2_kernel_enabled():
        for layout in sorted(ssd_layouts, key=str):
            warm_mamba2_ssd_kernels(*layout)
    if grouped_gated_rmsnorm_enabled():
        for layout in sorted(norm_layouts, key=str):
            warm_grouped_gated_rmsnorm_kernel(*layout)
    if fused_relu2_enabled():
        for layout in sorted(relu2_layouts, key=str):
            warm_relu2_kernel(*layout)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_block_recompute_elision() -> None:
    """Elide dead ``out_proj`` / ``o_proj`` forward GEMMs inside checkpoint recomputation of Mamba and Attention blocks."""

    def _wrap_proj_once(proj: nn.Module | None) -> None:
        if proj is None or getattr(proj, "_halo_recomp_elide_wrapped", False):
            return
        orig_fwd = proj.forward

        @functools.wraps(orig_fwd)
        def fwd(x, *a, **kw):
            if not a and not kw:
                scope = active_recompute_scope()
                if scope is not None and scope.is_recompute and recompute_elision_enabled():
                    skipped = skip_forward_linear_module(proj, x)
                    if skipped is not None:
                        return skipped
            return orig_fwd(x, *a, **kw)

        proj.forward = fwd
        proj._halo_recomp_elide_wrapped = True

    blk_cls = nemotron_modeling.NemotronHBlock
    orig_blk_fwd = blk_cls.forward

    def _wire_mamba_norm_out(mixer) -> None:
        if getattr(mixer, "_halo_norm_out_wired", False):
            return
        norm = getattr(mixer, "norm", None)
        proj = getattr(mixer, "out_proj", None)
        if norm is None or proj is None:
            return
        mixer._halo_norm_out_wired = True
        # A direct module assignment would register out_proj twice and change the FSDP state dict.
        norm._halo_fused_out_proj = True
        orig_proj_fwd = proj.forward

        @functools.wraps(orig_proj_fwd)
        def fused_out_fwd(x, *a, **kw):
            pending = getattr(norm, "_halo_pending_norm_in", None)
            scope = active_recompute_scope()
            elide = bool(scope is not None and scope.is_recompute and recompute_elision_enabled())
            if pending is not None:
                norm._halo_pending_norm_in = None
                if not a and not kw and x is pending[0]:
                    y_in, z_in = pending
                    if type(proj) is nn.Linear and not proj._forward_hooks and not proj._forward_pre_hooks:
                        w = proj.weight
                        if type(w.data) is torch.Tensor and w.is_cuda and w.dtype == y_in.dtype:
                            return _FusedGatedRMSNormLinear.apply(
                                y_in, z_in, norm.weight, w, proj.bias, norm.group_size, norm.variance_epsilon, elide
                            )
                    lp = _extract_frozen_lora_with_drop(proj, y_in.dtype)
                    if lp is not None:
                        return _FusedGatedRMSNormFrozenLoRA.apply(
                            y_in,
                            z_in,
                            norm.weight,
                            lp[0],
                            lp[1],
                            lp[2],
                            lp[3],
                            norm.group_size,
                            norm.variance_epsilon,
                            elide,
                            lp[4],
                        )
                    x = grouped_gated_rmsnorm(y_in, z_in, norm.weight, norm.group_size, norm.variance_epsilon)
            if not a and not kw and elide:
                skipped = skip_forward_linear_module(proj, x)
                if skipped is not None:
                    return skipped
            return orig_proj_fwd(x, *a, **kw)

        proj.forward = fused_out_fwd
        proj._halo_recomp_elide_wrapped = True

    @functools.wraps(orig_blk_fwd)
    def blk_fwd(self, hidden_states, *args, **kwargs):
        if self.block_type == "linear_attention" and not args:
            output = _block_graph(self, orig_blk_fwd, hidden_states, kwargs)
            if output is not None:
                return output
        if self.block_type in ("mamba", "linear_attention") and hidden_states.numel() // hidden_states.shape[-1] >= 4096:
            _wire_mamba_norm_out(self.mixer)
        elif self.block_type in ("attention", "full_attention"):
            scope = active_recompute_scope()
            if scope is not None and scope.is_recompute and recompute_elision_enabled():
                _wrap_proj_once(getattr(self.mixer, "o_proj", None))
        return orig_blk_fwd(self, hidden_states, *args, **kwargs)

    patch_layer_forward(blk_cls, blk_fwd)


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNorm.forward, ("self", "hidden_states"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(nemotron_modeling.NemotronHMLP.forward, ("self", "x"), patch)
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_nemotron_rmsnorm()
    _patch_gated_rmsnorm()
    _patch_mlp_relu2()
    _patch_block_recompute_elision()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_nemotron_mamba_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan onto the fused Triton SSD kernel, its grouped gated RMSNorm and relu2 "
            "MLPs, its time-step limit, Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
