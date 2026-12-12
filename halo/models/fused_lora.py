"""Idempotent PEFT LoRA ``Linear.forward`` patch routing eligible frozen-base adapters to fused cuBLAS epilogues."""

from __future__ import annotations

import functools

import peft.tuners.lora.layer as peft_lora_layer
import torch
import torch.nn as nn

from halo.kernels.fused_lora import _FusedFrozenLoRALinearPhilox, fused_frozen_lora_linear, fused_lora_enabled
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_ATTR = "_halo_fused_lora_patched"


def _is_plain_cuda_tensor(t: torch.Tensor) -> bool:
    return t.is_cuda and not t.is_meta and type(t.data) is torch.Tensor


def _try_fused_peft_lora_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor | None:
    if args or kwargs or not fused_lora_enabled():
        return None
    if self.merged or self.disable_adapters or len(self.active_adapters) != 1:
        return None
    base = self.base_layer
    if type(base) is not nn.Linear or base._forward_hooks or base._forward_pre_hooks:
        return None
    w_base = base.weight
    if w_base.requires_grad:
        return None
    adapter = self.active_adapters[0]
    if adapter not in self.lora_A:
        return None
    if getattr(self, "use_dora", {}).get(adapter, False):
        return None
    dropout = self.lora_dropout[adapter]
    if not isinstance(dropout, (nn.Identity, nn.Dropout)):
        return None
    mod_a = self.lora_A[adapter]
    mod_b = self.lora_B[adapter]
    if (
        type(mod_a) is not nn.Linear
        or type(mod_b) is not nn.Linear
        or mod_a.bias is not None
        or mod_b.bias is not None
        or mod_a._forward_hooks
        or mod_b._forward_hooks
    ):
        return None
    w_a = mod_a.weight
    w_b = mod_b.weight
    b_base = base.bias
    dtype = x.dtype
    if (
        dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or not _is_plain_cuda_tensor(x)
        or not _is_plain_cuda_tensor(w_base)
        or not _is_plain_cuda_tensor(w_a)
        or not _is_plain_cuda_tensor(w_b)
        or w_base.dtype != dtype
        or w_a.dtype != dtype
        or w_b.dtype != dtype
        or (b_base is not None and (not _is_plain_cuda_tensor(b_base) or b_base.dtype != dtype))
    ):
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != dtype:
        return None
    scaling = self.scaling[adapter]
    if isinstance(scaling, torch.Tensor):
        return None
    has_active_dropout = isinstance(dropout, nn.Dropout) and dropout.p > 0.0 and dropout.training
    if has_active_dropout:
        drop_p = float(dropout.p)
        if (
            drop_p < 1.0
            and dtype in (torch.bfloat16, torch.float16)
            and (x.numel() // max(1, x.shape[-1])) >= 4096
        ):
            return _FusedFrozenLoRALinearPhilox.apply(x, w_base, b_base, w_a, w_b, float(scaling), drop_p)
        return fused_frozen_lora_linear(x, w_base, b_base, w_a, w_b, float(scaling), x_drop=dropout(x))
    return fused_frozen_lora_linear(x, w_base, b_base, w_a, w_b, float(scaling), x_drop=None)


def apply_fused_lora_patch() -> None:
    """Idempotently patch ``peft.tuners.lora.layer.Linear.forward`` through :func:`patch_layer_forward`."""
    lora_cls = peft_lora_layer.Linear
    if getattr(lora_cls.forward, _PATCHED_ATTR, False):
        return
    original_forward = lora_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x: torch.Tensor, *args, **kwargs):
        fused = _try_fused_peft_lora_forward(self, x, *args, **kwargs)
        if fused is not None:
            return fused
        return original_forward(self, x, *args, **kwargs)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(lora_cls, forward)
