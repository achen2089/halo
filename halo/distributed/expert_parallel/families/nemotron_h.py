"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_lora import (
    dead_add,
    recompute_elision_enabled,
    skip_forward_linear_module,
    try_fused_relu2_lora_mlp,
)
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.moe_router import fp32_out_linear, fused_moe_router_enabled, supports_fp32_out_linear
from halo.kernels.relu2 import fused_relu2, fused_relu2_enabled
from halo.kernels.sonic_moe import (
    quack_relu2_mlp,
    sonic_moe_enabled,
    sonic_moe_relu2_ffn,
    sonic_moe_relu2_lora_ffn,
    supports_quack_relu2_mlp,
    supports_sonic_moe_relu2,
    warm_sonic_moe_relu2,
)
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import NEMOTRON_H


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _shared_overlap_enabled(self) -> bool:
        return env_flag("HALO_EP_SHARED_OVERLAP", True)

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        if tokens.is_cuda and fused_relu2_enabled():
            return fused_relu2(tokens)
        with torch.amp.autocast("cuda", enabled=False):
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        if fused_moe_router_enabled() and supports_fp32_out_linear(flat, self.gate.weight):
            return fp32_out_linear(flat, self.gate.weight)
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(flat.float(), self.gate.weight.float())

    def _dispatch_compute_combine_shared(
        self,
        flat: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        input_dtype: torch.dtype,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor] | None,
    ) -> torch.Tensor:
        fc2 = self.fc2_latent_proj
        scope = active_recompute_scope()
        if (
            shared_fn is not None
            and flat.is_cuda
            and scope is not None
            and scope.is_recompute
            and recompute_elision_enabled()
        ):
            if self._shared_overlap_enabled():
                side = self._shared_overlap_stream(flat.device)
                current = torch.cuda.current_stream()
                side.wait_stream(current)
                with torch.cuda.stream(side):
                    sh_out = self._run_shared_experts_fast(flat, orig_shape, shared_fn, elide_output=True)
                fc1_out = skip_forward_linear_module(self.fc1_latent_proj, flat) if not self.dispatcher._noop else None
                if fc1_out is None:
                    fc1_out = self.fc1_latent_proj(flat)
                combined = EPMoELayerBase._dispatch_compute_combine(self, fc1_out, experts, weights, input_dtype)
                fc2_out = skip_forward_linear_module(self.fc2_latent_proj, combined, out_shape=tuple(orig_shape))
                if fc2_out is None:
                    fc2_out = self.fc2_latent_proj(combined).view(*orig_shape)
                current.wait_stream(side)
                sh_out.record_stream(current)
            else:
                fc1_out = skip_forward_linear_module(self.fc1_latent_proj, flat) if not self.dispatcher._noop else None
                if fc1_out is None:
                    fc1_out = self.fc1_latent_proj(flat)
                combined = EPMoELayerBase._dispatch_compute_combine(self, fc1_out, experts, weights, input_dtype)
                fc2_out = skip_forward_linear_module(self.fc2_latent_proj, combined, out_shape=tuple(orig_shape))
                if fc2_out is None:
                    fc2_out = self.fc2_latent_proj(combined).view(*orig_shape)
                sh_out = self._run_shared_experts_fast(flat, orig_shape, shared_fn, elide_output=True)
            return dead_add(fc2_out, sh_out)
        fc2_is_identity = isinstance(fc2, nn.Identity)
        fc2_is_plain_linear = (
            type(fc2) is nn.Linear
            and fc2.bias is None
            and not fc2._forward_hooks
            and not fc2._forward_pre_hooks
        )
        if shared_fn is None or not flat.is_cuda or not (fc2_is_identity or fc2_is_plain_linear):
            return super()._dispatch_compute_combine_shared(
                flat, experts, weights, input_dtype, orig_shape, shared_fn
            )
        if self._shared_overlap_enabled():
            side = self._shared_overlap_stream(flat.device)
            current = torch.cuda.current_stream()
            side.wait_stream(current)
            with torch.cuda.stream(side):
                shared = self._run_shared_experts_fast(flat, orig_shape, shared_fn, elide_output=False)
            combined = EPMoELayerBase._dispatch_compute_combine(
                self, self.fc1_latent_proj(flat), experts, weights, input_dtype
            )
            current.wait_stream(side)
            shared.record_stream(current)
        else:
            combined = EPMoELayerBase._dispatch_compute_combine(
                self, self.fc1_latent_proj(flat), experts, weights, input_dtype
            )
            shared = self._run_shared_experts_fast(flat, orig_shape, shared_fn, elide_output=False)
        if fc2_is_identity:
            return combined.view(*orig_shape) + shared
        w = fc2.weight
        if (
            type(w.data) is torch.Tensor
            and combined.dtype == shared.dtype == w.dtype
            and not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != combined.dtype)
        ):
            shared_2d = shared.reshape(-1, shared.shape[-1])
            combined_2d = combined.reshape(-1, combined.shape[-1])
            return torch.addmm(shared_2d, combined_2d, w.t()).view(*orig_shape)
        return fc2(combined).view(*orig_shape) + shared

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def _run_shared_experts_fast(
        self,
        flat: torch.Tensor,
        orig_shape: torch.Size,
        shared_fn: Callable[[], torch.Tensor],
        *,
        elide_output: bool = False,
    ) -> torch.Tensor:
        se = self.shared_experts
        up = getattr(se, "up_proj", None)
        dn = getattr(se, "down_proj", None)
        if (
            type(up) is nn.Linear
            and type(dn) is nn.Linear
            and up.bias is None
            and dn.bias is None
            and not up._forward_hooks
            and not dn._forward_hooks
            and type(up.weight.data) is torch.Tensor
            and type(dn.weight.data) is torch.Tensor
            and flat.shape[0] >= 12288
            and supports_quack_relu2_mlp(flat, up.weight, dn.weight)
        ):
            return quack_relu2_mlp(flat, up.weight, dn.weight, elide_output=elide_output).view(*orig_shape)
        if up is not None and dn is not None:
            lora_mlp = try_fused_relu2_lora_mlp(flat, up, dn, elide_output=elide_output)
            if lora_mlp is not None:
                return lora_mlp.view(*orig_shape)
        if elide_output:
            sh_mid = fused_relu2(up(flat)) if fused_relu2_enabled() else se.act_fn(up(flat))
            sh_out = skip_forward_linear_module(dn, sh_mid, out_shape=tuple(orig_shape))
            return sh_out if sh_out is not None else dn(sh_mid).view(*orig_shape)
        return shared_fn()

    def _sonic_lora_dropout_p(self) -> float | None:
        if not (self._expert_adapters_enabled and self._expert_lora_attrs == frozenset({"up_proj", "down_proj"})):
            return None
        if self.up_proj.requires_grad or self.down_proj.requires_grad:
            return None
        if not (hasattr(self, "up_proj_lora_A") and hasattr(self, "down_proj_lora_A")):
            return None
        drop = getattr(self, "expert_lora_dropout", None)
        if drop is None or isinstance(drop, nn.Identity):
            return 0.0
        if isinstance(drop, nn.Dropout):
            p = float(drop.p) if (self.training and drop.p > 0.0) else 0.0
            return p if p < 1.0 else None
        return None

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        was_warmed = self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not was_warmed and self._expert_kernels_warmed and self._lowp is None and sonic_moe_enabled():
            se = self.shared_experts
            sh_h = se.up_proj.in_features if type(se.up_proj) is nn.Linear else 0
            sh_i = se.up_proj.out_features if type(se.up_proj) is nn.Linear else 0
            drop_p = self._sonic_lora_dropout_p()
            lora_r = int(self.up_proj_lora_A.shape[-1]) if drop_p is not None else 0
            if lora_r > 0 or not (self._expert_adapters_enabled and self._expert_lora_attrs):
                with (
                    torch.inference_mode(False),
                    torch.enable_grad(),
                    torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
                ):
                    warm_sonic_moe_relu2(
                        self.experts_per_rank,
                        hidden,
                        self._expert_intermediate_width(),
                        top_k,
                        device,
                        dtype,
                        lora_rank=lora_r,
                        lora_dropout=float(drop_p or 0.0),
                        shared_hidden=sh_h,
                        shared_intermediate=sh_i,
                    )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if self._lowp is None and sonic_moe_enabled():
            lora_drop_p = self._sonic_lora_dropout_p()
            use_lora = lora_drop_p is not None
            use_full = not (self._expert_adapters_enabled and self._expert_lora_attrs)
            if use_full or use_lora:
                up_w = self.up_proj.to(output_dtype)
                dn_w = self.down_proj.to(output_dtype)
                tok = tokens.to(output_dtype)
                counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
                active_m = sum(counts) if counts is not None else int(experts.numel())
                min_tokens = 16384
                if supports_sonic_moe_relu2(tok, up_w, dn_w, total_m=active_m, min_tokens=min_tokens):
                    sorted_token_idx, sorted_weights, _sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
                        experts, weights, self.experts_per_rank, counts
                    )
                    scope = active_recompute_scope()
                    dispatcher = getattr(self, "dispatcher", None)
                    elide_out = (
                        scope is not None
                        and scope.is_recompute
                        and recompute_elision_enabled()
                        and dispatcher is not None
                        and not getattr(dispatcher, "_noop", True)
                    )
                    if use_lora:
                        return sonic_moe_relu2_lora_ffn(
                            tok,
                            sorted_weights,
                            up_w,
                            self.up_proj_lora_A.to(output_dtype),
                            self.up_proj_lora_B.to(output_dtype),
                            dn_w,
                            self.down_proj_lora_A.to(output_dtype),
                            self.down_proj_lora_B.to(output_dtype),
                            float(self.expert_lora_scaling),
                            offs,
                            sorted_token_idx,
                            inv_map,
                            elide_output=elide_out,
                            dropout_p=float(lora_drop_p),
                        )
                    return sonic_moe_relu2_ffn(
                        tok,
                        sorted_weights,
                        up_w,
                        dn_w,
                        offs,
                        sorted_token_idx,
                        inv_map,
                        elide_output=elide_out,
                    )
        return super()._compute_experts_grouped(
            tokens, experts, weights, output_dtype, recv_counts=recv_counts
        )

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )
