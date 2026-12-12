"""Toolkit patches for Meta's Muse-Glimmer family: fused centered RMSNorm and sandwich residual norms, fused
QK-RMSNorm + scaling + RoPE + layout transpose, fused sigmoid attention gating, and chunked softcapped linear
cross-entropy without materializing ``[B*S, 202048]`` logits. Idempotent; a moved upstream signature fails loud."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
import transformers.models.muse_glimmer.modeling_muse_glimmer as muse_modeling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.fused_lora import (
    try_fused_dual_lora,
    try_fused_quad_lora,
    try_fused_sigmoid_mul_lora_out,
    try_fused_swiglu_lora_down,
)
from halo.kernels.lorafusion import (
    try_packed_lorafusion_norm_quad_attn,
    try_packed_lorafusion_norm_swiglu_mlp,
    try_packed_lorafusion_quad_attn,
    try_packed_lorafusion_sigmoid_mul_out,
    try_packed_lorafusion_swiglu_mlp,
    warm_packed_lorafusion_kernels,
)
from halo.kernels.muse_glimmer_ops import (
    fused_centered_rmsnorm,
    fused_chunked_softcapped_ce_loss,
    fused_postnorm_residual_add,
    fused_postnorm_residual_prenorm,
    fused_qk_norm_rope,
    fused_sigmoid_mul,
    muse_glimmer_kernels_enabled,
    supports_muse_glimmer_norm,
    supports_muse_glimmer_qk_rope,
    warm_muse_glimmer_ops,
)
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_muse_glimmer_patched"


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    """Plain Tensor/Parameter (excludes DTensor/meta/quantized subclasses without importing torch.distributed)."""
    return not tensor.is_meta and type(tensor.data) is torch.Tensor


def _is_fusable_centered_norm(module: nn.Module, x: torch.Tensor) -> bool:
    return (
        isinstance(module, muse_modeling.MuseGlimmerTextCenteredRMSNorm)
        and supports_muse_glimmer_norm(x)
        and _is_plain_tensor(module.weight)
        and module.weight.is_cuda
        and not module._forward_hooks
        and not module._forward_pre_hooks
    )


def _patch_centered_rmsnorm() -> None:
    norm_cls = muse_modeling.MuseGlimmerTextCenteredRMSNorm
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if muse_glimmer_kernels_enabled() and _is_fusable_centered_norm(self, x):
            return fused_centered_rmsnorm(x, self.weight, self.eps)
        return original_forward(self, x)

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(norm_cls, forward)


def _patch_text_attention() -> None:
    attn_cls = muse_modeling.MuseGlimmerTextAttention
    original_forward = attn_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cache=None,
        **kwargs,
    ):
        pending_norm = getattr(self, "_halo_pending_input_norm", None)
        if pending_norm is not None:
            self._halo_pending_input_norm = None
        if not (
            muse_glimmer_kernels_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and not self.qk_norm.with_scale
            and not self.qk_norm._forward_hooks
        ):
            if pending_norm is not None:
                hidden_states = fused_centered_rmsnorm(hidden_states, pending_norm[0], pending_norm[1])
            return original_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )

        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        wh = getattr(self, "_halo_weight_handle", None)
        quad = None
        if pending_norm is not None:
            quad = try_packed_lorafusion_norm_quad_attn(
                hidden_states,
                pending_norm[0],
                pending_norm[1],
                wh,
                self.q_proj,
                self.k_proj,
                self.v_proj,
                self.gate_proj,
            )
            if quad is None:
                hidden_states = fused_centered_rmsnorm(hidden_states, pending_norm[0], pending_norm[1])
        if quad is None:
            quad = try_packed_lorafusion_quad_attn(
                hidden_states, wh, self.q_proj, self.k_proj, self.v_proj, self.gate_proj
            )
        if quad is None:
            quad = try_fused_quad_lora(hidden_states, self.q_proj, self.k_proj, self.v_proj, self.gate_proj)
        if quad is not None:
            q_raw = quad[0].view(hidden_shape)
            k_raw = quad[1].view(hidden_shape)
            value_states = quad[2].view(hidden_shape).transpose(1, 2)
            precomputed_gate = quad[3]
        else:
            q_raw = self.q_proj(hidden_states).view(hidden_shape)
            k_raw = self.k_proj(hidden_states).view(hidden_shape)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            precomputed_gate = None

        if supports_muse_glimmer_qk_rope(q_raw, k_raw):
            cos = position_embeddings[0] if position_embeddings is not None else None
            sin = position_embeddings[1] if position_embeddings is not None else None
            query_states, key_states = fused_qk_norm_rope(
                q_raw, k_raw, cos, sin, self.qk_scale_factor, self.qk_norm.eps
            )
        else:
            query_states = self.qk_norm(q_raw.transpose(1, 2)) * self.qk_scale_factor
            key_states = self.qk_norm(k_raw.transpose(1, 2))
            if position_embeddings is not None:
                cos, sin = position_embeddings
                query_states, key_states = muse_modeling.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, muse_modeling.eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=self.attention_dropout if self.training else 0.0,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1)
        gate = precomputed_gate if precomputed_gate is not None else self.gate_proj(hidden_states)
        fused_o = try_packed_lorafusion_sigmoid_mul_out(attn_output, gate, wh, self.o_proj)
        if fused_o is None:
            fused_o = try_fused_sigmoid_mul_lora_out(attn_output, gate, self.o_proj)
        if fused_o is not None:
            attn_output = fused_o
        else:
            attn_output = fused_sigmoid_mul(attn_output, gate)
            attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(attn_cls, forward)


def _patch_text_decoder_layer() -> None:
    layer_cls = muse_modeling.MuseGlimmerTextDecoderLayer
    original_forward = layer_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        **kwargs,
    ) -> torch.Tensor:
        can_fuse = (
            muse_glimmer_kernels_enabled()
            and _is_fusable_centered_norm(self.input_layernorm, hidden_states)
            and _is_fusable_centered_norm(self.post_attention_layernorm, hidden_states)
            and _is_fusable_centered_norm(self.pre_feedforward_layernorm, hidden_states)
            and _is_fusable_centered_norm(self.post_feedforward_layernorm, hidden_states)
        )
        if not can_fuse:
            return original_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )

        residual = hidden_states
        wh = getattr(self, "_halo_weight_handle", None)
        if getattr(wh, "graph_state", None) is not None:
            wh.allow_replay = self.training and not getattr(self, "gradient_checkpointing", False)
        if (
            wh is not None
            and (hidden_states.numel() // max(1, hidden_states.shape[-1])) > 1024
            and not self.input_layernorm.weight.requires_grad
            and not self.pre_feedforward_layernorm.weight.requires_grad
        ):
            self.self_attn._halo_pending_input_norm = (self.input_layernorm.weight, self.input_layernorm.eps)
            attn_out, _ = self.self_attn(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
            residual = fused_postnorm_residual_add(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.post_attention_layernorm.eps,
            )
            mlp_out = (
                try_packed_lorafusion_norm_swiglu_mlp(
                    residual,
                    self.pre_feedforward_layernorm.weight,
                    self.pre_feedforward_layernorm.eps,
                    wh,
                    self.mlp.gate_proj,
                    self.mlp.up_proj,
                    self.mlp.down_proj,
                )
                if hasattr(self.mlp, "gate_proj") and hasattr(self.mlp, "up_proj") and hasattr(self.mlp, "down_proj")
                else None
            )
            if mlp_out is None:
                mlp_in = fused_centered_rmsnorm(
                    residual, self.pre_feedforward_layernorm.weight, self.pre_feedforward_layernorm.eps
                )
                mlp_out = (
                    try_packed_lorafusion_swiglu_mlp(
                        mlp_in, wh, self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj
                    )
                    if hasattr(self.mlp, "gate_proj")
                    and hasattr(self.mlp, "up_proj")
                    and hasattr(self.mlp, "down_proj")
                    else None
                )
                if mlp_out is None:
                    mlp_out = self.mlp(mlp_in)
            return fused_postnorm_residual_add(
                mlp_out,
                residual,
                self.post_feedforward_layernorm.weight,
                self.post_feedforward_layernorm.eps,
            )
        normed = fused_centered_rmsnorm(hidden_states, self.input_layernorm.weight, self.input_layernorm.eps)
        attn_out, _ = self.self_attn(
            hidden_states=normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        residual, mlp_in = fused_postnorm_residual_prenorm(
            attn_out,
            residual,
            self.post_attention_layernorm.weight,
            self.pre_feedforward_layernorm.weight,
            self.post_attention_layernorm.eps,
            self.pre_feedforward_layernorm.eps,
        )
        mlp_lf = (
            try_packed_lorafusion_swiglu_mlp(mlp_in, wh, self.mlp.gate_proj, self.mlp.up_proj, self.mlp.down_proj)
            if hasattr(self.mlp, "gate_proj") and hasattr(self.mlp, "up_proj") and hasattr(self.mlp, "down_proj")
            else None
        )
        if mlp_lf is not None:
            mlp_out = mlp_lf
        else:
            mlp_du = (
                try_fused_dual_lora(mlp_in, self.mlp.gate_proj, self.mlp.up_proj)
                if hasattr(self.mlp, "gate_proj") and hasattr(self.mlp, "up_proj")
                else None
            )
            if mlp_du is not None:
                fused_dn = try_fused_swiglu_lora_down(mlp_du[0], mlp_du[1], self.mlp.down_proj)
                if fused_dn is not None:
                    mlp_out = fused_dn
                else:
                    mlp_out = self.mlp.down_proj(torch.nn.functional.silu(mlp_du[0]) * mlp_du[1])
            else:
                mlp_out = self.mlp(mlp_in)
        return fused_postnorm_residual_add(
            mlp_out,
            residual,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(layer_cls, forward)


def _patch_conditional_generation_head() -> None:
    model_cls = muse_modeling.MuseGlimmerForConditionalGeneration
    original_forward = model_cls.forward

    @takes_legacy_cache_names
    @functools.wraps(original_forward)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        shift_labels = kwargs.pop("shift_labels", None)
        skip_logits = kwargs.pop("skip_logits", None)
        kwargs.pop("return_token_accuracy", None)
        use_token_scaling = kwargs.pop("use_token_scaling", False)
        num_items_in_batch = kwargs.get("num_items_in_batch")

        has_labels = labels is not None or shift_labels is not None
        want_fused = (self.training and has_labels) if skip_logits is None else bool(skip_logits and has_labels)
        head = self.lm_head
        text_cfg = self.config.text_config
        output_multiplier = getattr(text_cfg, "output_multiplier", None)
        softcap = getattr(text_cfg, "final_logit_softcapping", None)

        can_fuse_head = (
            want_fused
            and muse_glimmer_kernels_enabled()
            and not use_token_scaling
            and type(head) is nn.Linear
            and _is_plain_tensor(head.weight)
            and head.weight.is_cuda
            and head.weight.shape == (head.out_features, head.in_features)
            and output_multiplier is not None
            and output_multiplier > 0
            and softcap is not None
            and softcap > 0
        )
        if not can_fuse_head:
            if shift_labels is not None:
                kwargs["shift_labels"] = shift_labels
            return original_forward(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )

        kwargs.pop("num_items_in_batch", None)
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden = hidden_states[:, slice_indices, :]
        loss, token_accuracy = fused_chunked_softcapped_ce_loss(
            kept_hidden,
            head.weight,
            head.bias,
            labels,
            output_multiplier,
            softcap,
            shift_labels=shift_labels,
            num_items_in_batch=num_items_in_batch,
        )
        result = muse_modeling.MuseGlimmerCausalLMOutputWithPast(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
        )
        result.token_accuracy = token_accuracy
        return result

    setattr(forward, _PATCHED_ATTR, True)
    patch_layer_forward(model_cls, forward)


def warm_muse_glimmer_kernels(model: nn.Module) -> None:
    """Compile Muse-Glimmer Triton kernels at model load so no kernel compiles mid-step."""
    if not muse_glimmer_kernels_enabled() or not torch.cuda.is_available():
        return
    layouts: set[tuple] = set()
    head_trainable = False
    vocab_size = 4096
    for module in model.modules():
        if isinstance(module, muse_modeling.MuseGlimmerForConditionalGeneration):
            head_trainable = head_trainable or module.lm_head.weight.requires_grad
            vocab_size = module.lm_head.out_features
        elif isinstance(module, muse_modeling.MuseGlimmerTextDecoderLayer):
            w = module.input_layernorm.weight
            if w.is_cuda and _is_plain_tensor(w):
                cfg = module.config
                layouts.add(
                    (
                        w.device,
                        w.dtype,
                        cfg.hidden_size,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        module.self_attn.head_dim,
                        w.requires_grad,
                    )
                )
    for device, dtype, hidden, n_heads, n_kv, head_dim, norms_trainable in sorted(layouts, key=str):
        warm_muse_glimmer_ops(
            device,
            dtype,
            hidden,
            n_heads,
            n_kv,
            head_dim,
            vocab_size,
            norms_trainable=norms_trainable,
            head_trainable=head_trainable,
        )
    for module in model.modules():
        if isinstance(module, muse_modeling.MuseGlimmerTextDecoderLayer):
            gp = getattr(module.mlp, "gate_proj", None)
            if gp is not None and hasattr(gp, "lora_A") and getattr(gp, "active_adapters", None):
                ad = gp.active_adapters[0]
                if ad in gp.lora_A:
                    wa = gp.lora_A[ad].weight
                    if wa.is_cuda and _is_plain_tensor(wa):
                        attn_dim = module.config.num_attention_heads * module.self_attn.head_dim
                        sa = module.self_attn
                        qkvg_dims = (
                            sa.q_proj.base_layer.out_features,
                            sa.k_proj.base_layer.out_features,
                            sa.v_proj.base_layer.out_features,
                            sa.gate_proj.base_layer.out_features,
                        )
                        warm_packed_lorafusion_kernels(
                            wa.device,
                            wa.dtype,
                            gp.base_layer.out_features,
                            qkvg_dims,
                            attn_dim,
                            wa.shape[0],
                            hidden_size=module.config.hidden_size,
                        )
                        break


def apply_muse_glimmer_patches() -> None:
    """Install all fused Triton forwards for Muse-Glimmer. Idempotent; verifies upstream signatures first."""
    norm_cls = muse_modeling.MuseGlimmerTextCenteredRMSNorm
    attn_cls = muse_modeling.MuseGlimmerTextAttention
    layer_cls = muse_modeling.MuseGlimmerTextDecoderLayer
    model_cls = muse_modeling.MuseGlimmerForConditionalGeneration
    if getattr(layer_cls.forward, _PATCHED_ATTR, False):
        return
    patch = "apply_muse_glimmer_patches"
    verify_upstream_parameters(norm_cls.forward, ("self", "x"), patch)
    verify_upstream_parameters(
        attn_cls.forward, ("self", "hidden_states", "position_embeddings", "attention_mask", "cache", "kwargs"), patch
    )
    verify_upstream_parameters(
        layer_cls.forward,
        ("self", "hidden_states", "position_embeddings", "attention_mask", "position_ids", "cache", "kwargs"),
        patch,
    )
    verify_upstream_parameters(
        model_cls.forward,
        (
            "self",
            "input_ids",
            "pixel_values",
            "image_grid_thw",
            "pixel_values_videos",
            "video_grid_thw",
            "attention_mask",
            "position_ids",
            "cache",
            "inputs_embeds",
            "labels",
            "use_cache",
            "logits_to_keep",
            "mm_encoder_outputs",
            "kwargs",
        ),
        patch,
    )
    _patch_centered_rmsnorm()
    _patch_text_attention()
    _patch_text_decoder_layer()
    _patch_conditional_generation_head()
    register_kernel_warmup(warm_muse_glimmer_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Muse-Glimmer with fused centered/sandwich RMSNorm, QK-norm+RoPE, gated attention, and chunked "
            "softcapped linear cross-entropy kernels"
        )
