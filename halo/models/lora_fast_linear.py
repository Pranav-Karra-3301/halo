"""Install the fused CUDA LoRA linear path on eligible single-adapter frozen-base PEFT ``LoraLinear`` modules;
ineligible calls (DTensor, quantized, multi-adapter, hooks, CPU) fall back to stock PEFT ``Linear.forward``."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch
import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.lora_linear import (
    fused_lora_linear,
    fused_lora_linear_enabled,
    warm_lora_philox_kernels,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_fused_lora_linear"
PHILOX_SALT_ATTR = "_halo_philox_salt"
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_FAST_DTYPES = (torch.bfloat16, torch.float16)


def is_fast_lora_installed(module: nn.Module) -> bool:
    return bool(getattr(module, _PATCHED_ATTR, False))


def module_philox_salt(module: nn.Module) -> int:
    return int(getattr(module, PHILOX_SALT_ATTR, 0))


def _is_plain_tensor(tensor: torch.Tensor | None) -> bool:
    return tensor is not None and type(tensor) in _PLAIN_TENSOR_TYPES


def _has_hooks(module: nn.Module) -> bool:
    return bool(
        module._forward_hooks
        or module._forward_pre_hooks
        or module._backward_hooks
        or module._backward_pre_hooks
    )


def extract_fast_lora_params(
    module: PeftLoraLinear, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, float, float, bool] | None:
    """Return ``(base_w, base_b, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training)`` if ``module`` is eligible
    for fused CUDA LoRA execution on ``x``, else ``None``."""
    if not x.is_cuda or x.dtype not in _FAST_DTYPES:
        return None
    if module.disable_adapters or module.merged:
        return None
    active = module.active_adapters
    if len(active) != 1:
        return None
    adapter = active[0]
    if adapter not in module.lora_A or adapter in module.lora_variant:
        return None

    base = module.base_layer
    if not isinstance(base, nn.Linear) or type(base).forward is not nn.Linear.forward:
        return None
    base_w = base.weight
    if base_w.requires_grad or not _is_plain_tensor(base_w) or base_w.dtype != x.dtype:
        return None
    base_b = base.bias
    if base_b is not None and (base_b.requires_grad or not _is_plain_tensor(base_b) or base_b.dtype != x.dtype):
        return None

    lora_a_mod = module.lora_A[adapter]
    lora_b_mod = module.lora_B[adapter]
    if (
        not isinstance(lora_a_mod, nn.Linear)
        or not isinstance(lora_b_mod, nn.Linear)
        or lora_a_mod.bias is not None
        or lora_b_mod.bias is not None
    ):
        return None
    lora_a_w = lora_a_mod.weight
    lora_b_w = lora_b_mod.weight
    if not _is_plain_tensor(lora_a_w) or not _is_plain_tensor(lora_b_w):
        return None
    same_dtype = lora_a_w.dtype == x.dtype and lora_b_w.dtype == x.dtype
    mixed_fp32_autocast = (
        lora_a_w.dtype == torch.float32
        and lora_b_w.dtype == torch.float32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == x.dtype
    )
    if not same_dtype and not mixed_fp32_autocast:
        return None

    dropout_mod = module.lora_dropout[adapter]
    if isinstance(dropout_mod, nn.Identity):
        dropout_p = 0.0
        dropout_training = False
    elif isinstance(dropout_mod, nn.Dropout) and 0.0 <= dropout_mod.p < 1.0:
        dropout_p = float(dropout_mod.p)
        dropout_training = bool(dropout_mod.training)
    else:
        return None

    if _has_hooks(base) or _has_hooks(lora_a_mod) or _has_hooks(lora_b_mod) or _has_hooks(dropout_mod):
        return None

    return base_w, base_b, lora_a_w, lora_b_w, float(module.scaling[adapter]), dropout_p, dropout_training


def _warm_lora_dropout_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Pre-compile every LoRA Philox Triton kernel once at install time without touching CUDA RNG."""
    with torch.inference_mode(False), torch.enable_grad():
        seed = torch.ones((), dtype=torch.int64, device=device)
        x = torch.zeros((16, 64), device=device, dtype=dtype, requires_grad=True)
        w = torch.zeros((32, 64), device=device, dtype=dtype)
        a = torch.zeros((8, 64), device=device, dtype=dtype, requires_grad=True)
        b = torch.zeros((32, 8), device=device, dtype=dtype, requires_grad=True)
        out = fused_lora_linear(x, w, None, a, b, 2.0, 0.05, True, salt=1, seed_tensor=seed)
        out.sum().backward()
        warm_lora_philox_kernels(device, dtype)


def install_fused_lora_linear(model: nn.Module) -> int:
    """Patch eligible ``PeftLoraLinear`` instances on ``model`` to run the fused CUDA path with unique deterministic
    Philox salts. Idempotent."""
    if not fused_lora_linear_enabled():
        return 0
    stock_forward = PeftLoraLinear.forward
    patched = 0
    next_salt = 1
    warm_device: torch.device | None = None
    warm_dtype: torch.dtype | None = None

    for module in model.modules():
        if type(module) is not PeftLoraLinear:
            continue
        if getattr(module, _PATCHED_ATTR, False):
            patched += 1
            next_salt = max(next_salt, module_philox_salt(module) + 1)
            continue
        base = module.base_layer
        if not isinstance(base, nn.Linear) or base.weight.requires_grad:
            continue
        if warm_device is None and base.weight.is_cuda and base.weight.dtype in _FAST_DTYPES:
            warm_device = base.weight.device
            warm_dtype = base.weight.dtype

        salt = next_salt
        next_salt += 1
        setattr(module, PHILOX_SALT_ATTR, salt)

        @functools.wraps(stock_forward)
        def _fast_forward(
            x: torch.Tensor, *args: Any, _self: PeftLoraLinear = module, _salt: int = salt, **kwargs: Any
        ) -> torch.Tensor:
            fast = None if (args or kwargs) else extract_fast_lora_params(_self, x)
            if fast is None:
                return stock_forward(_self, x, *args, **kwargs)
            base_w, base_b, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training = fast
            return fused_lora_linear(
                x, base_w, base_b, lora_a_w, lora_b_w, scaling, dropout_p, dropout_training, salt=_salt
            )

        module.forward = _fast_forward
        setattr(module, _PATCHED_ATTR, True)
        patched += 1

    if patched and warm_device is not None and warm_dtype is not None:
        _warm_lora_dropout_kernels(warm_device, warm_dtype)
    if patched and is_global_main_process():
        logger.info(f"Installed fused CUDA LoRA linear on {patched} LoraLinear module(s)")
    return patched
