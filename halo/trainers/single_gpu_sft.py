"""Single-GPU SFT fast-path helpers: CPU batch metadata precomputation, fused chunked head loss, adaptive GC and
backbone CUDA Graph wiring, deferred gradient clipping, and LoRA dropout step-counter advancement."""

from __future__ import annotations

import contextlib
import logging
import os
import weakref

import torch
import torch.nn as nn
from accelerate.data_loader import DataLoaderShard
from accelerate.utils import send_to_device
from transformers.modeling_outputs import CausalLMOutputWithPast

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    build_single_gpu_adaptive_checkpointing_callback,
)
from halo.checkpoint.atomic import staged_file
from halo.kernels.head_cross_entropy import (
    fused_chunked_head_ce_sum,
    fused_head_ce_enabled,
    warm_head_cross_entropy_kernel,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left
from halo.kernels.lora_linear import (
    advance_lora_dropout_counter_from_step,
    advance_lora_philox_step,
    fused_lora_linear_enabled,
    get_lora_dropout_counter_state,
    load_lora_dropout_counter_state,
)
from halo.models.attention.backend_setup import ALL_ATTENDED_MEMO_ATTR
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.cuda_graph_backbone import BackboneCudaGraphRunner, cuda_graph_backbone_enabled
from halo.models.families.qwen3 import NO_SYNTH_POS_SYNC_ATTR, install_packed_qwen3_projections
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.models.lora_fast_linear import install_fused_lora_linear
from halo.trainers.parallelism.grad_clipping import is_clipping_enabled

logger = logging.getLogger(__name__)

_MULTIMODAL_INPUT_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "mm_encoder_outputs",
    "image_grid_thw",
    "video_grid_thw",
)
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
VALID_TOKEN_IDX_ATTR = "_halo_valid_token_idx"
_UNIFORM_CAUSAL_MEMO_ATTR = "_halo_uniform_causal"
_REDUNDANT_UNIFORM_CAUSAL_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "position_ids")
# Prefix matches RESUME_SIDECAR_PREFIXES ("rng_state") so exports drop it while resume copies preserve it.
LORA_DROPOUT_RNG_FILE = "rng_state_lora_dropout.pt"
# Weak cache mapping model -> hidden_state_backbone so per-step LoRA checks never re-walk the module tree.
_backbone_cache: weakref.WeakKeyDictionary[nn.Module, nn.Module | None] = weakref.WeakKeyDictionary()


def _cpu_scalar_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.numel() == 1:
        return int(value.item())
    return None


def _is_uniform_cu_seqlens_cpu(cu, bsz: int, seq_len: int) -> bool:
    if not isinstance(cu, torch.Tensor) or cu.device.type != "cpu" or cu.ndim != 1 or cu.numel() != bsz + 1:
        return False
    if bsz == 1:
        return int(cu[0]) == 0 and int(cu[1]) == seq_len
    expected = torch.arange(0, (bsz + 1) * seq_len, seq_len, dtype=cu.dtype)
    return bool((cu == expected).all())


def is_uniform_causal_batch_cpu(inputs: dict, all_attended: bool | None) -> bool | None:
    """True when a CPU batch represents uniform unpadded single-document rows of length ``S`` (even if the collator
    attached one-document varlen markers), else False; ``None`` when ``input_ids`` is not on CPU."""
    input_ids = inputs.get("input_ids")
    if not isinstance(input_ids, torch.Tensor) or input_ids.device.type != "cpu" or input_ids.ndim != 2:
        return None
    bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if bsz < 1 or seq_len < 1:
        return False
    mask = inputs.get("attention_mask")
    if mask is not None and (all_attended is not True or tuple(mask.shape) != (bsz, seq_len)):
        return False
    if inputs.get("seq_idx") is not None:
        return False
    pos = inputs.get("position_ids")
    if pos is not None:
        if not isinstance(pos, torch.Tensor) or pos.device.type != "cpu" or tuple(pos.shape) != (bsz, seq_len):
            return False
        expected_pos = torch.arange(seq_len, dtype=pos.dtype).unsqueeze(0)
        if not bool((pos == expected_pos).all()):
            return False
    cu_q = inputs.get("cu_seq_lens_q")
    cu_k = inputs.get("cu_seq_lens_k")
    max_q = inputs.get("max_length_q")
    max_k = inputs.get("max_length_k")
    if cu_q is not None or cu_k is not None or max_q is not None or max_k is not None:
        if _cpu_scalar_int(max_q) != seq_len or _cpu_scalar_int(max_k) != seq_len:
            return False
        if not _is_uniform_cu_seqlens_cpu(cu_q, bsz, seq_len):
            return False
        if cu_k is not cu_q and not _is_uniform_cu_seqlens_cpu(cu_k, bsz, seq_len):
            return False
    return True


def extract_cpu_batch_meta(inputs) -> tuple[bool | None, bool | None, torch.Tensor | None, int]:
    """Compute all-attended mask flag, uniform-causal flag, and shifted valid-target indices on CPU before H2D
    transfer (zero CUDA sync)."""
    if not isinstance(inputs, dict):
        return None, None, None, 0
    all_attended: bool | None = None
    mask = inputs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.ndim == 2:
        all_attended = bool(mask.all())
    uniform_causal = is_uniform_causal_batch_cpu(inputs, all_attended)
    valid_idx_cpu: torch.Tensor | None = None
    shifted_len = 0
    cpu_labels = inputs.get("labels")
    if (
        isinstance(cpu_labels, torch.Tensor)
        and cpu_labels.device.type == "cpu"
        and cpu_labels.ndim == 2
        and cpu_labels.shape[1] >= 2
    ):
        shifted = cpu_labels[0, 1:] if cpu_labels.shape[0] == 1 else shift_labels_left(cpu_labels).reshape(-1)
        shifted_len = int(shifted.numel())
        valid_idx_cpu = torch.nonzero(shifted != LABEL_IGNORE_INDEX, as_tuple=False).reshape(-1)
    return all_attended, uniform_causal, valid_idx_cpu, shifted_len


def attach_cuda_batch_meta(
    prepared,
    all_attended: bool | None,
    uniform_causal: bool | None,
    valid_idx_cpu: torch.Tensor | None,
    shifted_len: int,
) -> None:
    if not isinstance(prepared, dict):
        return
    if all_attended is not None:
        cuda_mask = prepared.get("attention_mask")
        if isinstance(cuda_mask, torch.Tensor) and cuda_mask.is_cuda and not cuda_mask.is_inference():
            setattr(cuda_mask, ALL_ATTENDED_MEMO_ATTR, (cuda_mask._version, all_attended))
    if uniform_causal is not None:
        cuda_ids = prepared.get("input_ids")
        if isinstance(cuda_ids, torch.Tensor) and cuda_ids.is_cuda and not cuda_ids.is_inference():
            setattr(cuda_ids, _UNIFORM_CAUSAL_MEMO_ATTR, (cuda_ids._version, uniform_causal))
    if valid_idx_cpu is not None:
        cuda_labels = prepared.get("labels")
        if isinstance(cuda_labels, torch.Tensor) and cuda_labels.is_cuda and not cuda_labels.is_inference():
            valid_idx_cuda = valid_idx_cpu.to(device=cuda_labels.device, non_blocking=True)
            setattr(
                cuda_labels,
                VALID_TOKEN_IDX_ATTR,
                (cuda_labels._version, valid_idx_cuda, int(valid_idx_cpu.numel()), shifted_len),
            )


def memoized_valid_tokens(labels: torch.Tensor, cp_shard: tuple[int, int] | None) -> int | None:
    if cp_shard is not None:
        return None
    memo = getattr(labels, VALID_TOKEN_IDX_ATTR, None)
    if memo is not None and memo[0] == labels._version:
        return int(memo[2])
    return None


def memoized_all_attended(attention_mask: torch.Tensor) -> bool:
    memo = getattr(attention_mask, ALL_ATTENDED_MEMO_ATTR, None)
    return memo is not None and memo[0] == attention_mask._version and bool(memo[1])


class _CpuMetaDataLoader:
    """Wrap an Accelerate ``DataLoaderShard`` on single-GPU CUDA so CPU-side mask and label compaction metadata is
    extracted before ``send_to_device`` without adding keys to the batch dict."""

    def __init__(self, loader: DataLoaderShard):
        self._loader = loader
        self._target_device = loader.device
        self._non_blocking = bool(getattr(loader, "_non_blocking", False))
        loader.device = None

    def __iter__(self):
        for batch in self._loader:
            all_attended, uniform_causal, valid_idx_cpu, shifted_len = extract_cpu_batch_meta(batch)
            cuda_batch = send_to_device(batch, self._target_device, non_blocking=self._non_blocking)
            attach_cuda_batch_meta(cuda_batch, all_attended, uniform_causal, valid_idx_cpu, shifted_len)
            yield cuda_batch

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name: str):
        return getattr(self._loader, name)


def resolve_fused_head_spec(trainer, model: nn.Module):
    """Cached ``(backbone, head, head_transform)`` when direct backbone + chunked Triton CE is exact, else None."""
    cache = getattr(trainer, "_fused_head_cache", None)
    if cache is None:
        cache = trainer._fused_head_cache = {}
    key = id(model)
    if key in cache:
        return cache[key]
    spec = None
    try:
        base = base_transformers_model(model)
        text_cfg = base.config.get_text_config() if hasattr(base, "config") else None
        if getattr(text_cfg, "num_nextn_predict_layers", 0):
            cache[key] = None
            return None
        peft_model = find_peft_model(model)
        if peft_model is not None and getattr(peft_model, "prompt_encoder", None):
            cache[key] = None
            return None
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
        backbone = hidden_state_backbone(base) if head is not None else None
        if (
            head is None
            or backbone is None
            or backbone is base
            or not isinstance(head, nn.Linear)
            or type(head).forward is not nn.Linear.forward
            or type(head.weight) not in _PLAIN_TENSOR_TYPES
            or (head.bias is not None and type(head.bias) not in _PLAIN_TENSOR_TYPES)
            or any(getattr(m, "base_layer", None) is head for m in base.modules())
            or bool(head._forward_hooks or head._forward_pre_hooks or head._backward_hooks)
            or bool(model._forward_hooks or model._forward_pre_hooks)
            or bool(base._forward_hooks or base._forward_pre_hooks)
        ):
            cache[key] = None
            return None
        transform = resolve_head_transform(base)
        spec = (backbone, head, transform)
    except (TypeError, ValueError, AttributeError):
        spec = None
    cache[key] = spec
    return spec


def _install_single_gpu_dataloader_meta(trainer) -> None:
    cfg = trainer.parallelism_config
    if (
        cfg.world_size != 1
        or trainer._fsdp_wrapped
        or trainer._accelerate_manages_fsdp
        or trainer._accelerate_manages_ddp
        or getattr(trainer.accelerator, "_halo_cpu_meta_dl", False)
    ):
        return
    orig_prepare_dl = trainer.accelerator.prepare_data_loader

    def prepare_data_loader(data_loader, device_placement=None, slice_fn_for_dispatch=None):
        prepared = orig_prepare_dl(
            data_loader, device_placement=device_placement, slice_fn_for_dispatch=slice_fn_for_dispatch
        )
        if (
            isinstance(prepared, DataLoaderShard)
            and isinstance(getattr(prepared, "device", None), torch.device)
            and prepared.device.type == "cuda"
        ):
            return _CpuMetaDataLoader(prepared)
        return prepared

    trainer.accelerator.prepare_data_loader = prepare_data_loader
    trainer.accelerator._halo_cpu_meta_dl = True


def _warm_fused_head_ce(trainer) -> None:
    if (
        not fused_head_ce_enabled()
        or trainer.parallelism_config.world_size != 1
        or trainer._fsdp_wrapped
        or trainer._accelerate_manages_fsdp
        or trainer._accelerate_manages_ddp
        or trainer.LOSS_READS_LOGITS
        or getattr(trainer.args, "use_liger_kernel", False)
        or getattr(trainer.args, "loss_type", "nll") != "nll"
    ):
        return
    spec = resolve_fused_head_spec(trainer, trainer.model)
    if spec is None:
        return
    _, head, transform = spec
    if not head.weight.is_cuda:
        return
    vocab_size = transform.vocab_size if transform.vocab_size is not None else head.weight.shape[0]
    with torch.random.fork_rng(devices=[head.weight.device]):
        warm_head_cross_entropy_kernel(
            head.weight.device,
            head.weight.dtype,
            vocab_size,
            has_logit_scale=transform.logit_scale is not None,
            has_softcap=transform.softcap is not None,
        )


def _install_single_gpu_deferred_clip(trainer) -> None:
    cfg = trainer.parallelism_config
    if (
        cfg.world_size != 1
        or cfg.has_ep_group
        or cfg.is_tp_mode
        or cfg.is_cp_mode
        or cfg.is_pp_mode
        or trainer._fsdp_wrapped
        or trainer._accelerate_manages_fsdp
        or trainer._accelerate_manages_ddp
        or getattr(trainer, "_qlora_dp_sync", False)
    ):
        return
    base_clip = trainer.accelerator.clip_grad_norm_

    def single_gpu_clip_grad_norm_(parameters, max_norm, norm_type=2):
        if norm_type != 2 or getattr(trainer.accelerator, "scaler", None) is not None:
            return base_clip(parameters, max_norm, norm_type)
        params = list(parameters.parameters() if hasattr(parameters, "parameters") else parameters)
        grads = [p.grad for p in params if p.grad is not None]
        if not grads:
            return torch.tensor(0.0)
        first_device = grads[0].device
        if first_device.type != "cuda" or any(type(g) is not torch.Tensor or g.device != first_device for g in grads):
            return base_clip(params, max_norm, norm_type)
        norms = torch._foreach_norm(grads, 2.0)
        total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
        if not is_clipping_enabled(max_norm):
            return total_norm
        clip_coef = torch.nan_to_num((float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0), nan=1.0)
        deferred = trainer._grad_scale_deferring_optimizer(params)
        if deferred is not None:
            deferred.defer_grad_scale(clip_coef)
        else:
            torch._foreach_mul_(grads, clip_coef)
        return total_norm

    trainer.accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_


def _install_adaptive_single_gpu_gc(trainer) -> None:
    if any(isinstance(cb, GradientCheckpointingPlanCallback) for cb in trainer.callback_handler.callbacks):
        return
    cb = build_single_gpu_adaptive_checkpointing_callback(
        trainer.args, trainer.model, trainer.parallelism_config, type(trainer)
    )
    if cb is not None:
        trainer._adaptive_gc_callback = cb
        trainer.add_callback(cb)


def _install_single_gpu_cuda_graph_runner(trainer) -> None:
    cfg = trainer.parallelism_config
    if (
        not cuda_graph_backbone_enabled()
        or cfg.world_size != 1
        or cfg.has_ep_group
        or cfg.is_tp_mode
        or cfg.is_cp_mode
        or cfg.is_pp_mode
        or trainer._fsdp_wrapped
        or trainer._accelerate_manages_fsdp
        or trainer._accelerate_manages_ddp
        or getattr(trainer.args, "gradient_accumulation_steps", 1) != 1
        or getattr(trainer.args, "torch_compile", False)
    ):
        return
    trainer._cuda_graph_runner = BackboneCudaGraphRunner(warmup_steps_after_ready=1)


def _trainer_device(trainer) -> torch.device | None:
    model = getattr(trainer, "model", None)
    if model is not None:
        param = next(model.parameters(), None)
        if param is not None:
            return param.device
    device = getattr(getattr(trainer, "args", None), "device", None)
    return device if isinstance(device, torch.device) else None


def save_lora_dropout_rng_state(output_dir: str, *, device: torch.device | None = None) -> bool:
    """Atomically save live LoRA dropout step counters beside HF's ``rng_state.pth`` when active."""
    state = get_lora_dropout_counter_state(device=device)
    if not state:
        return False
    with staged_file(output_dir, LORA_DROPOUT_RNG_FILE) as staged:
        torch.save(state, staged)
    return True


def restore_lora_dropout_rng_state(
    checkpoint: str | None,
    *,
    device: torch.device | None = None,
    fallback_step_offset: int = 0,
) -> bool:
    """Restore saved LoRA dropout step counters on resume, or offset deterministically when resuming without one."""
    if checkpoint:
        path = os.path.join(checkpoint, LORA_DROPOUT_RNG_FILE)
        if os.path.isfile(path):
            state = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and state:
                load_lora_dropout_counter_state(state, device=device)
                return True
    if fallback_step_offset > 0 and device is not None:
        advance_lora_dropout_counter_from_step(device, fallback_step_offset)
        return True
    return False


def _install_single_gpu_lora_rng_state(trainer) -> None:
    if not fused_lora_linear_enabled() or getattr(trainer, "_halo_lora_rng_hooked", False):
        return
    orig_save_rng = getattr(trainer, "_save_rng_state", None)
    orig_load_rng = getattr(trainer, "_load_rng_state", None)
    if orig_save_rng is None or orig_load_rng is None:
        return

    def save_rng_state(output_dir):
        orig_save_rng(output_dir)
        save_lora_dropout_rng_state(output_dir, device=_trainer_device(trainer))

    def load_rng_state(checkpoint):
        orig_load_rng(checkpoint)
        step = int(getattr(getattr(trainer, "state", None), "global_step", 0) or 0)
        grad_accum = max(1, int(getattr(getattr(trainer, "args", None), "gradient_accumulation_steps", 1) or 1))
        restore_lora_dropout_rng_state(
            checkpoint,
            device=_trainer_device(trainer),
            fallback_step_offset=step * grad_accum,
        )

    trainer._save_rng_state = save_rng_state
    trainer._load_rng_state = load_rng_state
    trainer._halo_lora_rng_hooked = True


def install_single_gpu_sft_optimizations(trainer) -> None:
    """Install all default-on, auto-guarded single-GPU SFT fast paths on ``trainer``."""
    trainer._fused_head_cache = {}
    trainer._adaptive_gc_callback = None
    trainer._cuda_graph_runner = None
    if (
        not trainer._fsdp_wrapped
        and not trainer._accelerate_manages_fsdp
        and not trainer._accelerate_manages_ddp
        and not trainer.parallelism_config.is_tp_mode
    ):
        install_fused_lora_linear(trainer.model)
        install_packed_qwen3_projections(trainer.model)
        _install_single_gpu_lora_rng_state(trainer)
    _warm_fused_head_ce(trainer)
    _install_single_gpu_dataloader_meta(trainer)
    _install_single_gpu_deferred_clip(trainer)
    _install_adaptive_single_gpu_gc(trainer)
    _install_single_gpu_cuda_graph_runner(trainer)


def handle_multimodal_single_gpu_gc(trainer, model: nn.Module, inputs: dict) -> None:
    adaptive_gc = getattr(trainer, "_adaptive_gc_callback", None)
    if adaptive_gc is not None and any(inputs.get(k) is not None for k in _MULTIMODAL_INPUT_KEYS):
        adaptive_gc.mark_multimodal(model)
        runner = getattr(trainer, "_cuda_graph_runner", None)
        if runner is not None:
            runner.invalidate()


def _cached_hidden_state_backbone(model: nn.Module) -> nn.Module | None:
    try:
        if model in _backbone_cache:
            return _backbone_cache[model]
    except TypeError:
        return hidden_state_backbone(model)
    backbone = hidden_state_backbone(model)
    with contextlib.suppress(TypeError):
        _backbone_cache[model] = backbone
    return backbone


def advance_sft_lora_step_if_needed(model: nn.Module, inputs: dict, labels: torch.Tensor | None) -> None:
    """Advance the LoRA dropout step counter once per training forward for models whose backbone does not advance it
    itself (covers non-Qwen3 models, ``HALO_QWEN3_KERNELS=0``, Liger, SDPA, padded, and CP fallbacks)."""
    if not (fused_lora_linear_enabled() and model is not None and model.training and torch.is_grad_enabled()):
        return
    backbone = _cached_hidden_state_backbone(model)
    if backbone is not None and getattr(backbone.forward, NO_SYNTH_POS_SYNC_ATTR, False):
        return
    for candidate in (labels, inputs.get("input_ids"), inputs.get("inputs_embeds")):
        if isinstance(candidate, torch.Tensor) and candidate.is_cuda:
            advance_lora_philox_step(candidate.device)
            return


def can_use_fused_head_loss(trainer, model, inputs, labels, cp_shard) -> bool:
    if (
        not fused_head_ce_enabled()
        or cp_shard is not None
        or model is None
        or not model.training
        or trainer.parallelism_config.world_size != 1
        or trainer._fsdp_wrapped
        or trainer._accelerate_manages_fsdp
        or trainer._accelerate_manages_ddp
        or isinstance(model, nn.parallel.DistributedDataParallel)
        or labels is None
        or not labels.is_cuda
        or trainer.LOSS_READS_LOGITS
        or getattr(trainer.args, "use_liger_kernel", False)
        or getattr(trainer.args, "loss_type", "nll") != "nll"
        or getattr(trainer, "aux_loss_enabled", False)
        or getattr(trainer, "label_smoother", None) is not None
        or getattr(trainer, "compute_loss_func", None) is not None
        or inputs.get(TREE_ATTENTION_KEY) is not None
        or inputs.get("shift_labels") is not None
        or inputs.get("logits_to_keep", 0) != 0
        or any(inputs.get(k) is not None for k in _MULTIMODAL_INPUT_KEYS)
    ):
        return False
    return resolve_fused_head_spec(trainer, model) is not None


def compute_fused_head_loss(trainer, model, inputs, labels, num_items_in_batch):
    backbone, head, transform = resolve_fused_head_spec(trainer, model)
    backbone_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "num_items_in_batch")}
    if getattr(backbone.forward, NO_SYNTH_POS_SYNC_ATTR, False):
        input_ids = backbone_inputs.get("input_ids")
        if isinstance(input_ids, torch.Tensor):
            uc_memo = getattr(input_ids, _UNIFORM_CAUSAL_MEMO_ATTR, None)
            if uc_memo is not None and uc_memo[0] == input_ids._version and uc_memo[1]:
                for key in _REDUNDANT_UNIFORM_CAUSAL_KEYS:
                    backbone_inputs.pop(key, None)
    runner = getattr(trainer, "_cuda_graph_runner", None)
    hidden: torch.Tensor | None = None
    all_attended = False
    gc_settled = False
    if runner is not None:
        attn_mask = backbone_inputs.get("attention_mask")
        all_attended = True if attn_mask is None else memoized_all_attended(attn_mask)
        adaptive_gc = getattr(trainer, "_adaptive_gc_callback", None)
        gc_settled = adaptive_gc is None or adaptive_gc.checkpointed_layers is not None
        hidden = runner.maybe_forward(
            backbone,
            backbone_inputs,
            all_attended=all_attended,
            gc_settled=gc_settled,
            autocast_factory=trainer.accelerator.autocast,
        )

    with trainer.accelerator.autocast():
        if hidden is None:
            track_mem = runner is not None and gc_settled and labels.is_cuda
            alloc_before = torch.cuda.memory_allocated(labels.device) if track_mem else 0
            outputs = backbone(**backbone_inputs)
            hidden = outputs.last_hidden_state
            if track_mem:
                dynamic_bytes = max(0, torch.cuda.memory_allocated(labels.device) - alloc_before)
                runner.record_eager_dynamic_bytes(backbone, backbone_inputs, dynamic_bytes, all_attended=all_attended)
        if hidden.shape[0] == 1:
            flat_hidden = hidden[0, :-1, :]
            flat_targets = labels[0, 1:]
        else:
            flat_hidden = hidden.reshape(-1, hidden.shape[-1])
            flat_targets = shift_labels_left(labels).reshape(-1)
        memo = getattr(labels, VALID_TOKEN_IDX_ATTR, None)
        valid_indices: torch.Tensor | None = None
        n_valid_known: int | None = None
        if memo is not None and memo[0] == labels._version and memo[3] == flat_targets.numel():
            n_valid_known = memo[2]
            if n_valid_known < flat_targets.numel():
                valid_indices = memo[1]
        loss_sum, correct_sum, entropy_sum = fused_chunked_head_ce_sum(
            flat_hidden,
            head.weight,
            head.bias,
            flat_targets,
            valid_indices=valid_indices,
            hidden_scale=transform.hidden_scale,
            logit_scale=transform.logit_scale,
            softcap=transform.softcap,
            vocab_size=transform.vocab_size,
            frozen_head=not head.weight.requires_grad,
            compute_accuracy=True,
            compute_entropy=True,
        )
        valid_tokens = (
            None if n_valid_known is not None else (flat_targets != LABEL_IGNORE_INDEX).sum().to(torch.float32)
        )
        if getattr(trainer, "model_accepts_loss_kwargs", False) and num_items_in_batch is not None:
            if torch.is_tensor(num_items_in_batch):
                denom = num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
                loss = torch.where(denom > 0, loss_sum / denom.clamp(min=1.0), loss_sum * 0.0)
            else:
                denom_f = float(num_items_in_batch)
                loss = loss_sum / denom_f if denom_f > 0.0 else loss_sum * 0.0
            if trainer.args.average_tokens_across_devices:
                if trainer.args.n_gpu > 1:
                    hf_loss_scale = trainer.args.n_gpu
                else:
                    hf_loss_scale = trainer.accelerator.num_processes // trainer.get_tp_size()
                loss = loss * hf_loss_scale
        elif n_valid_known is not None:
            loss = loss_sum / float(n_valid_known) if n_valid_known > 0 else loss_sum * 0.0
        else:
            loss = torch.where(valid_tokens > 0, loss_sum / valid_tokens.clamp(min=1.0), loss_sum * 0.0)
        if n_valid_known is not None:
            token_accuracy = correct_sum / float(n_valid_known) if n_valid_known > 0 else correct_sum.new_zeros(())
        else:
            token_accuracy = torch.where(
                valid_tokens > 0, correct_sum / valid_tokens.clamp(min=1.0), correct_sum.new_zeros(())
            )
    fused_outputs = CausalLMOutputWithPast(loss=loss, logits=None)
    fused_outputs.token_accuracy = token_accuracy
    fused_outputs.entropy_sum = entropy_sum
    return loss, fused_outputs
