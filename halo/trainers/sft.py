"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import inspect
import logging
from functools import cached_property
from typing import ClassVar

import datasets
import torch
import torch.nn as nn
from accelerate.data_loader import DataLoaderShard
from accelerate.utils import send_to_device
from transformers import Trainer
from transformers.modeling_outputs import CausalLMOutputWithPast
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    build_single_gpu_adaptive_checkpointing_callback,
)
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.kernels.head_cross_entropy import (
    fused_chunked_head_ce_sum,
    fused_head_ce_enabled,
    warm_head_cross_entropy_kernel,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX, shift_labels_left
from halo.kernels.lora_linear import advance_lora_philox_step, fused_lora_linear_enabled
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.backend_setup import ALL_ATTENDED_MEMO_ATTR
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.cuda_graph_backbone import BackboneCudaGraphRunner, cuda_graph_backbone_enabled
from halo.models.families.qwen3 import NO_SYNTH_POS_SYNC_ATTR, install_packed_qwen3_projections
from halo.models.head_transform import resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.models.lora_fast_linear import install_fused_lora_linear
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism.grad_clipping import is_clipping_enabled

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")
_MULTIMODAL_INPUT_KEYS = ("pixel_values", "pixel_values_videos", "mm_encoder_outputs", "image_grid_thw", "video_grid_thw")
_PLAIN_TENSOR_TYPES = (torch.Tensor, nn.Parameter)
_VALID_TOKEN_IDX_ATTR = "_halo_valid_token_idx"
_UNIFORM_CAUSAL_MEMO_ATTR = "_halo_uniform_causal"
_REDUNDANT_UNIFORM_CAUSAL_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "position_ids")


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


def _is_uniform_causal_batch_cpu(inputs: dict, all_attended: bool | None) -> bool | None:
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


def _extract_cpu_batch_meta(inputs) -> tuple[bool | None, bool | None, torch.Tensor | None, int]:
    """Compute all-attended mask flag, uniform-causal flag, and shifted valid-target indices on CPU before H2D
    transfer (zero CUDA sync)."""
    if not isinstance(inputs, dict):
        return None, None, None, 0
    all_attended: bool | None = None
    mask = inputs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.ndim == 2:
        all_attended = bool(mask.all())
    uniform_causal = _is_uniform_causal_batch_cpu(inputs, all_attended)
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


def _attach_cuda_batch_meta(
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
                _VALID_TOKEN_IDX_ATTR,
                (cuda_labels._version, valid_idx_cuda, int(valid_idx_cpu.numel()), shifted_len),
            )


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
            all_attended, uniform_causal, valid_idx_cpu, shifted_len = _extract_cpu_batch_meta(batch)
            cuda_batch = send_to_device(batch, self._target_device, non_blocking=self._non_blocking)
            _attach_cuda_batch_meta(cuda_batch, all_attended, uniform_causal, valid_idx_cpu, shifted_len)
            yield cuda_batch

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name: str):
        return getattr(self._loader, name)


def _hand_trl_a_row_stand_in(ctor_args: tuple, kwargs: dict) -> tuple[tuple, dict, torch.utils.data.Dataset | None]:
    """``(ctor_args, kwargs, rows)``: a map-style torch dataset of collated rows (the token mix) swapped for a one-row
    ``datasets.Dataset`` of its first row, and the dataset to restore after the base init, else ``rows`` None. TRL
    type-checks ``train_dataset`` against the ``datasets`` classes before it reads ``skip_prepare_dataset``, under
    which it reads only the first row's keys."""
    rows = get_ctor_arg(ctor_args, kwargs, "train_dataset", _CTOR_POSITIONS)
    if not isinstance(rows, torch.utils.data.Dataset) or isinstance(
        rows, datasets.Dataset | torch.utils.data.IterableDataset
    ):
        return ctor_args, kwargs, None
    training_args = get_ctor_config(ctor_args, kwargs, _CTOR_POSITIONS)
    if not (getattr(training_args, "dataset_kwargs", None) or {}).get("skip_prepare_dataset"):
        raise ValueError(
            f"train_dataset is a map-style {type(rows).__name__} of collated rows, which TRL's dataset preparation "
            "cannot map over. Pass it with dataset_kwargs={'skip_prepare_dataset': True}, as disable_trl_dataset_prep "
            "sets."
        )
    stand_in = datasets.Dataset.from_list([rows[0]])
    if "train_dataset" in kwargs:
        return ctor_args, {**kwargs, "train_dataset": stand_in}, rows
    slot = _CTOR_POSITIONS["train_dataset"]
    return (*ctor_args[:slot], stand_in, *ctor_args[slot + 1 :]), kwargs, rows


def _replace_chunked_nll_loss_type(training_args) -> None:
    """TRL defaults an unset ``loss_type`` to ``chunked_nll`` when ``use_liger_kernel`` is off, whose forward projects
    ``lm_head`` itself: it skips the family's head transform, the router aux loss and the logits a subclass's loss
    reads."""
    if training_args is None or getattr(training_args, "loss_type", None) != "chunked_nll":
        return
    if is_global_main_process():
        logger.warning(
            "Setting loss_type to 'nll': TRL's 'chunked_nll' replaces the model's forward with its own lm_head "
            "projection, which skips the family's head transform and the router aux loss."
        )
    training_args.loss_type = "nll"


@torch.no_grad()
def _record_loss_metrics(
    metrics: WorldMetrics, outputs, inputs, labels, cp_shard: tuple[int, int] | None, *, training: bool
) -> None:
    """No collective and no host read. ``cp_shard`` is ``(cp_rank, cp_size)`` when the forward covers its chunk alone;
    a non-final rank's last position then predicts the next chunk's first token, as in the loss."""
    logits = getattr(outputs, "logits", None)
    if labels is not None and logits is not None:
        if cp_shard is not None:
            shift_logits, shift_labels = cp_shift_against_full_labels(logits, labels, *cp_shard)
        else:
            # Prompt-learning adapters prepend virtual-token logits the labels do not cover.
            shift_logits, shift_labels = logits[:, logits.size(1) - labels.size(1) : -1], labels[:, 1:]
        mask = shift_labels != LABEL_IGNORE_INDEX
        tokens = mask.sum()
        metrics.fraction("mean_token_accuracy", ((shift_logits.argmax(dim=-1) == shift_labels) & mask).sum(), tokens)
        metrics.fraction("entropy", (entropy_from_logits(shift_logits) * mask).sum(), tokens)
    elif labels is not None and getattr(outputs, "token_accuracy", None) is not None:
        valid_memo = getattr(labels, _VALID_TOKEN_IDX_ATTR, None) if cp_shard is None else None
        if valid_memo is not None and valid_memo[0] == labels._version:
            tokens: int | torch.Tensor = valid_memo[2]
        else:
            targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
            tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
        if getattr(outputs, "entropy_sum", None) is not None:
            metrics.fraction("entropy", outputs.entropy_sum, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    if attention_mask is not None:
        mask_memo = getattr(attention_mask, ALL_ATTENDED_MEMO_ATTR, None)
        if mask_memo is not None and mask_memo[0] == attention_mask._version and mask_memo[1]:
            attended: int | torch.Tensor = attention_mask.numel()
        else:
            attended = attention_mask.sum()
    else:
        attended = inputs["input_ids"].numel()
    metrics.sum("attended_tokens", attended * int(training))

    aux_loss = getattr(outputs, "aux_loss", None)
    if aux_loss is not None:
        # mean(): a family whose aux loss arrives per layer must still record one value.
        metrics.fraction("aux_loss", aux_loss.detach().mean(), 1)

    mtp_split = getattr(outputs, "mtp_loss_split", None)
    if mtp_split is not None:
        metrics.fraction("ntp_ce", mtp_split.next_token_sum, mtp_split.next_token_targets)
        metrics.fraction("mtp_ce", mtp_split.head_sum, mtp_split.head_targets)

    acceptance = getattr(outputs, "mtp_acceptance", None)
    if acceptance is not None:
        metrics.fraction(MTP_ACCEPTANCE_TV, acceptance.overlap_sum, acceptance.positions)
        metrics.fraction(MTP_ACCEPTANCE_GREEDY, acceptance.greedy_sum, acceptance.positions)
        metrics.fraction(MTP_TOP1, acceptance.top1_sum, acceptance.positions)
        metrics.sum(MTP_SCORED_POSITIONS, acceptance.positions)


class DistributedSFTTrainer(DistributedTrainerMixin, SFTTrainer):
    SUPPORTS_CP = True
    SUPPORTS_HYBRID_CP = True
    # Canonical last-stage loss; the PP-incompatible knobs are rejected in _split_pipeline_stage.
    PP_REFUSAL = None
    SUPPORTS_LOWP_PRECISION = True
    SUPPORTS_NATIVE_LOWP = True
    # Forwards with ``labels``, so ``*ForCausalLM.forward`` folds the router aux loss into outputs.loss.
    ROUTER_AUX_LOSS_ADDED_BY = "model_forward"
    # False lets loss-only eval take Liger's fused-CE ``skip_logits`` path; a subclass whose loss reads
    # ``outputs.logits`` must flip it (lce_forward returns None there, and raises without labels).
    LOSS_READS_LOGITS: ClassVar[bool] = False
    # False for a subclass whose own loss records none of the loss metrics below: their per-log flush would be a
    # world collective carrying nothing.
    RECORDS_LOSS_METRICS: ClassVar[bool] = True

    def __init__(self, *args, **kwargs):
        _replace_chunked_nll_loss_type(get_ctor_config(args, kwargs, _CTOR_POSITIONS))
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        collator = get_ctor_arg(args, kwargs, "data_collator", _CTOR_POSITIONS)
        reject_cp_packed_collator(collator, is_cp_mode=self.parallelism_config.is_cp_mode)
        args, kwargs, rows = _hand_trl_a_row_stand_in(args, kwargs)
        super().__init__(*args, **kwargs)
        if rows is not None:
            # Every loader reads the dataset from here at train time; the base init kept the stand-in.
            self.train_dataset = rows
        # On the model the base built, so a model id handed to the constructor is checked too.
        reject_multi_document_collator(collator, getattr(self.model, "config", None))
        if self.parallelism_config.is_cp_mode:
            # The CP loss is its own mean: HF's num_items_in_batch scaling would inflate it cp_size x.
            self.model_accepts_loss_kwargs = False
        self._configure_distributed_modes()

        self._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
        self._fused_head_cache = {}
        self._adaptive_gc_callback = None
        self._cuda_graph_runner: BackboneCudaGraphRunner | None = None
        if (
            not self._fsdp_wrapped
            and not self._accelerate_manages_fsdp
            and not self._accelerate_manages_ddp
            and not self.parallelism_config.is_tp_mode
        ):
            install_fused_lora_linear(self.model)
            install_packed_qwen3_projections(self.model)
        self._warm_fused_head_ce()
        self._install_single_gpu_dataloader_meta()
        self._install_single_gpu_deferred_clip()
        self._install_adaptive_single_gpu_gc()
        self._install_single_gpu_cuda_graph_runner()

    def _install_single_gpu_cuda_graph_runner(self) -> None:
        cfg = self.parallelism_config
        if (
            not cuda_graph_backbone_enabled()
            or cfg.world_size != 1
            or cfg.has_ep_group
            or cfg.is_tp_mode
            or cfg.is_cp_mode
            or cfg.is_pp_mode
            or self._fsdp_wrapped
            or self._accelerate_manages_fsdp
            or self._accelerate_manages_ddp
            or getattr(self.args, "gradient_accumulation_steps", 1) != 1
            or getattr(self.args, "torch_compile", False)
        ):
            return
        self._cuda_graph_runner = BackboneCudaGraphRunner(warmup_steps_after_ready=1)

    def _install_single_gpu_dataloader_meta(self) -> None:
        """Intercept single-GPU Accelerate ``prepare_data_loader`` so CPU-side attention-mask and completion-label
        metadata is stamped before H2D transfer."""
        cfg = self.parallelism_config
        if (
            cfg.world_size != 1
            or self._fsdp_wrapped
            or self._accelerate_manages_fsdp
            or self._accelerate_manages_ddp
            or getattr(self.accelerator, "_halo_cpu_meta_dl", False)
        ):
            return
        orig_prepare_dl = self.accelerator.prepare_data_loader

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

        self.accelerator.prepare_data_loader = prepare_data_loader
        self.accelerator._halo_cpu_meta_dl = True

    def _warm_fused_head_ce(self) -> None:
        """Pre-compile the chunked head CE Triton kernel at setup so step 1 compiles nothing."""
        if (
            not fused_head_ce_enabled()
            or self.parallelism_config.world_size != 1
            or self._fsdp_wrapped
            or self._accelerate_manages_fsdp
            or self._accelerate_manages_ddp
            or self.LOSS_READS_LOGITS
            or getattr(self.args, "use_liger_kernel", False)
            or getattr(self.args, "loss_type", "nll") != "nll"
        ):
            return
        spec = self._resolve_fused_head_spec(self.model)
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

    def _prepare_inputs(self, inputs):
        all_attended, uniform_causal, valid_idx_cpu, shifted_len = _extract_cpu_batch_meta(inputs)
        prepared = super()._prepare_inputs(inputs)
        _attach_cuda_batch_meta(prepared, all_attended, uniform_causal, valid_idx_cpu, shifted_len)
        return prepared

    def _install_adaptive_single_gpu_gc(self) -> None:
        if any(isinstance(cb, GradientCheckpointingPlanCallback) for cb in self.callback_handler.callbacks):
            return
        cb = build_single_gpu_adaptive_checkpointing_callback(
            self.args, self.model, self.parallelism_config, type(self)
        )
        if cb is not None:
            self._adaptive_gc_callback = cb
            self.add_callback(cb)

    def _install_single_gpu_deferred_clip(self) -> None:
        """On single-GPU dense runs, defer the clip scale into ``AdamWBF16.step`` instead of issuing a second pass over
        every gradient tensor, preserving stock ``clip_grad_norm_`` norm and coefficient rounding bit for bit."""
        cfg = self.parallelism_config
        if (
            cfg.world_size != 1
            or cfg.has_ep_group
            or cfg.is_tp_mode
            or cfg.is_cp_mode
            or cfg.is_pp_mode
            or self._fsdp_wrapped
            or self._accelerate_manages_fsdp
            or self._accelerate_manages_ddp
            or getattr(self, "_qlora_dp_sync", False)
        ):
            return
        base_clip = self.accelerator.clip_grad_norm_

        def single_gpu_clip_grad_norm_(parameters, max_norm, norm_type=2):
            if norm_type != 2 or getattr(self.accelerator, "scaler", None) is not None:
                return base_clip(parameters, max_norm, norm_type)
            params = list(parameters.parameters() if hasattr(parameters, "parameters") else parameters)
            grads = [p.grad for p in params if p.grad is not None]
            if not grads:
                return torch.tensor(0.0)
            first_device = grads[0].device
            if first_device.type != "cuda" or any(
                type(g) is not torch.Tensor or g.device != first_device for g in grads
            ):
                return base_clip(params, max_norm, norm_type)
            # Match torch.nn.utils.clip_grad_norm_ exact L2 norm and clip-coefficient rounding.
            norms = torch._foreach_norm(grads, 2.0)
            total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
            if not is_clipping_enabled(max_norm):
                return total_norm
            clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0)
            deferred = self._grad_scale_deferring_optimizer(params)
            if deferred is not None:
                deferred.defer_grad_scale(clip_coef)
            else:
                torch._foreach_mul_(grads, clip_coef)
            return total_norm

        self.accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_

    def _resolve_fused_head_spec(self, model: nn.Module):
        """Cached ``(backbone, head, head_transform)`` when direct backbone + chunked Triton CE is exact, else None."""
        cache = getattr(self, "_fused_head_cache", None)
        if cache is None:
            cache = self._fused_head_cache = {}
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

    def _can_use_fused_head_loss(self, model, inputs, labels, cp_shard) -> bool:
        if (
            not fused_head_ce_enabled()
            or cp_shard is not None
            or model is None
            or not model.training
            or self.parallelism_config.world_size != 1
            or self._fsdp_wrapped
            or self._accelerate_manages_fsdp
            or self._accelerate_manages_ddp
            or isinstance(model, nn.parallel.DistributedDataParallel)
            or labels is None
            or not labels.is_cuda
            or self.LOSS_READS_LOGITS
            or getattr(self.args, "use_liger_kernel", False)
            or getattr(self.args, "loss_type", "nll") != "nll"
            or getattr(self, "aux_loss_enabled", False)
            or getattr(self, "label_smoother", None) is not None
            or getattr(self, "compute_loss_func", None) is not None
            or inputs.get(TREE_ATTENTION_KEY) is not None
            or inputs.get("shift_labels") is not None
            or inputs.get("logits_to_keep", 0) != 0
            or any(inputs.get(k) is not None for k in _MULTIMODAL_INPUT_KEYS)
        ):
            return False
        return self._resolve_fused_head_spec(model) is not None

    def _compute_fused_head_loss(self, model, inputs, labels, num_items_in_batch):
        backbone, head, transform = self._resolve_fused_head_spec(model)
        backbone_inputs = {k: v for k, v in inputs.items() if k not in ("labels", "num_items_in_batch")}
        if getattr(backbone.forward, NO_SYNTH_POS_SYNC_ATTR, False):
            input_ids = backbone_inputs.get("input_ids")
            if isinstance(input_ids, torch.Tensor):
                uc_memo = getattr(input_ids, _UNIFORM_CAUSAL_MEMO_ATTR, None)
                if uc_memo is not None and uc_memo[0] == input_ids._version and uc_memo[1]:
                    for key in _REDUNDANT_UNIFORM_CAUSAL_KEYS:
                        backbone_inputs.pop(key, None)
        elif fused_lora_linear_enabled() and model.training and torch.is_grad_enabled() and labels.is_cuda:
            advance_lora_philox_step(labels.device)
        runner = getattr(self, "_cuda_graph_runner", None)
        hidden: torch.Tensor | None = None
        all_attended = False
        gc_settled = False
        if runner is not None:
            attn_mask = backbone_inputs.get("attention_mask")
            if attn_mask is None:
                all_attended = True
            else:
                mask_memo = getattr(attn_mask, ALL_ATTENDED_MEMO_ATTR, None)
                all_attended = mask_memo is not None and mask_memo[0] == attn_mask._version and bool(mask_memo[1])
            adaptive_gc = getattr(self, "_adaptive_gc_callback", None)
            gc_settled = adaptive_gc is None or adaptive_gc.checkpointed_layers is not None
            hidden = runner.maybe_forward(
                backbone,
                backbone_inputs,
                all_attended=all_attended,
                gc_settled=gc_settled,
                autocast_factory=self.accelerator.autocast,
            )

        with self.accelerator.autocast():
            if hidden is None:
                track_mem = runner is not None and gc_settled and labels.is_cuda
                alloc_before = torch.cuda.memory_allocated(labels.device) if track_mem else 0
                outputs = backbone(**backbone_inputs)
                hidden = outputs.last_hidden_state
                if track_mem:
                    dynamic_bytes = max(0, torch.cuda.memory_allocated(labels.device) - alloc_before)
                    runner.record_eager_dynamic_bytes(
                        backbone, backbone_inputs, dynamic_bytes, all_attended=all_attended
                    )
            if hidden.shape[0] == 1:
                flat_hidden = hidden[0, :-1, :]
                flat_targets = labels[0, 1:]
            else:
                flat_hidden = hidden.reshape(-1, hidden.shape[-1])
                flat_targets = shift_labels_left(labels).reshape(-1)
            memo = getattr(labels, _VALID_TOKEN_IDX_ATTR, None)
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
            if getattr(self, "model_accepts_loss_kwargs", False) and num_items_in_batch is not None:
                if torch.is_tensor(num_items_in_batch):
                    denom = num_items_in_batch.to(device=loss_sum.device, dtype=torch.float32)
                    loss = torch.where(denom > 0, loss_sum / denom.clamp(min=1.0), loss_sum * 0.0)
                else:
                    denom_f = float(num_items_in_batch)
                    loss = loss_sum / denom_f if denom_f > 0.0 else loss_sum * 0.0
                if self.args.average_tokens_across_devices:
                    if self.args.n_gpu > 1:
                        hf_loss_scale = self.args.n_gpu
                    else:
                        hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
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

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Under CP, the wrapper's loss on this rank's chunk. Metrics are recorded for the once-per-log flush, where
        TRL gathers and reads them per micro-batch."""
        self._warn_once_on_empty_labels(inputs)
        prediction_loss_only = inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        config = self.parallelism_config
        cp_shard = (self.cp_config.cp_rank, config.cp_size) if config.is_cp_mode else None
        if cp_shard is not None:
            self._pad_to_cp_multiple(inputs)
        # Set aside: HF pops the labels under a label smoother or a compute_loss_func.
        labels = inputs.get("labels")
        adaptive_gc = getattr(self, "_adaptive_gc_callback", None)
        if adaptive_gc is not None and any(inputs.get(k) is not None for k in _MULTIMODAL_INPUT_KEYS):
            adaptive_gc.mark_multimodal(model)
            if self._cuda_graph_runner is not None:
                self._cuda_graph_runner.invalidate()
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        elif self._can_use_fused_head_loss(model, inputs, labels, cp_shard):
            loss, outputs = self._compute_fused_head_loss(model, inputs, labels, num_items_in_batch)
        else:
            self._add_trl_forward_inputs(inputs, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                loss, outputs = Trainer.compute_loss(
                    self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch
                )
            loss = self._weigh_router_aux_loss(model, loss, outputs, num_items_in_batch)
        training = self.model.training
        _record_loss_metrics(
            self._loss_metrics["train" if training else "eval"], outputs, inputs, labels, cp_shard, training=training
        )
        return (loss, outputs) if return_outputs else loss

    def _add_trl_forward_inputs(self, inputs, prediction_loss_only: bool | None) -> None:
        """The forward inputs ``SFTTrainer.compute_loss`` adds: router logits where TRL weighs the aux loss and, under
        Liger, the skip-logits verdict, token accuracy and DFT's token scaling."""
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True
        if self.args.use_liger_kernel:
            inputs["skip_logits"] = (
                self.model.training
                or self.args.prediction_loss_only
                or (
                    self.compute_metrics is None
                    and self.preprocess_logits_for_metrics is None
                    and prediction_loss_only is not False
                )
            )
            inputs["return_token_accuracy"] = True
            inputs["use_token_scaling"] = self.args.loss_type == "dft"

    def _pad_to_cp_multiple(self, inputs) -> None:
        """Pad sequence columns in place to a multiple of ``cp_size``, with the tokenizer's pad id (never vocabulary
        token 0) on ``input_ids`` and the ignore index on ``labels``."""
        cp_size = self.parallelism_config.cp_size
        labels = inputs.get("labels")
        if labels is None or labels.shape[1] % cp_size == 0:
            return
        pad_len = cp_size - labels.shape[1] % cp_size
        pad_token_id = resolve_tokenizer(self.processing_class).pad_token_id
        if pad_token_id is None:
            raise ValueError(
                "Context parallelism pads every sequence to a multiple of "
                "context_parallel_size and needs the tokenizer's pad_token_id; the "
                "processing_class passed to the trainer has none. Set one (commonly the "
                "EOS token) rather than padding with vocabulary token 0."
            )
        fills = {"input_ids": pad_token_id, "labels": LABEL_IGNORE_INDEX, "attention_mask": 0, "position_ids": 0}
        for key, fill in fills.items():
            if key in inputs:
                inputs[key] = torch.nn.functional.pad(inputs[key], (0, pad_len), value=fill)

    def _weigh_router_aux_loss(self, model, loss, outputs, num_items_in_batch):
        """``coef x mean(aux)`` per optimizer step, ``coef x aux`` in an eval batch; HF's ``num_items_in_batch`` path
        would weigh the aux mean ``processes x accumulation`` times. The forward adds the term only when handed labels,
        which HF withholds under a label smoother or ``compute_loss_func``; it is then added here alone."""
        aux = outputs.get("aux_loss") if isinstance(outputs, dict) else None
        if aux is None or num_items_in_batch is None:
            return loss
        weighted = require_router_aux_loss_coef(base_transformers_model(model).config) * aux.to(loss.dtype)
        forward_added = weighted if self.label_smoother is None and self.compute_loss_func is None else 0.0
        target = weighted / self.current_gradient_accumulation_steps if model.training else weighted
        # The factor Trainer.compute_loss multiplies a loss by on the num_items_in_batch path.
        if not self.args.average_tokens_across_devices:
            hf_loss_scale = 1
        elif self.args.n_gpu > 1:
            hf_loss_scale = self.args.n_gpu
        else:
            hf_loss_scale = self.accelerator.num_processes // self.get_tp_size()
        return loss - forward_added * hf_loss_scale + target

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """Fold the deferred loss-metric sums into ``_metrics`` before the base trainer averages them."""
        self._drain_loss_metrics()
        super().log(logs, start_time)

    def _drain_loss_metrics(self):
        """COLLECTIVE outside PP. A window with no loss forward anywhere emits nothing rather than a 0.0 accuracy. PP
        records nothing here, so it skips the flush, as does a subclass with :attr:`RECORDS_LOSS_METRICS` off."""
        if self._pp_runner is not None or not self.RECORDS_LOSS_METRICS:
            return
        mode = "train" if self.model.training else "eval"
        world = self._loss_metrics[mode].flush()
        if not world:
            return
        # Every rank records its whole batch, which the ranks of a TP/ETP/CP group share.
        attended = int(world.pop("attended_tokens")) // self.parallelism_config.non_dp_replication_factor
        self._total_train_tokens += attended
        self._metrics[mode]["num_attended_tokens_seen"] = [self._total_train_tokens]
        for key, value in world.items():
            self._metrics[mode][key].append(value)

    @cached_property
    def _forward_accepts_skip_logits(self) -> bool:
        """Whether forward was patched with Liger ``lce_forward``; read at the first eval step, so both the class-level
        patch and TRL's instance-level re-application are visible."""
        model = self._top_level_model()
        try:
            return "skip_logits" in inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            return False

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        """Route loss-only eval through Liger's fused CE rather than materialize full ``[B, S, vocab]`` fp32 logits;
        every other clause names a consumer that still needs real logits."""
        if (
            prediction_loss_only
            and not self.LOSS_READS_LOGITS
            and not self.parallelism_config.is_cp_mode
            and self.args.use_liger_kernel
            and "skip_logits" not in inputs
            and inputs.get("labels") is not None
            and self._forward_accepts_skip_logits
        ):
            inputs = {**inputs, "skip_logits": True}
        return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)
