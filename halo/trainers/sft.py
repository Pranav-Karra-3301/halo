"""TRL's SFTTrainer under the trainer spine, with tree packing, router aux-loss weighting, the CP loss and its own loss
metrics, folded across the world once per log."""

import contextlib
import copy
import gc
import inspect
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar

import datasets
import torch
from accelerate.data_loader import DataLoaderShard
from accelerate.utils import send_to_device
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from torch.distributed.tensor import DTensor
from transformers import Trainer
from trl import SFTTrainer
from trl.trainer.utils import entropy_from_logits

from halo.callbacks.gradient_checkpointing_plan import (
    GradientCheckpointingPlanCallback,
    build_single_gpu_adaptive_checkpointing_callback,
)
from halo.distributed.context_parallel.sequence_chunks import cp_local_targets, cp_shift_against_full_labels
from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger.cross_entropy import FusedHeadLossUnavailable, fused_head_loss
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR, fused_loss_applied
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.tree_plan import TREE_ATTENTION_KEY
from halo.models.backbone_graph import BackboneGraphRunner
from halo.models.families.inkling2_packing import install_packed_inkling2_projections
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.lora_fast_linear import install_fused_lora_linear
from halo.models.moe.balancing import expert_load_token_weights
from halo.models.moe.config_fields import require_router_aux_loss_coef
from halo.models.mtp.acceptance import MTP_ACCEPTANCE_GREEDY, MTP_ACCEPTANCE_TV, MTP_SCORED_POSITIONS, MTP_TOP1
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.ctor_slots import get_ctor_arg, get_ctor_config, resolve_ctor_positions
from halo.trainers.construction.trainer_rules import reject_cp_packed_collator, reject_multi_document_collator
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.hidden_state_forward import forward_redirection
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.parallelism.grad_clipping import is_clipping_enabled

logger = logging.getLogger(__name__)

_CTOR_POSITIONS = resolve_ctor_positions(SFTTrainer, "model", "args", "data_collator", "train_dataset")

_FUSED_HEAD_DISQUALIFYING_INPUTS = (
    "pixel_values",
    "mm_encoder_outputs",
    "shift_labels",
    "logits_to_keep",
    "output_router_logits",
    "output_hidden_states",
    "output_attentions",
)
_FUSED_HEAD_NON_BACKBONE_KEYS = frozenset({"labels", "num_items_in_batch", "return_loss"})
_MULTIMODAL_INPUT_KEYS = ("pixel_values", "pixel_values_videos", "mm_encoder_outputs", "image_grid_thw", "video_grid_thw")
_VALID_TOKEN_IDX_ATTR = "_halo_valid_token_idx"
_BATCH_STATIC_META_ATTR = "_halo_batch_static_meta"


def _extract_cpu_batch_meta(inputs) -> tuple[bool | None, bool, torch.Tensor | None, int]:
    """Extract all-attended flag, sequential-position flag, and shifted valid-target indices on CPU before H2D
    transfer so the GPU step avoids per-step ``torch.nonzero`` and mask-check host syncs."""
    if not isinstance(inputs, dict):
        return None, False, None, 0
    all_attended: bool | None = None
    mask = inputs.get("attention_mask")
    if mask is None:
        all_attended = True
    elif isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.ndim == 2:
        all_attended = bool(mask.all())

    sequential_positions = False
    pos = inputs.get("position_ids")
    input_ids = inputs.get("input_ids")
    if pos is None:
        sequential_positions = isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2
    elif isinstance(pos, torch.Tensor) and pos.device.type == "cpu" and pos.ndim == 2:
        expected = torch.arange(pos.shape[1], dtype=pos.dtype).unsqueeze(0)
        sequential_positions = bool((pos == expected).all())

    valid_idx_cpu: torch.Tensor | None = None
    shifted_len = 0
    cpu_labels = inputs.get("labels")
    if (
        isinstance(cpu_labels, torch.Tensor)
        and cpu_labels.device.type == "cpu"
        and cpu_labels.ndim == 2
        and cpu_labels.shape[1] >= 2
    ):
        shifted = cpu_labels[:, 1:].reshape(-1)
        shifted_len = int(shifted.numel())
        valid_idx_cpu = torch.nonzero(shifted != LABEL_IGNORE_INDEX, as_tuple=False).reshape(-1)
    return all_attended, sequential_positions, valid_idx_cpu, shifted_len


def _attach_cuda_batch_meta(
    prepared,
    all_attended: bool | None,
    sequential_positions: bool,
    valid_idx_cpu: torch.Tensor | None,
    shifted_len: int,
) -> None:
    if not isinstance(prepared, dict):
        return
    cuda_ids = prepared.get("input_ids")
    if all_attended is not None and isinstance(cuda_ids, torch.Tensor) and cuda_ids.is_cuda and not cuda_ids.is_inference():
        setattr(cuda_ids, _BATCH_STATIC_META_ATTR, (cuda_ids._version, all_attended, sequential_positions))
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
    """Wrap an Accelerate ``DataLoaderShard`` on single-GPU CUDA so CPU-side mask, position, and label compaction
    metadata is extracted before ``send_to_device`` without altering batch dict keys."""

    def __init__(self, loader: DataLoaderShard):
        self._loader = loader
        self._target_device = loader.device
        self._non_blocking = bool(getattr(loader, "_non_blocking", False))
        loader.device = None

    def __iter__(self):
        for batch in self._loader:
            all_attended, seq_pos, valid_idx_cpu, shifted_len = _extract_cpu_batch_meta(batch)
            cuda_batch = send_to_device(batch, self._target_device, non_blocking=self._non_blocking)
            _attach_cuda_batch_meta(cuda_batch, all_attended, seq_pos, valid_idx_cpu, shifted_len)
            yield cuda_batch

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name: str):
        return getattr(self._loader, name)


class _SynthesizedLigerConfig(dict):
    """Dict synthesized by ``DistributedTrainerMixin`` with a default ``fused_linear_cross_entropy=False``; clears its
    marker if a caller explicitly writes ``fused_linear_cross_entropy`` in place before reusing ``training_args``."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._synthetic_flce_false = True

    def __setitem__(self, key, value):
        if key == "fused_linear_cross_entropy":
            self._synthetic_flce_false = False
        super().__setitem__(key, value)

    def update(self, *args, **kwargs):
        other = dict(*args, **kwargs)
        if "fused_linear_cross_entropy" in other:
            self._synthetic_flce_false = False
        super().update(other)

    def __ior__(self, other):
        other_dict = dict(other)
        if "fused_linear_cross_entropy" in other_dict:
            self._synthetic_flce_false = False
        return super().__ior__(other_dict)

    def setdefault(self, key, default=None):
        if key == "fused_linear_cross_entropy":
            self._synthetic_flce_false = False
        return super().setdefault(key, default)

    def __copy__(self):
        cloned = _SynthesizedLigerConfig(self)
        cloned._synthetic_flce_false = self._synthetic_flce_false
        return cloned

    def __deepcopy__(self, memo):
        cloned = _SynthesizedLigerConfig(copy.deepcopy(dict(self), memo))
        cloned._synthetic_flce_false = self._synthetic_flce_false
        return cloned


@dataclass(frozen=True)
class _SftFusedHead:
    """Cached frozen-head FLCE capability for one base model, resolved once so the meta-shell head-transform probe
    never runs per step."""

    base: torch.nn.Module
    backbone: torch.nn.Module
    head: torch.nn.Linear
    fused_loss: Callable[..., tuple[torch.Tensor, torch.Tensor]]
    backbone_params: frozenset[str]
    takes_var_kwargs: bool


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
        targets = labels[:, 1:] if cp_shard is None else cp_local_targets(labels, *cp_shard)
        tokens = (targets != LABEL_IGNORE_INDEX).sum()
        metrics.fraction("mean_token_accuracy", outputs.token_accuracy * tokens, tokens)
        entropy = getattr(outputs, "entropy", None)
        if entropy is not None:
            metrics.fraction("entropy", entropy * tokens, tokens)
    # The whole batch on every rank, padding-free rows by their length: the flush divides the world sum by the ranks
    # sharing a batch. Only train advances the run's counter; eval contributes a structural zero.
    attention_mask = inputs.get("attention_mask")
    attended = attention_mask.sum() if attention_mask is not None else inputs["input_ids"].numel()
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
        ctor_cfg = get_ctor_config(args, kwargs, _CTOR_POSITIONS)
        raw_liger = getattr(ctor_cfg, "liger_kernel_config", None)
        explicit_flce_off = (
            isinstance(raw_liger, Mapping)
            and not getattr(raw_liger, "_synthetic_flce_false", False)
            and raw_liger.get("fused_linear_cross_entropy") is False
        )
        _replace_chunked_nll_loss_type(ctor_cfg)
        kwargs = self._init_distributed_config(kwargs, ctor_args=args, ctor_positions=_CTOR_POSITIONS)
        if ctor_cfg is not None and not explicit_flce_off:
            post_liger = getattr(ctor_cfg, "liger_kernel_config", None)
            if (
                post_liger is not raw_liger
                and isinstance(post_liger, Mapping)
                and post_liger.get("fused_linear_cross_entropy") is False
            ):
                with contextlib.suppress(AttributeError, TypeError):
                    ctor_cfg.liger_kernel_config = _SynthesizedLigerConfig(post_liger)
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
        self._sft_fused_head_cache: dict[int, _SftFusedHead | None] = {}
        self._sft_unwrapped_cache: dict[int, torch.nn.Module] = {}
        self._sft_fused_head_active_logged: set[int] = set()
        self._sft_fused_head_miss_logged: set[tuple[int, str]] = set()
        self._sft_flce_explicitly_disabled = explicit_flce_off
        self._adaptive_gc_callback = None
        self._backbone_graph_runner: BackboneGraphRunner | None = None

        pc = self.parallelism_config
        has_accelerator = getattr(self, "accelerator", None) is not None
        fsdp_or_ddp = (
            getattr(self, "_fsdp_wrapped", False)
            or getattr(self, "_accelerate_manages_fsdp", False)
            or getattr(self, "_accelerate_manages_ddp", False)
        )
        single_gpu_plain = (
            has_accelerator
            and getattr(pc, "world_size", None) == 1
            and not fsdp_or_ddp
            and not getattr(pc, "is_tp_mode", False)
            and not getattr(pc, "is_cp_mode", False)
            and not getattr(pc, "is_pp_mode", False)
        )
        if has_accelerator and not fsdp_or_ddp and not getattr(pc, "is_tp_mode", False):
            install_fused_lora_linear(self.model)
            install_packed_inkling2_projections(self.model)
        if single_gpu_plain:
            self._install_single_gpu_dataloader_meta()
            self._install_single_gpu_deferred_clip()
            self._install_single_gpu_fast_train_mode()
            self._install_adaptive_single_gpu_gc()
            self._backbone_graph_runner = BackboneGraphRunner()

    def _install_single_gpu_dataloader_meta(self) -> None:
        """Intercept single-GPU Accelerate ``prepare_data_loader`` so CPU-side attention-mask, position, and
        completion-label compaction metadata is stamped before H2D transfer."""
        if getattr(self.accelerator, "_halo_cpu_meta_dl", False):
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

    def _install_single_gpu_deferred_clip(self) -> None:
        """Fast zero-sync single-GPU L2 gradient clipping with deferred scaling into ``AdamWBF16``."""
        if getattr(self.accelerator, "_halo_single_gpu_clip", False) or getattr(self, "_qlora_dp_sync", False):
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
            if first_device.type != "cuda" or any(type(g) is not torch.Tensor or g.device != first_device for g in grads):
                return base_clip(params, max_norm, norm_type)
            norms = torch._foreach_norm(grads, dtype=torch.float32)
            total_norm = torch.linalg.vector_norm(torch.stack(norms))
            if not is_clipping_enabled(max_norm):
                return total_norm
            clip_coef = torch.nan_to_num((float(max_norm) / (total_norm + 1e-6)).clamp(max=1.0), nan=1.0)
            deferred = self._grad_scale_deferring_optimizer(params)
            if deferred is not None:
                deferred.defer_grad_scale(clip_coef)
            else:
                torch._foreach_mul_(grads, clip_coef)
            return total_norm

        self.accelerator.clip_grad_norm_ = single_gpu_clip_grad_norm_
        self.accelerator._halo_single_gpu_clip = True

    def _install_single_gpu_fast_train_mode(self) -> None:
        """Skip redundant full-tree ``model.train(True)`` submodule walks on every single-GPU training step while
        resetting automatically on any ``model.eval()`` or ``model.train(False)`` call."""
        target = getattr(self, "model", None)
        if target is None or getattr(target, "_halo_fast_train_installed", False):
            return
        orig_train = target.train

        def fast_train(mode: bool = True):
            if mode and getattr(target, "_halo_all_train", False):
                return target
            res = orig_train(mode)
            target._halo_all_train = bool(mode)
            return res

        target.train = fast_train
        target._halo_all_train = False
        target._halo_fast_train_installed = True

    def _prepare_inputs(self, inputs):
        all_attended, seq_pos, valid_idx_cpu, shifted_len = _extract_cpu_batch_meta(inputs)
        prepared = super()._prepare_inputs(inputs)
        _attach_cuda_batch_meta(prepared, all_attended, seq_pos, valid_idx_cpu, shifted_len)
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

    def training_step(self, model, inputs, num_items_in_batch=None):
        adaptive_gc = getattr(self, "_adaptive_gc_callback", None)
        can_retry = adaptive_gc is not None and self.args.gradient_accumulation_steps == 1
        if not can_retry:
            return super().training_step(model, inputs, num_items_in_batch)

        cpu_rng = torch.get_rng_state()
        cuda_device = (
            next((t.device for t in inputs.values() if isinstance(t, torch.Tensor) and t.is_cuda), None)
            if isinstance(inputs, Mapping)
            else None
        )
        cuda_rng = torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None
        train_wm = self._loss_metrics["train"]
        wm_lens = {k: len(rows) for k, (_, rows) in train_wm._records.items()}
        trl_metrics = getattr(self, "_metrics", None)
        trl_train = trl_metrics.get("train") if isinstance(trl_metrics, dict) else None
        trl_lens = {k: len(v) for k, v in trl_train.items()} if isinstance(trl_train, dict) else None

        oom_msg: str | None = None
        try:
            return super().training_step(model, inputs, num_items_in_batch)
        except torch.OutOfMemoryError as exc:
            oom_msg = str(exc)

        # Outside the except block: exception traceback frames and failed-step activations are released before recovery.
        if not adaptive_gc.backoff_after_oom(model):
            raise torch.OutOfMemoryError(oom_msg or "CUDA out of memory")
        if self._backbone_graph_runner is not None:
            self._backbone_graph_runner.disable()
        model.zero_grad(set_to_none=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Restore RNG streams and roll back any metrics recorded before the OOM so the retry never double-logs.
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None and cuda_device is not None:
            torch.cuda.set_rng_state(cuda_rng, cuda_device)
        for key in list(train_wm._records.keys()):
            if key not in wm_lens:
                del train_wm._records[key]
            else:
                _, rows = train_wm._records[key]
                del rows[wm_lens[key] :]
        if trl_lens is not None and isinstance(trl_train, dict):
            for key in list(trl_train.keys()):
                if key not in trl_lens:
                    del trl_train[key]
                else:
                    del trl_train[key][trl_lens[key] :]

        return super().training_step(model, inputs, num_items_in_batch)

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
            if self._backbone_graph_runner is not None:
                self._backbone_graph_runner.invalidate()
        if cp_shard is not None:
            # No num_items_in_batch: per-token loss scaling is wrong under CP.
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True)
        else:
            fused_head = self._resolve_eligible_fused_head(model, inputs, labels, prediction_loss_only)
            tree_plan = inputs.get(TREE_ATTENTION_KEY)
            if fused_head is not None:
                with expert_load_token_weights(None if tree_plan is None else tree_plan["leaf_count"]):
                    loss, outputs = self._compute_fused_head_loss(
                        model, fused_head, inputs, labels, num_items_in_batch
                    )
            else:
                self._add_trl_forward_inputs(inputs, prediction_loss_only)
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

    def _resolve_sft_fused_head(self, model) -> _SftFusedHead | None:
        """Resolve once per base model whether SFT can score a frozen bias-free head through Liger's chunked FLCE
        without materializing ``[B, S, V]`` fp32 logits (e.g. softcapped or vocab-truncated heads that Liger's
        ``lce_forward`` does not patch)."""
        if model is None or getattr(self, "_sft_flce_explicitly_disabled", False):
            return None
        cache = self._sft_fused_head_cache
        model_key = id(model)
        if model_key in cache:
            return cache[model_key]
        base = base_transformers_model(model)
        base_key = id(base)
        if base_key in cache:
            result = cache[base_key]
            cache[model_key] = result
            return result
        result = self._probe_sft_fused_head(model, base)
        cache[base_key] = result
        cache[model_key] = result
        return result

    @staticmethod
    def _probe_sft_fused_head(model, base) -> _SftFusedHead | None:
        cfg = getattr(base, "config", None)
        applied = getattr(cfg, LIGER_APPLIED_CONFIG_ATTR, None)
        if cfg is None or applied is None or fused_loss_applied(cfg):
            return None
        if applied.get("fused_linear_cross_entropy") is False:
            return None
        for carrier in (model, base):
            peft_cfg = getattr(carrier, "peft_config", None)
            if isinstance(peft_cfg, dict) and any(getattr(c, "is_prompt_learning", False) for c in peft_cfg.values()):
                return None
        if (
            get_config_field(cfg, "output_router_logits", False)
            or get_config_field(cfg, "output_hidden_states", False)
            or get_config_field(cfg, "output_attentions", False)
            or get_config_field(cfg, "num_nextn_predict_layers", 0)
        ):
            return None
        backbone = hidden_state_backbone(base)
        if backbone is None or backbone is base:
            return None
        head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
        if not isinstance(head, torch.nn.Linear) or head.bias is not None or head.weight.requires_grad:
            return None
        try:
            fused_loss = fused_head_loss(base)
        except FusedHeadLossUnavailable:
            return None
        params = inspect.signature(backbone.forward).parameters
        takes_var_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        backbone_params = frozenset(
            name
            for name, p in params.items()
            if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
        )
        return _SftFusedHead(base, backbone, head, fused_loss, backbone_params, takes_var_kwargs)

    def _log_fused_head_miss_once(self, entry: _SftFusedHead, reason: str, *, message: str | None = None) -> None:
        logged = self._sft_fused_head_miss_logged
        key = (id(entry.base), reason)
        if key not in logged:
            logged.add(key)
            if is_global_main_process():
                logger.info(
                    message
                    or "Frozen-head chunked cross-entropy bypassed on %s (%s); falling back to standard forward.",
                    type(entry.base).__name__,
                    reason,
                )

    def _resolve_eligible_fused_head(
        self, model, inputs: dict, labels: torch.Tensor | None, prediction_loss_only: bool | None
    ) -> _SftFusedHead | None:
        entry = self._resolve_sft_fused_head(model)
        if entry is None:
            return None
        reason: str | None = None
        config = self.parallelism_config
        if labels is None or self.LOSS_READS_LOGITS:
            reason = "no_labels_or_loss_reads_logits"
        elif getattr(config, "tp_size", 1) > 1 or getattr(config, "pp_size", 1) > 1:
            reason = "tp_or_pp_enabled"
        elif getattr(self, "label_smoother", None) is not None or getattr(self, "compute_loss_func", None) is not None:
            reason = "custom_loss_or_label_smoother"
        elif getattr(self, "aux_loss_enabled", False) or getattr(self.args, "loss_type", "nll") != "nll":
            reason = "aux_loss_or_non_nll"
        elif inputs.get("return_dict") is False or (
            inputs.get("return_dict") is None
            and (
                not getattr(entry.base.config, "use_return_dict", True)
                or not getattr(getattr(entry.backbone, "config", None), "use_return_dict", True)
            )
        ):
            reason = "return_dict_false"
        elif not self.model.training and not (
            getattr(self.args, "prediction_loss_only", False)
            or (
                getattr(self, "compute_metrics", None) is None
                and getattr(self, "preprocess_logits_for_metrics", None) is None
                and prediction_loss_only is not False
            )
        ):
            reason = "eval_requires_logits"
        elif any(inputs.get(k) is not None for k in _FUSED_HEAD_DISQUALIFYING_INPUTS):
            reason = "disqualifying_forward_input"
        elif not isinstance(labels, torch.Tensor) or not labels.is_cuda or labels.ndim != 2 or labels.shape[1] < 2:
            reason = "invalid_or_non_cuda_labels"
        else:
            input_ids, inputs_embeds = inputs.get("input_ids"), inputs.get("inputs_embeds")
            if (input_ids is None) == (inputs_embeds is None) or (
                (input_ids is not None and not input_ids.is_cuda)
                or (inputs_embeds is not None and not inputs_embeds.is_cuda)
            ):
                reason = "invalid_or_non_cuda_inputs"
            elif getattr(self.args, "fp16", False):
                reason = "fp16_enabled"
            elif (
                type(entry.head) is not torch.nn.Linear
                or entry.head.weight.requires_grad
                or isinstance(entry.head.weight, DTensor)
                or hasattr(entry.head, "_hf_hook")
                or entry.head._forward_hooks
                or entry.head._forward_pre_hooks
                or entry.head._backward_hooks
                or entry.head._backward_pre_hooks
            ):
                reason = "head_sharded_trainable_or_hooked"
            elif not entry.takes_var_kwargs:
                backbone_keys = {k for k in inputs if k not in _FUSED_HEAD_NON_BACKBONE_KEYS}
                if not (backbone_keys <= entry.backbone_params):
                    reason = "extra_backbone_kwargs"
        if reason is not None:
            self._log_fused_head_miss_once(entry, reason)
            return None
        return entry

    def _hf_loss_scale(self) -> int:
        """The factor ``Trainer.compute_loss`` multiplies a loss by on the ``num_items_in_batch`` path."""
        if not getattr(self.args, "average_tokens_across_devices", False):
            return 1
        if getattr(self.args, "n_gpu", 1) > 1:
            return self.args.n_gpu
        return self.accelerator.num_processes // self.get_tp_size()

    def _compute_fused_head_loss(
        self,
        model,
        entry: _SftFusedHead,
        inputs: dict,
        labels: torch.Tensor,
        num_items_in_batch,
    ) -> tuple[torch.Tensor, LigerMoeCausalLMOutputWithPast]:
        """Run the backbone and chunked fused linear cross-entropy inside ``model``'s wrapper hooks via
        :func:`forward_redirection` (composed, avoiding MRO conflicts with ``HiddenStateForwardMixin`` subclasses)."""
        backbone_inputs = {k: v for k, v in inputs.items() if k not in _FUSED_HEAD_NON_BACKBONE_KEYS}
        backbone_inputs["use_cache"] = False
        use_num_items = num_items_in_batch is not None and getattr(self, "model_accepts_loss_kwargs", False)
        adaptive_gc = getattr(self, "_adaptive_gc_callback", None)
        gc_settled = adaptive_gc is None or adaptive_gc.checkpointed_calls is not None
        graph_runner = getattr(self, "_backbone_graph_runner", None) if model.training else None

        input_ids = inputs.get("input_ids")
        static_meta = getattr(input_ids, _BATCH_STATIC_META_ATTR, None) if isinstance(input_ids, torch.Tensor) else None
        all_attended = False
        sequential_positions = False
        if static_meta is not None and static_meta[0] == input_ids._version:
            all_attended = bool(static_meta[1])
            sequential_positions = bool(static_meta[2])

        valid_idx_memo = getattr(labels, _VALID_TOKEN_IDX_ATTR, None)
        valid_idx_cuda: torch.Tensor | None = None
        n_valid_known: int | None = None
        expected_shifted = labels.shape[0] * (labels.shape[1] - 1)
        if (
            valid_idx_memo is not None
            and valid_idx_memo[0] == labels._version
            and valid_idx_memo[3] == expected_shifted
        ):
            valid_idx_cuda = valid_idx_memo[1]
            n_valid_known = int(valid_idx_memo[2])

        def _fused_forward(**call_kwargs) -> LigerMoeCausalLMOutputWithPast:
            bump_forward_generation()
            if graph_runner is not None:
                backbone_out = graph_runner.run(
                    entry.backbone,
                    model,
                    call_kwargs,
                    all_attended=all_attended,
                    sequential_positions=sequential_positions,
                    gc_settled=gc_settled,
                )
            else:
                backbone_out = entry.backbone(**call_kwargs)
            hidden = backbone_out.last_hidden_state
            shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
            shift_labels = labels[:, 1:].reshape(-1)
            fused_kwargs: dict[str, object] = {
                "frozen_head": True,
                "reduction": "sum" if use_num_items else "mean",
                "use_chunked_ce": True,
                "return_entropy": True,
            }
            if valid_idx_cuda is not None:
                fused_kwargs["valid_idx"] = valid_idx_cuda
            loss, predicted_tokens, mean_entropy = entry.fused_loss(
                shift_hidden,
                shift_labels,
                **fused_kwargs,
            )
            with torch.no_grad():
                valid_mask = shift_labels != LABEL_IGNORE_INDEX
                if n_valid_known is not None:
                    token_accuracy = (
                        ((predicted_tokens == shift_labels) & valid_mask).sum().float() / float(max(n_valid_known, 1))
                    )
                    has_valid = n_valid_known > 0
                else:
                    valid_count = valid_mask.sum()
                    token_accuracy = ((predicted_tokens == shift_labels) & valid_mask).sum().float() / valid_count.clamp(
                        min=1
                    )
                    has_valid = None
            if mean_entropy is not None:
                if id(entry.base) not in self._sft_fused_head_active_logged and (
                    has_valid if has_valid is not None else valid_count.item() > 0
                ):
                    self._sft_fused_head_active_logged.add(id(entry.base))
                    if is_global_main_process():
                        logger.info(
                            "Frozen-head chunked cross-entropy active on %s "
                            "(set liger_kernel_config.fused_linear_cross_entropy=false to disable).",
                            type(entry.base).__name__,
                        )
            else:
                self._log_fused_head_miss_once(
                    entry,
                    f"runtime_liger_fallback_{shift_hidden.dtype}_{entry.head.weight.dtype}",
                    message=(
                        "Frozen-head chunked cross-entropy fell back to Liger FLCE (without entropy) on %s (%s) "
                        "inside the redirected backbone forward."
                    ),
                )
            if use_num_items:
                denom = (
                    num_items_in_batch.to(loss.device).clamp(min=1)
                    if isinstance(num_items_in_batch, torch.Tensor)
                    else max(num_items_in_batch, 1)
                )
                loss = loss / denom * self._hf_loss_scale()
            output = LigerMoeCausalLMOutputWithPast(
                loss=loss,
                aux_loss=None,
                token_accuracy=token_accuracy,
                logits=None,
                cache=getattr(backbone_out, "cache", getattr(backbone_out, "past_key_values", None)),
                hidden_states=getattr(backbone_out, "hidden_states", None),
                attentions=getattr(backbone_out, "attentions", None),
                router_logits=getattr(backbone_out, "router_logits", None),
            )
            if mean_entropy is not None:
                output.entropy = mean_entropy
            return output

        redirection = forward_redirection(self)
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None:
            unwrap_cache = getattr(self, "_sft_unwrapped_cache", None)
            if unwrap_cache is None:
                unwrap_cache = {}
                self._sft_unwrapped_cache = unwrap_cache
            unwrapped = unwrap_cache.get(id(model))
            if unwrapped is None:
                unwrapped = accelerator.unwrap_model(model)
                unwrap_cache[id(model)] = unwrapped
        else:
            unwrapped = model
        outputs = redirection(model, unwrapped, _fused_forward, **backbone_inputs)
        return outputs.loss, outputs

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
        hf_loss_scale = self._hf_loss_scale()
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
        if getattr(model, "_halo_all_train", False):
            model._halo_all_train = False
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
