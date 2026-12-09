"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import env_flag
from halo.hardware import detect_gpu_model
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    adaptive_single_gpu_budget_bytes,
    apply_call_prefix_checkpointing_policy,
    apply_checkpointing_policy,
    apply_two_tier_checkpointing_policy,
    candidate_policies,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_layers,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_call_prefix_checkpoint_count,
    resolve_policy,
    resolve_two_tier_checkpoint_counts,
    restore_call_prefix_checkpointing_policy,
    scale_step_memory_to_max_tokens,
)
from halo.models.introspection.loops import is_looped
from halo.models.introspection.module_tree import backbone_with_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak at each micro-step's first backward
    recompute, each recompute's allocation delta, a checkpoint's input size and the peak before the optimizer step.
    transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._head_phase_peak = 0
        self._backward_peak: int | None = None
        self._recompute: list[int] = []
        self._layer_input = 0
        self._base_allocated = reader.allocated()
        self._max_tokens = 0
        self._call_cursor = 0
        self._call_layer_indices: list[int] = []
        self._call_input_bytes: list[int] = []
        self._call_recompute_bytes: dict[int, int] = {}
        self._call_mlp_recompute_bytes: dict[int, int] = {}
        self._call_mlp_io_bytes: dict[int, int] = {}
        self._active_recompute_call: int | None = None
        self._mlp_start_alloc = 0
        self._in_backward_recompute = False
        layers = plan_layers(model)
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for layer_idx, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(layer_idx, checkpoint)
        self._mlp_hooks: list[torch.utils.hooks.RemovableHandle] = []
        for layer in layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, torch.nn.Module):
                self._mlp_hooks.append(mlp.register_forward_pre_hook(self._on_mlp_pre))
                self._mlp_hooks.append(mlp.register_forward_hook(self._on_mlp_post))
        backbone = backbone_with_layers(base_transformers_model(model))
        self._backbone_hook = (
            backbone.register_forward_pre_hook(self._on_backbone_forward) if backbone is not None else None
        )
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def _on_backbone_forward(self, _module, _args) -> None:
        if not in_backward_pass():
            self._call_cursor = 0

    def _on_mlp_pre(self, _module, _args) -> None:
        if self._active_recompute_call is not None:
            self._mlp_start_alloc = self._reader.allocated()

    def _on_mlp_post(self, _module, args, output) -> None:
        call_pos = self._active_recompute_call
        if call_pos is None:
            return
        delta = max(self._reader.allocated() - self._mlp_start_alloc, 0)
        self._call_mlp_recompute_bytes[call_pos] = max(self._call_mlp_recompute_bytes.get(call_pos, 0), delta)
        in_t = args[0] if args and isinstance(args[0], torch.Tensor) else None
        out_t = output[0] if isinstance(output, tuple) and output else output
        io_bytes = (in_t.untyped_storage().nbytes() if isinstance(in_t, torch.Tensor) else 0) + (
            out_t.untyped_storage().nbytes() if isinstance(out_t, torch.Tensor) else 0
        )
        self._call_mlp_io_bytes[call_pos] = max(self._call_mlp_io_bytes.get(call_pos, 0), io_bytes)

    def mark_backward_end(self) -> None:
        """Take the peak of the step's forwards and backwards, before the optimizer step allocates its own."""
        self._backward_peak = self._reader.peak()

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        for handle in self._mlp_hooks:
            handle.remove()
        self._mlp_hooks.clear()
        if self._backbone_hook is not None:
            self._backbone_hook.remove()
            self._backbone_hook = None
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        peak = self._reader.peak()
        return StepMemory(
            peak=peak,
            head_phase_peak=self._head_phase_peak,
            backward_peak=peak if self._backward_peak is None else self._backward_peak,
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, layer_idx: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            call_pos = self._call_cursor
            self._call_cursor = call_pos + 1
            if call_pos == len(self._call_layer_indices):
                self._call_layer_indices.append(layer_idx)
                self._call_input_bytes.append(0)
            return checkpoint(functools.partial(self._measure, call_pos, function), *args, **kwargs)

        return measuring

    @property
    def base_allocated_bytes(self) -> int:
        return self._base_allocated

    @property
    def measured_tokens(self) -> int:
        return self._max_tokens

    @property
    def call_layer_indices(self) -> tuple[int, ...]:
        return tuple(self._call_layer_indices)

    @property
    def call_recompute_bytes(self) -> tuple[int, ...]:
        fallback = max(self._recompute) if self._recompute else 0
        return tuple(self._call_recompute_bytes.get(i, fallback) for i in range(len(self._call_layer_indices)))

    @property
    def call_input_bytes(self) -> tuple[int, ...]:
        return tuple(self._call_input_bytes)

    @property
    def call_mlp_recompute_bytes(self) -> tuple[int, ...]:
        return tuple(self._call_mlp_recompute_bytes.get(i, 0) for i in range(len(self._call_layer_indices)))

    @property
    def call_mlp_io_bytes(self) -> tuple[int, ...]:
        return tuple(self._call_mlp_io_bytes.get(i, 0) for i in range(len(self._call_layer_indices)))

    def _measure(self, call_pos: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            self._in_backward_recompute = False
            hs = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
            if isinstance(hs, torch.Tensor):
                inp_bytes = hs.untyped_storage().nbytes()
                self._layer_input = inp_bytes
                if call_pos < len(self._call_input_bytes):
                    self._call_input_bytes[call_pos] = max(self._call_input_bytes[call_pos], inp_bytes)
                if hs.ndim >= 2:
                    self._max_tokens = max(self._max_tokens, math.prod(hs.shape[:-1]))
            return function(*args, **kwargs)
        if not self._in_backward_recompute:
            self._head_phase_peak = max(self._head_phase_peak, self._reader.peak())
            self._in_backward_recompute = True
        start = self._reader.allocated()
        self._active_recompute_call = call_pos
        try:
            output = function(*args, **kwargs)
        finally:
            self._active_recompute_call = None
        delta = max(self._reader.allocated() - start, 0)
        self._recompute.append(delta)
        self._call_recompute_bytes[call_pos] = max(self._call_recompute_bytes.get(call_pos, 0), delta)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, backward, recompute, neg_input, world_ratio, non_torch = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.backward_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, backward, recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, self.floor_index)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} (0 = off{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, reserved {world.reserved_peak / gib:.2f} GiB, one "
                f"layer's activations {world.layer_recompute_bytes / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)


class AdaptiveSingleGpuCheckpointingCallback(TrainerCallback):
    """Single-GPU bounded-length SFT checkpointing relaxation (standard and looped backbones): measures step
    :data:`MEASURE_STEP` fully checkpointed, conservatively scales dynamic activations up to ``max_tokens``, and
    relaxes trailing forward calls from step 3 onward without changing forward math or RNG state."""

    def __init__(
        self,
        *,
        num_layers: int,
        max_tokens: int,
        total_device_bytes: int,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.num_layers = num_layers
        self.max_tokens = max_tokens
        self.total_device_bytes = total_device_bytes
        self.reader = reader
        self.checkpointed_calls: int | None = None
        self.moe_only_checkpointed_calls: int = 0
        self.total_calls: int = num_layers
        self.call_layer_indices: tuple[int, ...] = tuple(range(num_layers))
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._saw_multimodal = False

    def mark_multimodal(self, model=None) -> None:
        self._saw_multimodal = True
        if model is not None and self.checkpointed_calls is not None and self.checkpointed_calls < self.total_calls:
            apply_call_prefix_checkpointing_policy(model, self.total_calls, self.call_layer_indices)
            self.checkpointed_calls = self.total_calls
            self.moe_only_checkpointed_calls = 0

    def backoff_after_oom(self, model) -> bool:
        """Tighten checkpointing back to full GC after a post-relaxation OOM. Returns True if any call changed."""
        if model is None or self.checkpointed_calls is None or self.checkpointed_calls >= self.total_calls:
            return False
        apply_call_prefix_checkpointing_policy(model, self.total_calls, self.call_layer_indices)
        self.checkpointed_calls = self.total_calls
        self.moe_only_checkpointed_calls = 0
        if is_global_main_process():
            logger.warning(
                "Adaptive 1-GPU checkpointing backed off to full checkpointing (%d/%d calls) after CUDA OOM.",
                self.total_calls,
                self.total_calls,
            )
        return True

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if (
            self.checkpointed_calls is not None
            or self._steps_begun != MEASURE_STEP
            or self._saw_multimodal
            or model is None
        ):
            return
        layers = plan_layers(model)
        if len(layers) != self.num_layers or not all(
            layer.gradient_checkpointing and getattr(layer, "_gradient_checkpointing_func", None) is not None
            for layer in layers
        ):
            return
        self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        probe, self._probe = self._probe, None
        reading = probe.close()
        if reading is None or self._saw_multimodal or model is None or not probe.call_layer_indices:
            self.checkpointed_calls = self.total_calls
            return
        self.call_layer_indices = probe.call_layer_indices
        self.total_calls = len(self.call_layer_indices)
        scaled_pair = scale_step_memory_to_max_tokens(
            reading,
            base_allocated_bytes=probe.base_allocated_bytes,
            measured_tokens=probe.measured_tokens,
            max_tokens=self.max_tokens,
            call_recompute_bytes=probe.call_recompute_bytes,
        )
        if scaled_pair is None:
            self.checkpointed_calls = self.total_calls
            return
        scaled_step, scaled_call_recompute = scaled_pair
        budget = adaptive_single_gpu_budget_bytes(scaled_step, self.total_device_bytes)
        mlp_bytes = probe.call_mlp_recompute_bytes
        layers = plan_layers(model)
        can_two_tier = (
            bool(layers)
            and all(
                isinstance(getattr(layer, "mlp", None), torch.nn.Module)
                and getattr(getattr(layer, "_gradient_checkpointing_func", None), "_ep_scoped", False)
                for layer in layers
            )
            and any(b > 0 for b in mlp_bytes)
        )
        if can_two_tier:
            ratio = max(1.0, self.max_tokens / probe.measured_tokens)
            scaled_mlp_bytes = tuple(math.ceil(b * ratio) for b in mlp_bytes)
            scaled_mlp_io = tuple(math.ceil(b * ratio) for b in probe.call_mlp_io_bytes)
            full_calls, moe_only_calls, predicted = resolve_two_tier_checkpoint_counts(
                scaled_step,
                scaled_call_recompute,
                scaled_mlp_bytes,
                probe.call_input_bytes,
                scaled_mlp_io,
                budget,
            )
            self.checkpointed_calls = full_calls
            self.moe_only_checkpointed_calls = moe_only_calls
            if full_calls < self.total_calls:
                apply_two_tier_checkpointing_policy(model, full_calls, moe_only_calls, self.call_layer_indices)
            if is_global_main_process():
                gib = 2**30
                uncheckpointed = self.total_calls - full_calls - moe_only_calls
                logger.info(
                    f"Adaptive 1-GPU checkpointing at step {state.global_step}: "
                    f"full={full_calls}/{self.total_calls}, moe_only={moe_only_calls}/{self.total_calls}, "
                    f"uncheckpointed={uncheckpointed}/{self.total_calls} across {self.num_layers} layers, "
                    f"predicted peak {predicted / gib:.2f} GiB against {budget / gib:.2f} GiB budget "
                    f"(measured {probe.measured_tokens} tok, bound {self.max_tokens} tok, "
                    f"max call={max(scaled_call_recompute, default=0) / gib:.3f} GiB, "
                    f"max mlp={max(scaled_mlp_bytes, default=0) / gib:.3f} GiB)."
                )
            return

        checkpointed, predicted = resolve_call_prefix_checkpoint_count(
            scaled_step, scaled_call_recompute, probe.call_input_bytes, budget
        )
        self.checkpointed_calls = checkpointed
        self.moe_only_checkpointed_calls = 0
        if checkpointed < self.total_calls:
            apply_call_prefix_checkpointing_policy(model, checkpointed, self.call_layer_indices)
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Adaptive 1-GPU checkpointing at step {state.global_step}: checkpointing first "
                f"{checkpointed}/{self.total_calls} calls across {self.num_layers} layers "
                f"(relaxing trailing {self.total_calls - checkpointed}), "
                f"predicted peak {predicted / gib:.2f} GiB against {budget / gib:.2f} GiB budget "
                f"(measured {probe.measured_tokens} tok, bound {self.max_tokens} tok, "
                f"max call activations {max(scaled_call_recompute, default=0) / gib:.3f} GiB)."
            )

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if model is not None:
            restore_call_prefix_checkpointing_policy(model)


def build_single_gpu_adaptive_checkpointing_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
) -> AdaptiveSingleGpuCheckpointingCallback | None:
    """Return an :class:`AdaptiveSingleGpuCheckpointingCallback` for an eligible 1-GPU CUDA SFT run (enabled by
    default; set ``HALO_ADAPTIVE_SINGLE_GPU_GC=0`` to disable), else ``None``."""
    if not env_flag("HALO_ADAPTIVE_SINGLE_GPU_GC", True) or not torch.cuda.is_available():
        return None
    if (
        parallelism_config.world_size != 1
        or parallelism_config.has_ep_group
        or parallelism_config.is_pp_mode
        or parallelism_config.is_tp_mode
        or parallelism_config.is_cp_mode
    ):
        return None
    layers = plan_layers(model)
    if not layers:
        return None
    # EP gradient checkpointing enables scoped GC on layers and clears args.gradient_checkpointing before this runs.
    gc_active = bool(getattr(training_config, "gradient_checkpointing", False)) or all(
        layer.gradient_checkpointing for layer in layers
    )
    if not gc_active:
        return None
    gc_kwargs = getattr(training_config, "gradient_checkpointing_kwargs", None) or {}
    if "every_n_layers" in gc_kwargs or gc_kwargs.get("offload", False):
        return None
    if (
        getattr(training_config, "torch_compile", False)
        or getattr(training_config, "auto_find_batch_size", False)
        or getattr(training_config, "gradient_accumulation_steps", 1) > 1
        or getattr(trainer_cls, "SYNCS_TO_EXTERNAL_GENERATOR", False)
    ):
        return None
    max_length = getattr(training_config, "max_length", None)
    batch_size = getattr(training_config, "per_device_train_batch_size", None)
    if not isinstance(max_length, int) or max_length <= 0 or not isinstance(batch_size, int) or batch_size <= 0:
        return None
    total_device_bytes = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    return AdaptiveSingleGpuCheckpointingCallback(
        num_layers=len(layers),
        max_tokens=batch_size * max_length,
        total_device_bytes=total_device_bytes,
    )
