#!/usr/bin/env python
"""``DistributedSFTTrainer``'s loss metrics fold once per log, not once per micro-batch, under every mode.
TRL's per-micro-batch fold costs four collectives and three host stalls each: hundreds per step at 512 GPUs."""

import types
from collections import defaultdict
from unittest import mock

import pytest
import torch
from transformers import Trainer
from trl.trainer.utils import entropy_from_logits

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.liger import dispatch as liger_dispatch
from halo.model_loading.liger.cross_entropy import fused_head_ce_sum
from halo.model_loading.liger.dispatch import LIGER_APPLIED_CONFIG_ATTR
from halo.models.head_transform import HeadTransform
from halo.trainers.metrics import world_metrics
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.trainers.sft import DistributedSFTTrainer, _SftFusedHead
from tests.common.world_metrics import fake_world, rank_states

CP_SIZE = 2
VOCAB = 32
SEQ = 8


def _rank(cp_rank=0, *, training=True, cp=True, replication=None):
    """A bare trainer running the real ``compute_loss`` and drain: one rank of a CP pair, or with ``cp=False`` a
    rank whose batch ``replication`` ranks share (a TP/ETP group; 1 for plain data parallelism)."""
    trainer = object.__new__(DistributedSFTTrainer)
    trainer.model = types.SimpleNamespace(training=training)
    trainer.cp_config = types.SimpleNamespace(cp_rank=cp_rank)
    trainer.parallelism_config = types.SimpleNamespace(
        cp_size=CP_SIZE if cp else 1,
        is_cp_mode=cp,
        non_dp_replication_factor=(CP_SIZE if cp else 1) if replication is None else replication,
    )
    trainer.args = types.SimpleNamespace(use_liger_kernel=False)
    trainer.aux_loss_enabled = False
    trainer._warned_empty_labels = True
    trainer._loss_metrics = {"train": WorldMetrics(), "eval": WorldMetrics()}
    trainer._sft_fused_head_cache = {}
    trainer._sft_fused_head_active_logged = set()
    trainer._sft_fused_head_miss_logged = set()
    trainer._total_train_tokens = 0
    trainer._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return trainer


def _no_collective():
    return mock.patch.object(world_metrics, "_world_states", side_effect=AssertionError("a collective ran"))


def _accumulate(rank, outputs, labels, attention_mask):
    """One micro-batch through the trainer's real loss path, the forward replaced by ``outputs``."""
    inputs = {"input_ids": torch.zeros_like(labels), "labels": labels, "attention_mask": attention_mask}
    with mock.patch.object(Trainer, "compute_loss", return_value=(torch.zeros(()), outputs)), _no_collective():
        DistributedSFTTrainer.compute_loss(rank, None, inputs)


def _microbatch(seed, rows=2, aux_loss=None, attended=SEQ, cp=True):
    """``(outputs, labels, attention_mask)``; under ``cp`` the logits cover rank 0's chunk.
    ``attended`` lets a caller give the micro-batches unequal token counts."""
    generator = torch.Generator().manual_seed(seed)
    width = SEQ // CP_SIZE if cp else SEQ
    outputs = types.SimpleNamespace(logits=torch.randn(rows, width, VOCAB, generator=generator))
    if aux_loss is not None:
        outputs.aux_loss = torch.tensor(aux_loss)
    labels = torch.randint(0, VOCAB, (rows, SEQ), generator=generator)
    mask = torch.zeros(rows, SEQ, dtype=torch.long)
    mask[:, :attended] = 1
    labels[mask == 0] = LABEL_IGNORE_INDEX
    return outputs, labels, mask


def _drain_in_lockstep(ranks):
    """Every rank's drain, each flush folding every rank's window as the world's."""
    with fake_world(*(rank._loss_metrics["train" if rank.model.training else "eval"] for rank in ranks)):
        for rank in ranks:
            rank._drain_loss_metrics()


def _run(ranks, batches, *, drain_every_microbatch):
    """Drain once at the end (shipped) or after every micro-batch (the unbatched formulation).
    Both go through the same code, so the comparison cannot drift."""
    for batch in batches:
        for rank in ranks:
            _accumulate(rank, *batch)
        if drain_every_microbatch:
            _drain_in_lockstep(ranks)
    if not drain_every_microbatch:
        _drain_in_lockstep(ranks)


def _metric(rank, key):
    return rank._metrics["train"][key]


@pytest.mark.parametrize("cp", [True, False], ids=["cp", "no-cp"])
def test_accumulation_runs_no_collective_and_emits_nothing(cp):
    rank = _rank(cp=cp)
    for seed in range(4):
        _accumulate(rank, *_microbatch(seed, aux_loss=0.25, cp=cp))
    assert rank._loss_metrics["train"], "nothing was recorded"
    assert not rank._metrics["train"], "accumulation emitted a metric, which means it reduced"


def test_token_counter_is_exactly_fold_of_sums_equals_sum_of_folds():
    """``num_attended_tokens_seen`` is a pure sum, so batching it is an identity and takes no tolerance."""
    batches = [_microbatch(seed) for seed in range(5)]

    batched = [_rank(0), _rank(1)]
    _run(batched, batches, drain_every_microbatch=False)
    per_microbatch = [_rank(0), _rank(1)]
    _run(per_microbatch, batches, drain_every_microbatch=True)

    assert batched[0]._total_train_tokens == per_microbatch[0]._total_train_tokens == 5 * 2 * SEQ
    assert _metric(batched[0], "num_attended_tokens_seen") == _metric(per_microbatch[0], "num_attended_tokens_seen")
    # The fold is global, so both ranks of the group agree.
    assert batched[0]._total_train_tokens == batched[1]._total_train_tokens


@pytest.mark.parametrize("replication", [1, 2], ids=["data-parallel", "tp-pair"])
def test_ranks_sharing_a_batch_count_it_once(replication):
    """Two DP ranks hold distinct batches and both count; a TP/ETP pair holds one batch, which counts once."""
    outputs, labels, mask = _microbatch(0, attended=SEQ // 2, cp=False)
    ranks = [_rank(cp=False, replication=replication) for _ in range(2)]
    for rank in ranks:
        _accumulate(rank, outputs, labels, mask)
    _drain_in_lockstep(ranks)
    attended = int(mask.sum())
    assert _metric(ranks[0], "num_attended_tokens_seen") == [attended * 2 // replication]


def test_ratio_metrics_match_the_per_microbatch_formulation_on_equal_token_counts():
    """Accuracy and entropy are token-weighted over the log window, which equals the unweighted mean only here."""
    batches = [_microbatch(seed, aux_loss=0.1 * seed) for seed in range(4)]

    batched = [_rank(0), _rank(1)]
    _run(batched, batches, drain_every_microbatch=False)
    per_microbatch = [_rank(0), _rank(1)]
    _run(per_microbatch, batches, drain_every_microbatch=True)

    for key in ("mean_token_accuracy", "entropy", "aux_loss"):
        new = _metric(batched[0], key)
        old = _metric(per_microbatch[0], key)
        assert len(new) == 1 and len(old) == len(batches)
        # TRL's log() averages the list, and that average reaches the run's logs.
        assert new[0] == pytest.approx(sum(old) / len(old), rel=1e-12), key


def test_ratio_metrics_are_token_weighted_when_microbatches_differ_in_length():
    batches = [_microbatch(0, attended=SEQ, cp=False), _microbatch(1, attended=SEQ // 4, cp=False)]

    batched = [_rank(cp=False)]
    _run(batched, batches, drain_every_microbatch=False)
    per_microbatch = [_rank(cp=False)]
    _run(per_microbatch, batches, drain_every_microbatch=True)

    entropies = _metric(per_microbatch[0], "entropy")
    assert min(entropies) <= _metric(batched[0], "entropy")[0] <= max(entropies)
    # The token counter is a sum, so it stays exact even here.
    assert batched[0]._total_train_tokens == per_microbatch[0]._total_train_tokens


@pytest.mark.parametrize("cp", [True, False], ids=["cp", "no-cp"])
def test_drain_folds_once_per_log_on_every_rank_however_many_microbatches(cp):
    """A rank whose window is empty (its first log) enters the flush too; one rank sitting out hangs the other 511."""
    full, empty = _rank(0, cp=cp), _rank(1, cp=cp)
    for seed in range(8):
        _accumulate(full, *_microbatch(seed, aux_loss=0.3, cp=cp))
    for rank in (full, empty):
        with mock.patch.object(
            world_metrics,
            "_world_states",
            side_effect=lambda records, layout, group, key_mismatch_error: (rank_states(records), layout),
        ) as fold:
            rank._drain_loss_metrics()
        assert fold.call_count == 1


def _oracle(logits, labels):
    """TRL's ``SFTTrainer.compute_loss`` metrics: accuracy and entropy over the supervised next-token positions."""
    shift_labels = labels[:, 1:]
    loss_mask = shift_labels != LABEL_IGNORE_INDEX
    accuracy = (((logits.argmax(-1) == shift_labels) & loss_mask).sum() / loss_mask.sum()).item()
    entropy = ((entropy_from_logits(logits) * loss_mask).sum() / loss_mask.sum()).item()
    return accuracy, entropy


@pytest.mark.parametrize("cp", [True, False], ids=["cp", "no-cp"])
def test_records_carry_the_quantities_their_names_claim(cp):
    """An independent recomputation: two passes of the same code would miss attended tokens swapped for the loss-token
    count, or entropy weighted by the attended tokens."""
    chunk = SEQ // CP_SIZE if cp else SEQ
    outputs, labels, mask = _microbatch(0, rows=2, attended=SEQ - 1, cp=cp)
    # Row 0 skips two ignored labels: accuracy covers the loss tokens alone, while the attended tokens count them.
    labels[0, 2:4] = LABEL_IGNORE_INDEX
    for position in (0, 3):
        outputs.logits[0, position, labels[0, position + 1]] += 100.0
    rank = _rank(0, cp=cp, replication=1)
    _accumulate(rank, outputs, labels, mask)
    _drain_in_lockstep([rank])

    expected_attended = int(mask.sum())
    assert expected_attended != int((labels != LABEL_IGNORE_INDEX).sum()), "fixture does not separate the counts"
    assert _metric(rank, "num_attended_tokens_seen") == [expected_attended]

    # Rank 0 of a CP pair is not the last rank: every local logit is scored, its last one against chunk 1's first
    # token. Without CP the last logit predicts nothing and is dropped.
    shift_logits = outputs.logits if cp else outputs.logits[:, :-1]
    accuracy, entropy = _oracle(shift_logits, labels[:, : chunk + 1])
    assert _metric(rank, "mean_token_accuracy")[0] == pytest.approx(accuracy, rel=1e-6)
    assert _metric(rank, "entropy")[0] == pytest.approx(entropy, rel=1e-6)
    assert "aux_loss" not in rank._metrics["train"], "a forward without an aux loss logs none"


def test_liger_token_accuracy_is_weighted_by_its_supervised_tokens():
    """A fused-loss forward skips the logits and reports its own accuracy; the window weighs it by its tokens."""
    rank = _rank(cp=False)
    for accuracy, attended in ((1.0, SEQ), (0.0, SEQ // 4)):
        _, labels, mask = _microbatch(0, attended=attended, cp=False)
        outputs = types.SimpleNamespace(logits=None, token_accuracy=torch.tensor(accuracy))
        _accumulate(rank, outputs, labels, mask)
    _drain_in_lockstep([rank])
    long_tokens, short_tokens = SEQ - 1, SEQ // 4 - 1
    assert _metric(rank, "mean_token_accuracy") == [pytest.approx(long_tokens / (long_tokens + short_tokens))]
    assert "entropy" not in rank._metrics["train"]


def test_empty_window_emits_nothing_rather_than_a_zero():
    """A run's final ``log()`` fires after the drain, and a 0.0 there would put a bogus last point on every curve.
    The skip reads the flushed result, so every rank skips together."""
    ranks = [_rank(0), _rank(1)]
    _run(ranks, [_microbatch(0)], drain_every_microbatch=False)
    after_real = {key: list(values) for key, values in ranks[0]._metrics["train"].items()}
    assert after_real["mean_token_accuracy"]

    _drain_in_lockstep(ranks)

    assert {key: list(values) for key, values in ranks[0]._metrics["train"].items()} == after_real


def test_drain_is_a_noop_under_pipeline_parallelism():
    """The schedule computes the loss on the last stage and records nothing here, so a flush would be wasted."""
    rank = _rank(cp=False)
    rank._pp_runner = object()
    with _no_collective():
        rank._drain_loss_metrics()
    assert not rank._metrics["train"]


def test_train_and_eval_windows_do_not_contaminate_each_other():
    rank = _rank(0)
    _accumulate(rank, *_microbatch(0))
    rank.model.training = False
    _accumulate(rank, *_microbatch(1))

    # Eval's attended tokens are a structural zero, so draining eval leaves the counter alone.
    _drain_in_lockstep([rank])
    assert rank._total_train_tokens == 0
    assert rank._metrics["eval"]["mean_token_accuracy"] and not rank._metrics["train"]
    assert rank._loss_metrics["train"], "the train window waits for its own log"


def test_accumulator_resets_after_a_drain():
    ranks = [_rank(0), _rank(1)]
    _run(ranks, [_microbatch(0)], drain_every_microbatch=False)
    first = ranks[0]._total_train_tokens
    assert not ranks[0]._loss_metrics["train"]

    _drain_in_lockstep(ranks)
    assert ranks[0]._total_train_tokens == first


class _FakeBackbone(torch.nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.proj = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, input_ids=None, attention_mask=None, use_cache=False):
        hidden = self.proj(torch.ones(*input_ids.shape, self.proj.in_features, dtype=torch.float32))
        return types.SimpleNamespace(last_hidden_state=hidden)


class _FakeLM(torch.nn.Module):
    def __init__(self, hidden_dim: int = 8, vocab: int = 16):
        super().__init__()
        self.model = _FakeBackbone(hidden_dim)
        self.lm_head = torch.nn.Linear(hidden_dim, vocab, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.config = types.SimpleNamespace()
        setattr(self.config, LIGER_APPLIED_CONFIG_ATTR, {"rms_norm": True, "cross_entropy": True})

    def get_output_embeddings(self):
        return self.lm_head

    @property
    def base_model(self):
        return self.model

    def forward(self, **kwargs):
        raise AssertionError("unfused model.forward should not run when frozen-head FLCE dispatches")


def test_frozen_head_flce_dispatches_and_scales_num_items_in_batch():
    """Frozen-head SFT FLCE computes mean or num_items_in_batch-normalized loss without calling unfused forward."""
    model = _FakeLM()
    rank = _rank(cp=False)
    rank.model = model
    rank.args = types.SimpleNamespace(
        use_liger_kernel=True,
        loss_type="nll",
        average_tokens_across_devices=True,
        n_gpu=1,
    )
    rank.accelerator = types.SimpleNamespace(unwrap_model=lambda m: m, num_processes=2)
    rank.get_tp_size = lambda: 1
    seen: list[str] = []

    def fake_fused_loss(
        hidden, targets, *, frozen_head=False, reduction="sum", use_chunked_ce=False, return_entropy=False
    ):
        assert frozen_head is True
        assert use_chunked_ce is True
        seen.append(reduction)
        loss = (hidden.sum() * 0.0) + (12.0 if reduction == "sum" else 2.0)
        preds = torch.where(targets == LABEL_IGNORE_INDEX, -1, targets)
        ent = torch.tensor(1.5, dtype=torch.float32)
        return (loss, preds, ent) if return_entropy else (loss, preds)

    entry = _SftFusedHead(
        base=model,
        backbone=model.model,
        head=model.lm_head,
        fused_loss=fake_fused_loss,
        backbone_params=frozenset({"input_ids", "attention_mask", "use_cache"}),
        takes_var_kwargs=False,
    )
    inputs = {"input_ids": torch.ones(2, 4, dtype=torch.long), "attention_mask": torch.ones(2, 4, dtype=torch.long)}
    labels = torch.tensor([[1, 2, 3, LABEL_IGNORE_INDEX], [4, 5, LABEL_IGNORE_INDEX, 6]])

    rank.model_accepts_loss_kwargs = False
    loss_mean, out_mean = rank._compute_fused_head_loss(model, entry, inputs, labels, num_items_in_batch=6)
    assert seen[-1] == "mean" and loss_mean.item() == pytest.approx(2.0)
    assert out_mean.logits is None and out_mean.token_accuracy.item() == pytest.approx(1.0)
    assert out_mean.entropy.item() == pytest.approx(1.5)

    # Recording an output with both token_accuracy and entropy populates both metrics (weighted by supervised tokens).
    _accumulate(rank, out_mean, labels, inputs["attention_mask"])
    _drain_in_lockstep([rank])
    assert _metric(rank, "mean_token_accuracy") == [pytest.approx(1.0)]
    assert _metric(rank, "entropy") == [pytest.approx(1.5)]

    rank.model_accepts_loss_kwargs = True
    loss_sum, _ = rank._compute_fused_head_loss(model, entry, inputs, labels, num_items_in_batch=torch.tensor(6))
    assert seen[-1] == "sum" and loss_sum.item() == pytest.approx(12.0 / 6 * 2)

    loss_zero, _ = rank._compute_fused_head_loss(model, entry, inputs, labels, num_items_in_batch=torch.tensor(0))
    assert torch.isfinite(loss_zero)
    assert id(model) in rank._sft_fused_head_active_logged

    # All-ignored labels must not trigger the active banner before an actual supervised chunk runs.
    model_ign = _FakeLM()
    rank_ign = _rank(cp=False)
    rank_ign.model = model_ign
    rank_ign.args = rank.args
    rank_ign.accelerator = rank.accelerator
    rank_ign.get_tp_size = rank.get_tp_size
    rank_ign.model_accepts_loss_kwargs = False
    entry_ign = _SftFusedHead(
        base=model_ign,
        backbone=model_ign.model,
        head=model_ign.lm_head,
        fused_loss=fake_fused_loss,
        backbone_params=frozenset({"input_ids", "attention_mask", "use_cache"}),
        takes_var_kwargs=False,
    )
    all_ignored = torch.full_like(labels, LABEL_IGNORE_INDEX)
    rank_ign._compute_fused_head_loss(model_ign, entry_ign, inputs, all_ignored, num_items_in_batch=None)
    assert id(model_ign) not in rank_ign._sft_fused_head_active_logged

    # Runtime Liger fallback (mean_entropy=None) must log a miss rather than claiming chunked CE ran.
    model2 = _FakeLM()
    rank2 = _rank(cp=False)
    rank2.model = model2
    rank2.args = rank.args
    rank2.accelerator = rank.accelerator
    rank2.get_tp_size = rank.get_tp_size
    rank2.model_accepts_loss_kwargs = False

    def fallback_fused_loss(
        hidden, targets, *, frozen_head=False, reduction="sum", use_chunked_ce=False, return_entropy=False
    ):
        loss = (hidden.sum() * 0.0) + 2.0
        preds = torch.where(targets == LABEL_IGNORE_INDEX, -1, targets)
        return (loss, preds, None) if return_entropy else (loss, preds)

    entry2 = _SftFusedHead(
        base=model2,
        backbone=model2.model,
        head=model2.lm_head,
        fused_loss=fallback_fused_loss,
        backbone_params=frozenset({"input_ids", "attention_mask", "use_cache"}),
        takes_var_kwargs=False,
    )
    _, out_fb = rank2._compute_fused_head_loss(model2, entry2, inputs, labels, num_items_in_batch=None)
    assert getattr(out_fb, "entropy", None) is None
    assert id(model2) not in rank2._sft_fused_head_active_logged
    assert any(
        base_id == id(model2) and reason.startswith("runtime_liger_fallback_")
        for base_id, reason in rank2._sft_fused_head_miss_logged
    )


def test_frozen_head_flce_skips_ineligible_cases():
    """Eligibility rejects logits-reading losses, trainable/sharded heads, aux loss, return_dict=False, multimodal
    and non-CUDA inputs, after verifying the probe succeeds on a valid base model."""
    model = _FakeLM()
    rank = _rank(cp=False)
    rank.model = model
    rank.args = types.SimpleNamespace(use_liger_kernel=True, loss_type="nll")
    inputs = {"input_ids": torch.ones(1, 4, dtype=torch.long)}
    labels = torch.ones(1, 4, dtype=torch.long)

    with mock.patch("halo.trainers.sft.fused_head_loss", return_value=lambda *a, **kw: None):
        probed = rank._probe_sft_fused_head(model, model)
        assert probed is not None, "premise: a valid frozen bias-free Liger model must pass the probe"

        # Probe skips trainable head weights and explicit fused_linear_cross_entropy=False.
        model.lm_head.weight.requires_grad_(True)
        assert rank._probe_sft_fused_head(model, model) is None
        model.lm_head.weight.requires_grad_(False)
        setattr(model.config, LIGER_APPLIED_CONFIG_ATTR, {"fused_linear_cross_entropy": False})
        assert rank._probe_sft_fused_head(model, model) is None
        setattr(model.config, LIGER_APPLIED_CONFIG_ATTR, {"rms_norm": True, "cross_entropy": True})

        # CPU tensors are skipped (FLCE Triton path is CUDA-only) and record a miss reason.
        assert rank._resolve_eligible_fused_head(model, inputs, labels, None) is None
        assert (id(model), "invalid_or_non_cuda_labels") in rank._sft_fused_head_miss_logged

        # Eligibility skips return_dict=False (explicit input, config.use_return_dict=False, or None).
        assert rank._resolve_eligible_fused_head(model, {**inputs, "return_dict": False}, labels, None) is None
        assert (id(model), "return_dict_false") in rank._sft_fused_head_miss_logged
        for bad_val in (False, None):
            rank._sft_fused_head_miss_logged.clear()
            model.config.use_return_dict = bad_val
            assert rank._resolve_eligible_fused_head(model, inputs, labels, None) is None
            assert (id(model), "return_dict_false") in rank._sft_fused_head_miss_logged
        model.config.use_return_dict = True

        # Eligibility skips LOSS_READS_LOGITS, aux_loss_enabled, and multimodal pixel_values.
        rank.LOSS_READS_LOGITS = True
        assert rank._resolve_eligible_fused_head(model, inputs, labels, None) is None
        assert (id(model), "no_labels_or_loss_reads_logits") in rank._sft_fused_head_miss_logged
        rank.LOSS_READS_LOGITS = False
        rank.aux_loss_enabled = True
        assert rank._resolve_eligible_fused_head(model, inputs, labels, None) is None
        assert (id(model), "aux_loss_or_non_nll") in rank._sft_fused_head_miss_logged
        rank.aux_loss_enabled = False
        assert (
            rank._resolve_eligible_fused_head(model, {**inputs, "pixel_values": torch.zeros(1)}, labels, None) is None
        )
        assert (id(model), "disqualifying_forward_input") in rank._sft_fused_head_miss_logged

        # Eligibility skips fp16 AMP runs and hooked output heads (use tensor subclass mock for is_cuda).
        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        fake_ids = torch.ones(1, 4, dtype=torch.long).as_subclass(_FakeCudaTensor)
        fake_labels = torch.ones(1, 4, dtype=torch.long).as_subclass(_FakeCudaTensor)
        fake_inputs = {"input_ids": fake_ids}
        assert rank._resolve_eligible_fused_head(model, fake_inputs, fake_labels, None) is not None

        rank.args.fp16 = True
        assert rank._resolve_eligible_fused_head(model, fake_inputs, fake_labels, None) is None
        assert (id(model), "fp16_enabled") in rank._sft_fused_head_miss_logged
        rank.args.fp16 = False

        hook_handle = model.lm_head.register_forward_hook(lambda _m, _i, o: o)
        try:
            assert rank._resolve_eligible_fused_head(model, fake_inputs, fake_labels, None) is None
            assert (id(model), "head_sharded_trainable_or_hooked") in rank._sft_fused_head_miss_logged
        finally:
            hook_handle.remove()

        # Explicit user liger_kernel_config={"fused_linear_cross_entropy": False} is recorded on
        # LIGER_APPLIED_CONFIG_ATTR by apply_liger_kernel even when the family's applier omits that kwarg, while a
        # synthetic default on self.args.liger_kernel_config (e.g. from distributed_trainer normalization) must not
        # disable an eligible run.
        def _no_flce_applier(rms_norm=True):
            return None

        cfg_opt_out = types.SimpleNamespace(model_type="inkling2_test_optout", text_config=None)
        with mock.patch.dict(liger_dispatch._TOOLKIT_LIGER_APPLIERS, {"inkling2_test_optout": _no_flce_applier}):
            applied_off = liger_dispatch.apply_liger_kernel(cfg_opt_out, {"fused_linear_cross_entropy": False})
            applied_default = liger_dispatch.apply_liger_kernel(cfg_opt_out, None)
        assert applied_off["fused_linear_cross_entropy"] is False
        assert "fused_linear_cross_entropy" not in applied_default

        rank._sft_fused_head_cache.clear()
        setattr(model.config, LIGER_APPLIED_CONFIG_ATTR, applied_off)
        assert rank._resolve_sft_fused_head(model) is None

        rank._sft_fused_head_cache.clear()
        setattr(model.config, LIGER_APPLIED_CONFIG_ATTR, applied_default)
        rank.args.liger_kernel_config = {"fused_linear_cross_entropy": False}
        assert rank._resolve_sft_fused_head(model) is not None
        rank.args.liger_kernel_config = None

        # On a preloaded model whose Liger stamp omits FLCE, an explicit trainer-constructor
        # liger_kernel_config={"fused_linear_cross_entropy": False} captured before distributed_trainer
        # normalization still opts out, while an omitted trainer setting stays eligible.
        rank._sft_fused_head_cache.clear()
        rank._sft_flce_explicitly_disabled = True
        assert rank._resolve_sft_fused_head(model) is None
        rank._sft_flce_explicitly_disabled = False
        assert rank._resolve_sft_fused_head(model) is not None

        for raw_cfg, expected_disabled in (
            ({"fused_linear_cross_entropy": False}, True),
            ({}, False),
            (None, False),
        ):
            t = object.__new__(DistributedSFTTrainer)
            t.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
            t.model = model
            ctor_args = types.SimpleNamespace(liger_kernel_config=raw_cfg)
            with (
                mock.patch("halo.trainers.sft._replace_chunked_nll_loss_type"),
                mock.patch.object(DistributedSFTTrainer, "_init_distributed_config", side_effect=lambda kw, **_: kw),
                mock.patch("halo.trainers.sft.SFTTrainer.__init__", return_value=None),
                mock.patch("halo.trainers.sft.reject_cp_packed_collator"),
                mock.patch("halo.trainers.sft.reject_multi_document_collator"),
                mock.patch.object(DistributedSFTTrainer, "_configure_distributed_modes"),
            ):
                DistributedSFTTrainer.__init__(t, model=model, args=ctor_args)
            assert t._sft_flce_explicitly_disabled is expected_disabled

        # Reusing the same originally omitted training_args object after _init_distributed_config injects a synthetic
        # fused_linear_cross_entropy=False must keep fused CE eligible, whereas either mutating the synthesized dict
        # in place or replacing it with an explicit False dict opts out and stays opted out on further reuse.
        def _fake_init_dist(kw, **_):
            cfg = kw["args"]
            merged = dict(getattr(cfg, "liger_kernel_config", None) or {})
            merged.setdefault("fused_linear_cross_entropy", False)
            cfg.liger_kernel_config = merged
            return kw

        for mutate_kind in ("replace", "setitem", "update", "ior"):
            reused_args = types.SimpleNamespace(liger_kernel_config=None)
            for step in range(4):
                if step == 2:
                    if mutate_kind == "replace":
                        reused_args.liger_kernel_config = {"fused_linear_cross_entropy": False}
                    elif mutate_kind == "setitem":
                        reused_args.liger_kernel_config["fused_linear_cross_entropy"] = False
                    elif mutate_kind == "update":
                        reused_args.liger_kernel_config.update({"fused_linear_cross_entropy": False})
                    else:
                        reused_args.liger_kernel_config |= {"fused_linear_cross_entropy": False}
                t_reuse = object.__new__(DistributedSFTTrainer)
                t_reuse.parallelism_config = types.SimpleNamespace(is_cp_mode=False)
                t_reuse.model = model
                with (
                    mock.patch("halo.trainers.sft._replace_chunked_nll_loss_type"),
                    mock.patch.object(DistributedSFTTrainer, "_init_distributed_config", side_effect=_fake_init_dist),
                    mock.patch("halo.trainers.sft.SFTTrainer.__init__", return_value=None),
                    mock.patch("halo.trainers.sft.reject_cp_packed_collator"),
                    mock.patch("halo.trainers.sft.reject_multi_document_collator"),
                    mock.patch.object(DistributedSFTTrainer, "_configure_distributed_modes"),
                ):
                    DistributedSFTTrainer.__init__(t_reuse, model=model, args=reused_args)
                assert t_reuse._sft_flce_explicitly_disabled is (step >= 2), f"{mutate_kind} step {step}"

        # Non-long targets must raise RuntimeError before either frozen-head CE or Liger FLCE runs.
        for bad_dtype in (torch.float32, torch.int32):
            with pytest.raises(RuntimeError, match="Long"):
                fused_head_ce_sum(
                    model.lm_head,
                    HeadTransform(),
                    torch.zeros(2, 4),
                    torch.zeros(2, dtype=bad_dtype),
                    frozen_head=True,
                    use_chunked_ce=True,
                )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
