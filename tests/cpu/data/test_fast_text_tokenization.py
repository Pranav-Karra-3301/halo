"""Bit-exact parity, streaming, schema, and BFD property tests for bulk raw-text tokenization and packing."""

import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable, MemoryMappedTable
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import DataCollatorForLanguageModeling, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.collators.padded import DataCollatorForCausalLMWithPadding, DataCollatorForLanguageModelingWithVarlen
from halo.data.pipeline.coordinated_map import coordinated_pack
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import bfd_packing, gigatoken_bulk
from halo.data.preprocessed import text_tokenization as tt
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset, preprocess_parquet_files
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.preprocessed.text_tokenization import (
    supports_fast_text_dataset,
    supports_fast_text_tokenization,
    supports_fused_text_pack,
    tokenize_and_pack_parquet_files_fast,
    tokenize_and_pack_text_fast,
    tokenize_text_fast,
)
from halo.data.preprocessed.tokenization import tokenize_dataset

_BPE_WORDS = ["alpha", "beta", "gamma", "delta", "kappa", "lambda", "sigma", "omega", "theta", "zeta"]


def _make_fast_tokenizer(vocab_override: dict[str, int] | None = None) -> PreTrainedTokenizerFast:
    vocab = vocab_override or {
        "<eos>": 0,
        "<unk>": 1,
        "hello": 2,
        "world": 3,
        "foo": 4,
        "bar": 5,
        "baz": 6,
        "qux": 7,
        "alpha": 8,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>")


def _make_bpe_tokenizer(tmp_path=None, extra_added_tokens: list[str] | None = None) -> PreTrainedTokenizerFast:
    backend = Tokenizer(models.BPE())
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special_tokens = ["<eos>", "<pad>"]
    trainer = trainers.BpeTrainer(
        vocab_size=320,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    corpus = [" ".join(_BPE_WORDS[(i + j) % len(_BPE_WORDS)] for j in range(12)) for i in range(40)]
    backend.train_from_iterator(corpus, trainer)
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>", pad_token="<pad>")
    if extra_added_tokens:
        tok.add_tokens(extra_added_tokens)
    if tmp_path is not None:
        tok.save_pretrained(tmp_path)
        return PreTrainedTokenizerFast.from_pretrained(tmp_path)
    return tok


class _CustomBatchTokenizer(PreTrainedTokenizerFast):
    def _batch_encode_plus(self, *args, **kwargs):
        return super()._batch_encode_plus(*args, **kwargs)


class _CustomEncodePlusTokenizer(PreTrainedTokenizerFast):
    def _encode_plus(self, *args, **kwargs):
        return super()._encode_plus(*args, **kwargs)


class _CustomCallTokenizer(PreTrainedTokenizerFast):
    def __call__(self, *args, **kwargs):
        return super().__call__(*args, **kwargs)


def _legacy_tokenize_text(
    dataset: Dataset, tokenizer: PreTrainedTokenizerFast, config: PreprocessingConfig
) -> Dataset:
    row_fn = build_text_row_processor(
        tokenizer=tokenizer,
        max_length=config.max_length,
        text_field=config.text_field,
        append_eos=config.append_eos,
        truncate=not config.pack_sequences,
    )
    mapped = dataset.map(row_fn, remove_columns=list(dataset.column_names))
    return mapped.filter(is_valid_example)


def test_importing_text_tokenization_does_not_import_awkward_or_gigatoken():
    """Lazy optional imports keep default HF startup free of awkward's ~1.2s import cost."""
    code = (
        "import sys; import halo.data.preprocessed.text_tokenization; "
        "assert 'awkward' not in sys.modules, 'awkward eagerly imported'; "
        "assert 'gigatoken' not in sys.modules, 'gigatoken eagerly imported'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_text_fast_matches_legacy_bit_for_bit(append_eos, pack_sequences, num_proc):
    tokenizer = _make_fast_tokenizer()
    texts = [
        "hello world foo bar baz qux alpha",
        "",
        None,
        "foo bar",
        "alpha beta gamma delta epsilon zeta",
        "world",
    ] * 110
    dataset = Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=4,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        train_on_completions_only=False,
        num_proc=num_proc,
    )

    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_text_fast(dataset, tokenizer, config, "train")

    assert fast["input_ids"] == legacy["input_ids"]
    assert fast["attention_mask"] == legacy["attention_mask"]
    assert fast.data.schema.remove_metadata() == legacy.data.schema.remove_metadata()


def test_hf_backend_does_not_invoke_gigatoken_by_default(tmp_path, monkeypatch):
    """Default tokenizer_backend='hf' must never import or invoke gigatoken unless HALO_BULK_GIGATOKEN=1 is set."""
    monkeypatch.delenv("HALO_BULK_GIGATOKEN", raising=False)
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")

    def _fail_import():
        raise AssertionError("gigatoken must not be imported under tokenizer_backend='hf' by default")

    monkeypatch.setattr(gigatoken_bulk, "_import_optional_gigatoken", _fail_import)

    dataset = Dataset.from_dict({"text": ["alpha beta gamma", "delta kappa lambda"]})
    config_tok = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    config_pack = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=1,
    )

    out_tok = tokenize_text_fast(dataset, tokenizer, config_tok, "train")
    out_pack = tokenize_and_pack_text_fast(dataset, tokenizer, config_pack, "train")
    assert out_tok["input_ids"] == _legacy_tokenize_text(dataset, tokenizer, config_tok)["input_ids"]
    assert len(out_pack) > 0


@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("pack_sequences", [False, True])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_gigatoken_text_fast_matches_legacy_and_unicode_edges(
    tmp_path, monkeypatch, append_eos, pack_sequences, num_proc
):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")

    texts = [
        "alpha beta gamma delta kappa lambda sigma omega",
        "",
        None,
        "theta zeta",
        "alpha\x00beta cafe\u0301 café",
        "beta gamma delta kappa",
        "omega sigma lambda kappa delta gamma beta alpha theta zeta",
    ] * 10
    dataset = Dataset.from_dict({"text": texts, "id": list(range(len(texts)))})
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=6,
        append_eos=append_eos,
        pack_sequences=pack_sequences,
        train_on_completions_only=False,
        num_proc=num_proc,
    )

    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_text_fast(dataset, tokenizer, config, "train")

    assert fast["input_ids"] == legacy["input_ids"]
    assert fast["attention_mask"] == legacy["attention_mask"]
    assert fast.data.schema.remove_metadata() == legacy.data.schema.remove_metadata()


def test_gigatoken_honors_bounded_num_proc_parity(tmp_path, monkeypatch):
    """Encoding at num_proc=1, 2, 4 (strictly below CPU count) must produce bit-identical offsets and token values."""
    gigatoken = pytest.importorskip("gigatoken")
    pytest.importorskip("awkward")
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")
    gt_tok = gigatoken.Tokenizer(tokenizer)
    monkeypatch.setattr(gigatoken_bulk, "available_cpu_count", lambda: 16)

    arr = pa.array([f"alpha beta gamma delta kappa {i % 7}" for i in range(64)], type=pa.string())
    offs_1, vals_1 = gigatoken_bulk.encode_arrow_with_gigatoken(arr, gt_tok, num_proc=1)
    for workers in (2, 4, 16):
        offs_w, vals_w = gigatoken_bulk.encode_arrow_with_gigatoken(arr, gt_tok, num_proc=workers)
        assert np.array_equal(offs_w, offs_1)
        assert np.array_equal(vals_w, vals_1)


def test_gigatoken_handles_large_string_and_nonzero_offset_slices(tmp_path, monkeypatch):
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")
    base_arr = pa.array(
        ["alpha beta", "gamma delta", "kappa lambda", "sigma omega", "theta zeta"], type=pa.large_string()
    )
    sliced_arr = base_arr.slice(2, 3)
    assert sliced_arr.offset == 2

    dataset = Dataset(InMemoryTable(pa.table({"text": sliced_arr})))
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=2,
    )
    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_dataset(dataset, tokenizer, config, "train")
    assert fast["input_ids"] == legacy["input_ids"]


def test_tokenize_text_fast_honors_dataset_selection_indices(tmp_path):
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")
    dataset = Dataset.from_dict(
        {"text": ["alpha beta", "gamma delta", "kappa lambda", "sigma omega", "theta zeta alpha"]}
    )
    selected = dataset.select([4, 1, 3, 0])
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=2,
    )

    legacy = _legacy_tokenize_text(selected, tokenizer, config)
    fast = tokenize_dataset(selected, tokenizer, config, "train")

    assert fast["input_ids"] == legacy["input_ids"]
    assert fast["attention_mask"] == legacy["attention_mask"]


def test_with_transform_dataset_bypasses_raw_arrow_fast_path():
    tokenizer = _make_fast_tokenizer()
    dataset = Dataset.from_dict({"text": ["HELLO WORLD", "FOO BAR"]})
    dataset.set_transform(lambda batch: {"text": [s.lower() for s in batch["text"]]} if "text" in batch else batch)
    assert not supports_fast_text_dataset(dataset, tokenizer, "text")

    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    tokenized = tokenize_dataset(dataset, tokenizer, config, "train")
    assert tokenized["input_ids"][0] == [2, 3, 0]


def test_tokenize_text_fast_all_dropped_raises():
    tokenizer = _make_fast_tokenizer()
    dataset = Dataset.from_dict({"text": ["", None, ""]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )

    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped during tokenization"):
        tokenize_dataset(dataset, tokenizer, config, "train")


@pytest.mark.parametrize("strategy", ["bfd", "bfd_split", "wrapped"])
@pytest.mark.parametrize("use_gigatoken", [False, True])
def test_fused_text_pack_matches_legacy_across_batch_boundary(strategy, use_gigatoken, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    if use_gigatoken:
        pytest.importorskip("gigatoken")
        monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
        tokenizer = _make_bpe_tokenizer(tmp_path / f"bpe-{strategy}")
        patterns = [
            "alpha beta gamma",
            "delta kappa lambda sigma omega theta zeta alpha beta gamma",
            "alpha",
            "beta delta kappa lambda sigma",
            "omega theta zeta alpha beta gamma delta kappa lambda sigma omega",
        ]
    else:
        monkeypatch.delenv("HALO_BULK_GIGATOKEN", raising=False)
        tokenizer = _make_fast_tokenizer()
        patterns = [
            "hello world foo",
            "bar baz qux alpha hello world foo bar baz",
            "alpha",
            "hello foo bar baz qux",
            "world bar baz alpha foo hello world qux alpha bar",
        ]

    # 1,150 rows crosses the exact 1,000-row PACK_BATCH_ROWS boundary used by coordinated_pack.
    texts = [patterns[i % len(patterns)] for i in range(1150)]
    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / f"bpe-{strategy}") if use_gigatoken else "synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy=strategy,
        train_on_completions_only=False,
        num_proc=2,
    )

    assert supports_fused_text_pack(dataset, tokenizer, config)

    legacy_tok = _legacy_tokenize_text(dataset, tokenizer, config)
    legacy_packed = coordinated_pack(
        legacy_tok, seq_length=config.max_length, strategy=strategy, split="train", num_proc=1
    )
    fused = tokenize_and_pack_text_fast(dataset, tokenizer, config, "train")

    assert fused["input_ids"] == legacy_packed["input_ids"]
    assert fused["seq_lengths"] == legacy_packed["seq_lengths"]
    assert fused.data.schema.remove_metadata() == legacy_packed.data.schema.remove_metadata()


@pytest.mark.parametrize("use_gigatoken", [False, True])
def test_bounded_multi_window_streaming_spills_to_mmap_and_matches_legacy(use_gigatoken, tmp_path, monkeypatch):
    """Multi-window streaming with empty/null rows preserves exact 1,000-valid-doc BFD batches and spills to mmap."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    if use_gigatoken:
        pytest.importorskip("gigatoken")
        monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
        tokenizer = _make_bpe_tokenizer(tmp_path / "bpe-stream")
        patterns = ["alpha beta gamma", "delta kappa lambda sigma omega theta zeta", "alpha", "beta delta kappa"]
    else:
        monkeypatch.delenv("HALO_BULK_GIGATOKEN", raising=False)
        tokenizer = _make_fast_tokenizer()
        patterns = ["hello world foo", "bar baz qux alpha hello world foo bar", "alpha", "hello foo bar"]

    # 2,400 raw rows with interleaved empties/nulls -> >2,100 valid rows crossing two 1,000-doc BFD boundaries.
    texts: list[str | None] = []
    for i in range(2400):
        if i % 13 == 0:
            texts.append("")
        elif i % 19 == 0:
            texts.append(None)
        else:
            texts.append(patterns[i % len(patterns)])

    dataset = Dataset.from_dict({"text": texts})
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe-stream") if use_gigatoken else "synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=2,
    )

    legacy_tok = _legacy_tokenize_text(dataset, tokenizer, config)
    legacy_packed = coordinated_pack(
        legacy_tok, seq_length=config.max_length, strategy="bfd", split="train", num_proc=1
    )

    streamed = tokenize_and_pack_text_fast(
        dataset,
        tokenizer,
        config,
        "train",
        stream_window_bytes=8192,
        stream_window_rows=1000,
    )
    assert isinstance(streamed.data, MemoryMappedTable)
    assert streamed["input_ids"] == legacy_packed["input_ids"]
    assert streamed["seq_lengths"] == legacy_packed["seq_lengths"]

    saved_dir = tmp_path / f"saved-{use_gigatoken}"
    streamed.save_to_disk(str(saved_dir))
    reloaded = load_from_disk(str(saved_dir))
    assert reloaded["input_ids"] == legacy_packed["input_ids"]
    assert reloaded["seq_lengths"] == legacy_packed["seq_lengths"]


def test_multi_file_parquet_streaming_matches_single_table_bit_for_bit(tmp_path, monkeypatch):
    """Streaming multiple uneven Parquet shards preserves row order and 1,000-valid-doc BFD packing across files."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("HALO_BULK_GIGATOKEN", raising=False)
    tokenizer = _make_fast_tokenizer()
    patterns = ["hello world foo", "bar baz qux alpha hello world foo bar baz", "alpha", "hello foo bar baz"]

    all_texts: list[str | None] = [
        "" if i % 17 == 0 else (None if i % 23 == 0 else patterns[i % len(patterns)]) for i in range(2350)
    ]
    shard_dir = tmp_path / "parquet_shards"
    shard_dir.mkdir()
    cuts = [0, 317, 1111, 1899, 2350]
    shard_paths = []
    for idx, (s, e) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
        p = shard_dir / f"part-{idx:03d}.parquet"
        pq.write_table(pa.table({"id": list(range(s, e)), "text": all_texts[s:e]}), p, row_group_size=150)
        shard_paths.append(str(p))

    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=2,
    )

    legacy_tok = _legacy_tokenize_text(Dataset.from_dict({"text": all_texts}), tokenizer, config)
    legacy_packed = coordinated_pack(
        legacy_tok, seq_length=config.max_length, strategy="bfd", split="train", num_proc=1
    )

    streamed = tokenize_and_pack_parquet_files_fast(
        shard_paths,
        tokenizer,
        config,
        "train",
        stream_window_bytes=8192,
        stream_window_rows=1000,
    )
    assert streamed["input_ids"] == legacy_packed["input_ids"]
    assert streamed["seq_lengths"] == legacy_packed["seq_lengths"]

    out_dir = tmp_path / "baked_parquet_dir"
    res = preprocess_parquet_files(shard_paths, tokenizer, config, output_dir=str(out_dir))
    assert res["metadata"].total_train_examples == len(legacy_packed)
    reloaded = load_from_disk(str(out_dir))["train"]
    assert reloaded["input_ids"] == legacy_packed["input_ids"]
    assert reloaded["seq_lengths"] == legacy_packed["seq_lengths"]

    # An unconsumed image column in a Parquet shard must raise loudly.
    bad_path = tmp_path / "with_images.parquet"
    pq.write_table(pa.table({"text": ["hello"], "images": [b"img"]}), bad_path)
    with pytest.raises(ValueError, match="image column"):
        preprocess_parquet_files([str(bad_path)], tokenizer, config)


def test_direct_bfd_truncate_randomized_tie_heavy_differential_against_trl():
    """Differential property test against TRL _pack_bfd across 40 randomized tie-heavy corpora and batch boundaries."""
    rng = np.random.default_rng(20261207)
    eos_id = 999

    for trial in range(40):
        seq_length = int(rng.choice([4, 7, 16, 32, 64]))
        n_rows = int(rng.choice([1, 5, 37, 250, 1000, 1137])) if trial < 35 else 2150
        # Heavy tie distribution: concentrate lengths onto small discrete sets plus exact boundary lengths.
        choices = np.array(
            [0, 1, 2, max(1, seq_length // 2 - 1), seq_length // 2, seq_length - 1, seq_length, seq_length + 3]
        )
        lengths = rng.choice(choices, size=n_rows)
        rows = [rng.integers(1, 500, size=int(length), dtype=np.int32).tolist() for length in lengths]

        offsets = np.cumsum([0, *(len(r) for r in rows)], dtype=np.int64)
        values = np.array([tok for r in rows for tok in r], dtype=np.int32)
        direct = bfd_packing.pack_bfd_truncate_direct(
            offsets, values, eos_id=eos_id, seq_length=seq_length, num_proc=2
        )

        # Reference: TRL _pack_bfd applied per exact 1,000-row batch.
        ref_tables = []
        for s in range(0, n_rows, 1000):
            batch_rows = [r + [eos_id] for r in rows[s : s + 1000]]
            tbl = pa.table({"input_ids": pa.array(batch_rows, type=pa.list_(pa.int32()))})
            ref_tables.append(_pack_bfd(tbl, seq_length, on_seq_length_overflow="truncate"))
        ref = pa.concat_tables(ref_tables)

        assert direct["input_ids"].to_pylist() == ref["input_ids"].to_pylist(), f"trial={trial} seq_len={seq_length}"
        assert direct["seq_lengths"].to_pylist() == ref["seq_lengths"].to_pylist(), (
            f"trial={trial} seq_len={seq_length}"
        )

        # Also verify pack_hf_encodings_bfd on the first batch (up to 1,000 rows).
        class _StubEnc:
            __slots__ = ("ids",)

            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

            def __len__(self) -> int:
                return len(self.ids)

        first_batch_encs = [_StubEnc(r) for r in rows[:1000]]
        hf_packed = bfd_packing.pack_hf_encodings_bfd(first_batch_encs, eos_id=eos_id, max_length=seq_length)
        assert hf_packed["input_ids"].to_pylist() == ref_tables[0]["input_ids"].to_pylist()
        assert hf_packed["seq_lengths"].to_pylist() == ref_tables[0]["seq_lengths"].to_pylist()


def test_max_length_one_with_append_eos_returns_single_eos():
    """max_length=1 with append_eos=True must emit [eos_id] without passing an empty slice to pc.list_slice."""
    tokenizer = _make_fast_tokenizer()
    dataset = Dataset.from_dict({"text": ["hello world", "foo"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=1,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_text_fast(dataset, tokenizer, config, "train")
    assert fast["input_ids"] == legacy["input_ids"] == [[0], [0]]

    offsets = np.array([0, 3, 5], dtype=np.int64)
    values = np.array([2, 3, 4, 5, 6], dtype=np.int32)
    built = tt._build_token_list_array(
        offsets, values, eos_id=0, append_eos=True, truncate=True, max_length=1, num_proc=1
    )
    assert built.to_pylist() == [[0], [0]]


def test_corrupted_gigatoken_raises_loudly_under_opt_in_and_explicit_backend(tmp_path, monkeypatch):
    """Both tokenizer_backend='gigatoken' and HALO_BULK_GIGATOKEN=1 must fail loud on a divergent encoder."""
    ak = pytest.importorskip("awkward")
    monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe")

    class _BadGigatoken:
        vocab_size = tokenizer.backend_tokenizer.get_vocab_size()

        def encode_batch(self, arr, parallel=False):
            n = len(arr)
            return ak.Array(
                ak.contents.ListOffsetArray(
                    ak.index.Index64(np.arange(n + 1, dtype=np.int64)),
                    ak.contents.NumpyArray(np.zeros(n, dtype=np.uint32)),
                )
            )

    class _FakeMod:
        @staticmethod
        def Tokenizer(_src):
            return _BadGigatoken()

    monkeypatch.setattr(gigatoken_bulk, "_import_optional_gigatoken", lambda: (_FakeMod, ak))
    dataset = Dataset.from_dict({"text": ["alpha beta gamma", "delta kappa"]})
    config = PreprocessingConfig(
        model_name_or_path=str(tmp_path / "bpe"),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    with pytest.raises(ValueError, match="diverged"):
        tokenize_text_fast(dataset, tokenizer, config, "train")


def test_gigatoken_probes_cover_added_tokens_past_eight_and_corpus_rows(tmp_path):
    """Probes must include every added token (past 8) and corpus spot-check rows."""
    ak = pytest.importorskip("awkward")
    extra_tokens = [f"<custom_tok_{i}>" for i in range(12)]
    tokenizer = _make_bpe_tokenizer(tmp_path / "bpe", extra_added_tokens=extra_tokens)
    be = tt._acquire_hf_backend(tokenizer)

    probes = gigatoken_bulk.build_gigatoken_probe_texts(tokenizer, sample_texts=["unique_corpus_sentinel_xyz"])
    joined = "\n".join(probes)
    for tok in extra_tokens:
        assert tok in joined
    assert "unique_corpus_sentinel_xyz" in probes

    class _SelectiveBadGigatoken:
        vocab_size = tokenizer.backend_tokenizer.get_vocab_size()

        def encode_batch(self, arr, parallel=False):
            texts = ak.to_list(arr)
            rows = []
            for t in texts:
                ids = tokenizer.backend_tokenizer.encode(t, add_special_tokens=False).ids
                if "<custom_tok_11>" in t or "unique_corpus_sentinel_xyz" in t:
                    ids = [0]
                rows.append(ids)
            offsets = np.cumsum([0, *(len(r) for r in rows)], dtype=np.int64)
            vals = np.array([x for r in rows for x in r], dtype=np.uint32)
            return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(vals)))

    assert not gigatoken_bulk.verify_gigatoken_probes(be, _SelectiveBadGigatoken(), probes)

    class _CorpusOnlyBadGigatoken:
        vocab_size = tokenizer.backend_tokenizer.get_vocab_size()

        def encode_batch(self, arr, parallel=False):
            texts = ak.to_list(arr)
            rows = []
            for t in texts:
                ids = tokenizer.backend_tokenizer.encode(t, add_special_tokens=False).ids
                if "unique_corpus_sentinel_xyz" in t:
                    ids = [0]
                rows.append(ids)
            offsets = np.cumsum([0, *(len(r) for r in rows)], dtype=np.int64)
            vals = np.array([x for r in rows for x in r], dtype=np.uint32)
            return ak.Array(ak.contents.ListOffsetArray(ak.index.Index64(offsets), ak.contents.NumpyArray(vals)))

    base_probes = gigatoken_bulk.build_gigatoken_probe_texts(tokenizer, sample_texts=())
    assert gigatoken_bulk.verify_gigatoken_probes(be, _CorpusOnlyBadGigatoken(), base_probes)
    assert not gigatoken_bulk.verify_gigatoken_probes(be, _CorpusOnlyBadGigatoken(), ["unique_corpus_sentinel_xyz"])


def test_prefetched_gigatoken_rejects_same_size_config_mutation(tmp_path, monkeypatch):
    """A prebuilt gigatoken handle must be rejected on ANY live tokenizer mutation, even at identical vocab size."""
    pytest.importorskip("gigatoken")
    monkeypatch.setenv("HALO_BULK_GIGATOKEN", "1")
    tok_dir = tmp_path / "bpe"
    tokenizer = _make_bpe_tokenizer(tok_dir)
    live_digest = tt.tokenizer_content_digest(tokenizer)
    prepared = gigatoken_bulk.build_gigatoken_from_tokenizer(tokenizer, live_digest)
    assert prepared is not None

    # Exact match accepts the prebuilt handle when the live tokenizer is unchanged.
    assert gigatoken_bulk._matches_prepared_identity(
        prepared, live_digest=live_digest, live_model_path=str(tokenizer.name_or_path)
    )

    # Mutating live tokenizer while keeping vocab size identical (different digest) -> rejects prebuilt handle.
    tok_same_size = _make_fast_tokenizer({"<eos>": 0, "<unk>": 1, "hello": 2, "world": 3})
    tok_swapped = _make_fast_tokenizer({"<eos>": 0, "<unk>": 1, "hello": 3, "world": 2})
    assert tok_same_size.backend_tokenizer.get_vocab_size() == tok_swapped.backend_tokenizer.get_vocab_size()
    assert not gigatoken_bulk._matches_prepared_identity(
        gigatoken_bulk.PreparedGigatoken(
            tokenizer=prepared.tokenizer,
            canonical_digest=tt.tokenizer_content_digest(tok_same_size),
            model_name_or_path=str(tokenizer.name_or_path),
        ),
        live_digest=tt.tokenizer_content_digest(tok_swapped),
        live_model_path=str(tokenizer.name_or_path),
    )

    # End-to-end with an added token passed explicitly (no contextvar) -> rebuilds from live tokenizer cleanly.
    tokenizer.add_tokens(["<live_only_tok>"])
    dataset = Dataset.from_dict({"text": ["alpha <live_only_tok> beta", "gamma delta"]})
    config = PreprocessingConfig(
        model_name_or_path=str(tok_dir),
        mode="text",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    fast = tokenize_text_fast(dataset, tokenizer, config, "train", prefetched_gigatoken=prepared)
    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    assert fast["input_ids"] == legacy["input_ids"]


def test_fingerprint_changes_when_non_eos_vocab_changes():
    tok_a = _make_fast_tokenizer({"<eos>": 0, "<unk>": 1, "hello": 2, "world": 3})
    tok_b = _make_fast_tokenizer({"<eos>": 0, "<unk>": 1, "hello": 3, "world": 2})
    dataset = Dataset.from_dict({"text": ["hello world", "world hello"]})
    config = PreprocessingConfig(
        model_name_or_path="same-path",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )
    out_a = tokenize_text_fast(dataset, tok_a, config, "train")
    out_b = tokenize_text_fast(dataset, tok_b, config, "train")
    assert out_a["input_ids"] != out_b["input_ids"]
    assert out_a._fingerprint != out_b._fingerprint


def test_live_backend_state_is_never_mutated_and_fingerprint_tracks_split_special_tokens():
    """Fast tokenization owns its configured backend clone and never mutates the caller's live backend."""
    tok = _make_fast_tokenizer()
    dataset = Dataset.from_dict({"text": ["hello world", "foo bar"]})
    config = PreprocessingConfig(
        model_name_or_path="same-path",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )

    out_clean = tokenize_text_fast(dataset, tok, config, "train")
    tok.backend_tokenizer.enable_truncation(max_length=3)
    tok.backend_tokenizer.enable_padding(pad_id=0, pad_token="<eos>")
    before_trunc = dict(tok.backend_tokenizer.truncation)
    before_pad = dict(tok.backend_tokenizer.padding)

    owned = tt._acquire_hf_backend(tok)
    assert owned is not tok.backend_tokenizer
    assert tok.backend_tokenizer.truncation == before_trunc
    assert tok.backend_tokenizer.padding == before_pad

    out_mutated_state = tokenize_text_fast(dataset, tok, config, "train")
    assert out_mutated_state._fingerprint == out_clean._fingerprint
    assert tok.backend_tokenizer.truncation == before_trunc
    assert tok.backend_tokenizer.padding == before_pad

    tok.split_special_tokens = True
    out_split = tokenize_text_fast(dataset, tok, config, "train")
    assert out_split._fingerprint != out_clean._fingerprint


def test_exact_schema_and_collated_tensor_equivalence_after_save_and_reload(tmp_path):
    """Unpacked and packed artifacts match base Arrow schema and produce identical collated tensors after save/reload."""
    tokenizer = _make_fast_tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_dict({"text": ["hello world foo", "bar baz", "alpha foo bar baz qux"]})
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=False,
        train_on_completions_only=False,
        num_proc=1,
    )

    legacy = _legacy_tokenize_text(dataset, tokenizer, config)
    fast = tokenize_text_fast(dataset, tokenizer, config, "train")
    assert fast.data.schema.remove_metadata() == legacy.data.schema.remove_metadata()

    legacy_dir = tmp_path / "legacy_unpacked"
    fast_dir = tmp_path / "fast_unpacked"
    legacy.save_to_disk(str(legacy_dir))
    fast.save_to_disk(str(fast_dir))
    legacy_reloaded = load_from_disk(str(legacy_dir))
    fast_reloaded = load_from_disk(str(fast_dir))
    assert fast_reloaded.data.schema.remove_metadata() == legacy_reloaded.data.schema.remove_metadata()

    legacy_rows = [legacy_reloaded[i] for i in range(len(legacy_reloaded))]
    fast_rows = [fast_reloaded[i] for i in range(len(fast_reloaded))]

    for collator in (
        DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False),
        DataCollatorForLanguageModelingWithVarlen(pad_token_id=tokenizer.pad_token_id),
    ):
        base_batch = collator([dict(r) for r in legacy_rows])
        head_batch = collator([dict(r) for r in fast_rows])
        assert set(base_batch.keys()) == set(head_batch.keys())
        for key in base_batch:
            if isinstance(base_batch[key], torch.Tensor):
                assert head_batch[key].dtype == base_batch[key].dtype, f"dtype mismatch on {key}"
                assert torch.equal(head_batch[key], base_batch[key]), f"value mismatch on {key}"
            else:
                assert head_batch[key] == base_batch[key]


def test_preprocess_dataset_fused_path_handles_empty_rows_identically(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    tokenizer = _make_fast_tokenizer()
    config = PreprocessingConfig(
        model_name_or_path="synthetic",
        mode="text",
        text_field="text",
        max_length=8,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=False,
        num_proc=2,
    )

    clean = Dataset.from_dict({"text": ["hello world", "foo bar baz", "alpha qux"]})
    with_empty = Dataset.from_dict({"text": ["hello world", "", "foo bar baz", None, "alpha qux"]})
    assert supports_fused_text_pack(clean, tokenizer, config)
    assert supports_fused_text_pack(with_empty, tokenizer, config)

    res_clean = preprocess_dataset(clean, tokenizer, config)
    res_empty = preprocess_dataset(with_empty, tokenizer, config)
    assert res_clean["train"]["input_ids"] == res_empty["train"]["input_ids"]
    assert res_clean["train"]["seq_lengths"] == res_empty["train"]["seq_lengths"]


@pytest.mark.parametrize("cls", [_CustomBatchTokenizer, _CustomEncodePlusTokenizer, _CustomCallTokenizer])
def test_custom_tokenizer_subclasses_are_not_fast_pathed(cls):
    vocab = {"<eos>": 0, "<unk>": 1, "hello": 2}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    custom = cls(tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>")
    dataset = Dataset.from_dict({"text": ["hello"]})

    assert not supports_fast_text_tokenization(custom)
    assert not supports_fast_text_dataset(dataset, custom, "text")


def test_load_input_dataset_fast_local_parquet_ignores_hive_directory_names(tmp_path):
    hive_dir = tmp_path / "extra_part=99"
    hive_dir.mkdir()
    parquet_path = hive_dir / "sample.parquet"
    table = pa.table({"id": [0, 1, 2], "text": ["hello world", "foo bar", "baz qux"]})
    pq.write_table(table, parquet_path)

    loaded = load_input_dataset(PrepareDatasetArguments(input=str(parquet_path), output=str(tmp_path / "out")))

    assert list(loaded.keys()) == ["train"]
    assert loaded["train"].column_names == ["id", "text"]
    assert loaded["train"]["id"] == [0, 1, 2]
    assert loaded["train"]["text"] == ["hello world", "foo bar", "baz qux"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
