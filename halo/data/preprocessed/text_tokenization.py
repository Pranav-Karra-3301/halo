"""Bulk Arrow raw-text tokenization (HF fast Rust pool and opt-in verified ``gigatoken``) and single-pass BFD packing."""

import bisect
import concurrent.futures
import contextlib
import contextvars
import hashlib
import json
import logging
import threading
from collections import defaultdict, deque
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import tokenizers
import transformers
from datasets import Dataset, DatasetInfo, Features
from datasets.table import InMemoryTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerBase, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    TRL_PACKERS,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import bulk_gigatoken_enabled
from halo.model_loading.tokenizer_backend import (
    EQUIVALENCE_PROBE_TEXTS,
    GigatokenTokenizerProxy,
    resolve_tokenizer_backend,
)
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = None
    gigatoken = None

logger = logging.getLogger(__name__)

TOKENIZE_CHUNK_ROWS = 500
_INT32_MAX = (1 << 31) - 1
_ADDED_TOKEN_PROBE_CHUNK = 16
_CORPUS_SPOT_CHECK_ROWS = 32

_EXTRA_PARITY_PROBE_TEXTS = (
    "cafe\u0301 café naïve\u00a0space\u200bzero-width",
    "0" * 30 + " 123456789012345678901234567890",
    "a" + " " * 24 + "b\n\n\n\t\t\tc",
    "你好世界\x00\x01\x7f 𐐷 🏳️‍🌈",
)

_backend_state_lock = threading.Lock()
_prefetched_gigatoken_var: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "_prefetched_gigatoken", default=None
)

_TOKENIZER_BASE_CLASSES = tuple(
    cls
    for cls in (PreTrainedTokenizerBase, PreTrainedTokenizerFast, getattr(transformers, "TokenizersBackend", None))
    if cls is not None
)
_BASE_CALL_METHODS = tuple(cls.__call__ for cls in _TOKENIZER_BASE_CLASSES)
_BASE_ENCODE_PLUS_METHODS = tuple(
    cls._encode_plus for cls in _TOKENIZER_BASE_CLASSES if hasattr(cls, "_encode_plus")
)
_BASE_BATCH_ENCODE_METHODS = tuple(
    cls._batch_encode_plus for cls in _TOKENIZER_BASE_CLASSES if hasattr(cls, "_batch_encode_plus")
)


@dataclass(frozen=True)
class _BfdBatchPlan:
    start: int
    end: int
    flat_ids: list[int]
    bins_len: list[int]
    doc_counts: list[int]
    total_tokens: int
    num_bins: int
    num_docs: int
    needs_truncate: bool


@contextlib.contextmanager
def use_prefetched_gigatoken(gt_tokenizer: Any | None) -> Iterator[None]:
    """Scope a per-invocation prefetched ``gigatoken.Tokenizer`` without changing public preparation signatures."""
    token = _prefetched_gigatoken_var.set(gt_tokenizer)
    try:
        yield
    finally:
        _prefetched_gigatoken_var.reset(token)


@contextlib.contextmanager
def _unpadded_backend_state(tokenizer: PreTrainedTokenizer) -> Iterator[Any]:
    """Temporarily disable truncation/padding on ``tokenizer.backend_tokenizer`` and sync ``split_special_tokens``."""
    with _backend_state_lock:
        backend = tokenizer.backend_tokenizer
        saved_truncation = backend.truncation
        saved_padding = backend.padding
        has_encode_special = hasattr(backend, "encode_special_tokens")
        saved_encode_special = backend.encode_special_tokens if has_encode_special else None
        try:
            backend.no_truncation()
            backend.no_padding()
            if has_encode_special:
                backend.encode_special_tokens = bool(getattr(tokenizer, "split_special_tokens", False))
            yield backend
        finally:
            if saved_truncation is not None:
                backend.enable_truncation(**saved_truncation)
            else:
                backend.no_truncation()
            if saved_padding is not None:
                backend.enable_padding(**saved_padding)
            else:
                backend.no_padding()
            if has_encode_special and saved_encode_special is not None:
                backend.encode_special_tokens = saved_encode_special


def _tokenizer_content_digest(tokenizer: PreTrainedTokenizer) -> str:
    """Canonical 16-byte digest of the unpadded/untruncated backend tokenizer JSON."""
    with _unpadded_backend_state(tokenizer) as backend:
        raw = backend.to_str().encode()
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def _build_fingerprint_fields(
    *,
    op: str,
    encoder: str,
    dataset: Dataset,
    base_tokenizer: PreTrainedTokenizer,
    tok_digest: str,
    config: PreprocessingConfig,
    rows: int,
    tokens: int | None = None,
    include_attention_mask: bool | None = None,
    packing_strategy: str | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "op": op,
        "v": 3,
        "encoder": encoder,
        "tokenizers_version": tokenizers.__version__,
        "transformers_version": transformers.__version__,
        "split_special_tokens": bool(getattr(base_tokenizer, "split_special_tokens", False)),
        "source_fp": dataset._fingerprint,
        "tok_digest": tok_digest,
        "text_field": config.text_field,
        "max_length": config.max_length,
        "append_eos": config.append_eos,
        "pack_sequences": config.pack_sequences,
        "eos_id": base_tokenizer.eos_token_id,
        "rows": rows,
    }
    if encoder == "gigatoken":
        fields["gigatoken_version"] = getattr(gigatoken, "__version__", "")
    if tokens is not None:
        fields["tokens"] = tokens
    if include_attention_mask is not None:
        fields["include_attention_mask"] = include_attention_mask
    if packing_strategy is not None:
        fields["packing_strategy"] = packing_strategy
    return fields


def _in_memory_dataset(table: pa.Table, fingerprint_fields: dict[str, Any]) -> Dataset:
    """Wrap ``table`` as an in-memory ``Dataset`` with a deterministic structural fingerprint."""
    payload = json.dumps(fingerprint_fields, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=Features.from_arrow_schema(table.schema)),
        fingerprint=digest,
    )


def _raise_all_rows_dropped(split_name: str, original_len: int, config: PreprocessingConfig) -> None:
    raise ValueError(
        f"Every example in the '{split_name}' split was dropped during tokenization "
        f"({original_len} → 0). The usual cause is an empty or missing text column "
        f"(check text_field={config.text_field!r}), not max_length={config.max_length}. "
        f"Inspect one raw example against the config."
    )


def _unwrap_tokenizer(tokenizer: Any) -> Any:
    """Underlying HF tokenizer when ``tokenizer`` is a :class:`GigatokenTokenizerProxy`, else ``tokenizer`` itself."""
    return tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer


def supports_fast_text_tokenization(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` exposes an unoverridden fast backend eligible for bulk raw-text encoding."""
    base = _unwrap_tokenizer(tokenizer)
    if not getattr(base, "is_fast", False):
        return False
    backend = getattr(base, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch_fast"):
        return False
    cls = type(base)
    if cls.__call__ not in _BASE_CALL_METHODS:
        return False
    encode_plus = getattr(cls, "_encode_plus", None)
    if encode_plus is not None and encode_plus not in _BASE_ENCODE_PLUS_METHODS:
        return False
    batch_fn = getattr(cls, "_batch_encode_plus", None)
    return batch_fn is None or batch_fn in _BASE_BATCH_ENCODE_METHODS


def supports_fast_text_dataset(dataset: Dataset, tokenizer: Any, text_field: str) -> bool:
    """Whether ``dataset``'s ``text_field`` is an unformatted Arrow string column compatible with bulk encoding."""
    if not supports_fast_text_tokenization(tokenizer):
        return False
    if getattr(dataset, "_format_type", None) is not None or getattr(dataset, "_format_kwargs", None):
        return False
    if text_field not in dataset.column_names:
        return False
    col_type = dataset.data.schema.field(text_field).type
    return pa.types.is_string(col_type) or pa.types.is_large_string(col_type)


def _resolve_text_array(dataset: Dataset, text_field: str) -> pa.Array:
    """Contiguous Arrow string array for ``text_field``, widening to ``large_string`` before 32-bit offset overflow."""
    chunked = dataset.data.column(text_field)
    if chunked.num_chunks > 1 and pa.types.is_string(chunked.type) and chunked.nbytes >= _INT32_MAX:
        chunked = pc.cast(chunked, pa.large_string())
    col = chunked.combine_chunks()
    if dataset._indices is not None:
        indices = dataset._indices.column(0).combine_chunks()
        if pa.types.is_string(col.type) and (len(indices) > len(col) or col.nbytes >= _INT32_MAX // 2):
            taken_bytes = pc.sum(pc.take(pc.binary_length(col), indices)).as_py() or 0
            if taken_bytes >= _INT32_MAX:
                col = pc.cast(col, pa.large_string())
        col = pc.take(col, indices)
    return col


def _has_only_non_empty_strings(text_array: pa.Array | pa.ChunkedArray) -> bool:
    """Whether every row of ``text_array`` is a non-null, non-empty string without copying chunks."""
    if len(text_array) == 0:
        return False
    if not (pa.types.is_string(text_array.type) or pa.types.is_large_string(text_array.type)):
        return False
    if text_array.null_count > 0:
        return False
    min_len = pc.min(pc.binary_length(text_array)).as_py()
    return min_len is not None and min_len > 0


def supports_fused_text_pack(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether a raw-text packed bake can fuse tokenization and TRL packing over exact ``PACK_BATCH_ROWS`` units."""
    if config.is_vlm or config.mode != "text" or not config.pack_sequences or config.train_on_completions_only:
        return False
    if not config.append_eos or config.packing_strategy not in TRL_PACKERS:
        return False
    if config.max_length <= 0 or config.max_length > _INT32_MAX:
        return False
    resolved = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if not supports_fast_text_dataset(dataset, resolved, config.text_field) or resolved.eos_token_id is None:
        return False
    if len(dataset) == 0:
        return False
    chunked = dataset.data.column(config.text_field)
    # Fast zero-copy check over the backing column: if the full column has no nulls/empties, any non-empty index
    # selection also has none, avoiding a full take/combine copy before the pack stage.
    if _has_only_non_empty_strings(chunked):
        return True
    if dataset._indices is None:
        return False
    return _has_only_non_empty_strings(_resolve_text_array(dataset, config.text_field))


def prefetch_gigatoken_tokenizer(model_name_or_path: str) -> Any | None:
    """Construct a local ``gigatoken.Tokenizer`` from ``tokenizer.json`` for overlapping with CLI tokenizer/file load."""
    if gigatoken is None or ak is None or not model_name_or_path:
        return None
    tok_json = Path(model_name_or_path) / "tokenizer.json"
    if not tok_json.is_file():
        return None
    try:
        return gigatoken.Tokenizer(str(tok_json))
    except Exception as exc:
        logger.debug("Skipping gigatoken file prefetch for %s (%s)", tok_json, exc)
        return None


def _arrow_strings_to_awkward(text_array: pa.Array) -> Any:
    """Zero-copy non-nullable Awkward string array view over a contiguous Arrow string/large_string array."""
    bufs = text_array.buffers()
    n = len(text_array)
    offset = text_array.offset
    if pa.types.is_string(text_array.type):
        offsets = np.frombuffer(bufs[1], dtype=np.int32)[offset : offset + n + 1].astype(np.int64)
    else:
        offsets = np.frombuffer(bufs[1], dtype=np.int64)[offset : offset + n + 1]
    data_u8 = np.frombuffer(bufs[2], dtype=np.uint8) if bufs[2] is not None else np.empty(0, dtype=np.uint8)
    start_byte = int(offsets[0])
    if start_byte != 0:
        end_byte = int(offsets[-1])
        data_u8 = data_u8[start_byte:end_byte]
        offsets = offsets - start_byte
    return ak.Array(
        ak.contents.ListOffsetArray(
            ak.index.Index64(offsets),
            ak.contents.NumpyArray(data_u8, parameters={"__array__": "char"}),
            parameters={"__array__": "string"},
        )
    )


def _select_corpus_spot_check_texts(text_array: pa.Array) -> list[str]:
    """Deterministic sample of corpus rows (evenly spaced across the split plus the longest row) for parity checking."""
    n = len(text_array)
    if n == 0:
        return []
    sample_idx = np.linspace(0, n - 1, min(_CORPUS_SPOT_CHECK_ROWS, n), dtype=np.int64).tolist()
    lengths = pc.binary_length(text_array)
    max_len = pc.max(lengths).as_py()
    if max_len is not None and max_len > 0:
        longest_idx = pc.index(lengths, max_len).as_py()
        if longest_idx is not None and longest_idx >= 0:
            sample_idx.append(int(longest_idx))
    unique_idx = list(dict.fromkeys(sample_idx))
    raw_samples = pc.take(text_array, unique_idx).to_pylist()
    return [s for s in raw_samples if isinstance(s, str) and s]


def _gigatoken_probe_texts(tokenizer: PreTrainedTokenizer, sample_texts: Sequence[str] = ()) -> list[str]:
    """Build synthetic + full added-token + corpus spot-check probes for verifying ``gigatoken`` matches HF."""
    probes = [*EQUIVALENCE_PROBE_TEXTS, *_EXTRA_PARITY_PROBE_TEXTS]
    added_vocab = tokenizer.get_added_vocab() if hasattr(tokenizer, "get_added_vocab") else {}
    added_tokens = [tok for tok, _ in sorted(added_vocab.items(), key=lambda item: item[1]) if isinstance(tok, str)]
    if not added_tokens:
        added_tokens = [tok for tok in getattr(tokenizer, "all_special_tokens", ()) if isinstance(tok, str)]
    for start in range(0, len(added_tokens), _ADDED_TOKEN_PROBE_CHUNK):
        chunk = added_tokens[start : start + _ADDED_TOKEN_PROBE_CHUNK]
        probes.append(" text between ".join(chunk))
        probes.append("".join(f"x{tok}y" for tok in chunk))
        probes.append("".join(f" {tok} " for tok in chunk))
    if sample_texts:
        probes.extend(sample_texts)
    return probes


def _gigatoken_matches_hf(
    tokenizer: PreTrainedTokenizer, gt_tokenizer: Any, sample_texts: Sequence[str] = (), *, num_proc: int = 1
) -> bool:
    """Whether ``gt_tokenizer.encode_batch`` emits bit-identical IDs to ``tokenizer.backend_tokenizer`` on all probes."""
    probes = _gigatoken_probe_texts(tokenizer, sample_texts=sample_texts)
    probe_arr = pa.array(probes, type=pa.string())
    ak_probes = _arrow_strings_to_awkward(probe_arr)
    out = gt_tokenizer.encode_batch(ak_probes, parallel=num_proc > 1)
    offsets = np.asarray(out.layout.offsets, dtype=np.int64)
    start_off = int(offsets[0]) if len(offsets) else 0
    values = np.asarray(out.layout.content.data, dtype=np.int64)
    if start_off != 0:
        values = values[start_off : int(offsets[-1])]
        offsets = offsets - start_off
    with _unpadded_backend_state(tokenizer) as backend:
        workers = max(1, min(num_proc, len(probes)))
        if workers == 1 or len(probes) <= 4:
            expected = backend.encode_batch_fast(probes, add_special_tokens=False)
        else:
            step = (len(probes) + workers - 1) // workers
            chunks = [probes[i : i + step] for i in range(0, len(probes), step)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
                expected = [
                    enc
                    for batch in pool.map(lambda c: backend.encode_batch_fast(c, add_special_tokens=False), chunks)
                    for enc in batch
                ]
    for idx, enc in enumerate(expected):
        got = values[offsets[idx] : offsets[idx + 1]].tolist()
        if got != enc.ids:
            return False
    return True


def _resolve_verified_gigatoken(
    tokenizer: Any,
    *,
    require_gigatoken: bool = False,
    allow_gigatoken: bool | None = None,
    sample_texts: Sequence[str] = (),
    prefetched: Any | None = None,
    num_proc: int = 1,
) -> Any | None:
    """Return a probe-and-sample-verified ``gigatoken.Tokenizer`` when requested, else None for the pure-HF path.

    Under default ``tokenizer_backend="hf"``, returns ``None`` unless ``HALO_BULK_GIGATOKEN=1`` is explicitly set (or
    ``allow_gigatoken=True`` is passed). Under ``tokenizer_backend="gigatoken"`` (``require_gigatoken=True``), any
    missing dependency or probe mismatch raises rather than falling back silently.
    """
    enabled = (require_gigatoken or bulk_gigatoken_enabled()) if allow_gigatoken is None else allow_gigatoken
    if not enabled:
        return None
    base = _unwrap_tokenizer(tokenizer)
    if gigatoken is None or ak is None:
        if require_gigatoken:
            raise ImportError("tokenizer_backend='gigatoken' requires gigatoken and awkward.")
        logger.warning("HALO_BULK_GIGATOKEN is enabled but gigatoken/awkward are unavailable; using HF fast backend.")
        return None
    if getattr(base, "split_special_tokens", False):
        if require_gigatoken:
            raise ValueError("tokenizer_backend='gigatoken' does not support split_special_tokens=True.")
        logger.warning("HALO_BULK_GIGATOKEN does not support split_special_tokens=True; using HF fast backend.")
        return None

    if prefetched is None:
        prefetched = _prefetched_gigatoken_var.get()

    backend_vocab_size = base.backend_tokenizer.get_vocab_size()
    if prefetched is not None and getattr(prefetched, "vocab_size", None) == backend_vocab_size:
        try:
            if _gigatoken_matches_hf(base, prefetched, sample_texts=sample_texts, num_proc=num_proc):
                return prefetched
        except Exception as exc:
            logger.debug("Prefetched gigatoken handle failed parity check (%s); retrying from live tokenizer", exc)

    try:
        candidate = gigatoken.Tokenizer(base)
        if _gigatoken_matches_hf(base, candidate, sample_texts=sample_texts, num_proc=num_proc):
            return candidate
    except Exception as exc:
        if require_gigatoken:
            raise RuntimeError(f"gigatoken bulk encoding failed for {base.name_or_path}: {exc}") from exc
        logger.warning(
            "HALO_BULK_GIGATOKEN failed to initialize for %s (%s); falling back to HF fast backend.",
            base.name_or_path,
            exc,
        )
        return None

    if require_gigatoken:
        raise ValueError(f"gigatoken bulk encoding diverged from {base.name_or_path} on parity probes.")
    logger.warning(
        "HALO_BULK_GIGATOKEN diverged from %s on parity/corpus probes; falling back to HF fast backend.",
        base.name_or_path,
    )
    return None


def _filter_non_empty_texts(text_array: pa.Array) -> pa.Array:
    """Drop null and empty string rows in Arrow C++ without materializing Python strings."""
    if len(text_array) == 0:
        return text_array
    if text_array.null_count == 0:
        lengths = pc.binary_length(text_array)
        min_len = pc.min(lengths).as_py()
        if min_len is not None and min_len > 0:
            return text_array
        return pc.filter(text_array, pc.greater(lengths, 0))
    valid_mask = pc.and_kleene(pc.is_valid(text_array), pc.greater(pc.binary_length(text_array), 0))
    return pc.filter(text_array, valid_mask)


def _encode_arrow_with_gigatoken(
    text_array: pa.Array, gt_tokenizer: Any, num_proc: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a non-empty contiguous Arrow string array into normalized ``(offsets_i64, values_i32_or_i64)``."""
    ak_texts = _arrow_strings_to_awkward(text_array)
    encoded = gt_tokenizer.encode_batch(ak_texts, parallel=num_proc > 1)
    offsets = np.asarray(encoded.layout.offsets, dtype=np.int64)
    raw_values = np.asarray(encoded.layout.content.data)
    start_off = int(offsets[0]) if len(offsets) else 0
    if start_off != 0:
        raw_values = raw_values[start_off : int(offsets[-1])]
        offsets = offsets - start_off
    if raw_values.dtype == np.uint32:
        if len(raw_values) == 0 or int(raw_values.max()) <= _INT32_MAX:
            values = raw_values.view(np.int32)
        else:
            values = raw_values.astype(np.int64)
    elif raw_values.dtype == np.int32 or raw_values.dtype == np.int64:
        values = raw_values
    else:
        values = raw_values.astype(np.int32 if len(raw_values) == 0 or int(raw_values.max()) <= _INT32_MAX else np.int64)
    return offsets, values


def _build_list_array(offsets_i64: np.ndarray, values: np.ndarray, value_pa_type: pa.DataType) -> pa.Array:
    """Wrap contiguous offsets + values into an Arrow ``ListArray`` or ``LargeListArray`` when offsets exceed 32-bit."""
    total = int(offsets_i64[-1]) if len(offsets_i64) else 0
    val_arr = pa.array(values, type=value_pa_type)
    if total <= _INT32_MAX:
        return pa.ListArray.from_arrays(pa.array(offsets_i64.astype(np.int32), type=pa.int32()), val_arr)
    return pa.LargeListArray.from_arrays(pa.array(offsets_i64, type=pa.int64()), val_arr)


def _build_token_list_array(
    raw_offsets: np.ndarray,
    raw_values: np.ndarray,
    *,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    max_length: int,
    num_proc: int,
) -> pa.Array:
    """Build a contiguous Arrow list array with optional truncation and EOS append using GIL-free NumPy/Arrow."""
    n = len(raw_offsets) - 1
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None

    use_i64 = raw_values.dtype == np.int64 or (add_eos and eos_id > _INT32_MAX)
    np_dtype = np.int64 if use_i64 else np.int32
    pa_dtype = pa.int64() if use_i64 else pa.int32()
    if raw_values.dtype != np_dtype:
        raw_values = raw_values.astype(np_dtype, copy=False)

    if n == 0:
        return pa.array([], type=pa.list_(pa_dtype))

    raw_lens = np.diff(raw_offsets)
    if cap == 0:
        raw_offsets = np.zeros(n + 1, dtype=np.int64)
        raw_values = np.empty(0, dtype=np_dtype)
        raw_lens = np.zeros(n, dtype=np.int64)
    elif cap is not None and int(raw_lens.max()) > cap:
        raw_list = _build_list_array(raw_offsets, raw_values, pa_dtype)
        sliced = pc.list_slice(raw_list, 0, cap)
        raw_offsets = sliced.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if raw_offsets[0] != 0:
            raw_offsets = raw_offsets - raw_offsets[0]
        raw_values = sliced.flatten().to_numpy(zero_copy_only=False)
        raw_lens = np.diff(raw_offsets)

    if not add_eos:
        if int(raw_lens.min()) == 0:
            non_empty = raw_lens > 0
            if not non_empty.any():
                return pa.array([], type=pa.list_(pa_dtype))
            arr = _build_list_array(raw_offsets, raw_values, pa_dtype)
            return pc.filter(arr, pa.array(non_empty))
        return _build_list_array(raw_offsets, raw_values, pa_dtype)

    new_offsets = raw_offsets + np.arange(n + 1, dtype=np.int64)
    total_out = int(new_offsets[-1])
    out_values = np.empty(total_out, dtype=np_dtype)

    def _copy_eos_chunk(bounds: tuple[int, int]) -> None:
        s, e = bounds
        r0, r1 = int(raw_offsets[s]), int(raw_offsets[e])
        o0, o1 = int(new_offsets[s]), int(new_offsets[e])
        dst = out_values[o0:o1]
        mask = np.zeros(o1 - o0, dtype=np.bool_)
        eos_pos = new_offsets[s + 1 : e + 1] - o0 - 1
        mask[eos_pos] = True
        dst[eos_pos] = eos_id
        dst[~mask] = raw_values[r0:r1]

    workers = max(1, min(num_proc, n))
    if workers == 1 or total_out < 262_144:
        _copy_eos_chunk((0, n))
    else:
        step = (n + workers - 1) // workers
        chunks = [(i, min(i + step, n)) for i in range(0, n, step)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_copy_eos_chunk, chunks))

    return _build_list_array(new_offsets, out_values, pa_dtype)


def _plan_bfd_batch(start: int, end: int, raw_lengths: np.ndarray, seq_length: int) -> _BfdBatchPlan:
    """Exact Best-Fit Decreasing bin plan matching TRL ``_pack_bfd(..., on_seq_length_overflow='truncate')``."""
    doc_lengths = np.minimum(raw_lengths + 1, seq_length)
    nz = np.flatnonzero(doc_lengths > 0)
    capped = doc_lengths[nz]
    order = np.argsort(-capped, kind="stable")
    sorted_lens = capped[order].tolist()
    sorted_ids = nz[order].tolist()

    # Strictly increasing active capacities in (0, seq_length]; seq_length represents opening a new bin.
    active_spaces: list[int] = [seq_length]
    space_to_bin: defaultdict[int, deque[int]] = defaultdict(deque)
    bins_ids: list[list[int]] = []
    bins_len: list[int] = []

    bisect_left = bisect.bisect_left
    insort = bisect.insort

    for length, idx in zip(sorted_lens, sorted_ids, strict=True):
        pos = bisect_left(active_spaces, length)
        space = active_spaces[pos]
        if space < seq_length:
            queue = space_to_bin[space]
            b_idx = queue.popleft()
            if not queue:
                del active_spaces[pos]
        else:
            b_idx = len(bins_ids)
            bins_ids.append([])
            bins_len.append(0)

        bins_ids[b_idx].append(idx)
        bins_len[b_idx] += length
        rem = space - length
        rem_queue = space_to_bin[rem]
        rem_queue.append(b_idx)
        if rem > 0 and len(rem_queue) == 1:
            insort(active_spaces, rem)

    flat_ids = [idx for b in bins_ids for idx in b]
    doc_counts = [len(b) for b in bins_ids]
    max_raw = int(raw_lengths.max()) if len(raw_lengths) else 0
    return _BfdBatchPlan(
        start=start,
        end=end,
        flat_ids=flat_ids,
        bins_len=bins_len,
        doc_counts=doc_counts,
        total_tokens=sum(bins_len),
        num_bins=len(bins_len),
        num_docs=len(flat_ids),
        needs_truncate=max_raw > seq_length,
    )


def _pack_bfd_truncate_direct(
    raw_offsets: np.ndarray,
    raw_values: np.ndarray,
    *,
    eos_id: int,
    seq_length: int,
    num_proc: int,
) -> pa.Table:
    """Single-pass BFD truncate packing straight from raw token buffers into one contiguous Arrow table."""
    n = len(raw_offsets) - 1
    raw_lens = np.diff(raw_offsets)
    plans = [
        _plan_bfd_batch(s, min(s + PACK_BATCH_ROWS, n), raw_lens[s : min(s + PACK_BATCH_ROWS, n)], seq_length)
        for s in range(0, n, PACK_BATCH_ROWS)
    ]

    use_i64 = raw_values.dtype == np.int64 or eos_id > _INT32_MAX
    np_dtype = np.int64 if use_i64 else np.int32
    pa_dtype = pa.int64() if use_i64 else pa.int32()
    if raw_values.dtype != np_dtype:
        raw_values = raw_values.astype(np_dtype, copy=False)

    total_tokens = sum(p.total_tokens for p in plans)
    total_bins = sum(p.num_bins for p in plans)
    total_docs = sum(p.num_docs for p in plans)

    out_values = np.empty(total_tokens, dtype=np_dtype)
    out_seq_lens = np.empty(total_docs, dtype=np.int32)

    all_bin_lens = np.empty(total_bins + 1, dtype=np.int64)
    all_bin_lens[0] = 0
    all_doc_counts = np.empty(total_bins + 1, dtype=np.int64)
    all_doc_counts[0] = 0

    work_items: list[tuple[_BfdBatchPlan, int, int, int, int]] = []
    bin_cursor = 0
    tok_cursor = 0
    doc_cursor = 0
    for plan in plans:
        next_bin = bin_cursor + plan.num_bins
        next_tok = tok_cursor + plan.total_tokens
        next_doc = doc_cursor + plan.num_docs
        all_bin_lens[bin_cursor + 1 : next_bin + 1] = plan.bins_len
        all_doc_counts[bin_cursor + 1 : next_bin + 1] = plan.doc_counts
        work_items.append((plan, tok_cursor, next_tok, doc_cursor, next_doc))
        bin_cursor, tok_cursor, doc_cursor = next_bin, next_tok, next_doc

    row_offsets_i64 = np.cumsum(all_bin_lens, dtype=np.int64)
    doc_offsets_i64 = np.cumsum(all_doc_counts, dtype=np.int64)
    raw_list = _build_list_array(raw_offsets, raw_values, pa_dtype)

    def _gather_batch(item: tuple[_BfdBatchPlan, int, int, int, int]) -> None:
        plan, t0, t1, d0, d1 = item
        if not plan.flat_ids:
            return
        sub_raw = raw_list.slice(plan.start, plan.end - plan.start)
        source = pc.list_slice(sub_raw, 0, seq_length) if plan.needs_truncate else sub_raw
        taken = pc.take(source, plan.flat_ids)
        taken_offs = taken.offsets.to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
        if taken_offs[0] != 0:
            taken_offs = taken_offs - taken_offs[0]
        taken_raw_lens = np.diff(taken_offs)
        taken_vals = taken.flatten().to_numpy(zero_copy_only=False)

        # Every doc shorter than seq_length keeps its appended EOS; longer/exact-length docs had EOS sliced off.
        has_eos = taken_raw_lens < seq_length
        final_lens = taken_raw_lens + has_eos
        out_seq_lens[d0:d1] = final_lens.astype(np.int32)

        dst = out_values[t0:t1]
        if has_eos.any():
            final_ends = np.cumsum(final_lens)
            eos_pos = final_ends[has_eos] - 1
            mask = np.zeros(t1 - t0, dtype=np.bool_)
            mask[eos_pos] = True
            dst[eos_pos] = eos_id
            dst[~mask] = taken_vals
        else:
            dst[:] = taken_vals

    workers = max(1, min(num_proc, len(work_items)))
    if workers == 1:
        for item in work_items:
            _gather_batch(item)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_gather_batch, work_items))

    packed_ids = _build_list_array(row_offsets_i64, out_values, pa_dtype)
    packed_lens = _build_list_array(doc_offsets_i64, out_seq_lens, pa.int32())
    return pa.table({"input_ids": packed_ids, "seq_lengths": packed_lens})


def _compact_int32_list_columns(table: pa.Table) -> pa.Table:
    """Narrow ``list<int64>`` columns TRL widened back to ``list<int32>`` when values fit in int32."""
    arrays = []
    changed = False
    for name in table.column_names:
        col = table.column(name)
        if pa.types.is_list(col.type) and pa.types.is_int64(col.type.value_type):
            max_val = pc.max(col.combine_chunks().flatten()).as_py()
            if max_val is None or max_val <= _INT32_MAX:
                arrays.append(pc.cast(col, pa.list_(pa.int32())))
                changed = True
                continue
        arrays.append(col)
    return pa.Table.from_arrays(arrays, names=table.column_names) if changed else table


def _hf_encode_text_array(
    text_array: pa.Array,
    tokenizer: PreTrainedTokenizer,
    *,
    num_proc: int,
    max_length: int,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
) -> tuple[pa.Table | None, int]:
    """Thread-safe HF Rust ``encode_batch_fast`` bulk tokenization."""
    n = len(text_array)
    tasks = [(start, min(start + TOKENIZE_CHUNK_ROWS, n)) for start in range(0, n, TOKENIZE_CHUNK_ROWS)]
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    use_i64 = add_eos and eos_id > _INT32_MAX

    with _unpadded_backend_state(tokenizer) as backend:

        def _encode_chunk(bounds: tuple[int, int]) -> tuple[pa.Table | None, int]:
            start, end = bounds
            raw_texts = text_array.slice(start, end - start).to_pylist()
            valid_texts = [t for t in raw_texts if isinstance(t, str) and t]
            if not valid_texts:
                return None, 0
            encodings = backend.encode_batch_fast(valid_texts, add_special_tokens=False)
            rows: list[list[int]] = []
            max_id = eos_id if add_eos else 0
            for enc in encodings:
                ids = enc.ids
                if cap is not None and len(ids) > cap:
                    ids = ids[:cap]
                if add_eos:
                    ids.append(eos_id)
                if ids:
                    rows.append(ids)
                    row_max = max(ids)
                    if row_max > max_id:
                        max_id = row_max
            if not rows:
                return None, 0
            val_type = pa.int64() if (use_i64 or max_id > _INT32_MAX) else pa.int32()
            ids_arr = pa.array(rows, type=pa.list_(val_type))
            if include_attention_mask:
                mask_values = pa.array(np.ones(len(ids_arr.values), dtype=np.int8), type=pa.int8())
                mask_arr = pa.ListArray.from_arrays(ids_arr.offsets, mask_values)
                return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr}), len(rows)
            return pa.table({"input_ids": ids_arr}), len(rows)

        workers = max(1, min(num_proc, len(tasks)))
        if workers == 1:
            results = [_encode_chunk(task) for task in tasks]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_encode_chunk, tasks))

    tables = [tbl for tbl, count in results if count > 0 and tbl is not None]
    filtered_len = sum(count for _, count in results)
    if not tables:
        return None, 0
    return pa.concat_tables(tables, promote_options="permissive"), filtered_len


def _pack_hf_encodings_bfd(encodings: list[Any], *, eos_id: int, max_length: int) -> pa.Table:
    """Direct single-pass BFD packing from one ``PACK_BATCH_ROWS`` slice of HF Rust encodings."""
    raw_lens = np.fromiter((len(enc.ids) for enc in encodings), dtype=np.int64, count=len(encodings))
    plan = _plan_bfd_batch(0, len(encodings), raw_lens, max_length)
    max_id = eos_id
    packed_values: list[int] = []
    packed_seq_lens = np.empty(plan.num_docs, dtype=np.int32)
    for pos, idx in enumerate(plan.flat_ids):
        ids = encodings[idx].ids
        raw_len = len(ids)
        if raw_len < max_length:
            packed_values.extend(ids)
            packed_values.append(eos_id)
            packed_seq_lens[pos] = raw_len + 1
            if raw_len:
                row_max = max(ids)
                if row_max > max_id:
                    max_id = row_max
        else:
            chunk = ids[:max_length]
            packed_values.extend(chunk)
            packed_seq_lens[pos] = max_length
            if chunk:
                row_max = max(chunk)
                if row_max > max_id:
                    max_id = row_max
    use_i64 = max_id > _INT32_MAX
    np_dtype = np.int64 if use_i64 else np.int32
    pa_dtype = pa.int64() if use_i64 else pa.int32()
    row_offsets = np.cumsum([0, *plan.bins_len], dtype=np.int64)
    doc_offsets = np.cumsum([0, *plan.doc_counts], dtype=np.int64)
    ids_arr = _build_list_array(row_offsets, np.asarray(packed_values, dtype=np_dtype), pa_dtype)
    lens_arr = _build_list_array(doc_offsets, packed_seq_lens, pa.int32())
    return pa.table({"input_ids": ids_arr, "seq_lengths": lens_arr})


def _hf_encode_and_pack_text_array(
    text_array: pa.Array,
    tokenizer: PreTrainedTokenizer,
    *,
    num_proc: int,
    max_length: int,
    eos_id: int,
    strategy: str,
) -> pa.Table:
    """Thread-safe HF Rust ``encode_batch_fast`` + direct BFD (or TRL) packing over exact ``PACK_BATCH_ROWS`` batches."""
    n = len(text_array)
    tasks = [(start, min(start + PACK_BATCH_ROWS, n)) for start in range(0, n, PACK_BATCH_ROWS)]
    packer = TRL_PACKERS[strategy]

    with _unpadded_backend_state(tokenizer) as backend:

        def _encode_pack_batch(bounds: tuple[int, int]) -> pa.Table:
            start, end = bounds
            texts = text_array.slice(start, end - start).to_pylist()
            encodings = backend.encode_batch_fast(texts, add_special_tokens=False)
            if strategy == "bfd":
                return _pack_hf_encodings_bfd(encodings, eos_id=eos_id, max_length=max_length)
            rows: list[list[int]] = []
            max_id = eos_id
            for enc in encodings:
                ids = enc.ids
                ids.append(eos_id)
                rows.append(ids)
                row_max = max(ids)
                if row_max > max_id:
                    max_id = row_max
            val_type = pa.int64() if max_id > _INT32_MAX else pa.int32()
            batch_table = pa.table({"input_ids": pa.array(rows, type=pa.list_(val_type))})
            return _compact_int32_list_columns(packer(batch_table, max_length))

        workers = max(1, min(num_proc, len(tasks)))
        if workers == 1:
            tables = [_encode_pack_batch(task) for task in tasks]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                tables = list(pool.map(_encode_pack_batch, tasks))

    return pa.concat_tables(tables, promote_options="permissive")


def tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    include_attention_mask: bool = True,
    prefetched_gigatoken: Any | None = None,
) -> Dataset:
    """Fast bulk raw-text tokenization producing bit-identical token IDs to :func:`tokenize_dataset`."""
    require_gigatoken = type(tokenizer) is GigatokenTokenizerProxy
    base_tokenizer = _unwrap_tokenizer(tokenizer)
    original_len = len(dataset)
    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"tokenizing {split_name}"

    def _run() -> Dataset:
        if original_len == 0:
            cols = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
            if include_attention_mask:
                cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return Dataset(InMemoryTable(pa.table(cols)))

        text_arr = _resolve_text_array(dataset, config.text_field)
        tok_digest = _tokenizer_content_digest(base_tokenizer)
        allow_gt = require_gigatoken or bulk_gigatoken_enabled()
        valid_texts = _filter_non_empty_texts(text_arr) if allow_gt else None
        if valid_texts is not None and len(valid_texts) == 0:
            _raise_all_rows_dropped(split_name, original_len, config)
        sample_texts = _select_corpus_spot_check_texts(valid_texts) if valid_texts is not None else ()
        gt_tokenizer = _resolve_verified_gigatoken(
            tokenizer,
            require_gigatoken=require_gigatoken,
            allow_gigatoken=allow_gt,
            sample_texts=sample_texts,
            prefetched=prefetched_gigatoken,
            num_proc=num_proc,
        )
        if gt_tokenizer is not None:
            assert valid_texts is not None
            logger.info(
                "Bulk tokenizing '%s' with verified gigatoken backend (IDs verified against %s).",
                split_name,
                base_tokenizer.name_or_path,
            )
            raw_offsets, raw_values = _encode_arrow_with_gigatoken(valid_texts, gt_tokenizer, num_proc)
            ids_arr = _build_token_list_array(
                raw_offsets,
                raw_values,
                eos_id=base_tokenizer.eos_token_id,
                append_eos=config.append_eos,
                truncate=not config.pack_sequences,
                max_length=config.max_length,
                num_proc=num_proc,
            )
            filtered_len = len(ids_arr)
            if original_len > 0 and filtered_len == 0:
                _raise_all_rows_dropped(split_name, original_len, config)
            report_rejected_rows(
                original_len,
                filtered_len,
                f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
            )
            if include_attention_mask:
                mask_values = pa.array(np.ones(len(ids_arr.values), dtype=np.int8), type=pa.int8())
                mask_arr = type(ids_arr).from_arrays(ids_arr.offsets, mask_values)
                table = pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})
            else:
                table = pa.table({"input_ids": ids_arr})
            return _in_memory_dataset(
                table,
                _build_fingerprint_fields(
                    op="tokenize_text_fast",
                    encoder="gigatoken",
                    dataset=dataset,
                    base_tokenizer=base_tokenizer,
                    tok_digest=tok_digest,
                    config=config,
                    rows=len(ids_arr),
                    tokens=len(ids_arr.values),
                    include_attention_mask=include_attention_mask,
                ),
            )

        logger.info(
            "Bulk tokenizing '%s' with HF fast Rust backend (%s).",
            split_name,
            base_tokenizer.name_or_path,
        )
        combined, filtered_len = _hf_encode_text_array(
            text_arr,
            base_tokenizer,
            num_proc=num_proc,
            max_length=config.max_length,
            eos_id=base_tokenizer.eos_token_id,
            append_eos=config.append_eos,
            truncate=not config.pack_sequences,
            include_attention_mask=include_attention_mask,
        )
        if original_len > 0 and (filtered_len == 0 or combined is None):
            _raise_all_rows_dropped(split_name, original_len, config)
        report_rejected_rows(
            original_len, filtered_len, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
        )
        return _in_memory_dataset(
            combined,
            _build_fingerprint_fields(
                op="tokenize_text_fast",
                encoder="hf_fast",
                dataset=dataset,
                base_tokenizer=base_tokenizer,
                tok_digest=tok_digest,
                config=config,
                rows=combined.num_rows,
                include_attention_mask=include_attention_mask,
            ),
        )

    return run_load_rank_first(_run, operation_name)


def tokenize_and_pack_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    prefetched_gigatoken: Any | None = None,
) -> Dataset:
    """Fused raw-text tokenization + TRL-identical sequence packing over exact 1,000-row batches."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    resolved = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    require_gigatoken = type(resolved) is GigatokenTokenizerProxy
    base_tokenizer = _unwrap_tokenizer(resolved)
    original_len = len(dataset)
    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"tokenizing and packing {split_name}"

    def _run() -> Dataset:
        if original_len == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        text_arr = _resolve_text_array(dataset, config.text_field)
        tok_digest = _tokenizer_content_digest(base_tokenizer)
        allow_gt = require_gigatoken or bulk_gigatoken_enabled()
        sample_texts = _select_corpus_spot_check_texts(text_arr) if allow_gt else ()
        gt_tokenizer = _resolve_verified_gigatoken(
            resolved,
            require_gigatoken=require_gigatoken,
            allow_gigatoken=allow_gt,
            sample_texts=sample_texts,
            prefetched=prefetched_gigatoken,
            num_proc=num_proc,
        )
        if gt_tokenizer is not None:
            logger.info(
                "Bulk tokenizing and packing '%s' with verified gigatoken backend (IDs verified against %s).",
                split_name,
                base_tokenizer.name_or_path,
            )
            raw_offsets, raw_values = _encode_arrow_with_gigatoken(text_arr, gt_tokenizer, num_proc)
            report_rejected_rows(
                original_len,
                original_len,
                f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
            )
            if config.packing_strategy == "bfd":
                packed = _pack_bfd_truncate_direct(
                    raw_offsets,
                    raw_values,
                    eos_id=base_tokenizer.eos_token_id,
                    seq_length=config.max_length,
                    num_proc=num_proc,
                )
            else:
                ids_arr = _build_token_list_array(
                    raw_offsets,
                    raw_values,
                    eos_id=base_tokenizer.eos_token_id,
                    append_eos=True,
                    truncate=False,
                    max_length=config.max_length,
                    num_proc=num_proc,
                )
                packer = TRL_PACKERS[config.packing_strategy]
                slices = [(s, min(s + PACK_BATCH_ROWS, original_len)) for s in range(0, original_len, PACK_BATCH_ROWS)]

                def _pack_slice(bounds: tuple[int, int]) -> pa.Table:
                    s, e = bounds
                    return _compact_int32_list_columns(
                        packer(pa.table({"input_ids": ids_arr.slice(s, e - s)}), config.max_length)
                    )

                workers = max(1, min(num_proc, len(slices)))
                if workers == 1:
                    tables = [_pack_slice(bounds) for bounds in slices]
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                        tables = list(pool.map(_pack_slice, slices))
                packed = pa.concat_tables(tables, promote_options="permissive")
            return _in_memory_dataset(
                packed,
                _build_fingerprint_fields(
                    op="tokenize_and_pack_text_fast",
                    encoder="gigatoken",
                    dataset=dataset,
                    base_tokenizer=base_tokenizer,
                    tok_digest=tok_digest,
                    config=config,
                    rows=packed.num_rows,
                    packing_strategy=config.packing_strategy,
                ),
            )

        logger.info(
            "Bulk tokenizing and packing '%s' with HF fast Rust backend (%s).",
            split_name,
            base_tokenizer.name_or_path,
        )
        combined = _hf_encode_and_pack_text_array(
            text_arr,
            base_tokenizer,
            num_proc=num_proc,
            max_length=config.max_length,
            eos_id=base_tokenizer.eos_token_id,
            strategy=config.packing_strategy,
        )
        report_rejected_rows(
            original_len, original_len, f"tokenization of '{split_name}' (rows over max_length={config.max_length})"
        )
        return _in_memory_dataset(
            combined,
            _build_fingerprint_fields(
                op="tokenize_and_pack_text_fast",
                encoder="hf_fast",
                dataset=dataset,
                base_tokenizer=base_tokenizer,
                tok_digest=tok_digest,
                config=config,
                rows=combined.num_rows,
                packing_strategy=config.packing_strategy,
            ),
        )

    return run_load_rank_first(_run, operation_name)
