"""Bounded-memory bulk Arrow raw-text tokenization (HF fast Rust pool and opt-in verified ``gigatoken``) and BFD packing."""

import concurrent.futures
import hashlib
import json
import logging
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import tokenizers
import transformers
from datasets import Dataset, DatasetInfo, Features
from datasets.table import InMemoryTable, MemoryMappedTable
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.pipeline.coordinated_map import (
    PACK_BATCH_ROWS,
    TRL_PACKERS,
    ensure_cache_dir,
    resolve_map_num_proc,
    run_load_rank_first,
)
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed.bfd_packing import (
    INT32_MAX,
    build_list_array,
    compact_int32_list_columns,
    pack_bfd_truncate_direct,
    pack_hf_encodings_bfd,
)
from halo.data.preprocessed.gigatoken_bulk import (
    PreparedGigatoken,
    encode_arrow_with_gigatoken,
    gigatoken_version,
    resolve_verified_gigatoken,
    select_corpus_spot_check_texts,
    verify_gigatoken_probes,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.env import bulk_gigatoken_enabled
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_tokenizer_backend
from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort

logger = logging.getLogger(__name__)

TOKENIZE_CHUNK_ROWS = 500
# Minimum split size before cloning the HF backend to enable Rust-side truncation on overflow-truncating paths.
_HF_TRUNCATE_CLONE_MIN_ROWS = 4_000
# Bounded streaming window limits: keeps peak working memory bounded on multi-file / multi-GB corpora while letting a
# 100k-row (~440 MiB) sample execute in one in-memory window without an extra disk spill.
STREAM_WINDOW_TARGET_BYTES = 512 << 20
STREAM_WINDOW_MAX_ROWS = 100_000
_SOURCE_SLICE_ROWS = 25_000

_FAST_TOKENIZER_BASE_CLASSES = tuple(cls for cls in PreTrainedTokenizerFast.__mro__ if cls is not object)


@dataclass
class _WindowRowStats:
    original_rows: int = 0
    valid_rows: int = 0


def _unwrap_tokenizer(tokenizer: Any) -> Any:
    """Underlying HF tokenizer when ``tokenizer`` is a :class:`GigatokenTokenizerProxy`, else ``tokenizer`` itself."""
    return tokenizer._wrapped if type(tokenizer) is GigatokenTokenizerProxy else tokenizer


def _defines_unoverridden_method(cls: type, method_name: str) -> bool:
    """Whether ``method_name`` (if defined on ``cls``) comes from ``PreTrainedTokenizerFast``'s own MRO."""
    for base in cls.__mro__:
        if method_name in base.__dict__:
            return base in _FAST_TOKENIZER_BASE_CLASSES
    return True


def supports_fast_text_tokenization(tokenizer: Any) -> bool:
    """Whether ``tokenizer`` exposes an unoverridden fast backend eligible for bulk raw-text encoding."""
    base = _unwrap_tokenizer(tokenizer)
    if not getattr(base, "is_fast", False):
        return False
    backend = getattr(base, "backend_tokenizer", None)
    if backend is None or not hasattr(backend, "encode_batch_fast"):
        return False
    cls = type(base)
    return (
        _defines_unoverridden_method(cls, "__call__")
        and _defines_unoverridden_method(cls, "_encode_plus")
        and _defines_unoverridden_method(cls, "_batch_encode_plus")
    )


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


def supports_fused_text_pack(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> bool:
    """Whether a raw-text packed bake can fuse tokenization and TRL packing over exact ``PACK_BATCH_ROWS`` units."""
    if config.is_vlm or config.mode != "text" or not config.pack_sequences or config.train_on_completions_only:
        return False
    if not config.append_eos or config.packing_strategy not in TRL_PACKERS:
        return False
    if config.max_length <= 0 or config.max_length > INT32_MAX:
        return False
    resolved = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    if not supports_fast_text_dataset(dataset, resolved, config.text_field) or resolved.eos_token_id is None:
        return False
    return len(dataset) > 0


def _truncation_matches(truncation: dict[str, Any] | None, target_max_length: int | None) -> bool:
    if target_max_length is None:
        return truncation is None
    if truncation is None:
        return False
    return (
        truncation.get("max_length") == target_max_length
        and truncation.get("strategy") == "longest_first"
        and truncation.get("direction") == "right"
        and truncation.get("stride", 0) == 0
    )


def _acquire_hf_backend(tokenizer: PreTrainedTokenizer, *, truncate_max_length: int | None = None) -> Any:
    """Return a read-only or owned private HF ``tokenizers.Tokenizer`` without mutating ``tokenizer.backend_tokenizer``."""
    backend = tokenizer.backend_tokenizer
    want_special = bool(getattr(tokenizer, "split_special_tokens", False))
    has_encode_special = hasattr(backend, "encode_special_tokens")
    special_matches = (not has_encode_special) or (bool(backend.encode_special_tokens) == want_special)
    if backend.padding is None and _truncation_matches(backend.truncation, truncate_max_length) and special_matches:
        return backend
    cloned = tokenizers.Tokenizer.from_str(backend.to_str())
    cloned.no_padding()
    if truncate_max_length is None:
        cloned.no_truncation()
    else:
        cloned.enable_truncation(max_length=truncate_max_length, strategy="longest_first", direction="right", stride=0)
    if has_encode_special:
        cloned.encode_special_tokens = want_special
    return cloned


def tokenizer_content_digest(tokenizer: PreTrainedTokenizer, unpadded_backend: Any | None = None) -> str:
    """Canonical 16-byte BLAKE2b digest of the unpadded, untruncated backend tokenizer JSON."""
    backend = unpadded_backend if unpadded_backend is not None else _acquire_hf_backend(tokenizer)
    return hashlib.blake2b(backend.to_str().encode(), digest_size=16).hexdigest()


def _build_fingerprint_fields(
    *,
    op: str,
    encoder: str,
    source_fp: str,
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
        "v": 4,
        "encoder": encoder,
        "tokenizers_version": tokenizers.__version__,
        "transformers_version": transformers.__version__,
        "split_special_tokens": bool(getattr(base_tokenizer, "split_special_tokens", False)),
        "source_fp": source_fp,
        "tok_digest": tok_digest,
        "text_field": config.text_field,
        "max_length": config.max_length,
        "append_eos": config.append_eos,
        "pack_sequences": config.pack_sequences,
        "eos_id": base_tokenizer.eos_token_id,
        "rows": rows,
    }
    if encoder == "gigatoken":
        fields["gigatoken_version"] = gigatoken_version()
    if tokens is not None:
        fields["tokens"] = tokens
    if include_attention_mask is not None:
        fields["include_attention_mask"] = include_attention_mask
    if packing_strategy is not None:
        fields["packing_strategy"] = packing_strategy
    return fields


def _fingerprint_digest(fingerprint_fields: dict[str, Any]) -> str:
    payload = json.dumps(fingerprint_fields, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _in_memory_dataset(table: pa.Table, fingerprint_fields: dict[str, Any]) -> Dataset:
    """Wrap ``table`` as an in-memory ``Dataset`` with a deterministic structural fingerprint."""
    return Dataset(
        InMemoryTable(table),
        info=DatasetInfo(features=Features.from_arrow_schema(table.schema)),
        fingerprint=_fingerprint_digest(fingerprint_fields),
    )


class _StreamingTableSink:
    """Keep single-window results in memory; spill multi-window outputs to a memory-mapped Arrow IPC file."""

    def __init__(self, split_name: str) -> None:
        self._split_name = split_name
        self._first_table: pa.Table | None = None
        self._ipc_path: str | None = None
        self._file_sink: pa.OSFile | None = None
        self._writer: pa.ipc.RecordBatchStreamWriter | None = None
        self._schema: pa.Schema | None = None
        self.num_rows = 0
        self.num_tokens = 0

    def write(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        self.num_rows += table.num_rows
        if "input_ids" in table.column_names:
            self.num_tokens += sum(len(chunk.values) for chunk in table.column("input_ids").chunks)

        if self._writer is None and self._first_table is None:
            self._first_table = table
            return

        if self._writer is None:
            first = self._first_table
            self._first_table = None
            if first is not None:
                self._open_ipc_stream(self._promote_schema(first.schema, table.schema))
                self._write_casted(first)
        self._write_casted(table)

    def _promote_schema(self, left: pa.Schema, right: pa.Schema) -> pa.Schema:
        if left == right:
            return left
        return pa.unify_schemas([left, right], promote_options="permissive")

    def _open_ipc_stream(self, schema: pa.Schema) -> None:
        cache_dir = ensure_cache_dir()
        self._ipc_path = os.path.join(cache_dir, f"halo-text-stream-{self._split_name}-{uuid.uuid4().hex}.arrow")
        self._schema = schema
        self._file_sink = pa.OSFile(self._ipc_path, "wb")
        self._writer = pa.ipc.new_stream(self._file_sink, schema)

    def _write_casted(self, table: pa.Table) -> None:
        if self._writer is None or self._schema is None:
            return
        if table.schema != self._schema:
            table = table.cast(self._schema)
        self._writer.write_table(table)

    def finalize(self, fingerprint_fields: dict[str, Any]) -> Dataset:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._file_sink is not None:
            self._file_sink.close()
            self._file_sink = None
        if self._ipc_path is not None:
            mm_table = MemoryMappedTable.from_file(self._ipc_path)
            return Dataset(
                mm_table,
                info=DatasetInfo(features=Features.from_arrow_schema(mm_table.schema)),
                fingerprint=_fingerprint_digest(fingerprint_fields),
            )
        if self._first_table is None:
            raise ValueError(f"No rows were written for '{self._split_name}'.")
        return _in_memory_dataset(self._first_table, fingerprint_fields)

    def abort(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._file_sink is not None:
            self._file_sink.close()
            self._file_sink = None
        if self._ipc_path is not None and os.path.exists(self._ipc_path):
            os.remove(self._ipc_path)


def _raise_all_rows_dropped(split_name: str, original_len: int, config: PreprocessingConfig) -> None:
    raise ValueError(
        f"Every example in the '{split_name}' split was dropped during tokenization "
        f"({original_len} → 0). The usual cause is an empty or missing text column "
        f"(check text_field={config.text_field!r}), not max_length={config.max_length}. "
        f"Inspect one raw example against the config."
    )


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


def _concat_string_arrays(arrays: list[pa.Array]) -> pa.Array:
    """Combine Arrow string chunks into one contiguous array, widening to ``large_string`` before 32-bit overflow."""
    if len(arrays) == 1:
        return arrays[0]
    total_bytes = sum(arr.nbytes for arr in arrays)
    needs_large = total_bytes >= INT32_MAX or any(pa.types.is_large_string(arr.type) for arr in arrays)
    if needs_large:
        arrays = [pc.cast(arr, pa.large_string()) if pa.types.is_string(arr.type) else arr for arr in arrays]
    return pa.concat_arrays(arrays)


def _iter_dataset_text_arrays(dataset: Dataset, text_field: str) -> Iterator[pa.Array]:
    """Yield bounded Arrow string arrays from ``dataset`` in row order without calling ``combine_chunks`` whole-split."""
    chunked = dataset.data.column(text_field)
    if dataset._indices is None:
        if chunked.num_chunks == 1:
            yield chunked.chunk(0)
            return
        for chunk in chunked.chunks:
            if len(chunk) > 0:
                yield chunk
        return

    indices_col = dataset._indices.column(0)
    total = len(indices_col)
    base_col = chunked.chunk(0) if chunked.num_chunks == 1 else chunked
    for start in range(0, total, _SOURCE_SLICE_ROWS):
        idx_slice = indices_col.slice(start, min(_SOURCE_SLICE_ROWS, total - start)).combine_chunks()
        if pa.types.is_string(base_col.type):
            taken_bytes = pc.sum(pc.take(pc.binary_length(base_col), idx_slice)).as_py() or 0
            if taken_bytes >= INT32_MAX:
                taken = pc.take(pc.cast(base_col, pa.large_string()), idx_slice)
            else:
                taken = pc.take(base_col, idx_slice)
        else:
            taken = pc.take(base_col, idx_slice)
        if isinstance(taken, pa.ChunkedArray):
            taken = _concat_string_arrays(list(taken.chunks))
        yield taken


def iter_parquet_files_text_arrays(parquet_files: list[str], text_field: str) -> Iterator[pa.Array]:
    """Stream one text column row-group by row-group across one or more local Parquet files in order."""
    for path in parquet_files:
        pf = pq.ParquetFile(path, memory_map=True)
        for rg_idx in range(pf.metadata.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=[text_field])
            col = tbl.column(text_field)
            for chunk in col.chunks:
                if len(chunk) > 0:
                    yield chunk


def _iter_bounded_text_windows(
    source_arrays: Iterator[pa.Array],
    stats: _WindowRowStats,
    *,
    align_rows: int | None,
    max_window_bytes: int = STREAM_WINDOW_TARGET_BYTES,
    max_window_rows: int = STREAM_WINDOW_MAX_ROWS,
) -> Iterator[pa.Array]:
    """Accumulate non-empty Arrow string arrays into bounded RAM windows, aligned to ``align_rows`` across chunks."""
    pending: list[pa.Array] = []
    pending_rows = 0
    pending_bytes = 0

    for raw_arr in source_arrays:
        stats.original_rows += len(raw_arr)
        filtered = _filter_non_empty_texts(raw_arr)
        valid_n = len(filtered)
        if valid_n == 0:
            continue
        stats.valid_rows += valid_n

        # Fast zero-copy pass-through when a single contiguous source array already fills one clean window.
        if (
            not pending
            and valid_n <= max_window_rows
            and filtered.nbytes <= max_window_bytes
            and (align_rows is None or valid_n % align_rows == 0)
        ):
            # Hold in pending so small chunks coalesce into one window rather than emitting tiny windows.
            pending.append(filtered)
            pending_rows = valid_n
            pending_bytes = filtered.nbytes
        else:
            pending.append(filtered)
            pending_rows += valid_n
            pending_bytes += filtered.nbytes

        while pending_rows >= max_window_rows or pending_bytes >= max_window_bytes:
            combined = _concat_string_arrays(pending)
            target_rows = min(pending_rows, max_window_rows)
            if pending_bytes > max_window_bytes:
                avg_bytes = max(1, pending_bytes // pending_rows)
                byte_rows = max(align_rows or 1, max_window_bytes // avg_bytes)
                target_rows = min(target_rows, byte_rows)
            if align_rows is not None:
                emit_rows = (target_rows // align_rows) * align_rows
                if emit_rows == 0:
                    # Need more rows to reach one align_rows batch (unless single docs exceed max_window_bytes).
                    pending = [combined]
                    break
            else:
                emit_rows = max(1, target_rows)
            yield combined.slice(0, emit_rows)
            rem = len(combined) - emit_rows
            if rem > 0:
                tail = combined.slice(emit_rows, rem)
                pending = [tail]
                pending_rows = rem
                pending_bytes = tail.nbytes
            else:
                pending = []
                pending_rows = 0
                pending_bytes = 0

    if pending:
        yield _concat_string_arrays(pending)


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

    use_i64 = raw_values.dtype == np.int64 or (add_eos and eos_id > INT32_MAX)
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
        raw_list = build_list_array(raw_offsets, raw_values, pa_dtype)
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
            arr = build_list_array(raw_offsets, raw_values, pa_dtype)
            return pc.filter(arr, pa.array(non_empty))
        return build_list_array(raw_offsets, raw_values, pa_dtype)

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

    return build_list_array(new_offsets, out_values, pa_dtype)


def _hf_encode_window(
    text_array: pa.Array,
    hf_backend: Any,
    *,
    num_proc: int,
    max_length: int,
    eos_id: int | None,
    append_eos: bool,
    truncate: bool,
    include_attention_mask: bool,
    use_int64: bool,
) -> pa.Table | None:
    """Encode one non-empty Arrow string window through an owned/read-only HF fast Rust backend."""
    n = len(text_array)
    if n == 0:
        return None
    tasks = [(start, min(start + TOKENIZE_CHUNK_ROWS, n)) for start in range(0, n, TOKENIZE_CHUNK_ROWS)]
    add_eos = append_eos and eos_id is not None
    cap = (max_length - 1 if add_eos else max_length) if truncate else None
    force_i64 = use_int64 or (add_eos and eos_id > INT32_MAX)

    def _encode_chunk(bounds: tuple[int, int]) -> pa.Table | None:
        start, end = bounds
        texts = text_array.slice(start, end - start).to_pylist()
        if cap == 0:
            if not add_eos:
                return None
            rows = [[eos_id] for _ in texts]
        else:
            encodings = hf_backend.encode_batch_fast(texts, add_special_tokens=False)
            rows = []
            for enc in encodings:
                ids = enc.ids
                if cap is not None and len(ids) > cap:
                    ids = ids[:cap]
                if add_eos:
                    ids.append(eos_id)
                if ids:
                    rows.append(ids)
        if not rows:
            return None
        if force_i64:
            ids_arr = pa.array(rows, type=pa.list_(pa.int64()))
        else:
            try:
                ids_arr = pa.array(rows, type=pa.list_(pa.int32()))
            except pa.ArrowInvalid:
                ids_arr = pa.array(rows, type=pa.list_(pa.int64()))
        if include_attention_mask:
            mask_values = pa.array(np.ones(len(ids_arr.values), dtype=np.int8), type=pa.int8())
            mask_arr = pa.ListArray.from_arrays(ids_arr.offsets, mask_values)
            return pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})
        return pa.table({"input_ids": ids_arr})

    workers = max(1, min(num_proc, len(tasks)))
    if workers == 1:
        results = [_encode_chunk(task) for task in tasks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_encode_chunk, tasks))

    tables = [tbl for tbl in results if tbl is not None and tbl.num_rows > 0]
    return pa.concat_tables(tables, promote_options="permissive") if tables else None


def _hf_encode_and_pack_window(
    text_array: pa.Array,
    hf_backend: Any,
    *,
    num_proc: int,
    max_length: int,
    eos_id: int,
    strategy: str,
    use_int64: bool,
) -> pa.Table:
    """Fine-grained HF Rust ``encode_batch_fast`` + single-pass BFD (or TRL) packing over exact 1,000-row units."""
    n = len(text_array)
    packer = TRL_PACKERS[strategy]
    batches = [(start, min(start + PACK_BATCH_ROWS, n)) for start in range(0, n, PACK_BATCH_ROWS)]

    def _pack_encodings(encodings: list[Any]) -> pa.Table:
        if strategy == "bfd":
            return pack_hf_encodings_bfd(encodings, eos_id=eos_id, max_length=max_length, use_int64=use_int64)
        rows: list[list[int]] = []
        for enc in encodings:
            ids = enc.ids
            ids.append(eos_id)
            rows.append(ids)
        if use_int64 or eos_id > INT32_MAX:
            ids_arr = pa.array(rows, type=pa.list_(pa.int64()))
        else:
            try:
                ids_arr = pa.array(rows, type=pa.list_(pa.int32()))
            except pa.ArrowInvalid:
                ids_arr = pa.array(rows, type=pa.list_(pa.int64()))
        return compact_int32_list_columns(packer(pa.table({"input_ids": ids_arr}), max_length))

    def _encode_and_pack_batch(bounds: tuple[int, int]) -> pa.Table:
        s, e = bounds
        texts = text_array.slice(s, e - s).to_pylist()
        encodings = hf_backend.encode_batch_fast(texts, add_special_tokens=False)
        return _pack_encodings(encodings)

    workers = max(1, min(num_proc, len(batches)))
    if workers == 1:
        tables = [_encode_and_pack_batch(bounds) for bounds in batches]
        return pa.concat_tables(tables, promote_options="permissive")

    # Encode and pack each exact 1,000-row batch immediately per worker so Rust Encoding objects are freed right away
    # instead of holding an entire window of Encoding buffers in memory before packing.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        tables = list(pool.map(_encode_and_pack_batch, batches))

    return pa.concat_tables(tables, promote_options="permissive")


def _pack_gigatoken_window(
    raw_offsets: np.ndarray,
    raw_values: np.ndarray,
    *,
    eos_id: int,
    max_length: int,
    strategy: str,
    num_proc: int,
) -> pa.Table:
    if strategy == "bfd":
        return pack_bfd_truncate_direct(
            raw_offsets,
            raw_values,
            eos_id=eos_id,
            seq_length=max_length,
            num_proc=num_proc,
        )
    ids_arr = _build_token_list_array(
        raw_offsets,
        raw_values,
        eos_id=eos_id,
        append_eos=True,
        truncate=False,
        max_length=max_length,
        num_proc=num_proc,
    )
    packer = TRL_PACKERS[strategy]
    n = len(ids_arr)
    slices = [(s, min(s + PACK_BATCH_ROWS, n)) for s in range(0, n, PACK_BATCH_ROWS)]

    def _pack_slice(bounds: tuple[int, int]) -> pa.Table:
        s, e = bounds
        return compact_int32_list_columns(packer(pa.table({"input_ids": ids_arr.slice(s, e - s)}), max_length))

    workers = max(1, min(num_proc, len(slices)))
    if workers == 1:
        tables = [_pack_slice(bounds) for bounds in slices]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            tables = list(pool.map(_pack_slice, slices))
    return pa.concat_tables(tables, promote_options="permissive")


def _encode_gigatoken_window(
    window_arr: pa.Array,
    *,
    gt_tokenizer: Any,
    unpadded_backend: Any,
    base_tokenizer: PreTrainedTokenizer,
    require_gigatoken: bool,
    num_proc: int,
    spot_check: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode one text window with gigatoken, overlapping window-0 corpus parity spot-checks."""
    spot_future = None
    spot_pool = None
    if spot_check:
        spot_texts = select_corpus_spot_check_texts(window_arr)
        if spot_texts:
            spot_pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            spot_future = spot_pool.submit(
                verify_gigatoken_probes, unpadded_backend, gt_tokenizer, spot_texts, num_proc=1
            )
    try:
        raw_offsets, raw_values = encode_arrow_with_gigatoken(window_arr, gt_tokenizer, num_proc)
        if spot_future is not None and not spot_future.result():
            flag = "tokenizer_backend='gigatoken'" if require_gigatoken else "HALO_BULK_GIGATOKEN=1"
            raise ValueError(f"{flag} diverged from {base_tokenizer.name_or_path} on corpus spot-check rows.")
        return raw_offsets, raw_values
    finally:
        if spot_pool is not None:
            spot_pool.shutdown(wait=True)


def tokenize_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    include_attention_mask: bool = True,
    prefetched_gigatoken: PreparedGigatoken | None = None,
    stream_window_bytes: int = STREAM_WINDOW_TARGET_BYTES,
    stream_window_rows: int = STREAM_WINDOW_MAX_ROWS,
) -> Dataset:
    """Bounded-memory bulk raw-text tokenization producing bit-identical token IDs and schema to ``tokenize_dataset``."""
    require_gigatoken = type(tokenizer) is GigatokenTokenizerProxy
    base_tokenizer = _unwrap_tokenizer(tokenizer)
    original_len = len(dataset)
    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"tokenizing {split_name}"

    def _run() -> Dataset:
        if original_len == 0:
            cols: dict[str, pa.Array] = {"input_ids": pa.array([], type=pa.list_(pa.int32()))}
            if include_attention_mask:
                cols["attention_mask"] = pa.array([], type=pa.list_(pa.int8()))
            return Dataset(InMemoryTable(pa.table(cols)))

        unpadded_backend = _acquire_hf_backend(base_tokenizer)
        tok_digest = tokenizer_content_digest(base_tokenizer, unpadded_backend)
        allow_gt = require_gigatoken or bulk_gigatoken_enabled()
        use_int64 = base_tokenizer.backend_tokenizer.get_vocab_size() > INT32_MAX

        stats = _WindowRowStats()
        windows = _iter_bounded_text_windows(
            _iter_dataset_text_arrays(dataset, config.text_field),
            stats,
            align_rows=None,
            max_window_bytes=stream_window_bytes,
            max_window_rows=stream_window_rows,
        )

        first_window = next(windows, None)
        if first_window is None:
            _raise_all_rows_dropped(split_name, original_len, config)

        gt_tokenizer = resolve_verified_gigatoken(
            base_tokenizer,
            unpadded_backend,
            tok_digest,
            require_gigatoken=require_gigatoken,
            allow_gigatoken=allow_gt,
            prefetched=prefetched_gigatoken,
            num_proc=num_proc,
        )

        add_eos = config.append_eos and base_tokenizer.eos_token_id is not None
        truncate = not config.pack_sequences
        cap = (config.max_length - 1 if add_eos else config.max_length) if truncate else None
        hf_encode_backend = unpadded_backend
        if gt_tokenizer is None and cap is not None and cap > 0 and original_len >= _HF_TRUNCATE_CLONE_MIN_ROWS:
            hf_encode_backend = _acquire_hf_backend(base_tokenizer, truncate_max_length=cap)

        sink = _StreamingTableSink(split_name)
        encoder_name = "gigatoken" if gt_tokenizer is not None else "hf_fast"
        if gt_tokenizer is not None:
            logger.info(
                "Bulk tokenizing '%s' with verified gigatoken backend (IDs verified against %s).",
                split_name,
                base_tokenizer.name_or_path,
            )
        else:
            logger.info(
                "Bulk tokenizing '%s' with HF fast Rust backend (%s).", split_name, base_tokenizer.name_or_path
            )

        try:
            for win_idx, window_arr in enumerate(_chain_first(first_window, windows)):
                if gt_tokenizer is not None:
                    raw_offsets, raw_values = _encode_gigatoken_window(
                        window_arr,
                        gt_tokenizer=gt_tokenizer,
                        unpadded_backend=unpadded_backend,
                        base_tokenizer=base_tokenizer,
                        require_gigatoken=require_gigatoken,
                        num_proc=num_proc,
                        spot_check=(win_idx == 0),
                    )
                    ids_arr = _build_token_list_array(
                        raw_offsets,
                        raw_values,
                        eos_id=base_tokenizer.eos_token_id,
                        append_eos=config.append_eos,
                        truncate=truncate,
                        max_length=config.max_length,
                        num_proc=num_proc,
                    )
                    if len(ids_arr) == 0:
                        continue
                    if include_attention_mask:
                        mask_values = pa.array(np.ones(len(ids_arr.values), dtype=np.int8), type=pa.int8())
                        mask_arr = type(ids_arr).from_arrays(ids_arr.offsets, mask_values)
                        tbl = pa.table({"input_ids": ids_arr, "attention_mask": mask_arr})
                    else:
                        tbl = pa.table({"input_ids": ids_arr})
                    sink.write(tbl)
                else:
                    tbl = _hf_encode_window(
                        window_arr,
                        hf_encode_backend,
                        num_proc=num_proc,
                        max_length=config.max_length,
                        eos_id=base_tokenizer.eos_token_id,
                        append_eos=config.append_eos,
                        truncate=truncate,
                        include_attention_mask=include_attention_mask,
                        use_int64=use_int64,
                    )
                    if tbl is not None:
                        sink.write(tbl)
        except BaseException:
            sink.abort()
            raise

        if original_len > 0 and sink.num_rows == 0:
            sink.abort()
            _raise_all_rows_dropped(split_name, original_len, config)

        report_rejected_rows(
            original_len,
            sink.num_rows,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        return sink.finalize(
            _build_fingerprint_fields(
                op="tokenize_text_fast",
                encoder=encoder_name,
                source_fp=dataset._fingerprint,
                base_tokenizer=base_tokenizer,
                tok_digest=tok_digest,
                config=config,
                rows=sink.num_rows,
                tokens=sink.num_tokens,
                include_attention_mask=include_attention_mask,
            )
        )

    return run_load_rank_first(_run, operation_name)


def _chain_first(first: pa.Array, rest: Iterator[pa.Array]) -> Iterator[pa.Array]:
    yield first
    yield from rest


def _tokenize_and_pack_source(
    source_arrays: Iterator[pa.Array],
    *,
    source_fp: str,
    estimated_rows: int,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str,
    prefetched_gigatoken: PreparedGigatoken | None = None,
    stream_window_bytes: int = STREAM_WINDOW_TARGET_BYTES,
    stream_window_rows: int = STREAM_WINDOW_MAX_ROWS,
) -> Dataset:
    """Core bounded-memory fused tokenize + pack driver shared by Arrow Datasets and direct multi-file Parquet streams."""
    reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
    resolved = resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
    require_gigatoken = type(resolved) is GigatokenTokenizerProxy
    base_tokenizer = _unwrap_tokenizer(resolved)
    num_proc = resolve_map_num_proc(config.num_proc)
    operation_name = f"tokenizing and packing {split_name}"

    def _run() -> Dataset:
        if estimated_rows == 0:
            raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")

        unpadded_backend = _acquire_hf_backend(base_tokenizer)
        tok_digest = tokenizer_content_digest(base_tokenizer, unpadded_backend)
        allow_gt = require_gigatoken or bulk_gigatoken_enabled()
        use_int64 = base_tokenizer.backend_tokenizer.get_vocab_size() > INT32_MAX

        stats = _WindowRowStats()
        windows = _iter_bounded_text_windows(
            source_arrays,
            stats,
            align_rows=PACK_BATCH_ROWS,
            max_window_bytes=stream_window_bytes,
            max_window_rows=stream_window_rows,
        )

        first_window = next(windows, None)
        if first_window is None:
            _raise_all_rows_dropped(split_name, max(estimated_rows, stats.original_rows), config)

        gt_tokenizer = resolve_verified_gigatoken(
            base_tokenizer,
            unpadded_backend,
            tok_digest,
            require_gigatoken=require_gigatoken,
            allow_gigatoken=allow_gt,
            prefetched=prefetched_gigatoken,
            num_proc=num_proc,
        )

        hf_encode_backend = unpadded_backend
        if gt_tokenizer is None and config.packing_strategy == "bfd" and estimated_rows >= _HF_TRUNCATE_CLONE_MIN_ROWS:
            hf_encode_backend = _acquire_hf_backend(base_tokenizer, truncate_max_length=config.max_length)

        sink = _StreamingTableSink(split_name)
        encoder_name = "gigatoken" if gt_tokenizer is not None else "hf_fast"
        if gt_tokenizer is not None:
            logger.info(
                "Bulk tokenizing and packing '%s' with verified gigatoken backend (IDs verified against %s).",
                split_name,
                base_tokenizer.name_or_path,
            )
        else:
            logger.info(
                "Bulk tokenizing and packing '%s' with HF fast Rust backend (%s).",
                split_name,
                base_tokenizer.name_or_path,
            )

        try:
            for win_idx, window_arr in enumerate(_chain_first(first_window, windows)):
                if gt_tokenizer is not None:
                    raw_offsets, raw_values = _encode_gigatoken_window(
                        window_arr,
                        gt_tokenizer=gt_tokenizer,
                        unpadded_backend=unpadded_backend,
                        base_tokenizer=base_tokenizer,
                        require_gigatoken=require_gigatoken,
                        num_proc=num_proc,
                        spot_check=(win_idx == 0),
                    )
                    packed = _pack_gigatoken_window(
                        raw_offsets,
                        raw_values,
                        eos_id=base_tokenizer.eos_token_id,
                        max_length=config.max_length,
                        strategy=config.packing_strategy,
                        num_proc=num_proc,
                    )
                    sink.write(packed)
                else:
                    packed = _hf_encode_and_pack_window(
                        window_arr,
                        hf_encode_backend,
                        num_proc=num_proc,
                        max_length=config.max_length,
                        eos_id=base_tokenizer.eos_token_id,
                        strategy=config.packing_strategy,
                        use_int64=use_int64,
                    )
                    sink.write(packed)
        except BaseException:
            sink.abort()
            raise

        report_rejected_rows(
            stats.original_rows,
            stats.valid_rows,
            f"tokenization of '{split_name}' (rows over max_length={config.max_length})",
        )
        return sink.finalize(
            _build_fingerprint_fields(
                op="tokenize_and_pack_text_fast",
                encoder=encoder_name,
                source_fp=source_fp,
                base_tokenizer=base_tokenizer,
                tok_digest=tok_digest,
                config=config,
                rows=sink.num_rows,
                tokens=sink.num_tokens,
                packing_strategy=config.packing_strategy,
            )
        )

    return run_load_rank_first(_run, operation_name)


def tokenize_and_pack_text_fast(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    prefetched_gigatoken: PreparedGigatoken | None = None,
    stream_window_bytes: int = STREAM_WINDOW_TARGET_BYTES,
    stream_window_rows: int = STREAM_WINDOW_MAX_ROWS,
) -> Dataset:
    """Fused raw-text tokenization and TRL-identical sequence packing over exact 1,000-valid-doc batches."""
    return _tokenize_and_pack_source(
        _iter_dataset_text_arrays(dataset, config.text_field),
        source_fp=dataset._fingerprint,
        estimated_rows=len(dataset),
        tokenizer=tokenizer,
        config=config,
        split_name=split_name,
        prefetched_gigatoken=prefetched_gigatoken,
        stream_window_bytes=stream_window_bytes,
        stream_window_rows=stream_window_rows,
    )


def tokenize_and_pack_parquet_files_fast(
    parquet_files: list[str],
    tokenizer: PreTrainedTokenizer,
    config: PreprocessingConfig,
    split_name: str = "train",
    *,
    prefetched_gigatoken: PreparedGigatoken | None = None,
    stream_window_bytes: int = STREAM_WINDOW_TARGET_BYTES,
    stream_window_rows: int = STREAM_WINDOW_MAX_ROWS,
) -> Dataset:
    """Stream one or more local Parquet files row-group by row-group straight into a packed dataset with bounded RAM."""
    file_meta = []
    total_rows = 0
    for path in parquet_files:
        st = os.stat(path)
        pf = pq.ParquetFile(path, memory_map=True)
        if config.text_field not in pf.schema_arrow.names:
            raise ValueError(
                f"Parquet file {path} has no column {config.text_field!r} (available: {pf.schema_arrow.names})."
            )
        col_type = pf.schema_arrow.field(config.text_field).type
        if not (pa.types.is_string(col_type) or pa.types.is_large_string(col_type)):
            raise ValueError(f"Column {config.text_field!r} in {path} is {col_type}, not string/large_string.")
        total_rows += pf.metadata.num_rows
        file_meta.append({"path": str(Path(path).resolve()), "size": st.st_size, "mtime_ns": st.st_mtime_ns})
    source_fp = hashlib.sha256(json.dumps(file_meta, sort_keys=True).encode()).hexdigest()[:16]
    return _tokenize_and_pack_source(
        iter_parquet_files_text_arrays(parquet_files, config.text_field),
        source_fp=source_fp,
        estimated_rows=total_rows,
        tokenizer=tokenizer,
        config=config,
        split_name=split_name,
        prefetched_gigatoken=prefetched_gigatoken,
        stream_window_bytes=stream_window_bytes,
        stream_window_rows=stream_window_rows,
    )
