"""Single-pass Best-Fit Decreasing sequence packing matching TRL ``_pack_bfd(..., on_seq_length_overflow='truncate')``."""

import bisect
import concurrent.futures
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from halo.data.pipeline.coordinated_map import PACK_BATCH_ROWS

INT32_MAX = (1 << 31) - 1


@dataclass(frozen=True)
class BfdBatchPlan:
    """Bin-assignment plan for one ``PACK_BATCH_ROWS`` document slice."""

    start: int
    end: int
    flat_ids: list[int]
    bins_len: list[int]
    doc_counts: list[int]
    total_tokens: int
    num_bins: int
    num_docs: int
    needs_truncate: bool


def build_list_array(offsets_i64: np.ndarray, values: np.ndarray, value_pa_type: pa.DataType) -> pa.Array:
    """Wrap contiguous offsets and values into a ``ListArray`` or ``LargeListArray`` when offsets exceed 32-bit."""
    total = int(offsets_i64[-1]) if len(offsets_i64) else 0
    val_arr = pa.array(values, type=value_pa_type)
    if total <= INT32_MAX:
        return pa.ListArray.from_arrays(pa.array(offsets_i64.astype(np.int32), type=pa.int32()), val_arr)
    return pa.LargeListArray.from_arrays(pa.array(offsets_i64, type=pa.int64()), val_arr)


def compact_int32_list_columns(table: pa.Table) -> pa.Table:
    """Narrow ``list<int64>`` columns TRL widened back to ``list<int32>`` when values fit in int32."""
    arrays = []
    changed = False
    for name in table.column_names:
        col = table.column(name)
        if pa.types.is_list(col.type) and pa.types.is_int64(col.type.value_type):
            flat = col.combine_chunks().flatten()
            max_val = pc.max(flat).as_py()
            min_val = pc.min(flat).as_py()
            if (max_val is None or max_val <= INT32_MAX) and (min_val is None or min_val >= -INT32_MAX - 1):
                arrays.append(pc.cast(col, pa.list_(pa.int32())))
                changed = True
                continue
        arrays.append(col)
    return pa.Table.from_arrays(arrays, names=table.column_names) if changed else table


def plan_bfd_batch(start: int, end: int, raw_lengths: np.ndarray, seq_length: int) -> BfdBatchPlan:
    """Compute the exact Best-Fit Decreasing bin plan matching TRL ``_pack_bfd`` with ``truncate`` overflow."""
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
    return BfdBatchPlan(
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


def pack_bfd_truncate_direct(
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
    slices = [(s, min(s + PACK_BATCH_ROWS, n)) for s in range(0, n, PACK_BATCH_ROWS)]

    use_i64 = raw_values.dtype == np.int64 or eos_id > INT32_MAX
    np_dtype = np.int64 if use_i64 else np.int32
    pa_dtype = pa.int64() if use_i64 else pa.int32()
    if raw_values.dtype != np_dtype:
        raw_values = raw_values.astype(np_dtype, copy=False)

    workers = max(1, min(num_proc, len(slices)))

    def _plan_slice(bounds: tuple[int, int]) -> BfdBatchPlan:
        s, e = bounds
        return plan_bfd_batch(s, e, raw_lens[s:e], seq_length)

    if workers == 1:
        plans = [_plan_slice(bounds) for bounds in slices]
        pool_ctx = None
    else:
        pool_ctx = concurrent.futures.ThreadPoolExecutor(max_workers=workers)
        plans = list(pool_ctx.map(_plan_slice, slices))

    try:
        total_tokens = sum(p.total_tokens for p in plans)
        total_bins = sum(p.num_bins for p in plans)
        total_docs = sum(p.num_docs for p in plans)

        out_values = np.empty(total_tokens, dtype=np_dtype)
        out_seq_lens = np.empty(total_docs, dtype=np.int32)

        all_bin_lens = np.empty(total_bins + 1, dtype=np.int64)
        all_bin_lens[0] = 0
        all_doc_counts = np.empty(total_bins + 1, dtype=np.int64)
        all_doc_counts[0] = 0

        work_items: list[tuple[BfdBatchPlan, int, int, int, int]] = []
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
        raw_list = build_list_array(raw_offsets, raw_values, pa_dtype)

        def _gather_batch(item: tuple[BfdBatchPlan, int, int, int, int]) -> None:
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

            # Every doc shorter than seq_length keeps its appended EOS; at/over seq_length docs had EOS sliced off.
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

        if pool_ctx is None:
            for item in work_items:
                _gather_batch(item)
        else:
            list(pool_ctx.map(_gather_batch, work_items))
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    packed_ids = build_list_array(row_offsets_i64, out_values, pa_dtype)
    packed_lens = build_list_array(doc_offsets_i64, out_seq_lens, pa.int32())
    return pa.table({"input_ids": packed_ids, "seq_lengths": packed_lens})


def _fill_hf_packed_buffer(
    encodings: list[Any],
    plan: BfdBatchPlan,
    *,
    eos_id: int,
    max_length: int,
    np_dtype: type[np.int32] | type[np.int64],
) -> tuple[np.ndarray, np.ndarray]:
    """Copy packed token IDs directly from HF ``Encoding`` objects into contiguous NumPy arrays, reading ``ids`` once."""
    out_values = np.empty(plan.total_tokens, dtype=np_dtype)
    out_seq_lens = np.empty(plan.num_docs, dtype=np.int32)
    cursor = 0
    for pos, idx in enumerate(plan.flat_ids):
        ids = encodings[idx].ids
        raw_len = len(ids)
        if raw_len < max_length:
            end = cursor + raw_len
            out_values[cursor:end] = ids
            out_values[end] = eos_id
            cursor = end + 1
            out_seq_lens[pos] = raw_len + 1
        else:
            end = cursor + max_length
            out_values[cursor:end] = ids[:max_length]
            cursor = end
            out_seq_lens[pos] = max_length
    return out_values, out_seq_lens


def pack_hf_encodings_bfd(
    encodings: list[Any],
    *,
    eos_id: int,
    max_length: int,
    use_int64: bool = False,
) -> pa.Table:
    """Direct single-pass BFD packing from one ``PACK_BATCH_ROWS`` slice of HF Rust encodings."""
    raw_lens = np.fromiter((len(enc) for enc in encodings), dtype=np.int64, count=len(encodings))
    plan = plan_bfd_batch(0, len(encodings), raw_lens, max_length)
    use_i64 = use_int64 or eos_id > INT32_MAX
    if use_i64:
        out_values, out_seq_lens = _fill_hf_packed_buffer(
            encodings, plan, eos_id=eos_id, max_length=max_length, np_dtype=np.int64
        )
        pa_dtype = pa.int64()
    else:
        try:
            out_values, out_seq_lens = _fill_hf_packed_buffer(
                encodings, plan, eos_id=eos_id, max_length=max_length, np_dtype=np.int32
            )
            pa_dtype = pa.int32()
        except OverflowError:
            out_values, out_seq_lens = _fill_hf_packed_buffer(
                encodings, plan, eos_id=eos_id, max_length=max_length, np_dtype=np.int64
            )
            pa_dtype = pa.int64()
    row_offsets = np.cumsum([0, *plan.bins_len], dtype=np.int64)
    doc_offsets = np.cumsum([0, *plan.doc_counts], dtype=np.int64)
    ids_arr = build_list_array(row_offsets, out_values, pa_dtype)
    lens_arr = build_list_array(doc_offsets, out_seq_lens, pa.int32())
    return pa.table({"input_ids": ids_arr, "seq_lengths": lens_arr})
