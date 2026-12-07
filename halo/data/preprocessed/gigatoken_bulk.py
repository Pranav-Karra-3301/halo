"""Verified zero-copy Arrow ``gigatoken`` bulk encoding for raw-text dataset preparation, with lazy optional imports."""

import concurrent.futures
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from transformers import PreTrainedTokenizer

from halo.data.preprocessed.bfd_packing import INT32_MAX
from halo.env import bulk_gigatoken_enabled
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import EQUIVALENCE_PROBE_TEXTS

logger = logging.getLogger(__name__)

_ADDED_TOKEN_PROBE_CHUNK = 16
_CORPUS_SPOT_CHECK_ROWS = 32

_EXTRA_PARITY_PROBE_TEXTS = (
    "cafe\u0301 café naïve\u00a0space\u200bzero-width",
    "0" * 30 + " 123456789012345678901234567890",
    "a" + " " * 24 + "b\n\n\n\t\t\tc",
    "你好世界\x00\x01\x7f 𐐷 🏳️‍🌈",
)


@dataclass(frozen=True)
class PreparedGigatoken:
    """Live-built ``gigatoken.Tokenizer`` paired with the canonical BLAKE2b digest of its source HF backend."""

    tokenizer: Any
    canonical_digest: str
    model_name_or_path: str


def _import_optional_gigatoken() -> tuple[Any | None, Any | None]:
    """Lazily import optional ``gigatoken`` and ``awkward`` so default HF runs pay zero startup overhead."""
    try:
        import awkward as ak  # noqa: PLC0415
        import gigatoken  # noqa: PLC0415
    except ImportError:
        return None, None
    return gigatoken, ak


def warm_optional_gigatoken() -> bool:
    """Import optional ``gigatoken`` and ``awkward`` ahead of encoding (for overlapping with Parquet/tokenizer I/O)."""
    gt_mod, ak = _import_optional_gigatoken()
    return gt_mod is not None and ak is not None


def gigatoken_version() -> str:
    """Installed ``gigatoken`` version string when available, else empty string."""
    gt_mod, _ = _import_optional_gigatoken()
    return str(getattr(gt_mod, "__version__", "")) if gt_mod is not None else ""


def build_gigatoken_from_tokenizer(base_tokenizer: PreTrainedTokenizer, live_digest: str) -> PreparedGigatoken | None:
    """Construct a :class:`PreparedGigatoken` directly from the finalized live HF tokenizer."""
    if getattr(base_tokenizer, "split_special_tokens", False):
        return None
    gt_mod, ak = _import_optional_gigatoken()
    if gt_mod is None or ak is None:
        return None
    try:
        gt_tok = gt_mod.Tokenizer(base_tokenizer)
        return PreparedGigatoken(
            tokenizer=gt_tok,
            canonical_digest=live_digest,
            model_name_or_path=str(getattr(base_tokenizer, "name_or_path", "")),
        )
    except Exception as exc:
        logger.debug("Deferring gigatoken construction for %s (%s)", base_tokenizer.name_or_path, exc)
        return None


def _arrow_strings_to_awkward(text_array: pa.Array, ak: Any) -> Any:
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


def select_corpus_spot_check_texts(text_array: pa.Array) -> list[str]:
    """Deterministic sample of corpus rows (evenly spaced across the window plus the longest row) for parity checks."""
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


def build_gigatoken_probe_texts(tokenizer: PreTrainedTokenizer, sample_texts: Sequence[str] = ()) -> list[str]:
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


def _normalize_awkward_tokens(encoded: Any) -> tuple[np.ndarray, np.ndarray]:
    """Extract zero-based ``(offsets_i64, values_i32_or_i64)`` from a ``gigatoken`` Awkward result."""
    offsets = np.asarray(encoded.layout.offsets, dtype=np.int64)
    raw_values = np.asarray(encoded.layout.content.data)
    start_off = int(offsets[0]) if len(offsets) else 0
    if start_off != 0:
        raw_values = raw_values[start_off : int(offsets[-1])]
        offsets = offsets - start_off
    if raw_values.dtype == np.uint32:
        if len(raw_values) == 0 or int(raw_values.max()) <= INT32_MAX:
            values = raw_values.view(np.int32)
        else:
            values = raw_values.astype(np.int64)
    elif raw_values.dtype == np.int32 or raw_values.dtype == np.int64:
        values = raw_values
    else:
        values = raw_values.astype(
            np.int32 if len(raw_values) == 0 or int(raw_values.max()) <= INT32_MAX else np.int64
        )
    return offsets, values


def encode_arrow_with_gigatoken(
    text_array: pa.Array, gt_tokenizer: Any, num_proc: int
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a non-empty contiguous Arrow string array into ``(offsets_i64, values)``, honoring ``num_proc``."""
    _, ak = _import_optional_gigatoken()
    if ak is None:
        raise ImportError("gigatoken bulk encoding requires awkward to be installed.")
    n = len(text_array)
    if n == 0:
        return np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.int32)

    if num_proc <= 1:
        encoded = gt_tokenizer.encode_batch(_arrow_strings_to_awkward(text_array, ak), parallel=False)
        return _normalize_awkward_tokens(encoded)

    # When num_proc matches or exceeds usable CPUs, gigatoken's native Rayon pool runs directly on one zero-copy view.
    # When num_proc is strictly below usable CPUs (e.g. --num_proc 4 on a 16-CPU host), bound concurrency explicitly
    # via ThreadPoolExecutor with parallel=False (GIL-free Rust on each thread) so gigatoken never oversubscribes.
    if num_proc >= available_cpu_count() or n < num_proc * 4:
        encoded = gt_tokenizer.encode_batch(_arrow_strings_to_awkward(text_array, ak), parallel=True)
        return _normalize_awkward_tokens(encoded)

    step = (n + num_proc - 1) // num_proc
    slices = [text_array.slice(i, min(step, n - i)) for i in range(0, n, step)]

    def _encode_slice(sub: pa.Array) -> tuple[np.ndarray, np.ndarray]:
        out = gt_tokenizer.encode_batch(_arrow_strings_to_awkward(sub, ak), parallel=False)
        return _normalize_awkward_tokens(out)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(slices)) as pool:
        parts = list(pool.map(_encode_slice, slices))

    use_i64 = any(vals.dtype == np.int64 for _, vals in parts)
    out_dtype = np.int64 if use_i64 else np.int32
    total_vals = sum(len(vals) for _, vals in parts)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    values = np.empty(total_vals, dtype=out_dtype)
    row_cursor = 0
    val_cursor = 0
    for part_offs, part_vals in parts:
        m = len(part_offs) - 1
        k = len(part_vals)
        offsets[row_cursor + 1 : row_cursor + m + 1] = part_offs[1:] + val_cursor
        values[val_cursor : val_cursor + k] = part_vals
        row_cursor += m
        val_cursor += k
    return offsets, values


def verify_gigatoken_probes(
    hf_backend: Any,
    gt_tokenizer: Any,
    probes: Sequence[str],
    *,
    num_proc: int = 1,
) -> bool:
    """Whether ``gt_tokenizer.encode_batch`` emits bit-identical IDs to ``hf_backend`` on every probe string."""
    if not probes:
        return True
    _, ak = _import_optional_gigatoken()
    if ak is None:
        return False
    probe_arr = pa.array(list(probes), type=pa.string())
    offsets, values = encode_arrow_with_gigatoken(
        probe_arr, gt_tokenizer, num_proc=1 if len(probes) <= 8 else num_proc
    )
    workers = max(1, min(num_proc, len(probes)))
    if workers == 1 or len(probes) <= 4:
        expected = hf_backend.encode_batch_fast(list(probes), add_special_tokens=False)
    else:
        step = (len(probes) + workers - 1) // workers
        chunks = [list(probes[i : i + step]) for i in range(0, len(probes), step)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(chunks)) as pool:
            expected = [
                enc
                for batch in pool.map(lambda c: hf_backend.encode_batch_fast(c, add_special_tokens=False), chunks)
                for enc in batch
            ]
    for idx, enc in enumerate(expected):
        got = values[offsets[idx] : offsets[idx + 1]].tolist()
        if got != enc.ids:
            return False
    return True


def _matches_prepared_identity(
    prepared: PreparedGigatoken | Any,
    *,
    live_digest: str,
    live_model_path: str,
) -> bool:
    """Accept a prebuilt handle only when its canonical serialized backend digest matches the live tokenizer."""
    if not isinstance(prepared, PreparedGigatoken):
        return False
    return prepared.canonical_digest == live_digest and prepared.model_name_or_path == live_model_path


def resolve_verified_gigatoken(
    base_tokenizer: PreTrainedTokenizer,
    hf_backend: Any,
    live_digest: str,
    *,
    require_gigatoken: bool = False,
    allow_gigatoken: bool | None = None,
    sample_texts: Sequence[str] = (),
    prefetched: PreparedGigatoken | Any | None = None,
    num_proc: int = 1,
) -> Any | None:
    """Return a verified ``gigatoken.Tokenizer`` when requested, else ``None`` for pure-HF.

    Both explicit ``tokenizer_backend='gigatoken'`` and ``HALO_BULK_GIGATOKEN=1`` fail loud on missing dependencies,
    unsupported tokenizer flags, or parity divergence rather than masking a mismatch behind a silent fallback.
    """
    enabled = (require_gigatoken or bulk_gigatoken_enabled()) if allow_gigatoken is None else allow_gigatoken
    if not enabled:
        return None
    source_flag = "tokenizer_backend='gigatoken'" if require_gigatoken else "HALO_BULK_GIGATOKEN=1"
    remedy = (
        "use tokenizer_backend='hf'"
        if require_gigatoken
        else "unset HALO_BULK_GIGATOKEN to encode with the HF fast backend"
    )
    gt_mod, ak = _import_optional_gigatoken()
    if gt_mod is None or ak is None:
        raise ImportError(
            f"{source_flag} requires the optional gigatoken and awkward packages; install halo[gigatoken] or {remedy}."
        )
    if getattr(base_tokenizer, "split_special_tokens", False):
        raise ValueError(f"{source_flag} does not support split_special_tokens=True; {remedy}.")

    probes = build_gigatoken_probe_texts(base_tokenizer, sample_texts=sample_texts)

    if prefetched is not None and _matches_prepared_identity(
        prefetched, live_digest=live_digest, live_model_path=str(getattr(base_tokenizer, "name_or_path", ""))
    ):
        if verify_gigatoken_probes(hf_backend, prefetched.tokenizer, probes, num_proc=num_proc):
            return prefetched.tokenizer
        raise ValueError(
            f"{source_flag} diverged from {base_tokenizer.name_or_path} on parity/corpus probes; {remedy}."
        )

    try:
        candidate = gt_mod.Tokenizer(base_tokenizer)
    except Exception as exc:
        raise RuntimeError(
            f"{source_flag} failed to initialize for {base_tokenizer.name_or_path} ({exc}); {remedy}."
        ) from exc

    if not verify_gigatoken_probes(hf_backend, candidate, probes, num_proc=num_proc):
        raise ValueError(
            f"{source_flag} diverged from {base_tokenizer.name_or_path} on parity/corpus probes; {remedy}."
        )
    return candidate
