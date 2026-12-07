"""Tensor-keyed derivations reused across layers and reentrant activation-checkpoint recomputes: :class:`TensorMemo`
for single-tensor lookups and :func:`cached_on_tensor` for keyed attributes invalidated on mutation or inference mode."""

from __future__ import annotations

from collections.abc import Callable

import torch


def tensor_version(tensor: torch.Tensor) -> int | None:
    """Return ``tensor._version`` when attribute caching is safe, or ``None`` for inference tensors or inside
    ``torch.inference_mode()`` (preventing inference-derived metadata from being cached onto ordinary tensors)."""
    if torch.is_inference_mode_enabled() or tensor.is_inference():
        return None
    return tensor._version


def cached_on_tensor[T](
    tensor: torch.Tensor,
    attr: str,
    key: object,
    compute: Callable[[], T],
    *,
    extra_tensors: tuple[torch.Tensor | None, ...] = (),
) -> T:
    """Cache ``compute()`` on ``tensor`` under ``attr`` keyed by ``key`` and every input tensor's ``_version``,
    bypassing both reads and writes whenever any input is an inference tensor or inference mode is active."""
    version = tensor_version(tensor)
    if version is None:
        return compute()
    extra_versions: list[int | None] = []
    for extra in extra_tensors:
        if extra is None:
            extra_versions.append(None)
        else:
            extra_version = tensor_version(extra)
            if extra_version is None:
                return compute()
            extra_versions.append(extra_version)
    cached = getattr(tensor, attr, None)
    if cached is None or cached[0] != version:
        cache: dict = {}
        setattr(tensor, attr, (version, cache))
    else:
        cache = cached[1]
    entry = cache.get(key)
    if entry is not None:
        stored_extras, stored_versions, value = entry
        if len(stored_extras) == len(extra_tensors) and all(
            a is b and va == vb
            for a, b, va, vb in zip(stored_extras, extra_tensors, stored_versions, extra_versions, strict=True)
        ):
            return value
    value = compute()
    cache[key] = (extra_tensors, tuple(extra_versions), value)
    return value


class TensorMemo[T]:
    """``derive(tensor)`` for the last tensor asked about. The memo keeps that tensor alive, as freed storage could
    come back to a later tensor of other contents at the same address, shape and version."""

    def __init__(self, derive: Callable[[torch.Tensor], T]):
        self._derive = derive
        self._source: torch.Tensor | None = None
        self._key: tuple | None = None
        self._value: T | None = None

    @torch.compiler.disable
    def __call__(self, tensor: torch.Tensor) -> T:
        if tensor.is_inference():
            return self._derive(tensor)
        key = (
            tensor.device,
            tensor.untyped_storage().data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tensor.stride(),
            tensor._version,
        )
        if key != self._key:
            self._value = self._derive(tensor)
            self._source, self._key = tensor, key
        return self._value
