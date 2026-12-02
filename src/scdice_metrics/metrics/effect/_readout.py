"""Effect profiles and contrasts with explicit aggregation order.

Terminology matches ``SpaPert-model_factory/docs/unified_effect_estimands_and_constraints_plan.md``:

- **L1M** / ``log1p_mean_normalized``: log1p of mean normalized expression (historical ``pb`` / ΔL1M).
- **ML1** / ``log_mean_log1p_normalized``: mean of per-cell log1p(CP10k) (LR-ML1 arms).

Inputs are per-cell matrices already in ``log1p(normalized count)`` space unless noted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import sparse

ProfileKind = Literal[
    "log1p_mean_normalized",
    "log_mean_log1p_normalized",
    "mean_log1p_normalized",
]
ContrastKind = Literal["target_minus_source"]

DEFAULT_EPS = 1e-6
DEFAULT_TARGET_SUM = 10_000.0


@dataclass(frozen=True)
class EffectReadoutSpec:
    """Scoring/training contract for a population-level effect vector."""

    profile: ProfileKind
    contrast: ContrastKind = "target_minus_source"
    epsilon: float = DEFAULT_EPS
    target_sum: float = DEFAULT_TARGET_SUM
    input_space: Literal["log1p_normalized"] = "log1p_normalized"

    def __post_init__(self) -> None:
        if self.epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        if self.target_sum <= 0:
            raise ValueError("target_sum must be positive.")


def legacy_profile_kind(spec: EffectReadoutSpec) -> str:
    """Map to historical short names used in factory scripts."""
    if spec.profile == "log1p_mean_normalized":
        return "pb"
    if spec.profile == "log_mean_log1p_normalized":
        return "spatial"
    raise ValueError(f"unknown profile {spec.profile!r}")


def _validate_shape(cells: Any, *, name: str) -> tuple[int, int]:
    if not hasattr(cells, "shape"):
        raise ValueError(f"{name} must be one- or two-dimensional.")
    shape = cells.shape
    if len(shape) == 1:
        return 1, int(shape[0])
    if len(shape) != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")
    if shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")
    return int(shape[0]), int(shape[1])


def counts_to_log1p_normalized(counts: Any, *, target_sum: float = DEFAULT_TARGET_SUM) -> np.ndarray:
    """Eq. (1) in unified_effect_estimands plan: log1p(s * x / library)."""
    if sparse.issparse(counts):
        _validate_shape(counts, name="counts")
        csr = counts.tocsr(copy=True)
        csr.data = np.asarray(csr.data, dtype=np.float64)
        if not np.all(np.isfinite(csr.data)):
            raise ValueError("counts contains non-finite values.")
        if np.any(csr.data < 0):
            raise ValueError("counts must be non-negative.")
        row_sums = np.asarray(csr.sum(axis=1)).ravel().astype(np.float64, copy=False)
        scale = float(target_sum) / np.maximum(row_sums, 1e-8)
        row_idx = np.repeat(np.arange(csr.shape[0]), np.diff(csr.indptr))
        csr.data *= scale[row_idx]
        np.log1p(csr.data, out=csr.data)
        return csr.toarray()

    arr = np.asarray(counts, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim != 2:
        raise ValueError("counts must be one- or two-dimensional.")
    if arr.shape[0] == 0:
        raise ValueError("counts must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("counts contains non-finite values.")
    if np.any(arr < 0):
        raise ValueError("counts must be non-negative.")
    row_sums = arr.sum(axis=1, keepdims=True)
    out = arr.copy()
    out /= np.maximum(row_sums, 1e-8)
    out *= float(target_sum)
    np.log1p(out, out=out)
    return out


def profile_l1m(cells_log1p: Any) -> np.ndarray:
    """L1M: log(1 + mean expm1(y)) — consistent with ``_pseudobulk_log1p_profile``."""
    n_cells, n_genes = _validate_shape(cells_log1p, name="cells_log1p")
    if sparse.issparse(cells_log1p):
        csr = cells_log1p.tocsr()
        if not np.all(np.isfinite(csr.data)):
            raise ValueError("cells_log1p contains non-finite values.")
        expm1_data = np.expm1(np.asarray(csr.data, dtype=np.float64))
        if not np.all(np.isfinite(expm1_data)):
            raise ValueError("cells_log1p contains non-finite values.")
        col_mean = np.bincount(csr.indices, weights=expm1_data, minlength=n_genes) / float(n_cells)
        return np.log1p(col_mean)

    arr = np.asarray(cells_log1p)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    col_sum = np.zeros(n_genes, dtype=np.float64)
    chunk_rows = 4096
    for start in range(0, n_cells, chunk_rows):
        stop = min(start + chunk_rows, n_cells)
        lin_chunk = np.expm1(np.asarray(arr[start:stop], dtype=np.float64))
        if not np.all(np.isfinite(lin_chunk)):
            raise ValueError("cells_log1p contains non-finite values.")
        col_sum += lin_chunk.sum(axis=0)
    return np.log1p(col_sum / float(n_cells))


def profile_ml1(cells_log1p: Any, *, epsilon: float = DEFAULT_EPS) -> np.ndarray:
    """ML1: mean log1p; ``epsilon`` unused here (reserved for contrast)."""
    del epsilon
    _validate_shape(cells_log1p, name="cells_log1p")
    if sparse.issparse(cells_log1p):
        if not np.all(np.isfinite(cells_log1p.data)):
            raise ValueError("cells_log1p contains non-finite values.")
        return np.asarray(cells_log1p.mean(axis=0)).ravel().astype(np.float64, copy=False)

    arr = np.asarray(cells_log1p)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    out = np.asarray(arr.mean(axis=0, dtype=np.float64), dtype=np.float64).ravel()
    if not np.all(np.isfinite(out)):
        raise ValueError("cells_log1p contains non-finite values.")
    return out


def contrast_delta_l1m(target_log1p: Any, source_log1p: Any) -> np.ndarray:
    """ΔL1M = L1M(target) - L1M(source)."""
    return profile_l1m(target_log1p) - profile_l1m(source_log1p)


def contrast_lr_ml1(
    target_log1p: Any,
    source_log1p: Any,
    *,
    epsilon: float = DEFAULT_EPS,
) -> np.ndarray:
    """LR-ML1 = log(mean_T + eps) - log(mean_S + eps); CONCERT ``pseudobulk_lfc``."""
    mt = profile_ml1(target_log1p)
    ms = profile_ml1(source_log1p)
    return np.log(mt + float(epsilon)) - np.log(ms + float(epsilon))


def effect_contrast(
    target: Any,
    source: Any,
    spec: EffectReadoutSpec,
) -> np.ndarray:
    """Apply ``spec`` to matched target/source cell matrices in log1p space."""
    if spec.contrast != "target_minus_source":
        raise ValueError(f"unsupported contrast {spec.contrast!r}")
    if spec.profile == "log1p_mean_normalized":
        return contrast_delta_l1m(target, source)
    if spec.profile == "log_mean_log1p_normalized":
        return contrast_lr_ml1(target, source, epsilon=spec.epsilon)
    if spec.profile == "mean_log1p_normalized":
        return profile_ml1(target) - profile_ml1(source)
    raise ValueError(f"unsupported profile {spec.profile!r}")
