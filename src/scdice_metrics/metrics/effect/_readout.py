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


def _as_2d(cells: Any, *, name: str) -> np.ndarray:
    arr = cells.toarray() if hasattr(cells, "toarray") else np.asarray(cells)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def counts_to_log1p_normalized(counts: Any, *, target_sum: float = DEFAULT_TARGET_SUM) -> np.ndarray:
    """Eq. (1) in unified_effect_estimands plan: log1p(s * x / library)."""
    dense = _as_2d(counts, name="counts")
    if np.any(dense < 0):
        raise ValueError("counts must be non-negative.")
    row_sums = dense.sum(axis=1, keepdims=True)
    normed = dense / np.maximum(row_sums, 1e-8) * float(target_sum)
    return np.log1p(normed)


def profile_l1m(cells_log1p: Any) -> np.ndarray:
    """L1M: log(1 + mean expm1(y)) — consistent with ``_pseudobulk_log1p_profile``."""
    cells = _as_2d(cells_log1p, name="cells_log1p")
    linear = np.expm1(cells)
    return np.log1p(linear.mean(axis=0))


def profile_ml1(cells_log1p: Any, *, epsilon: float = DEFAULT_EPS) -> np.ndarray:
    """ML1: mean log1p; ``epsilon`` unused here (reserved for contrast)."""
    del epsilon
    cells = _as_2d(cells_log1p, name="cells_log1p")
    return cells.mean(axis=0)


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
