"""Scalar score wrappers for Benchmarker and reporting."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from ._aggregate import summarize_mi_matrix
from ._estimators import EstimatorName, smi
from ._structured import aligned_specificity_from_matrix, concat_mig, mi_matrix_smi


def _dimension_mi_matrix_smi(
    latent: np.ndarray,
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    *,
    estimator: EstimatorName = "histogram",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
) -> np.ndarray:
    from .._factor_encoding import encode_factors

    latent = np.asarray(latent)
    if latent.ndim == 1:
        latent = latent.reshape(-1, 1)
    encoded = encode_factors(factors)
    factor_names = sorted(encoded)
    matrix = np.full((latent.shape[1], len(factor_names)), np.nan)
    for dim in range(latent.shape[1]):
        for j, name in enumerate(factor_names):
            matrix[dim, j] = smi(
                latent[:, [dim]],
                encoded[name],
                estimator=estimator,
                random_state=random_state,
                cv_splits=cv_splits,
                k=k,
            )["smi"]
    return matrix


def mi_matrix_aggregate_scores(
    latent_or_blocks: np.ndarray | Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    *,
    alignment: Mapping[str, str] | None = None,
    block_ids: list[str] | None = None,
    factor_names: list[str] | None = None,
    estimator: EstimatorName = "histogram",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
) -> dict[str, float]:
    """Return MSAS / LMS / MIG macro scores from an estimated SMI matrix."""
    if isinstance(latent_or_blocks, Mapping):
        mat_info = mi_matrix_smi(
            latent_or_blocks,
            factors,
            block_ids=block_ids,
            factor_names=factor_names,
            estimator=estimator,
            random_state=random_state,
            cv_splits=cv_splits,
            k=k,
        )
        matrix = mat_info["mi_matrix"]
        row_ids = mat_info["block_ids"]
        col_names = mat_info["factor_names"]
    else:
        matrix = _dimension_mi_matrix_smi(
            latent_or_blocks,
            factors,
            estimator=estimator,
            random_state=random_state,
            cv_splits=cv_splits,
            k=k,
        )
        row_ids = [f"dim_{i}" for i in range(matrix.shape[0])]
        col_names = sorted(encode_factors_sorted_keys(factors))

    summary = summarize_mi_matrix(matrix)
    scores = {key: float(val) for key, val in summary.items()}

    if alignment and isinstance(latent_or_blocks, Mapping):
        nsg = aligned_specificity_from_matrix(
            matrix,
            block_ids=row_ids,
            factor_names=col_names,
            alignment=alignment,
        )
        scores["specificity_gap"] = float(nsg["NSG"])

    return scores


def encode_factors_sorted_keys(factors: pd.DataFrame | Mapping[str, np.ndarray]) -> list[str]:
    from .._factor_encoding import encode_factors

    return sorted(encode_factors(factors))


def concat_mig_scores(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],
    **kwargs: object,
) -> dict[str, float]:
    """Scalar summaries from structured :func:`concat_mig`."""
    out = concat_mig(latent_blocks, factors, alignment, **kwargs)  # type: ignore[arg-type]
    return {
        "concat_mig": float(out["concat_mig"]),
        "mean_retention_smi": float(np.nanmean(out["retention_per_target"])),
        "mean_leakage_smi": float(np.nanmean(out["leakage_per_target"])),
    }


def specificity_gap_scores(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],
    **kwargs: object,
) -> dict[str, float]:
    """NSG macro score for aligned structured blocks."""
    aligned_blocks = sorted(alignment.keys())
    aligned_factors = list(dict.fromkeys(alignment[b] for b in aligned_blocks))
    call_kwargs = dict(kwargs)
    call_kwargs.setdefault("block_ids", aligned_blocks)
    call_kwargs.setdefault("factor_names", aligned_factors)
    mat_info = mi_matrix_smi(latent_blocks, factors, **call_kwargs)  # type: ignore[arg-type]
    nsg = aligned_specificity_from_matrix(
        mat_info["mi_matrix"],
        block_ids=mat_info["block_ids"],
        factor_names=mat_info["factor_names"],
        alignment=alignment,
    )
    return {"specificity_gap": float(nsg["NSG"])}


def conditional_concat_mig_scores(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],
    conditioning: Mapping[str, list[str]],
    **kwargs: object,
) -> dict[str, float]:
    from ._conditional import conditional_concat_mig

    out = conditional_concat_mig(
        latent_blocks,
        factors,
        alignment,
        conditioning,
        **kwargs,  # type: ignore[arg-type]
    )
    return {
        "conditional_concat_mig": float(out["conditional_concat_mig"]),
        "mean_conditional_retention_smi": float(np.nanmean(out["retention_per_target"])),
        "mean_conditional_leakage_smi": float(np.nanmean(out["leakage_per_target"])),
    }