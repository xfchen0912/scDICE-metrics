"""Attach naive LFC predictions to SpatialLFCTask (expression views from pipeline)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from scdice_metrics.metrics.spatial_lfc import (
    pred_lfc_knn_local,
    pred_lfc_mean_niche,
    pred_lfc_mean_target,
)

from ._spatial_lfc import PROTOCOL_SPAC, SpatialLFCTask

NAIVE_METHOD_KEYS = ("mean_target", "mean_niche", "knn_local")


@dataclass(frozen=True)
class SpacSeenNaiveInputs:
    """Authorized train/source expression for SPAC seen naive baselines (log-CP10K)."""

    source_expr_logcp10k: np.ndarray
    reference_expr_logcp10k: np.ndarray
    source_row_indices: np.ndarray
    reference_row_indices: np.ndarray
    query_expr_logcp10k: np.ndarray | None = None


def naive_predictions_spac_seen(
    inputs: SpacSeenNaiveInputs,
    *,
    target_gene: str,
    n_genes: int,
    knn_k: int = 5,
) -> dict[str, np.ndarray]:
    """Compute naive pred LFC vectors (same length as scored gene axis)."""
    if n_genes <= 0:
        raise ValueError("n_genes must be positive")
    gene_ids = np.array([f"g{i}" for i in range(n_genes)], dtype=str)
    s = np.asarray(inputs.source_row_indices, dtype=int)
    r = np.asarray(inputs.reference_row_indices, dtype=int)
    src = np.asarray(inputs.source_expr_logcp10k, dtype=np.float64)
    ref = np.asarray(inputs.reference_expr_logcp10k, dtype=np.float64)
    q = inputs.query_expr_logcp10k
    if q is None:
        q = src[s]
    return {
        "mean_target": pred_lfc_mean_target(src, target_gene, gene_ids),
        "mean_niche": pred_lfc_mean_niche(src, s, ref, r),
        "knn_local": pred_lfc_knn_local(src, q, s, ref, r, k=knn_k),
    }


def augment_task_with_naive(
    task: SpatialLFCTask,
    naive_preds: dict[str, np.ndarray],
) -> SpatialLFCTask:
    """Return a new task with naive methods merged into ``predicted``."""
    if task.assay_protocol != PROTOCOL_SPAC:
        raise ValueError("naive augmentation for SPAC seen only in this module")
    merged = dict(task.predicted)
    for key, vec in naive_preds.items():
        v = np.asarray(vec, dtype=np.float64).ravel()
        if v.size != np.asarray(task.obs_lfc).size:
            raise ValueError(f"naive {key}: length {v.size} != task axis {task.obs_lfc.size}")
        merged[key] = v
    return replace(task, predicted=merged)
