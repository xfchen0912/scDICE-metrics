# SPDX-License-Identifier: MIT
"""Naive spatial LFC predictions (train/source view only; no GT access)."""

from __future__ import annotations

import numpy as np

from ._core import pseudobulk_lfc


def pred_lfc_mean_target(
    source_expr_logcp10k: np.ndarray,
    target_gene: str,
    gene_ids: np.ndarray | list[str],
) -> np.ndarray:
    """Predict KO LFC as zero vector (mean-target baseline: match source reference only).

    CONCERT ``mean_target`` uses pseudobulk(source) as both arms -> LFC=0. This helper
    returns the implied prediction vector on ``gene_ids`` (all zeros).
    """
    g = np.asarray(gene_ids, dtype=str)
    out = np.zeros(g.size, dtype=np.float64)
    if target_gene in g.tolist():
        out[list(g).index(str(target_gene))] = 0.0
    _ = source_expr_logcp10k  # reserved for future non-trivial mean-target on expression space
    return out


def pred_lfc_knn_local(
    source_expr_logcp10k: np.ndarray,
    query_expr_logcp10k: np.ndarray,
    source_row_indices: np.ndarray,
    reference_expr_logcp10k: np.ndarray,
    reference_row_indices: np.ndarray,
    *,
    k: int = 5,
) -> np.ndarray:
    """Local kNN: k source rows closest to query centroid vs reference pseudobulk."""
    s = np.asarray(source_row_indices, dtype=int)
    r = np.asarray(reference_row_indices, dtype=int)
    src = np.asarray(source_expr_logcp10k[s], dtype=np.float64)
    q = np.asarray(query_expr_logcp10k, dtype=np.float64)
    ref_b = np.asarray(reference_expr_logcp10k[r], dtype=np.float64)
    if src.shape[0] == 0 or q.shape[0] == 0:
        return np.zeros(src.shape[1], dtype=np.float64)
    k = min(int(k), src.shape[0])
    dist = np.linalg.norm(src - q.mean(axis=0), axis=1)
    top = np.argpartition(dist, k - 1)[:k] if k < dist.shape[0] else np.arange(dist.shape[0])
    pred_b = src[top]
    return np.nan_to_num(pseudobulk_lfc(pred_b, ref_b), nan=0.0, posinf=0.0, neginf=0.0)


def pred_lfc_mean_niche(
    source_expr_logcp10k: np.ndarray,
    source_row_indices: np.ndarray,
    reference_expr_logcp10k: np.ndarray,
    reference_row_indices: np.ndarray,
) -> np.ndarray:
    """Pseudobulk LFC from mean source vs mean reference (same niche patch)."""
    s = np.asarray(source_row_indices, dtype=int)
    r = np.asarray(reference_row_indices, dtype=int)
    pred_b = np.asarray(source_expr_logcp10k[s], dtype=np.float64)
    ref_b = np.asarray(reference_expr_logcp10k[r], dtype=np.float64)
    return np.nan_to_num(pseudobulk_lfc(pred_b, ref_b), nan=0.0, posinf=0.0, neginf=0.0)
