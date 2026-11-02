# SPDX-License-Identifier: MIT
# SPAC-seq seen LFC construction (CONCERT spacseq_slides / lfc_scoring semantics, array-only).

from __future__ import annotations

import numpy as np

from ._core import pseudobulk_lfc
from ._normalize import preds_concert_to_scoring_space, raw_counts_to_logcp10k


def observed_lfc_spac_seen_niche(
    ko_expr_logcp10k: np.ndarray,
    unassigned_expr_logcp10k: np.ndarray,
) -> np.ndarray:
    """Dominant KO vs unassigned in niche (prepared ``adata.X`` space)."""
    return pseudobulk_lfc(
        np.asarray(ko_expr_logcp10k, dtype=np.float64),
        np.asarray(unassigned_expr_logcp10k, dtype=np.float64),
    )


def pred_lfc_spac_seen_source(
    pred_expr_logcp10k: np.ndarray,
    ref_expr_logcp10k: np.ndarray,
    source_row_indices: np.ndarray,
) -> np.ndarray:
    """Predicted pseudobulk LFC for one niche record (source patch vs reference source rows)."""
    rows = np.asarray(source_row_indices, dtype=int)
    pred_b = np.asarray(pred_expr_logcp10k, dtype=np.float64)[rows]
    ref_b = np.asarray(ref_expr_logcp10k, dtype=np.float64)[rows]
    out = pseudobulk_lfc(pred_b, ref_b)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def concert_poisson_depth_to_scoring_space(
    pred_mean_counts: np.ndarray,
    raw_src_counts: np.ndarray,
    model_gene_columns: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Poisson depth draw then log-CP10K (CONCERT ``--cf_output poisson_depth`` path)."""
    from ._normalize import poisson_at_observed_depth

    sampled = poisson_at_observed_depth(pred_mean_counts, raw_src_counts, model_gene_columns, seed)
    return preds_concert_to_scoring_space(sampled)


def spac_seen_lfc_from_per_cell(
    pred_mean_counts: np.ndarray,
    raw_src_counts: np.ndarray,
    model_gene_columns: np.ndarray,
    source_row_indices: np.ndarray,
    ko_expr_logcp10k: np.ndarray,
    unassigned_expr_logcp10k: np.ndarray,
    *,
    poisson_seed: int,
    cf_poisson_seed_base: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Canonical SPAC seen record: Poisson-depth pred + unassigned vs KO obs LFC."""
    seed = int(cf_poisson_seed_base) + int(poisson_seed)
    pred_log = concert_poisson_depth_to_scoring_space(
        pred_mean_counts, raw_src_counts, model_gene_columns, seed,
    )
    ref_log = raw_counts_to_logcp10k(raw_src_counts)
    pred_lfc = pred_lfc_spac_seen_source(pred_log, ref_log, source_row_indices)
    obs_lfc = observed_lfc_spac_seen_niche(ko_expr_logcp10k, unassigned_expr_logcp10k)
    return pred_lfc, obs_lfc


def build_gene_mask(
    gene_names: np.ndarray | list[str],
    ko_gene: str,
    hvg_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Mask scored genes: drop KO target and optionally restrict to HVG indices."""
    names = np.asarray(gene_names, dtype=str)
    keep = np.ones(len(names), dtype=bool)
    if ko_gene in names.tolist():
        keep[list(names).index(ko_gene)] = False
    if hvg_indices is not None and len(hvg_indices):
        hvg_mask = np.zeros(len(names), dtype=bool)
        idx = np.asarray(hvg_indices, dtype=int)
        idx = idx[(idx >= 0) & (idx < len(names))]
        if idx.size == 0:
            return keep
        hvg_mask[idx] = True
        keep &= hvg_mask
    return keep
