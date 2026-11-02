"""CONCERT-compatible spatial perturbation LFC scoring (pure arrays)."""

from ._align import GeneAxisError, align_vectors_to_gene_ids, validate_gene_axis
from ._core import EPS, pseudobulk_lfc, score_lfc_agreement
from ._normalize import (
    LOG_CP10K_CLIP,
    poisson_at_observed_depth,
    preds_concert_to_scoring_space,
    raw_counts_to_logcp10k,
    stable_poisson_seed,
)
from ._perturbmap_ref import (
    observed_lfc_pm,
    observed_lfc_pm_niche,
    observed_lfc_pm_unseen_cross_slide,
    to_axis,
    to_dense,
)
from ._naive import pred_lfc_knn_local, pred_lfc_mean_niche, pred_lfc_mean_target
from ._spac_obs_ref import observed_lfc_spac_seen_patch_niche
from ._spac_ref import (
    build_gene_mask,
    concert_poisson_depth_to_scoring_space,
    observed_lfc_spac_seen_niche,
    pred_lfc_spac_seen_source,
    spac_seen_lfc_from_per_cell,
)

__all__ = [
    "EPS",
    "LOG_CP10K_CLIP",
    "GeneAxisError",
    "align_vectors_to_gene_ids",
    "validate_gene_axis",
    "build_gene_mask",
    "concert_poisson_depth_to_scoring_space",
    "observed_lfc_pm",
    "observed_lfc_pm_niche",
    "observed_lfc_pm_unseen_cross_slide",
    "to_axis",
    "to_dense",
    "observed_lfc_spac_seen_niche",
    "observed_lfc_spac_seen_patch_niche",
    "poisson_at_observed_depth",
    "pred_lfc_knn_local",
    "pred_lfc_mean_niche",
    "pred_lfc_mean_target",
    "pred_lfc_spac_seen_source",
    "spac_seen_lfc_from_per_cell",
    "preds_concert_to_scoring_space",
    "pseudobulk_lfc",
    "raw_counts_to_logcp10k",
    "score_lfc_agreement",
    "stable_poisson_seed",
]
