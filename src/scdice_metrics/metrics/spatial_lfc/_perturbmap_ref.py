# SPDX-License-Identifier: MIT
# Adapted from CONCERT benchmark_evaluation/perturbmap_reference.py (MIT).

from __future__ import annotations

import numpy as np

from ._core import pseudobulk_lfc
from ._utils import to_dense

CTRL = "control"


def pm_roles(adata) -> np.ndarray:
    if "role" not in adata.obs:
        raise KeyError("Perturb-map reference requires obs['role']")
    return adata.obs["role"].to_numpy().astype(int)


def pm_source_idx(adata, niche_key: str) -> np.ndarray:
    b, p = (int(x) for x in str(niche_key).split(":"))
    role = pm_roles(adata)
    patch = adata.obs["patch_id"].to_numpy().astype(int)
    tbin = adata.obs["target_bin"].to_numpy().astype(int)
    return np.where((role == 1) & (patch == p) & (tbin == b))[0]


def pm_ko_idx(adata, gene: str, niche_bin: int, min_g_cells: int) -> tuple[np.ndarray, str]:
    canon = adata.obs["perturbation_canon"].astype(str).to_numpy()
    bin_id = adata.obs["bin_id"].to_numpy().astype(int)
    ko = np.where((canon == gene) & (bin_id == niche_bin))[0]
    if len(ko) >= min_g_cells:
        return ko, "niche"
    return np.where(canon == gene)[0], "slide"


def pm_reference(adata, niche_bin: int, min_g_cells: int) -> tuple[np.ndarray, str]:
    canon = adata.obs["perturbation_canon"].astype(str).to_numpy()
    bin_id = adata.obs["bin_id"].to_numpy().astype(int)
    role = pm_roles(adata)
    base = (canon == CTRL) & (role == 0)
    ref = np.where(base & (bin_id == niche_bin))[0]
    scope = "niche"
    if len(ref) < min_g_cells:
        ref = np.where(base)[0]
        scope = "slide"
    if np.isin(role[ref], (1, 2)).any():
        raise AssertionError("reference contains a role-1/2 cell")
    return ref, scope


def observed_lfc_pm(
    adata,
    gene: str,
    niche_key: str,
    min_g_cells: int,
    *,
    source_idx: np.ndarray | None = None,
):
    b = int(str(niche_key).split(":")[0])
    ko, ko_scope = pm_ko_idx(adata, gene, b, min_g_cells)
    ref, ref_scope = pm_reference(adata, b, min_g_cells)
    src = pm_source_idx(adata, niche_key) if source_idx is None else np.asarray(source_idx, dtype=int)
    if len(np.intersect1d(ref, src)) != 0:
        raise AssertionError(f"reference overlaps source cells ({gene} {niche_key})")
    if len(np.intersect1d(ref, ko)) != 0:
        raise AssertionError("reference overlaps knockout cells")
    info = {
        "n_ko": int(len(ko)),
        "ko_scope": ko_scope,
        "n_ref": int(len(ref)),
        "ref_scope": ref_scope,
        "n_src": int(len(src)),
    }
    if len(ko) < min_g_cells or len(ref) < min_g_cells:
        return None, info
    return pseudobulk_lfc(to_dense(adata[ko].X), to_dense(adata[ref].X)), info


def observed_lfc_pm_niche(adata, gene: str, niche_bin: int, min_g_cells: int) -> np.ndarray | None:
    canon = adata.obs["perturbation_canon"].astype(str).to_numpy()
    bin_id = adata.obs["bin_id"].to_numpy().astype(int)
    ko = np.where((canon == gene) & (bin_id == niche_bin))[0]
    if len(ko) < min_g_cells:
        ko = np.where(canon == gene)[0]
    ctrl = np.where((canon == CTRL) & (bin_id == niche_bin))[0]
    if len(ctrl) < min_g_cells:
        ctrl = np.where(canon == CTRL)[0]
    if len(ko) < min_g_cells or len(ctrl) < min_g_cells:
        return None
    return pseudobulk_lfc(to_dense(adata[ko].X), to_dense(adata[ctrl].X))


def observed_lfc_pm_unseen_cross_slide(
    ko_expr_logcp10k: np.ndarray,
    reference_expr_logcp10k: np.ndarray,
) -> np.ndarray:
    """Whole-slide KO holdout vs donor reference pool (prepared ``adata.X`` space)."""
    return pseudobulk_lfc(
        np.asarray(ko_expr_logcp10k, dtype=np.float64),
        np.asarray(reference_expr_logcp10k, dtype=np.float64),
    )


def to_axis(full: np.ndarray, prep_names: np.ndarray, target_gene_names: np.ndarray) -> np.ndarray:
    pmap = {g: i for i, g in enumerate(np.asarray(prep_names).astype(str))}
    out = np.full(len(target_gene_names), np.nan, dtype=np.float64)
    for i, g in enumerate(target_gene_names):
        pi = pmap.get(str(g))
        if pi is not None:
            out[i] = full[pi]
    return out
