# SPDX-License-Identifier: MIT
# SPAC-seq seen patch-niche obs LFC (CONCERT lfc_scoring.observed_lfc_seen_patch_niche semantics).

from __future__ import annotations

from pathlib import Path

import numpy as np

from ._core import pseudobulk_lfc
from ._perturbmap_ref import to_axis
from ._utils import to_dense

UNASSIGNED_LABELS = frozenset(
    {
        "unassigned",
        "Unassigned",
        "No_guide",
        "no_guide",
        "unknown",
    }
)


def patch_holdout_npz_path(prepared_or_holdout_root: Path, slide_id: str) -> Path:
    """``patch_holdout/{slide}.npz`` next to ``spacseq/prepared`` (CONCERT layout)."""
    root = prepared_or_holdout_root.expanduser().resolve()
    if root.name == "patch_holdout":
        return root / f"{slide_id}.npz"
    return root / "patch_holdout" / f"{slide_id}.npz"


def load_patch_roles(
    holdout_root: Path,
    slide_id: str,
    adata,
) -> np.ndarray | None:
    path = patch_holdout_npz_path(holdout_root, slide_id)
    if not path.is_file():
        return None
    d = np.load(path, allow_pickle=True)
    obs = np.asarray(adata.obs_names)
    npz_obs = d["obs_name"].astype(str)
    role = np.asarray(d["role"], dtype=int)
    if np.array_equal(obs, npz_obs):
        return role
    pos = {n: i for i, n in enumerate(npz_obs)}
    if not all(n in pos for n in obs):
        raise ValueError(f"patch holdout {path} obs_names do not cover slide {slide_id}")
    order = np.array([pos[n] for n in obs], dtype=int)
    return role[order]


def observed_lfc_spac_seen_patch_niche(
    adata,
    gene: str,
    niche_bin: int,
    *,
    holdout_root: Path,
    slide_id: str,
    min_g_cells: int,
    exclude_patch_holdout: bool = True,
    target_gene_names: np.ndarray | None = None,
) -> np.ndarray | None:
    """Dominant KO vs unassigned in niche (prepared ``adata.X`` log-CP10K space)."""
    if "bin_id" not in adata.obs.columns:
        raise KeyError("SPAC obs LFC requires obs['bin_id']")
    canon = adata.obs["perturbation_canon"].astype(str).to_numpy()
    bin_id = adata.obs["bin_id"].to_numpy().astype(int)
    prep_names = np.asarray(adata.var_names).astype(str)
    una_mask = np.isin(canon, list(UNASSIGNED_LABELS | {"unassigned"}))

    ko_idx = np.where((canon == gene) & (bin_id == niche_bin))[0]
    una_b = np.where(una_mask & (bin_id == niche_bin))[0]

    if exclude_patch_holdout:
        role = load_patch_roles(holdout_root, slide_id, adata)
        if role is not None:
            exclude = set(np.where(np.isin(role, (1, 2)) & una_mask)[0].tolist())
            if exclude:
                una_b = np.array([i for i in una_b if i not in exclude], dtype=int)

    if len(ko_idx) < min_g_cells or len(una_b) < min_g_cells:
        return None

    obs_full = pseudobulk_lfc(to_dense(adata[ko_idx].X), to_dense(adata[una_b].X))
    if target_gene_names is None:
        return obs_full
    return to_axis(obs_full, prep_names, np.asarray(target_gene_names, dtype=str))
