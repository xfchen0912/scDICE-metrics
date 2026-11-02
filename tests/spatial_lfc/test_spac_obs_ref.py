from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from scdice_metrics.metrics.spatial_lfc._spac_obs_ref import (
    load_patch_roles,
    observed_lfc_spac_seen_patch_niche,
)


def test_observed_lfc_spac_seen_patch_niche_synthetic(tmp_path: Path) -> None:
    n, g = 12, 5
    X = np.random.RandomState(0).rand(n, g).astype(np.float32)
    adata = ad.AnnData(X=X)
    adata.var_names = [f"g{i}" for i in range(g)]
    adata.obs["perturbation_canon"] = ["unassigned"] * n
    adata.obs["bin_id"] = np.array([1] * 6 + [2] * 6, dtype=int)
    for i in range(3):
        adata.obs.iloc[i, adata.obs.columns.get_loc("perturbation_canon")] = "GeneA"

    spac_root = tmp_path / "spacseq"
    holdout = spac_root / "patch_holdout"
    holdout.mkdir(parents=True)
    (spac_root / "prepared").mkdir()
    np.savez(
        holdout / "1-1.npz",
        obs_name=np.asarray(adata.obs_names, dtype=str),
        role=np.zeros(n, dtype=int),
        subpatch=np.zeros(n, dtype=int),
    )
    assert load_patch_roles(spac_root, "1-1", adata) is not None

    out = observed_lfc_spac_seen_patch_niche(
        adata,
        "GeneA",
        1,
        holdout_root=spac_root,
        slide_id="1-1",
        min_g_cells=2,
        target_gene_names=np.asarray(adata.var_names, dtype=str),
    )
    assert out is not None
    assert out.shape == (g,)
    assert np.isfinite(out).all()
