"""Recompute PM obs LFC via scDICE port; requires NAS prepared h5ad."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scdice_metrics.metrics.spatial_lfc import (
    observed_lfc_pm,
    observed_lfc_pm_niche,
    to_axis,
)

NAS_PM = Path(
    "/mnt/TrueNas/project/chenxufeng/Data/Perturb_Data/spatial/"
    "PMID35290801_Cell2022_Dhainaut-Perturb-map/CONCERT_data"
)
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pm_smoke"
MIN_G = 5


@pytest.mark.smoke
def test_pm_reported_obs_matches_golden_npz() -> None:
    if not NAS_PM.is_dir():
        pytest.skip("NAS PM CONCERT_data not mounted")
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    anndata = pytest.importorskip("anndata")

    for item in manifest["seen_record_slices"]:
        rec = item["record"]
        npz_path = FIXTURE / item["obs_npz"]
        if not npz_path.is_file():
            pytest.skip(f"missing {npz_path}")
        golden_obs = np.load(npz_path)["obs_lfc_reported"]

        slide = rec["slide"]
        h5 = NAS_PM / f"perturbmap/prepared/slide_{slide}.h5ad"
        if not h5.is_file():
            pytest.skip(f"missing {h5}")

        adata = anndata.read_h5ad(h5)
        train_hvg = NAS_PM / "runs/perturb_map_seen_smoke/hvg_gene_names.txt"
        axis = np.asarray([ln.strip() for ln in train_hvg.read_text().splitlines() if ln.strip()])
        full, _info = observed_lfc_pm(adata, rec["gene"], rec["niche_key"], MIN_G)
        assert full is not None
        obs = to_axis(full, np.asarray(adata.var_names), axis)
        mask = np.isfinite(golden_obs) & np.isfinite(obs)
        assert mask.sum() > 100
        np.testing.assert_allclose(obs[mask], golden_obs[mask], rtol=0, atol=1e-5)


@pytest.mark.smoke
def test_pm_harness_obs_matches_golden_npz() -> None:
    if not NAS_PM.is_dir():
        pytest.skip("NAS PM CONCERT_data not mounted")
    manifest = json.loads((FIXTURE / "manifest.json").read_text())
    anndata = pytest.importorskip("anndata")

    item = manifest["seen_record_slices"][0]
    rec = item["record"]
    npz_path = FIXTURE / item["obs_npz"]
    golden_h = np.load(npz_path)["obs_lfc_harness"]

    adata = anndata.read_h5ad(NAS_PM / f"perturbmap/prepared/slide_{rec['slide']}.h5ad")
    train_hvg = NAS_PM / "runs/perturb_map_seen_smoke/hvg_gene_names.txt"
    axis = np.asarray([ln.strip() for ln in train_hvg.read_text().splitlines() if ln.strip()])
    niche_bin = int(str(rec["niche_key"]).split(":")[0])
    full = observed_lfc_pm_niche(adata, rec["gene"], niche_bin, MIN_G)
    assert full is not None
    obs = to_axis(full, np.asarray(adata.var_names), axis)
    mask = np.isfinite(golden_h) & np.isfinite(obs)
    np.testing.assert_allclose(obs[mask], golden_h[mask], rtol=0, atol=1e-5)
