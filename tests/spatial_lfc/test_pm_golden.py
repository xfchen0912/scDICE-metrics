"""PM smoke golden: agreement math matches CONCERT-rescore scalars."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scdice_metrics.metrics.spatial_lfc import pseudobulk_lfc, score_lfc_agreement

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "pm_smoke"
MANIFEST = FIXTURE_DIR / "manifest.json"


@pytest.fixture(scope="module")
def manifest() -> dict:
    if not MANIFEST.is_file():
        pytest.skip(f"missing {MANIFEST}")
    return json.loads(MANIFEST.read_text())


def test_pred_vector_lengths(manifest: dict) -> None:
    for item in manifest["seen_record_slices"]:
        rec = item["record"]
        npz_name = item.get("obs_npz") or f"slide_{rec['slide']}__{rec['gene']}__{str(rec['niche_key']).replace(':', '-')}.npz"
        npz = FIXTURE_DIR / npz_name
        if npz.is_file():
            pred = np.load(npz)["pred_lfc"]
        else:
            pred = item["pred_slice"]["pred_lfc"]
        assert len(pred) == rec["n_scored_genes"]


def test_golden_concert_scalars(manifest: dict) -> None:
    """Requires obs vectors written by preexperiment.py freeze-pm-golden --with-obs."""
    missing = []
    for item in manifest["seen_record_slices"]:
        rec = item["record"]
        npz = FIXTURE_DIR / (item.get("obs_npz") or f"slide_{rec['slide']}__{rec['gene']}__{rec['niche_key'].replace(':', '-')}.npz")
        if not npz.is_file():
            missing.append(key)
            continue
        arrays = np.load(npz)
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        obs_h = np.asarray(arrays["obs_lfc_harness"], dtype=np.float64)
        obs = np.asarray(arrays["obs_lfc_reported"], dtype=np.float64)

        sc_h = score_lfc_agreement(pred, obs_h, n_boot=2, seed=0)
        sc_r = score_lfc_agreement(pred, obs, n_boot=2, seed=0)

        assert sc_h["spearman"] == pytest.approx(rec["lfc_spearman_harness"], abs=1e-6, nan_ok=True)
        assert sc_h["lfc_dist"] == pytest.approx(rec["lfc_dist_harness"], abs=1e-5, nan_ok=True)
        assert sc_r["spearman"] == pytest.approx(rec["lfc_spearman"], abs=1e-6, nan_ok=True)
        assert sc_r["lfc_dist"] == pytest.approx(rec["lfc_dist"], abs=1e-5, nan_ok=True)

    if missing:
        pytest.skip(f"obs npz not frozen yet: {missing[:3]} ... run freeze-pm-golden --with-obs")


def test_pseudobulk_lfc_sanity() -> None:
    pert = np.array([[10.0, 20.0], [30.0, 40.0]])
    ntc = np.array([[5.0, 10.0], [5.0, 10.0]])
    out = pseudobulk_lfc(pert, ntc, eps=1e-6)
    expected = np.log(np.array([20.0, 30.0]) + 1e-6) - np.log(np.array([5.0, 10.0]) + 1e-6)
    np.testing.assert_allclose(out, expected)
