"""SPAC-seq smoke golden (optional until eval+rescore on NAS)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scdice_metrics.metrics.spatial_lfc import score_lfc_agreement

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "spac_smoke"
MANIFEST = FIXTURE_DIR / "manifest.json"


@pytest.fixture(scope="module")
def manifest() -> dict:
    if not MANIFEST.is_file():
        pytest.skip(f"missing {MANIFEST} (run SPAC eval+rescore then freeze-spac-golden)")
    return json.loads(MANIFEST.read_text())


def test_spac_golden_scalars(manifest: dict) -> None:
    missing = []
    for item in manifest.get("seen_record_slices", []):
        rec = item["record"]
        npz_path = FIXTURE_DIR / item.get("obs_npz", _spac_npz_name(rec))
        if not npz_path.is_file():
            missing.append(npz_path.name)
            continue
        arrays = np.load(npz_path)
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        obs = np.asarray(arrays["obs_lfc"], dtype=np.float64)
        sc = score_lfc_agreement(pred, obs, n_boot=2, seed=0)
        exp_s = float(rec["lfc_spearman"])
        exp_d = float(rec["lfc_dist"])
        assert sc["spearman"] == pytest.approx(exp_s, abs=1e-5, nan_ok=True)
        assert sc["lfc_dist"] == pytest.approx(exp_d, abs=1e-4, nan_ok=True)
    if missing:
        pytest.skip(f"obs npz missing: {missing}")


def _spac_npz_name(rec: dict) -> str:
    return f"slide_{rec['slide']}__{rec['gene']}__niche_{rec['niche_key']}.npz"
