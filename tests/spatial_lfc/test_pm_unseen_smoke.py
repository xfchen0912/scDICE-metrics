"""PM cross-slide unseen smoke scalars (CSV parity until vector freeze)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pm_unseen_smoke"
MANIFEST = FIXTURE / "manifest.json"
CSV = (
    Path(__file__).resolve().parents[3]
    / "notebooks/datasets/SpatialPerturb/PMID35290801_Cell2022_Dhainaut-Perturb-map/cohorts/concert/tables/cross_slide_per_record_smoke.csv"
)


@pytest.fixture(scope="module")
def manifest() -> dict:
    if not MANIFEST.is_file():
        pytest.skip("pm_unseen_smoke manifest missing")
    return json.loads(MANIFEST.read_text())


def test_unseen_scalars_match_cross_slide_csv(manifest: dict) -> None:
    if not CSV.is_file():
        pytest.skip("cross_slide_per_record_smoke.csv not in repo")
    csv_rows = list(csv.DictReader(CSV.open()))
    by_gene = {r["perturbation"]: r for r in csv_rows}
    scalars = manifest.get("unseen_record_scalars") or manifest.get("unseen_record_scalars_legacy") or []
    for rec in scalars:
        if "perturbation" in rec:
            rec = {
                "gene": rec["perturbation"],
                "lfc_spearman": rec["lfc_spearman"],
                "lfc_dist": rec["lfc_rmse"],
            }
        row = by_gene.get(rec["gene"])
        assert row is not None, rec["gene"]
        assert float(rec["lfc_spearman"]) == pytest.approx(float(row["lfc_spearman"]), rel=0, abs=1e-12)
        assert float(rec["lfc_dist"]) == pytest.approx(float(row["lfc_rmse"]), rel=0, abs=1e-12)
