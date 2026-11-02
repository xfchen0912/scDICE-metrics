"""PM unseen smoke: vector golden + scalar parity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scdice_metrics.benchmark import PROTOCOL_PERTURBMAP, SpatialLFCBenchmarker, SpatialLFCTask

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "pm_unseen_smoke"
MANIFEST = FIXTURE / "manifest.json"

@pytest.fixture(scope="module")
def manifest() -> dict:
    if not MANIFEST.is_file():
        pytest.skip("pm_unseen_smoke manifest missing")
    return json.loads(MANIFEST.read_text())


def test_pm_unseen_golden_vectors(manifest: dict) -> None:
    slices = manifest.get("unseen_record_slices") or []
    if not slices:
        pytest.skip("no unseen_record_slices (run freeze-pm-unseen-golden --with-obs)")
    tasks = []
    for item in slices:
        rec = item["record"]
        npz_path = FIXTURE / item.get("obs_npz", "")
        if not npz_path.is_file():
            continue
        arrays = np.load(npz_path)
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        n = pred.size
        gene_ids = np.array([f"g{i}" for i in range(n)], dtype=str)
        tasks.append(
            SpatialLFCTask(
                task_id=f"{rec['gene']}__slide_{rec['slide']}__unseen",
                assay_protocol=PROTOCOL_PERTURBMAP,
                gene_ids=gene_ids,
                obs_lfc=np.asarray(arrays["obs_lfc"], dtype=np.float64),
                predicted={"concert": pred},
                gene=rec["gene"],
                slide=str(rec["slide"]),
                niche_key=str(rec.get("niche_key", "")),
                regime="unseen",
                cohort_ids=("local_smoke_2",),
            )
        )
    if not tasks:
        pytest.skip("pm unseen obs npz missing")

    df = SpatialLFCBenchmarker(tasks, n_boot=2, seed=0).run()
    by_gene = {r["gene"]: r for _, r in df.iterrows()}
    for item in slices:
        rec = item["record"]
        row = by_gene.get(rec["gene"])
        if row is None:
            continue
        assert row["lfc_spearman"] == pytest.approx(rec["lfc_spearman"], abs=1e-5, nan_ok=True)
        assert row["lfc_dist"] == pytest.approx(rec["lfc_dist"], abs=1e-4, nan_ok=True)
