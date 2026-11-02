"""SpatialLFCBenchmarker vs git golden fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scdice_metrics.benchmark import (
    PROTOCOL_PERTURBMAP,
    PROTOCOL_SPAC,
    SpatialLFCBenchmarker,
    SpatialLFCTask,
)

PM_DIR = Path(__file__).resolve().parent / "fixtures" / "pm_smoke"
SPAC_DIR = Path(__file__).resolve().parent / "fixtures" / "spac_smoke"


def test_spatial_lfc_benchmarker_is_public_api() -> None:
    import scdice_metrics.benchmark as benchmark

    assert benchmark.SpatialLFCBenchmarker is SpatialLFCBenchmarker
    assert benchmark.SpatialLFCTask is SpatialLFCTask


def _load_pm_tasks() -> list[SpatialLFCTask]:
    manifest = json.loads((PM_DIR / "manifest.json").read_text())
    tasks: list[SpatialLFCTask] = []
    for item in manifest["seen_record_slices"]:
        rec = item["record"]
        npz = PM_DIR / item["obs_npz"]
        if not npz.is_file():
            continue
        arrays = np.load(npz)
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        n = pred.size
        gene_ids = np.array([f"g{i}" for i in range(n)], dtype=str)
        tasks.append(
            SpatialLFCTask(
                task_id=f"{rec['gene']}__slide_{rec['slide']}__{rec['niche_key']}",
                assay_protocol=PROTOCOL_PERTURBMAP,
                gene_ids=gene_ids,
                obs_lfc=np.asarray(arrays["obs_lfc_reported"], dtype=np.float64),
                obs_lfc_harness=np.asarray(arrays["obs_lfc_harness"], dtype=np.float64),
                predicted={"concert": pred},
                gene=str(rec["gene"]),
                slide=str(rec["slide"]),
                niche_key=str(rec["niche_key"]),
                regime="seen",
                cohort_ids=("local_smoke_pm",),
            )
        )
    return tasks


def _load_spac_tasks() -> list[SpatialLFCTask]:
    manifest = json.loads((SPAC_DIR / "manifest.json").read_text())
    tasks: list[SpatialLFCTask] = []
    for item in manifest.get("seen_record_slices", []):
        rec = item["record"]
        npz = SPAC_DIR / item.get("obs_npz", "")
        if not npz.is_file():
            continue
        arrays = np.load(npz)
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        n = pred.size
        gene_ids = np.array([f"g{i}" for i in range(n)], dtype=str)
        tasks.append(
            SpatialLFCTask(
                task_id=f"{rec['gene']}__slide_{rec['slide']}__niche_{rec['niche_key']}",
                assay_protocol=PROTOCOL_SPAC,
                gene_ids=gene_ids,
                obs_lfc=np.asarray(arrays["obs_lfc"], dtype=np.float64),
                predicted={"concert_seen": pred},
                gene=str(rec["gene"]),
                slide=str(rec["slide"]),
                niche_key=str(rec["niche_key"]),
                regime="seen",
                cohort_ids=("local_smoke_spac_1-1",),
            )
        )
    return tasks


@pytest.fixture(scope="module")
def pm_manifest() -> dict:
    p = PM_DIR / "manifest.json"
    if not p.is_file():
        pytest.skip("pm_smoke manifest missing")
    return json.loads(p.read_text())


@pytest.fixture(scope="module")
def spac_manifest() -> dict:
    p = SPAC_DIR / "manifest.json"
    if not p.is_file():
        pytest.skip("spac_smoke manifest missing")
    return json.loads(p.read_text())


def test_benchmarker_pm_matches_golden(pm_manifest: dict) -> None:
    tasks = _load_pm_tasks()
    if not tasks:
        pytest.skip("pm obs npz missing")
    df = SpatialLFCBenchmarker(tasks, n_boot=2, seed=0).run()
    by_key = {
        (r["gene"], r["niche_key"], r["reference_mode"]): r
        for _, r in df.iterrows()
    }
    for item in pm_manifest["seen_record_slices"]:
        rec = item["record"]
        row_r = by_key.get((rec["gene"], rec["niche_key"], "disjoint_reported"))
        row_h = by_key.get((rec["gene"], rec["niche_key"], "harness_niche_control"))
        if row_r is None:
            continue
        assert row_r["lfc_spearman"] == pytest.approx(rec["lfc_spearman"], abs=1e-6, nan_ok=True)
        assert row_r["lfc_dist"] == pytest.approx(rec["lfc_dist"], abs=1e-5, nan_ok=True)
        if row_h is not None:
            assert row_h["lfc_spearman"] == pytest.approx(rec["lfc_spearman_harness"], abs=1e-6, nan_ok=True)
            assert row_h["lfc_dist"] == pytest.approx(rec["lfc_dist_harness"], abs=1e-5, nan_ok=True)


def test_benchmarker_spac_matches_golden(spac_manifest: dict) -> None:
    tasks = _load_spac_tasks()
    if not tasks:
        pytest.skip("spac obs npz missing")
    df = SpatialLFCBenchmarker(tasks, n_boot=2, seed=0).run()
    by_key = {(r["gene"], r["niche_key"]): r for _, r in df.iterrows()}
    for item in spac_manifest.get("seen_record_slices", []):
        rec = item["record"]
        row = by_key.get((rec["gene"], rec["niche_key"]))
        if row is None:
            continue
        assert row["lfc_spearman"] == pytest.approx(float(rec["lfc_spearman"]), abs=1e-5, nan_ok=True)
        assert row["lfc_dist"] == pytest.approx(float(rec["lfc_dist"]), abs=1e-4, nan_ok=True)


def test_task_rejects_mismatched_pred_length() -> None:
    g = np.array(["a", "b"], dtype=str)
    with pytest.raises(ValueError, match="pred length"):
        SpatialLFCTask(
            task_id="t",
            assay_protocol=PROTOCOL_SPAC,
            gene_ids=g,
            obs_lfc=np.zeros(2),
            predicted={"m": np.zeros(3)},
        )


@pytest.mark.parametrize("gene_ids", [["a", "a"], ["a", ""]])
def test_task_rejects_invalid_gene_axis(gene_ids: list[str]) -> None:
    with pytest.raises(ValueError, match="gene_ids"):
        SpatialLFCTask(
            task_id="t",
            assay_protocol=PROTOCOL_SPAC,
            gene_ids=np.asarray(gene_ids, dtype=str),
            obs_lfc=np.zeros(2),
            predicted={"m": np.zeros(2)},
        )
