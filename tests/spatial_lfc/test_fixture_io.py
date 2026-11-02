"""Golden fixture manifest -> SpatialLFCTask loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scdice_metrics.benchmark import SpatialLFCBenchmarker, load_tasks_from_fixture_dir

FIX = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.parametrize(
    "subdir,min_tasks",
    [
        ("pm_smoke", 1),
        ("spac_smoke", 1),
        ("pm_unseen_smoke", 1),
    ],
)
def test_load_tasks_from_fixture_dir(subdir: str, min_tasks: int) -> None:
    d = FIX / subdir
    if not (d / "manifest.json").is_file():
        pytest.skip(f"missing {d / 'manifest.json'}")
    tasks = load_tasks_from_fixture_dir(d)
    assert len(tasks) >= min_tasks
    assert tasks[0].predicted


def test_fixture_io_scores_match_manifest_pm_unseen() -> None:
    d = FIX / "pm_unseen_smoke"
    manifest = json.loads((d / "manifest.json").read_text())
    if not manifest.get("unseen_record_slices"):
        pytest.skip("no unseen slices")
    tasks = load_tasks_from_fixture_dir(d)
    df = SpatialLFCBenchmarker(tasks, n_boot=2, seed=0).run()
    by_gene = {r["gene"]: r for _, r in df.iterrows()}
    for item in manifest["unseen_record_slices"]:
        rec = item["record"]
        row = by_gene[rec["gene"]]
        assert row["lfc_spearman"] == pytest.approx(rec["lfc_spearman"], abs=1e-5)
