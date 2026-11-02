"""Naive methods scored alongside primary predictions via SpatialLFCBenchmarker."""

from __future__ import annotations

import numpy as np
from scdice_metrics.benchmark import (
    PROTOCOL_SPAC,
    SpacSeenNaiveInputs,
    SpatialLFCBenchmarker,
    SpatialLFCTask,
    augment_task_with_naive,
    naive_predictions_spac_seen,
)


def test_naive_methods_produce_extra_benchmark_rows() -> None:
    rng = np.random.default_rng(0)
    n_genes = 20
    n_src, n_ref = 8, 6
    src = rng.uniform(0, 3, size=(12, n_genes))
    ref = rng.uniform(0, 3, size=(10, n_genes))
    src_rows = np.arange(n_src)
    ref_rows = np.arange(n_ref)
    obs = rng.uniform(-1, 1, size=n_genes)
    pred_primary = rng.uniform(-0.5, 0.5, size=n_genes)
    gene_ids = np.array([f"g{i}" for i in range(n_genes)], dtype=str)

    base = SpatialLFCTask(
        task_id="syn__App__15",
        assay_protocol=PROTOCOL_SPAC,
        gene_ids=gene_ids,
        obs_lfc=obs,
        predicted={"concert_seen": pred_primary},
        gene="App",
        slide="1-1",
        niche_key="15",
    )
    n_inputs = SpacSeenNaiveInputs(
        source_expr_logcp10k=src,
        reference_expr_logcp10k=ref,
        source_row_indices=src_rows,
        reference_row_indices=ref_rows,
    )
    naive_preds = naive_predictions_spac_seen(n_inputs, target_gene="App", n_genes=n_genes)
    task = augment_task_with_naive(base, naive_preds)

    df = SpatialLFCBenchmarker([task], n_boot=0, seed=0).run()
    methods = set(df["method"])
    assert "concert_seen" in methods
    assert "mean_target" in methods
    assert "mean_niche" in methods
    assert "knn_local" in methods
    mt = df[df["method"] == "mean_target"].iloc[0]
    assert np.isfinite(mt["lfc_dist"])
    assert len(methods) == 4
