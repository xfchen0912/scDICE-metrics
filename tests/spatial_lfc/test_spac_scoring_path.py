"""SPAC Poisson-depth + pseudobulk LFC path (synthetic CONCERT parity)."""

from __future__ import annotations

import numpy as np
from scdice_metrics.metrics.spatial_lfc import (
    concert_poisson_depth_to_scoring_space,
    observed_lfc_spac_seen_niche,
    poisson_at_observed_depth,
    pred_lfc_spac_seen_source,
    pseudobulk_lfc,
    raw_counts_to_logcp10k,
    score_lfc_agreement,
    stable_poisson_seed,
)


def test_stable_poisson_seed_deterministic() -> None:
    a = stable_poisson_seed(
        protocol_version="spacseq_poisson_depth_transform_v1",
        eval_unit_id="Agr3__1-1__15",
        method="concert",
    )
    b = stable_poisson_seed(
        protocol_version="spacseq_poisson_depth_transform_v1",
        eval_unit_id="Agr3__1-1__15",
        method="concert",
    )
    c = stable_poisson_seed(
        protocol_version="spacseq_poisson_depth_transform_v1",
        eval_unit_id="Agr3__1-1__15",
        method="kaleido",
    )
    assert a == b
    assert a != c


def test_poisson_depth_reproduces_with_fixed_seed() -> None:
    rng = np.random.default_rng(0)
    raw = rng.poisson(10, size=(4, 6)).astype(np.float64)
    pred = rng.uniform(0.1, 5.0, size=(4, 3))
    cols = np.array([0, 2, 4], dtype=int)
    a = poisson_at_observed_depth(pred, raw, cols, seed=123)
    b = poisson_at_observed_depth(pred, raw, cols, seed=123)
    np.testing.assert_array_equal(a, b)


def test_spac_seen_lfc_synthetic_roundtrip() -> None:
    """End-to-end: Poisson-depth pred + source ref -> pred LFC vs obs LFC."""
    n_src, n_genes = 6, 5
    cols = np.arange(n_genes, dtype=int)
    rng = np.random.default_rng(1)
    raw = rng.poisson(80, size=(n_src, n_genes)).astype(np.float64) + 1.0
    pred_mean = raw * rng.uniform(0.5, 2.0, size=(n_src, n_genes))
    seed = 42
    pred_log = concert_poisson_depth_to_scoring_space(pred_mean, raw, cols, seed)
    ref_log = raw_counts_to_logcp10k(raw)
    src_rows = np.array([0, 1, 2], dtype=int)
    pred_lfc = pred_lfc_spac_seen_source(pred_log, ref_log, src_rows)
    ko = raw_counts_to_logcp10k(rng.poisson(120, size=(3, n_genes)).astype(np.float64) + 1.0)
    una = raw_counts_to_logcp10k(rng.poisson(60, size=(3, n_genes)).astype(np.float64) + 1.0)
    obs_lfc = observed_lfc_spac_seen_niche(ko, una)
    sc = score_lfc_agreement(pred_lfc, obs_lfc, n_boot=0, seed=0)
    assert np.isfinite(sc["spearman"])
    assert np.isfinite(sc["lfc_dist"])
    np.testing.assert_allclose(obs_lfc, pseudobulk_lfc(ko, una), rtol=1e-5)
