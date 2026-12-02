"""Naive baseline helpers."""

from __future__ import annotations

import numpy as np
from scdice_metrics.metrics.spatial_lfc import (
    pred_lfc_mean_niche,
    pred_lfc_mean_target,
    pseudobulk_lfc,
)


def test_mean_target_is_zero_lfc() -> None:
    g = np.array(["A", "B", "C"], dtype=str)
    out = pred_lfc_mean_target(np.zeros((3, 3)), "B", g)
    assert out.shape == (3,)
    assert np.all(out == 0.0)


def test_mean_niche_pseudobulk() -> None:
    expr = np.array([[10.0, 20.0], [30.0, 40.0], [5.0, 10.0], [5.0, 10.0]], dtype=np.float64)
    lfc = pred_lfc_mean_niche(expr, np.array([0, 1]), expr, np.array([2, 3]))
    expected = pseudobulk_lfc(expr[[0, 1]], expr[[2, 3]])
    np.testing.assert_allclose(lfc, expected)


def test_naive_lfc_float32_inputs_match_float64():
    from scdice_metrics.metrics.spatial_lfc._naive import pred_lfc_knn_local, pred_lfc_mean_niche

    rng = np.random.default_rng(11)
    src = rng.uniform(0.0, 5.0, size=(20, 8)).astype(np.float32)
    ref = rng.uniform(0.0, 5.0, size=(15, 8)).astype(np.float32)
    s_idx = np.array([1, 3, 5, 7, 9, 11])
    r_idx = np.array([0, 2, 4, 6])
    q = src[s_idx[:2]]

    got_niche = pred_lfc_mean_niche(src, s_idx, ref, r_idx)
    exp_niche = pred_lfc_mean_niche(src.astype(np.float64), s_idx, ref.astype(np.float64), r_idx)
    np.testing.assert_allclose(got_niche, exp_niche, atol=1e-6)

    got_knn = pred_lfc_knn_local(src, q, s_idx, ref, r_idx, k=3)
    exp_knn = pred_lfc_knn_local(src.astype(np.float64), q.astype(np.float64), s_idx, ref.astype(np.float64), r_idx, k=3)
    np.testing.assert_allclose(got_knn, exp_knn, atol=1e-6)
