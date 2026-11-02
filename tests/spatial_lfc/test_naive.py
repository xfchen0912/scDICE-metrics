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
