"""Effect readout contract matches legacy pseudobulk and spatial LFC formulas."""

from __future__ import annotations

import numpy as np
import pytest

from scdice_metrics.metrics._counterfactual import _pseudobulk_log1p_profile
from scdice_metrics.metrics.effect import (
    EffectReadoutSpec,
    contrast_delta_l1m,
    contrast_lr_ml1,
    counts_to_log1p_normalized,
    effect_contrast,
    profile_l1m,
    profile_ml1,
)
from scdice_metrics.metrics.spatial_lfc._core import pseudobulk_lfc


def test_profile_l1m_matches_counterfactual_helper():
    rng = np.random.default_rng(0)
    log1p = np.log1p(rng.uniform(0, 5, size=(40, 12)))
    expected = _pseudobulk_log1p_profile(log1p, name="cells")
    assert np.allclose(profile_l1m(log1p), expected, rtol=0, atol=1e-12)


def test_lr_ml1_matches_pseudobulk_lfc():
    rng = np.random.default_rng(1)
    pert = np.log1p(rng.uniform(0, 8, size=(25, 50)))
    ctrl = np.log1p(rng.uniform(0, 8, size=(30, 50)))
    legacy = pseudobulk_lfc(pert, ctrl)
    ours = contrast_lr_ml1(pert, ctrl)
    assert np.allclose(legacy, ours, rtol=0, atol=1e-12)


def test_effect_spec_dispatch():
    rng = np.random.default_rng(2)
    a = np.log1p(rng.uniform(0, 3, size=(10, 8)))
    b = np.log1p(rng.uniform(0, 3, size=(12, 8)))
    sp = EffectReadoutSpec(profile="log_mean_log1p_normalized")
    pb = EffectReadoutSpec(profile="log1p_mean_normalized")
    assert np.allclose(effect_contrast(a, b, sp), contrast_lr_ml1(a, b))
    assert np.allclose(effect_contrast(a, b, pb), contrast_delta_l1m(a, b))


def test_counts_to_log1p_roundtrip_for_l1m():
    rng = np.random.default_rng(3)
    counts = rng.integers(0, 50, size=(15, 20)).astype(np.float64)
    log1p = counts_to_log1p_normalized(counts)
    direct = profile_l1m(log1p)
    from_rates = np.log1p(
        (counts / counts.sum(axis=1, keepdims=True).clip(min=1e-8) * 10_000).mean(axis=0)
    )
    assert np.allclose(direct, from_rates, rtol=0, atol=1e-10)


def test_ml1_is_not_l1m():
    cells = np.array([[0.0, 10.0], [2.0, 8.0]])
    assert not np.allclose(profile_ml1(cells), profile_l1m(cells), atol=1e-3)


def test_invalid_spec_rejects_bad_epsilon():
    with pytest.raises(ValueError):
        EffectReadoutSpec(profile="log_mean_log1p_normalized", epsilon=0.0)


def test_sparse_vs_dense_effect_readout_parity():
    from scipy import sparse

    rng = np.random.default_rng(7)
    counts_dense = np.where(rng.random((35, 16)) < 0.7, 0.0, rng.integers(1, 30, size=(35, 16))).astype(np.float32)
    counts_csr = sparse.csr_matrix(counts_dense)

    norm_dense = counts_to_log1p_normalized(counts_dense)
    norm_csr = counts_to_log1p_normalized(counts_csr)
    assert np.allclose(norm_csr, norm_dense, atol=1e-12)

    log1p_csr = sparse.csr_matrix(norm_dense)
    assert np.allclose(profile_ml1(log1p_csr), profile_ml1(norm_dense), atol=1e-12)
    assert np.allclose(profile_l1m(log1p_csr), profile_l1m(norm_dense), atol=1e-12)
