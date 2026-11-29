import numpy as np

import scdice_metrics


def test_conditional_concat_mig_smoke_discrete_conditioning():
    rng = np.random.default_rng(1)
    n = 200
    factor_a = np.repeat([0, 1], n // 2)
    factor_b = np.tile(np.repeat([0, 1], n // 4), 2)

    block_a = factor_a[:, None] + rng.normal(scale=0.05, size=(n, 1))
    block_b = factor_b[:, None] + rng.normal(scale=0.05, size=(n, 1))
    factors = {"factor_a": factor_a, "factor_b": factor_b}
    alignment = {"block_a": "factor_a", "block_b": "factor_b"}
    conditioning = {"factor_a": ["factor_b"], "factor_b": ["factor_a"]}

    out = scdice_metrics.conditional_concat_mig(
        {"block_a": block_a, "block_b": block_b},
        factors,
        alignment,
        conditioning,
        cv_splits=3,
        random_state=0,
    )
    assert out["block_ids"] == ["block_a", "block_b"]
    assert np.isfinite(out["conditional_concat_mig"])
    assert np.all(np.isfinite(out["gap_per_target"]))


def test_conditional_smi_constant_conditional_entropy_is_nan():
    y = np.repeat([0, 1], 50)
    z = y[:, None].astype(float)
    w = y  # H(Y|W) = 0
    factors = {"y": y, "w": w}
    out = scdice_metrics.conditional_smi(
        z,
        y,
        ["w"],
        factors,
        random_state=0,
        cv_splits=3,
    )
    assert np.isnan(out["c_smi"])


def test_conditional_smi_empty_conditioning_falls_back():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 60)
    z = y[:, None].astype(float) + rng.normal(scale=0.05, size=(120, 1))
    factors = {"y": y}
    out = scdice_metrics.conditional_smi(z, y, [], factors, cv_splits=3, random_state=0)
    ref = scdice_metrics.smi(z, y, estimator="classifier", cv_splits=3, random_state=0)
    assert np.isfinite(out["c_smi"])
    assert np.isclose(out["c_smi"], ref["smi"], atol=1e-6)


def test_conditional_smi_unordered_categorical_w_no_spurious_mi():
    rng = np.random.default_rng(42)
    n = 600
    w = rng.integers(0, 12, size=n)
    # Non-monotonic binary target determined (with 15% noise) by parity of unordered category w
    y = (w % 2) ^ (rng.random(n) < 0.15).astype(int)
    z_noise = rng.normal(size=(n, 4))
    factors = {"y": y, "w": w}
    out = scdice_metrics.conditional_smi(z_noise, y, ["w"], factors, cv_splits=3, random_state=0)
    assert np.isfinite(out["c_smi"])
    assert out["c_smi"] < 0.05