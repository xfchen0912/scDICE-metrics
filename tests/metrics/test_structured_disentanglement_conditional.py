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