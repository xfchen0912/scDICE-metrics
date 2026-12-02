import numpy as np
import pytest

import scdice_metrics


def _structured_latent_pair(*, entangled: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 160
    factor_a = np.repeat([0, 1], n // 2)
    factor_b = np.tile(np.repeat([0, 1], n // 4), 2)

    if entangled:
        signal_a = np.column_stack([factor_a, factor_b])
        signal_b = np.column_stack([factor_a, factor_b])
        block_a = signal_a + rng.normal(scale=0.08, size=signal_a.shape)
        block_b = signal_b + rng.normal(scale=0.08, size=signal_b.shape)
    else:
        block_a = factor_a[:, None] + rng.normal(scale=0.05, size=(n, 1))
        block_b = factor_b[:, None] + rng.normal(scale=0.05, size=(n, 1))

    factors = {"factor_a": factor_a, "factor_b": factor_b}
    blocks = {"block_a": block_a, "block_b": block_b}
    alignment = {"block_a": "factor_a", "block_b": "factor_b"}
    return blocks, factors, alignment


def test_smi_binary_signal_beats_noise():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 100)
    signal = scdice_metrics.smi(y[:, None].astype(float), y, estimator="histogram", random_state=0)["smi"]
    noise = scdice_metrics.smi(rng.normal(size=(200, 1)), y, estimator="histogram", random_state=0)["smi"]
    assert signal > noise


def test_smi_constant_target_is_nan():
    y = np.zeros(40, dtype=int)
    latent = np.random.randn(40, 2)
    out = scdice_metrics.smi(latent, y, estimator="histogram")
    assert np.isnan(out["smi"])
    assert np.isnan(out["mi_bits"])
    assert out["h_bits"] == 0.0


def test_concat_mig_disjoint_beats_entangled():
    blocks_good, factors, alignment = _structured_latent_pair(entangled=False)
    blocks_bad, _, _ = _structured_latent_pair(entangled=True)

    good = scdice_metrics.concat_mig(
        blocks_good,
        factors,
        alignment,
        estimator="classifier",
        cv_splits=3,
        random_state=0,
    )
    bad = scdice_metrics.concat_mig(
        blocks_bad,
        factors,
        alignment,
        estimator="classifier",
        cv_splits=3,
        random_state=0,
    )
    assert good["concat_mig"] > bad["concat_mig"]
    assert np.all(good["gap_per_target"] > bad["gap_per_target"])


def test_mi_bits_histogram_in_bits_and_rejects_multivariate():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    z1d = y[:, None].astype(float) + rng.normal(scale=0.01, size=(400, 1))
    out = scdice_metrics.smi(z1d, y, estimator="histogram", random_state=0)
    # 1 bit / 1 bit should be close to 1.0 (not ln(2) ~= 0.693)
    assert out["smi"] > 0.9

    with pytest.raises(ValueError, match="1D latent"):
        scdice_metrics.mi_bits_histogram(np.column_stack([z1d, z1d]), y)


def test_mi_bits_classifier_clamps_zero_proba_instead_of_dropping():
    from sklearn.base import BaseEstimator, ClassifierMixin

    class _ZeroOnWrongClf(ClassifierMixin, BaseEstimator):
        def fit(self, X, y):
            self.classes_ = np.unique(y)
            return self

        def predict_proba(self, X):
            # Predict class 1 with prob 1.0 for every sample -> class 0 gets prob 0.0
            out = np.zeros((len(X), len(self.classes_)), dtype=float)
            out[:, -1] = 1.0
            return out

    y = np.repeat([0, 1], 50)
    z = np.zeros((100, 2), dtype=float)
    mi = scdice_metrics.mi_bits_classifier(z, y, cv_splits=2, classifier=_ZeroOnWrongClf())
    # Must not drop the 0.0-prob errors (which would falsely yield mi == H(Y) == 1.0)
    assert np.isfinite(mi)
    assert mi < -10.0


def test_mi_matrix_smi_diagonal_dominates_when_disjoint():
    blocks, factors, alignment = _structured_latent_pair(entangled=False)
    out = scdice_metrics.mi_matrix_smi(
        blocks,
        factors,
        block_ids=["block_a", "block_b"],
        factor_names=["factor_a", "factor_b"],
        estimator="histogram",
        random_state=0,
    )
    M = out["mi_matrix"]
    assert M[0, 0] > M[0, 1]
    assert M[1, 1] > M[1, 0]

    nsg = scdice_metrics.aligned_specificity_from_matrix(
        M,
        block_ids=out["block_ids"],
        factor_names=out["factor_names"],
        alignment=alignment,
    )
    assert nsg["NSG"] > 0.0


def test_concat_mig_returns_metadata():
    blocks, factors, alignment = _structured_latent_pair(entangled=False)
    out = scdice_metrics.concat_mig(
        blocks,
        factors,
        alignment,
        estimator="histogram",
        random_state=0,
    )
    assert out["estimator"] == "histogram"
    assert set(out) >= {"concat_mig", "block_ids", "factor_names", "gap_per_target"}


def test_mixed_ksg_mi_vectorized_parity():
    import scipy.spatial as ss
    from scipy.special import digamma
    from scdice_metrics.metrics._disentanglement import mixed_ksg_mi

    def _ref_mixed_ksg(x, y, k=5):
        n = len(x)
        x = x.reshape(n, -1)
        y = y.reshape(n, -1)
        data = np.concatenate((x, y), axis=1)
        t_xy, t_x, t_y = ss.cKDTree(data), ss.cKDTree(x), ss.cKDTree(y)
        d = [t_xy.query(pt, k + 1, p=float("inf"))[0][k] for pt in data]
        est = 0.0
        for i in range(n):
            if d[i] == 0:
                lk = len(t_xy.query_ball_point(data[i], 1e-15, p=float("inf")))
                nx = len(t_x.query_ball_point(x[i], 1e-15, p=float("inf")))
                ny = len(t_y.query_ball_point(y[i], 1e-15, p=float("inf")))
            else:
                lk = k
                nx = len(t_x.query_ball_point(x[i], d[i] - 1e-15, p=float("inf")))
                ny = len(t_y.query_ball_point(y[i], d[i] - 1e-15, p=float("inf")))
            est += (digamma(lk) + np.log(n) - digamma(nx) - digamma(ny)) / n
        return float(est)

    rng = np.random.default_rng(42)
    y_1d = rng.integers(0, 4, size=120)
    x = rng.normal(size=(120, 3)) + y_1d[:, None] * 0.8
    # Include exact duplicate rows to exercise knn_distance == 0 branch
    x[:5] = x[0]
    y_1d[:5] = y_1d[0]
    assert mixed_ksg_mi(x, y_1d, k=5) == pytest.approx(_ref_mixed_ksg(x, y_1d, k=5))

    y_2d = np.column_stack([y_1d, rng.integers(0, 3, size=120)])
    assert mixed_ksg_mi(x, y_2d, k=5) == pytest.approx(_ref_mixed_ksg(x, y_2d, k=5))