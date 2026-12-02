from itertools import product

import numpy as np
import pandas as pd
import pytest
from scib.metrics import pc_regression

import scdice_metrics
from scdice_metrics.utils import get_ndarray
from tests.utils.sampling import categorical_sample, normal_sample, poisson_sample

PCR_PARAMS = list(product([10, 100, 1000], [10, 100, 1000], [False]))
# TODO(martinkim0): Currently not testing categorical covariates because of
# TODO(martinkim0): reproducibility issues with original scib. See comment in PR #16.


@pytest.mark.parametrize("n_obs, n_vars, categorical", PCR_PARAMS)
def test_pcr(n_obs, n_vars, categorical):
    def _test_pcr(n_obs: int, n_vars: int, n_components: int, categorical: bool, eps=1e-3, seed=123):
        X = poisson_sample(n_obs, n_vars, seed=seed)
        covariate = categorical_sample(n_obs, int(n_obs / 5)) if categorical else normal_sample(n_obs, seed=seed)

        pcr_true = pc_regression(
            get_ndarray(X),
            pd.Categorical(get_ndarray(covariate)) if categorical else get_ndarray(covariate),
            n_comps=n_components,
        )
        pcr = scdice_metrics.utils.principal_component_regression(
            X,
            covariate,
            categorical=categorical,
            n_components=n_components,
        )
        assert np.allclose(pcr_true, pcr, atol=eps)

    max_components = min(n_obs, n_vars)
    _test_pcr(n_obs, n_vars, n_components=max_components, categorical=categorical)
    _test_pcr(n_obs, n_vars, n_components=max_components - 1, categorical=categorical)
    _test_pcr(n_obs, n_vars, n_components=int(max_components / 2), categorical=categorical)
    _test_pcr(n_obs, n_vars, n_components=1, categorical=categorical)


def test_pcr_categorical_closed_form_matches_lstsq():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(120, 12))
    cov = np.array(["B0", "B1", "B2", "B3"])[rng.integers(0, 4, size=120)]
    pcr_fast = scdice_metrics.utils.principal_component_regression(X, cov, categorical=True, n_components=6)

    pca_res = scdice_metrics.utils.pca(X, n_components=6)
    X_pc = np.asarray(pca_res.coordinates, dtype=np.float64)
    var = np.asarray(pca_res.variance, dtype=np.float64)
    codes = pd.Categorical(cov).codes
    onehot = np.eye(4)[codes]
    onehot = onehot - onehot.mean(axis=0, keepdims=True)
    Y_c = X_pc - X_pc.mean(axis=0, keepdims=True)
    coef, _, _, _ = np.linalg.lstsq(onehot, Y_c, rcond=None)
    res_sum = np.sum((Y_c - onehot @ coef) ** 2, axis=0)
    tot_sum = np.sum(Y_c**2, axis=0)
    r2 = np.maximum(0.0, 1.0 - res_sum / tot_sum)
    pcr_ref = float(np.dot(r2, var) / np.sum(var))
    assert pcr_fast == pytest.approx(pcr_ref, abs=1e-10)
