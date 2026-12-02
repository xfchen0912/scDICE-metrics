from itertools import product

import pytest

import scdice_metrics
from tests.utils.sampling import categorical_sample, normal_sample, poisson_sample

PCR_COMPARISON_PARAMS = list(product([100], [100], [False, True]))


@pytest.mark.parametrize("n_obs, n_vars, categorical", PCR_COMPARISON_PARAMS)
def test_pcr_comparison(n_obs, n_vars, categorical):
    X_pre = poisson_sample(n_obs, n_vars, seed=0)
    X_post = poisson_sample(n_obs, n_vars, seed=1)
    covariate = categorical_sample(n_obs, int(n_obs / 5)) if categorical else normal_sample(n_obs, seed=0)

    score = scdice_metrics.pcr_comparison(X_pre, X_post, covariate, scale=True)
    assert score >= 0 and score <= 1


def test_pcr_comparison_reuses_pcr_pre():
    X_pre = poisson_sample(80, 20, seed=0)
    X_post = poisson_sample(80, 20, seed=1)
    cov = categorical_sample(80, 4)
    pcr_pre = scdice_metrics.utils.principal_component_regression(X_pre, cov, categorical=True)
    s_uncached = scdice_metrics.pcr_comparison(X_pre, X_post, cov, categorical=True, scale=True)
    s_cached = scdice_metrics.pcr_comparison(X_pre, X_post, cov, categorical=True, scale=True, pcr_pre=pcr_pre)
    assert s_cached == pytest.approx(s_uncached, abs=1e-12)
