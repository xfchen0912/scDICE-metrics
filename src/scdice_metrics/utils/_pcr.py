import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax import jit

from scdice_metrics._types import NdArray

from ._pca import pca
from ._utils import one_hot


def principal_component_regression(
    X: NdArray,
    covariate: NdArray,
    categorical: bool = False,
    n_components: int | None = None,
) -> float:
    """Principal component regression (PCR) :cite:p:`buttner2018`.

    Parameters
    ----------
    X
        Array of shape (n_cells, n_features).
    covariate
        Array of shape (n_cells,) or (n_cells, 1) representing batch/covariate values.
    categorical
        If True, batch will be treated as categorical and one-hot encoded.
    n_components:
        Number of components to compute, passed into :func:`~scdice_metrics.utils.pca`.
        If None, all components are used.

    Returns
    -------
    pcr: float
        Principal component regression using the first n_components principal components.
    """
    if len(X.shape) != 2:
        raise ValueError("Dimension mismatch: X must be 2-dimensional.")
    if X.shape[0] != covariate.shape[0]:
        raise ValueError("Dimension mismatch: X and batch must have the same number of samples.")
    pca_results = pca(X, n_components=n_components)

    if categorical:
        codes = np.asarray(pd.Categorical(np.asarray(covariate)).codes, dtype=np.int64)
        n_groups = int(codes.max()) + 1 if codes.size > 0 else 0
        X_pc = np.asarray(pca_results.coordinates, dtype=np.float64)
        var = np.asarray(pca_results.variance, dtype=np.float64)
        if n_groups <= 1 or X_pc.shape[0] == 0:
            return 0.0
        counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
        group_sums = np.zeros((n_groups, X_pc.shape[1]), dtype=np.float64)
        np.add.at(group_sums, codes, X_pc)
        g_mean = X_pc.mean(axis=0)
        total_ss = np.sum((X_pc - g_mean) ** 2, axis=0)
        b_mean = np.divide(
            group_sums,
            counts[:, np.newaxis],
            out=np.zeros_like(group_sums),
            where=counts[:, np.newaxis] > 0,
        )
        between_ss = np.sum(counts[:, np.newaxis] * (b_mean - g_mean) ** 2, axis=0)
        r2 = np.divide(between_ss, total_ss, out=np.zeros_like(total_ss), where=total_ss > 0)
        var_sum = float(np.sum(var))
        return float(np.dot(r2, var) / var_sum) if var_sum > 0 else 0.0

    covariate = np.asarray(covariate).reshape((covariate.shape[0], 1))
    # Center inputs for no intercept
    covariate = covariate - jnp.mean(covariate, axis=0)
    pcr = _pcr(pca_results.coordinates, covariate, pca_results.variance)
    return float(pcr)


@jit
def _pcr(
    X_pca: NdArray,
    covariate: NdArray,
    var: NdArray,
) -> NdArray:
    """Principal component regression.

    Parameters
    ----------
    X_pca
        Array of shape (n_cells, n_components) containing PCA coordinates. Must be standardized.
    covariate
        Array of shape (n_cells, 1) or (n_cells, n_classes) containing batch/covariate values. Must be standardized
        if not categorical (one-hot).
    var
        Array of shape (n_components,) containing the explained variance of each PC.
    """
    residual_sum = jnp.linalg.lstsq(covariate, X_pca)[1]
    total_sum = jnp.sum((X_pca - jnp.mean(X_pca, axis=0, keepdims=True)) ** 2, axis=0)
    r2 = jnp.maximum(0, 1 - residual_sum / total_sum)

    return jnp.dot(jnp.ravel(r2), var) / jnp.sum(var)
