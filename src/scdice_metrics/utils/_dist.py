from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np


@jax.jit
def _euclidean_distance(x: np.array, y: np.array) -> float:
    dist = jnp.sqrt(jnp.sum((x - y) ** 2))
    return dist


@jax.jit
def _cosine_distance(x: np.array, y: np.array) -> float:
    xy = jnp.dot(x, y)
    xx = jnp.dot(x, x)
    yy = jnp.dot(y, y)
    dist = 1.0 - xy / jnp.sqrt(xx * yy)
    # Clip the result to avoid rounding error
    return jnp.clip(dist, 0.0, 2.0)


@partial(jax.jit, static_argnames=["metric"])
def cdist(x: np.ndarray, y: np.ndarray, metric: Literal["euclidean", "cosine"] = "euclidean") -> jnp.ndarray:
    """Jax implementation of :func:`scipy.spatial.distance.cdist`.

    Uses euclidean distance by default, cosine distance is also available.

    Parameters
    ----------
    x
        Array of shape (n_cells_a, n_features)
    y
        Array of shape (n_cells_b, n_features)
    metric
        The distance metric to use. The distance function can be 'euclidean' (default) or 'cosine'.

    Returns
    -------
    dist
        Array of shape (n_cells_a, n_cells_b)
    """
    if metric not in ["euclidean", "cosine"]:
        raise ValueError("Invalid metric choice, must be one of ['euclidean' or 'cosine'].")
    if metric == "cosine":
        x_norm = jnp.linalg.norm(x, axis=1, keepdims=True)
        y_norm = jnp.linalg.norm(y, axis=1, keepdims=True)
        sim = (x @ y.T) / (x_norm * y_norm.T)
        return jnp.clip(1.0 - sim, 0.0, 2.0)
    diff = x[:, jnp.newaxis, :] - y[jnp.newaxis, :, :]
    return jnp.sqrt(jnp.sum(diff * diff, axis=-1))


@jax.jit
def _sqeuclidean_cdist(x: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    """Squared Euclidean pairwise distance without float32 cancellation."""
    diff = x[:, jnp.newaxis, :] - y[jnp.newaxis, :, :]
    return jnp.sum(diff * diff, axis=-1)


@jax.jit
def pdist_squareform(X: np.ndarray) -> jnp.ndarray:
    """Jax implementation of :func:`scipy.spatial.distance.pdist` and :func:`scipy.spatial.distance.squareform`.

    Uses euclidean distance.

    Parameters
    ----------
    X
        Array of shape (n_cells, n_features)

    Returns
    -------
    dist
        Array of shape (n_cells, n_cells)
    """
    n_cells = X.shape[0]
    inds = jnp.triu_indices(n_cells)

    def _body_fn(X, i_j):
        i, j = i_j
        return X, _euclidean_distance(X[i], X[j])

    dist_mat = jnp.zeros((n_cells, n_cells))
    dist_mat = dist_mat.at[inds].set(jax.lax.scan(_body_fn, X, (inds[0], inds[1]))[1])
    dist_mat = jnp.maximum(dist_mat, dist_mat.T)
    return dist_mat
