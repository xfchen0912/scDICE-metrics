from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ._dist import cdist
from ._utils import get_ndarray


@partial(jax.jit, static_argnames=["between_cluster_distances"])
def _silhouette_reduce(
    D_chunk: jnp.ndarray,
    start: int,
    labels: jnp.ndarray,
    label_freqs: jnp.ndarray,
    between_cluster_distances: Literal["nearest", "mean_other", "furthest"] = "nearest",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Accumulate silhouette statistics for vertical chunk of X.

    Follows scikit-learn implementation with default parameter usage ('nearest').

    Additional options enable BRAS compatible usage, addressing specific limitations of using silhouette in the context
     of evaluating data integration (see :func:`~scdice_metrics.metrics.bras` documentation).


    Parameters
    ----------
    D_chunk
        Array of shape (n_chunk_samples, n_samples)
        Precomputed distances for a chunk.
    start
        First index in the chunk.
    labels
        Array of shape (n_samples,)
        Corresponding cluster labels, encoded as {0, ..., n_clusters-1}.
    label_freqs
        Distribution of cluster labels in ``labels``.
    between_cluster_distances
        Method for computing inter-cluster distances.
        - 'nearest': Standard silhouette (distance to nearest cluster)
        - 'mean_other': BRAS-specific (mean distance to all other clusters)
        - 'furthest': BRAS-specific (distance to furthest cluster)

    """
    # accumulate distances from each sample to each cluster
    D_chunk_len = D_chunk.shape[0]

    # If running into memory issues, use fori_loop instead of vmap
    # clust_dists = jnp.zeros((D_chunk_len, len(label_freqs)), dtype=D_chunk.dtype)
    # def _bincount(i, _data):
    #     clust_dists, D_chunk, labels, label_freqs = _data
    #     clust_dists = clust_dists.at[i].set(jnp.bincount(labels, weights=D_chunk[i], length=label_freqs.shape[0]))
    #     return clust_dists, D_chunk, labels, label_freqs

    # clust_dists = jax.lax.fori_loop(
    #     0, D_chunk_len, lambda i, _data: _bincount(i, _data), (clust_dists, D_chunk, labels, label_freqs)
    # )[0]
    clust_dists = jax.vmap(partial(jnp.bincount, length=label_freqs.shape[0]), in_axes=(None, 0))(labels, D_chunk)

    # intra_index selects intra-cluster distances within clust_dists
    intra_index = (jnp.arange(D_chunk_len), jax.lax.dynamic_slice(labels, (start,), (D_chunk_len,)))
    # intra_clust_dists are averaged over cluster size outside this function
    intra_clust_dists = clust_dists[intra_index]

    if between_cluster_distances == "furthest":
        # of the remaining distances we normalise and extract the maximum
        clust_dists = clust_dists.at[intra_index].set(-jnp.inf)
        clust_dists /= label_freqs
        inter_clust_dists = clust_dists.max(axis=1)
    elif between_cluster_distances == "mean_other":
        clust_dists = clust_dists.at[intra_index].set(jnp.nan)
        total_other_dists = jnp.nansum(clust_dists, axis=1)
        total_other_count = jnp.sum(label_freqs) - label_freqs[jax.lax.dynamic_slice(labels, (start,), (D_chunk_len,))]
        inter_clust_dists = total_other_dists / total_other_count
    elif between_cluster_distances == "nearest":
        # of the remaining distances we normalise and extract the minimum
        clust_dists = clust_dists.at[intra_index].set(jnp.inf)
        clust_dists /= label_freqs
        inter_clust_dists = clust_dists.min(axis=1)
    else:
        raise ValueError("Parameter 'between_cluster_distances' must be one of ['nearest', 'mean_other', 'furthest'].")
    return intra_clust_dists, inter_clust_dists


def _pairwise_distances_chunked(
    X: np.ndarray | jnp.ndarray, chunk_size: int, reduce_fn: callable, metric: Literal["euclidean", "cosine"] = "euclidean"
) -> jnp.ndarray:
    """Compute pairwise distances in chunks to reduce memory usage."""
    n_samples = X.shape[0]
    n_chunks = int(np.ceil(n_samples / chunk_size))
    intra_dists_all = []
    inter_dists_all = []
    if metric == "euclidean":
        X_f64 = np.asarray(X, dtype=np.float64)
        x_sq = np.sum(X_f64 * X_f64, axis=1)
        for i in range(n_chunks):
            start = i * chunk_size
            end = min((i + 1) * chunk_size, n_samples)
            sq = x_sq[start:end, np.newaxis] + x_sq[np.newaxis, :] - 2.0 * (X_f64[start:end] @ X_f64.T)
            d_chunk = np.sqrt(np.maximum(sq, 0.0))
            intra_cluster_dists, inter_cluster_dists = reduce_fn(jnp.asarray(d_chunk), start=start)
            intra_dists_all.append(intra_cluster_dists)
            inter_dists_all.append(inter_cluster_dists)
        return jnp.concatenate(intra_dists_all), jnp.concatenate(inter_dists_all)

    X_jnp = jnp.asarray(X)
    for i in range(n_chunks):
        start = i * chunk_size
        end = min((i + 1) * chunk_size, n_samples)
        intra_cluster_dists, inter_cluster_dists = reduce_fn(cdist(X_jnp[start:end], X_jnp, metric=metric), start=start)
        intra_dists_all.append(intra_cluster_dists)
        inter_dists_all.append(inter_cluster_dists)
    return jnp.concatenate(intra_dists_all), jnp.concatenate(inter_dists_all)


def _silhouette_samples_cosine(
    X: np.ndarray,
    labels_codes: np.ndarray,
    label_freqs: np.ndarray,
    between_cluster_distances: Literal["nearest", "mean_other", "furthest"],
    chunk_size: int,
) -> np.ndarray | None:
    """Exact O(NKD) cosine silhouette using unit-normalized cluster sums.

    Returns ``None`` if any row has zero norm so the caller can fall back to the
    pairwise distance path.
    """
    if between_cluster_distances not in ("nearest", "mean_other", "furthest"):
        raise ValueError("Parameter 'between_cluster_distances' must be one of ['nearest', 'mean_other', 'furthest'].")

    X_f64 = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X_f64, axis=1)
    if np.any(norms == 0.0):
        return None

    X_unit = X_f64 / norms[:, np.newaxis]
    n_samples, n_features = X_unit.shape
    n_clusters = len(label_freqs)
    if n_clusters <= 1:
        return np.zeros(n_samples, dtype=np.float64)

    cluster_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
    np.add.at(cluster_sums, labels_codes, X_unit)

    step = max(int(chunk_size), 8192)
    intra_clust_dists = np.empty(n_samples, dtype=np.float64)
    inter_clust_dists = np.empty(n_samples, dtype=np.float64)
    total_n = float(n_samples)
    freqs_f64 = label_freqs.astype(np.float64)

    for start in range(0, n_samples, step):
        end = min(start + step, n_samples)
        chunk_len = end - start
        chunk_labels = labels_codes[start:end]
        row_idx = np.arange(chunk_len)

        dots = X_unit[start:end] @ cluster_sums.T
        # For k == c, self-dot (1.0) cancels with -1 in (n_c - 1) so
        # n_c - dots[i, c] equals sum_{j in c, j != i} (1 - <x_i, x_j>).
        clust_dists = np.maximum(freqs_f64[np.newaxis, :] - dots, 0.0)
        intra_clust_dists[start:end] = clust_dists[row_idx, chunk_labels]

        if between_cluster_distances == "furthest":
            clust_dists[row_idx, chunk_labels] = -np.inf
            clust_dists /= freqs_f64[np.newaxis, :]
            inter_clust_dists[start:end] = clust_dists.max(axis=1)
        elif between_cluster_distances == "mean_other":
            clust_dists[row_idx, chunk_labels] = 0.0
            total_other_dists = clust_dists.sum(axis=1)
            total_other_count = total_n - freqs_f64[chunk_labels]
            inter_clust_dists[start:end] = total_other_dists / total_other_count
        else:  # "nearest"
            clust_dists[row_idx, chunk_labels] = np.inf
            clust_dists /= freqs_f64[np.newaxis, :]
            inter_clust_dists[start:end] = clust_dists.min(axis=1)

    denom = freqs_f64[labels_codes] - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        intra_mean = np.where(denom > 0.0, intra_clust_dists / denom, 0.0)
        sil = np.where(
            denom > 0.0,
            (inter_clust_dists - intra_mean) / np.maximum(intra_mean, inter_clust_dists),
            0.0,
        )
    return np.nan_to_num(sil)


def silhouette_samples(
    X: np.ndarray,
    labels: np.ndarray,
    chunk_size: int = 256,
    metric: Literal["euclidean", "cosine"] = "euclidean",
    between_cluster_distances: Literal["nearest", "mean_other", "furthest"] = "nearest",
) -> np.ndarray:
    """Compute the Silhouette Coefficient for each observation.

    Implements :func:`sklearn.metrics.silhouette_samples`.

    Default parameters ('euclidean', 'nearest') match scIB implementation.

    Additional options enable BRAS compatible usage (see `bras()` documentation).

    Parameters
    ----------
    X
        Array of shape (n_cells, n_features) representing a
        feature array.
    labels
        Array of shape (n_cells,) representing label values
        for each observation.
    chunk_size
        Number of samples to process at a time for distance computation.
    metric
        The distance metric to use. The distance function can be 'euclidean' (default) or 'cosine'.
    between_cluster_distances
        Method for computing inter-cluster distances.
        - 'nearest': Standard silhouette (distance to nearest cluster)
        - 'mean_other': BRAS-specific (mean distance to all other clusters)
        - 'furthest': BRAS-specific (distance to furthest cluster)

    Returns
    -------
    silhouette scores array of shape (n_cells,)
    """
    if X.shape[0] != labels.shape[0]:
        raise ValueError("X and labels should have the same number of samples")
    labels_codes = pd.Categorical(labels).codes
    if metric == "cosine":
        label_freqs_np = np.bincount(labels_codes)
        cosine_res = _silhouette_samples_cosine(
            X,
            labels_codes,
            label_freqs_np,
            between_cluster_distances=between_cluster_distances,
            chunk_size=chunk_size,
        )
        if cosine_res is not None:
            return cosine_res

    labels_jnp = jnp.asarray(labels_codes)
    label_freqs = jnp.bincount(labels_jnp)
    reduce_fn = partial(
        _silhouette_reduce, labels=labels_jnp, label_freqs=label_freqs, between_cluster_distances=between_cluster_distances
    )
    X_jnp = jnp.asarray(X)
    results = _pairwise_distances_chunked(X_jnp, chunk_size=chunk_size, reduce_fn=reduce_fn, metric=metric)
    intra_clust_dists, inter_clust_dists = results
    intra_np = np.asarray(get_ndarray(intra_clust_dists), dtype=np.float64)
    inter_np = np.asarray(get_ndarray(inter_clust_dists), dtype=np.float64)

    denom = np.maximum(np.asarray(get_ndarray(label_freqs), dtype=np.float64)[labels_codes] - 1.0, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        intra_np = np.where(denom > 0.0, intra_np / denom, 0.0)
        sil_samples = np.where(denom > 0.0, (inter_np - intra_np) / np.maximum(intra_np, inter_np), 0.0)
    return np.nan_to_num(sil_samples)
