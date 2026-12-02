"""Metrics for cell-type-specific OOD swap prediction."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from scdice_metrics.metrics._perturbation import pearson_delta_reference_metrics

try:
    import scipy.sparse as sp
except ImportError:  # pragma: no cover
    sp = None  # type: ignore[assignment]


# utilities


def _is_sparse(X: Any) -> bool:
    return sp is not None and sp.issparse(X)


def _asarray_1d(x: np.ndarray, *, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _n_features(X: Any, *, name: str) -> int:
    if not hasattr(X, "shape"):
        raise TypeError(f"{name} must be an array-like object with a shape attribute.")
    shape = X.shape
    if len(shape) == 1:
        return int(shape[0])
    if len(shape) == 2:
        return int(shape[1])
    raise ValueError(f"{name} must be one- or two-dimensional.")


def _validate_feature_dimensions(*arrays: tuple[Any, str]) -> None:
    if not arrays:
        return
    n_features = _n_features(arrays[0][0], name=arrays[0][1])
    for arr, arr_name in arrays[1:]:
        if _n_features(arr, name=arr_name) != n_features:
            raise ValueError(
                f"{arr_name} feature count ({_n_features(arr, name=arr_name)}) "
                f"does not match {arrays[0][1]} ({n_features})."
            )


def _mean_profile(X: Any, *, name: str) -> np.ndarray:
    """Return a dense gene profile from a vector or cell matrix."""
    if not hasattr(X, "shape"):
        raise TypeError(f"{name} must be an array-like object with a shape attribute.")

    shape = X.shape
    if len(shape) == 1:
        return _asarray_1d(np.asarray(X), name=name)
    if len(shape) != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")

    if shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")

    if _is_sparse(X):
        if not np.all(np.isfinite(X.data)):
            raise ValueError(f"{name} contains non-finite values.")
        profile = np.asarray(X.mean(axis=0)).ravel().astype(np.float64, copy=False)
    else:
        arr = np.asarray(X)
        profile = arr.mean(axis=0, dtype=np.float64)

    profile = np.asarray(profile, dtype=float).ravel()
    if profile.size == 0 or not np.all(np.isfinite(profile)):
        raise ValueError(f"{name} contains non-finite values.")
    return profile


def _to_dense_cells(
    X: Any,
    *,
    name: str,
    max_cells: int | None,
    random_state: int,
) -> np.ndarray:
    """Validate, optionally subsample rows, then densify cell-level input."""
    if not hasattr(X, "shape") or len(X.shape) != 2:
        raise ValueError(f"{name} must be a two-dimensional cell matrix.")

    n_cells = int(X.shape[0])
    if n_cells == 0:
        raise ValueError(f"{name} must not be empty.")

    if max_cells is not None and n_cells > max_cells:
        rng = np.random.default_rng(random_state)
        indices = np.sort(rng.choice(n_cells, size=max_cells, replace=False))
        subset = X[indices]
    else:
        subset = X

    if _is_sparse(subset):
        dense = np.asarray(subset.toarray(), dtype=float)
    else:
        dense = np.asarray(subset, dtype=float)

    if not np.all(np.isfinite(dense)):
        raise ValueError(f"{name} contains non-finite values.")
    return dense


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("Pearson inputs must have the same shape.")
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float(np.nan)
    return float(stats.pearsonr(x, y)[0])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("Spearman inputs must have the same shape.")
    if x.size < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return float(np.nan)
    return float(stats.spearmanr(x, y).correlation)


def _safe_cosine(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom == 0.0:
        return float(np.nan)
    return float(np.dot(x, y) / denom)


def _resolve_gene_indices(gene_indices: np.ndarray | None, n_genes: int) -> slice | np.ndarray:
    if gene_indices is None:
        return slice(None)
    idx = np.asarray(gene_indices, dtype=int).ravel()
    if idx.size == 0:
        raise ValueError("gene_indices must not be empty when provided.")
    if np.any(idx < 0) or np.any(idx >= n_genes):
        raise ValueError("gene_indices contains out-of-range positions.")
    return idx


def _subset_profile(profile: np.ndarray, gene_indices: np.ndarray | None) -> np.ndarray:
    idx = _resolve_gene_indices(gene_indices, profile.size)
    return profile[idx]


def _delta_profiles(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    gene_indices: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    obs = _subset_profile(_mean_profile(observed, name="observed"), gene_indices)
    pred = _subset_profile(_mean_profile(predicted, name="predicted"), gene_indices)
    ref = _subset_profile(_mean_profile(reference, name="reference"), gene_indices)
    _validate_feature_dimensions(
        (obs, "observed profile"),
        (pred, "predicted profile"),
        (ref, "reference profile"),
    )
    return obs - ref, pred - ref, obs


# pseudobulk metrics


def pseudobulk_pearson(
    observed: Any,
    predicted: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    obs = _subset_profile(_mean_profile(observed, name="observed"), gene_indices)
    pred = _subset_profile(_mean_profile(predicted, name="predicted"), gene_indices)
    _validate_feature_dimensions((obs, "observed profile"), (pred, "predicted profile"))
    return _safe_pearson(obs, pred)


def pseudobulk_spearman(
    observed: Any,
    predicted: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    obs = _subset_profile(_mean_profile(observed, name="observed"), gene_indices)
    pred = _subset_profile(_mean_profile(predicted, name="predicted"), gene_indices)
    _validate_feature_dimensions((obs, "observed profile"), (pred, "predicted profile"))
    return _safe_spearman(obs, pred)


def pseudobulk_rmse(
    observed: Any,
    predicted: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    obs = _subset_profile(_mean_profile(observed, name="observed"), gene_indices)
    pred = _subset_profile(_mean_profile(predicted, name="predicted"), gene_indices)
    _validate_feature_dimensions((obs, "observed profile"), (pred, "predicted profile"))
    return float(np.sqrt(np.mean((obs - pred) ** 2)))


def pseudobulk_mae(
    observed: Any,
    predicted: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    obs = _subset_profile(_mean_profile(observed, name="observed"), gene_indices)
    pred = _subset_profile(_mean_profile(predicted, name="predicted"), gene_indices)
    _validate_feature_dimensions((obs, "observed profile"), (pred, "predicted profile"))
    return float(np.mean(np.abs(obs - pred)))


# delta/effect metrics


def systema_pearson_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    top_k: int = 20,
) -> dict[str, float]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    obs = _mean_profile(observed, name="observed")
    pred = _mean_profile(predicted, name="predicted")
    ref = _mean_profile(reference, name="reference")
    _validate_feature_dimensions(
        (obs, "observed profile"),
        (pred, "predicted profile"),
        (ref, "reference profile"),
    )

    delta_true = obs - ref
    k_eff = min(top_k, obs.size)
    top_idx = np.argsort(-np.abs(delta_true))[:k_eff]

    raw = pearson_delta_reference_metrics(obs, pred, ref, top20_de_idxs=top_idx)
    out = {"all_genes": float(raw["corr_all_allpert"])}
    top_key = f"top{top_k}_true_effect"
    if "corr_20de_allpert" in raw:
        out[top_key] = float(raw["corr_20de_allpert"])
    return out


def systema_reference_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    template: Any | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    """Systema's PearsonΔ with the reference shifted by a shared response template.

    Systema ("beyond systematic variation", Vinas Torne et al., *Nat. Biotechnol.* 2025)
    recommends moving the reference from the control centroid to the **perturbed
    centroid** `O_pert`, the average of the training perturbations' centroids. Subtracting
    an additive shift ``template`` from ``reference`` is equivalent for the delta metric::

        (X - (reference + template)) == (X - reference) - template

    so the Pearson correlation is computed between
    ``(Δ_true - template)`` and ``(Δ_pred - template)``, i.e. on the part of the response
    that is *not* explained by the shared/systematic component.

    ``template`` is a per-gene vector (e.g. the cross-context average response). When it is
    ``None`` the metric degenerates to the plain control-referenced
    :func:`systema_pearson_delta_metrics`.

    Two top-k gene subsets are reported:

    * ``top{k}_true_effect`` — selected by the *un-shifted* ``|Δ_true|``, matching
      Systema's convention of reusing the control-vs-perturbed DE gene list.
    * ``top{k}_specific_effect`` — selected by ``|Δ_true - template|``, i.e. by the
      perturbation-*specific* effect. When a dataset is template-dominated (the shared
      response dwarfs the context-specific part) the raw DE list is mostly template genes,
      so the residual signal left after the reference shift is small and the first variant
      can even go negative for a no-skill predictor. The specific-selection variant avoids
      this and is the more informative one in that regime (see
      ``scDICE-pipeline/docs/ood_kaleido_evaluation_findings.md`` §4.6.7).
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    obs = _mean_profile(observed, name="observed")
    pred = _mean_profile(predicted, name="predicted")
    ref = _mean_profile(reference, name="reference")
    _validate_feature_dimensions(
        (obs, "observed profile"),
        (pred, "predicted profile"),
        (ref, "reference profile"),
    )

    delta_true = obs - ref
    k_eff = min(top_k, obs.size)

    shifted_reference = ref
    delta_specific = delta_true
    if template is not None:
        template_arr = np.asarray(template, dtype=float).ravel()
        if template_arr.size != obs.size:
            raise ValueError(
                f"template has {template_arr.size} genes but the profiles have {obs.size}."
            )
        shifted_reference = ref + template_arr
        delta_specific = delta_true - template_arr

    top_raw = np.argsort(-np.abs(delta_true))[:k_eff]
    top_specific = np.argsort(-np.abs(delta_specific))[:k_eff]

    raw = pearson_delta_reference_metrics(obs, pred, shifted_reference, top20_de_idxs=top_raw)
    specific = pearson_delta_reference_metrics(
        obs, pred, shifted_reference, top20_de_idxs=top_specific
    )
    out = {"all_genes": float(raw["corr_all_allpert"])}
    if "corr_20de_allpert" in raw:
        out[f"top{top_k}_true_effect"] = float(raw["corr_20de_allpert"])
        out[f"top{top_k}_specific_effect"] = float(specific["corr_20de_allpert"])
    return out


def _unavailable_reference_delta_metrics(*, top_k: int) -> dict[str, float]:
    """Return the stable output schema for an unavailable shifted reference."""
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")
    return {
        "all_genes": float("nan"),
        f"top{top_k}_true_effect": float("nan"),
        f"top{top_k}_specific_effect": float("nan"),
    }


def cross_context_residual_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    cross_context_template: Any | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    """Pearson-delta after removing a response learned from other contexts.

    This is the explicit name for the historical cross-context template estimand.  It is
    intentionally distinct from Systema's perturbed-centroid reference.  When no independent
    context is available, the metric is unavailable and returns NaNs rather than silently
    falling back to the control-referenced delta.
    """
    if cross_context_template is None:
        return _unavailable_reference_delta_metrics(top_k=top_k)
    return systema_reference_delta_metrics(
        observed,
        predicted,
        reference,
        template=cross_context_template,
        top_k=top_k,
    )


def systema_perturbed_centroid_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    perturbed_centroid_reference: Any | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    """Systema Pearson-delta using the absolute training-perturbation centroid.

    ``perturbed_centroid_reference`` is an absolute per-gene profile, constructed as the
    equal-weighted mean of eligible *training perturbation centroids*.  A missing reference
    makes the metric unavailable; it never falls back to the source-control centroid.
    """
    if perturbed_centroid_reference is None:
        return _unavailable_reference_delta_metrics(top_k=top_k)

    control_reference = _mean_profile(reference, name="reference")
    perturbed_reference = np.asarray(perturbed_centroid_reference, dtype=float).ravel()
    if perturbed_reference.size != control_reference.size:
        raise ValueError(
            "perturbed_centroid_reference has "
            f"{perturbed_reference.size} genes but the profiles have {control_reference.size}."
        )
    if not np.all(np.isfinite(perturbed_reference)):
        raise ValueError("perturbed_centroid_reference contains non-finite values.")

    return systema_reference_delta_metrics(
        observed,
        predicted,
        reference,
        template=perturbed_reference - control_reference,
        top_k=top_k,
    )


def _pseudobulk_log1p_profile(X: Any, *, name: str) -> np.ndarray:
    """Aggregate a cell matrix to a profile the *same* way on every side.

    The benchmark scores ``log1p(CPM)`` profiles, and the two sides of a comparison are
    built differently: observations contribute one *sparse realisation* per cell
    (``mean_i log1p(x_i)``), while a generative model contributes its *smooth expected
    rate* (``log1p(mean_i x_i)``). Because ``log1p`` is concave those two differ by a
    per-gene Jensen gap that can be several times larger than the condition effect
    (see ``scDICE-pipeline/docs/ood_kaleido_evaluation_findings.md`` §4.3.1).

    This helper removes that mismatch by applying one aggregation rule everywhere::

        profile = log1p(mean_i expm1(x_i))

    i.e. the per-gene mean of the per-cell (CPM) values, pushed back through ``log1p``.
    One-dimensional inputs are treated as an already-aggregated profile and pass through
    unchanged, so a method that emits a single mean profile keeps its own semantics.
    """
    if not hasattr(X, "shape"):
        raise TypeError(f"{name} must be an array-like object with a shape attribute.")

    shape = X.shape
    if len(shape) == 1:
        return _asarray_1d(np.asarray(X), name=name)
    if len(shape) != 2:
        raise ValueError(f"{name} must be one- or two-dimensional.")
    if shape[0] == 0:
        raise ValueError(f"{name} must not be empty.")

    # the evaluation layer is log1p(CPM), so expm1() brings each cell back to CPM/1e4
    n_cells, n_genes = int(shape[0]), int(shape[1])
    if _is_sparse(X):
        X_csr = X.tocsr()
        if not np.all(np.isfinite(X_csr.data)):
            raise ValueError(f"{name} contains non-finite values.")
        expm1_data = np.expm1(X_csr.data.astype(np.float64, copy=False))
        if not np.all(np.isfinite(expm1_data)):
            raise ValueError(f"{name} contains non-finite values.")
        col_mean = np.bincount(X_csr.indices, weights=expm1_data, minlength=n_genes) / float(n_cells)
    else:
        arr = np.asarray(X)
        col_sum = np.zeros(n_genes, dtype=np.float64)
        chunk_rows = 4096
        for start in range(0, n_cells, chunk_rows):
            stop = min(start + chunk_rows, n_cells)
            lin_chunk = np.expm1(np.asarray(arr[start:stop], dtype=np.float64))
            if not np.all(np.isfinite(lin_chunk)):
                raise ValueError(f"{name} contains non-finite values.")
            col_sum += lin_chunk.sum(axis=0)
        col_mean = col_sum / float(n_cells)

    profile = np.log1p(col_mean)
    profile = np.asarray(profile, dtype=float).ravel()
    if profile.size == 0 or not np.all(np.isfinite(profile)):
        raise ValueError(f"{name} produced an invalid profile.")
    return profile


def pseudobulk_log1p_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    top_k: int = 20,
) -> dict[str, float]:
    """Effect metrics computed after a *consistent* aggregation of both sides.

    ``observed`` / ``predicted`` / ``reference`` are aggregated with
    :func:`_pseudobulk_log1p_profile` and the usual delta metrics are then evaluated on::

        delta_true = pb(observed) - pb(reference)
        delta_pred = pb(predicted) - pb(reference)

    Equivalently: the reference cancels, so ``delta_rmse`` here is
    ``‖pb(observed) - pb(predicted)‖`` — still reference-insensitive, as in the per-cell
    convention (``docs/.../ood_kaleido_evaluation_findings.md`` §4.2). The correlation
    metrics, in contrast, do carry direction information and are the ones to rank on.

    Reported keys (flattened by the benchmarker to ``pseudobulk_log1p_delta_*``):
    ``spearman`` (all genes), ``pearson`` (all genes), ``pearson_top{top_k}`` (genes
    selected by ``|delta_true|``) and ``rmse``.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    obs = _pseudobulk_log1p_profile(observed, name="observed")
    pred = _pseudobulk_log1p_profile(predicted, name="predicted")
    ref = _pseudobulk_log1p_profile(reference, name="reference")
    _validate_feature_dimensions(
        (obs, "observed profile"),
        (pred, "predicted profile"),
        (ref, "reference profile"),
    )

    delta_true = obs - ref
    delta_pred = pred - ref
    k_eff = min(top_k, obs.size)
    top_idx = np.argsort(-np.abs(delta_true))[:k_eff]

    return {
        "spearman": _safe_spearman(delta_true, delta_pred),
        "pearson": _safe_pearson(delta_true, delta_pred),
        f"pearson_top{top_k}": _safe_pearson(delta_true[top_idx], delta_pred[top_idx]),
        "rmse": float(np.sqrt(np.mean((delta_true - delta_pred) ** 2))),
    }


def pseudobulk_log1p_reference_delta_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    template: Any | None = None,
    top_k: int = 20,
) -> dict[str, float]:
    """Systema-style reference, evaluated in the *consistent aggregation* space.

    Same two ingredients as :func:`pseudobulk_log1p_delta_metrics` (both sides aggregated as
    ``log1p(mean_i expm1(x_i))``) plus Systema's reference shift ``template`` (the shared
    response of the *other* tasks). It is the missing cell of the 2x2: consistent aggregation
    (no Jensen-gap mismatch) x perturbed-centroid reference (no systematic variation); see
    ``scDICE-pipeline/docs/ood_kaleido_evaluation_findings.md`` §4.7.

    Two top-k gene selections are reported, mirroring ``systema_reference_delta_metrics``:
    ``top{k}_true_effect`` (by the un-shifted ``|delta_true|``) and ``top{k}_specific_effect``
    (by ``|delta_true - template|``). ``rmse`` is reference-insensitive: the shifted reference
    cancels, so it equals ``‖pb(observed) - pb(predicted)‖`` for every reference choice.
    """
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    obs = _pseudobulk_log1p_profile(observed, name="observed")
    pred = _pseudobulk_log1p_profile(predicted, name="predicted")
    ref = _pseudobulk_log1p_profile(reference, name="reference")
    _validate_feature_dimensions(
        (obs, "observed profile"),
        (pred, "predicted profile"),
        (ref, "reference profile"),
    )

    # Gene selection follows Systema's convention: ``top{k}_true_effect`` reuses the
    # *un-shifted* ``|delta_true|`` (their control-vs-perturbed DE list), while
    # ``top{k}_specific_effect`` selects on the residual after the reference shift.
    delta_raw = obs - ref
    shifted_ref = ref
    if template is not None:
        template_arr = np.asarray(template, dtype=float).ravel()
        if template_arr.size != obs.size:
            raise ValueError(
                f"template has {template_arr.size} genes but the profiles have {obs.size}."
            )
        if not np.all(np.isfinite(template_arr)):
            raise ValueError("template contains non-finite values.")
        shifted_ref = ref + template_arr

    delta_true = obs - shifted_ref
    delta_pred = pred - shifted_ref
    k_eff = min(top_k, obs.size)
    top_raw = np.argsort(-np.abs(delta_raw))[:k_eff]
    top_spec = np.argsort(-np.abs(delta_true))[:k_eff]

    return {
        "spearman": _safe_spearman(delta_true, delta_pred),
        "pearson": _safe_pearson(delta_true, delta_pred),
        f"pearson_top{top_k}_true_effect": _safe_pearson(delta_true[top_raw], delta_pred[top_raw]),
        f"pearson_top{top_k}_specific_effect": _safe_pearson(
            delta_true[top_spec], delta_pred[top_spec]
        ),
        "rmse": float(np.sqrt(np.mean((obs - pred) ** 2))),
    }


def delta_pearson(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    if gene_indices is None:
        return systema_pearson_delta_metrics(observed, predicted, reference)["all_genes"]
    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference, gene_indices=gene_indices)
    return _safe_pearson(delta_true, delta_pred)


def delta_spearman(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference, gene_indices=gene_indices)
    return _safe_spearman(delta_true, delta_pred)


def delta_cosine(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference, gene_indices=gene_indices)
    return _safe_cosine(delta_true, delta_pred)


def delta_rmse(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference, gene_indices=gene_indices)
    return float(np.sqrt(np.mean((delta_true - delta_pred) ** 2)))


def delta_mae(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference, gene_indices=gene_indices)
    return float(np.mean(np.abs(delta_true - delta_pred)))


def delta_profile_metrics(
    observed: Any,
    predicted: Any,
    reference: Any,
    gene_indices: np.ndarray | None = None,
) -> dict[str, float]:
    return {
        "delta_pearson": delta_pearson(observed, predicted, reference, gene_indices=gene_indices),
        "delta_spearman": delta_spearman(observed, predicted, reference, gene_indices=gene_indices),
        "delta_cosine": delta_cosine(observed, predicted, reference, gene_indices=gene_indices),
        "delta_rmse": delta_rmse(observed, predicted, reference, gene_indices=gene_indices),
        "delta_mae": delta_mae(observed, predicted, reference, gene_indices=gene_indices),
    }


# differential-expression metrics


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float(np.nan)
    return float(numerator / denominator)


def signed_de_recovery(
    observed: Any,
    predicted: Any,
    reference: Any,
    *,
    top_k: int = 50,
    min_abs_effect: float = 0.0,
    deg: Any | None = None,
    **_: Any,
) -> dict[str, float]:
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    delta_true, delta_pred, _ = _delta_profiles(observed, predicted, reference)
    if deg is not None:
        top_mask = np.asarray(deg.top_mask, dtype=bool).ravel()
        if top_mask.shape != delta_true.shape:
            raise ValueError("deg.top_mask must match the evaluated gene dimension.")
        selector_effects = (
            np.asarray(deg.effects, dtype=float).ravel()
            if getattr(deg, "effects", None) is not None
            else np.asarray(deg.weights, dtype=float).ravel()
        )
        if selector_effects.shape != delta_true.shape:
            raise ValueError("deg effects/weights must match the evaluated gene dimension.")

        selected = np.flatnonzero(top_mask)
        if selected.size == 0:
            nan = float(np.nan)
            return {
                "topk_overlap": nan,
                "direction_accuracy": nan,
                "lfc_spearman": nan,
                "significant_deg_recall": nan,
            }
        k_eff = min(top_k, selected.size, delta_pred.size)
        true_top = selected[np.argsort(-np.abs(selector_effects[selected]))[:k_eff]]
        pred_top = np.argsort(-np.abs(delta_pred))[:k_eff]
        pred_top_set = set(pred_top.tolist())
        overlap = _safe_div(
            len(set(true_top.tolist()) & pred_top_set),
            len(true_top),
        )

        nonzero = delta_true[true_top] != 0.0
        direction_accuracy = (
            float(
                np.mean(
                    np.sign(delta_pred[true_top[nonzero]])
                    == np.sign(delta_true[true_top[nonzero]])
                )
            )
            if np.any(nonzero)
            else float(np.nan)
        )
        lfc_spearman = _safe_spearman(delta_true[true_top], delta_pred[true_top])

        significant_mask = getattr(deg, "significant_mask", None)
        if significant_mask is None:
            significant = selected
        else:
            significant_arr = np.asarray(significant_mask, dtype=bool).ravel()
            if significant_arr.shape != delta_true.shape:
                raise ValueError(
                    "deg.significant_mask must match the evaluated gene dimension."
                )
            significant = np.flatnonzero(significant_arr)
        recovered_significant = sum(
            gene in pred_top_set
            and delta_true[gene] != 0.0
            and np.sign(delta_pred[gene]) == np.sign(delta_true[gene])
            for gene in significant
        )
        significant_recall = _safe_div(recovered_significant, len(significant))
        return {
            "topk_overlap": overlap,
            "direction_accuracy": direction_accuracy,
            "lfc_spearman": lfc_spearman,
            "significant_deg_recall": significant_recall,
        }

    eligible = np.flatnonzero(np.abs(delta_true) >= min_abs_effect)
    if eligible.size == 0:
        nan = float(np.nan)
        return {
            "precision": nan,
            "recall": nan,
            "f1": nan,
            "jaccard": nan,
            "direction_accuracy_true_top": nan,
            "signed_precision": nan,
            "up_precision": nan,
            "down_precision": nan,
        }

    k_eff = min(top_k, eligible.size)
    ranked_true = eligible[np.argsort(-np.abs(delta_true[eligible]))[:k_eff]]
    ranked_pred = eligible[np.argsort(-np.abs(delta_pred[eligible]))[:k_eff]]

    true_set = set(ranked_true.tolist())
    pred_set = set(ranked_pred.tolist())
    intersection = true_set & pred_set
    union = true_set | pred_set

    precision = _safe_div(len(intersection), len(pred_set))
    recall = _safe_div(len(intersection), len(true_set))
    f1 = _safe_div(2.0 * precision * recall, precision + recall) if np.isfinite(precision + recall) else float(np.nan)
    jaccard = _safe_div(len(intersection), len(union))

    true_top = np.array(sorted(true_set), dtype=int)
    nonzero = delta_true[true_top] != 0.0
    if np.any(nonzero):
        direction_accuracy = float(
            np.mean(np.sign(delta_pred[true_top[nonzero]]) == np.sign(delta_true[true_top[nonzero]]))
        )
    else:
        direction_accuracy = float(np.nan)

    signed_matches = [
        g for g in pred_set if np.sign(delta_pred[g]) == np.sign(delta_true[g]) and delta_true[g] != 0.0
    ]
    signed_precision = _safe_div(len(signed_matches), len(pred_set))

    pred_up = [g for g in pred_set if delta_pred[g] > 0.0]
    pred_down = [g for g in pred_set if delta_pred[g] < 0.0]
    up_hits = [g for g in pred_up if g in true_set and delta_true[g] > 0.0]
    down_hits = [g for g in pred_down if g in true_set and delta_true[g] < 0.0]
    up_precision = _safe_div(len(up_hits), len(pred_up))
    down_precision = _safe_div(len(down_hits), len(pred_down))

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "jaccard": jaccard,
        "direction_accuracy_true_top": direction_accuracy,
        "signed_precision": signed_precision,
        "up_precision": up_precision,
        "down_precision": down_precision,
    }


# distribution metrics


def _sqeuclidean_gemm(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    x_sq = np.sum(X * X, axis=1, keepdims=True)
    y_sq = np.sum(Y * Y, axis=1)[np.newaxis, :]
    return np.maximum(x_sq + y_sq - 2.0 * (X @ Y.T), 0.0)


def _pairwise_mean_distance(X: np.ndarray) -> float:
    if X.shape[0] < 2:
        return 0.0
    distances = np.sqrt(_sqeuclidean_gemm(X, X))
    n = X.shape[0]
    return float((distances.sum() - np.trace(distances)) / (n * (n - 1)))


def energy_distance(
    observed: Any,
    predicted: Any,
    *,
    max_cells: int | None = 2000,
    random_state: int = 0,
) -> float:
    obs = _to_dense_cells(observed, name="observed", max_cells=max_cells, random_state=random_state)
    pred = _to_dense_cells(predicted, name="predicted", max_cells=max_cells, random_state=random_state + 1)
    _validate_feature_dimensions((obs, "observed"), (pred, "predicted"))
    cross = float(np.sqrt(_sqeuclidean_gemm(obs, pred)).mean())
    stat = 2.0 * cross - _pairwise_mean_distance(obs) - _pairwise_mean_distance(pred)
    return float(max(stat, 0.0))


def _median_bandwidth_from_sq(sq_xx: np.ndarray, sq_yy: np.ndarray, sq_xy: np.ndarray) -> float:
    if sq_xx.shape[0] + sq_yy.shape[0] < 2:
        return 1.0
    pos_xx = sq_xx[sq_xx > 0.0]
    pos_yy = sq_yy[sq_yy > 0.0]
    pos_xy = sq_xy[sq_xy > 0.0]
    if pos_xx.size == 0 and pos_yy.size == 0 and pos_xy.size == 0:
        return 1.0
    # Combined pairwise distance matrix has two copies of the (obs, pred) off-diagonal block.
    positive_sq = np.concatenate([pos_xx, pos_yy, pos_xy, pos_xy])
    return float(np.sqrt(np.median(positive_sq)))


def mmd_rbf(
    observed: Any,
    predicted: Any,
    *,
    bandwidth: float | str = "median",
    biased: bool = False,
    max_cells: int | None = 2000,
    random_state: int = 0,
) -> float:
    obs = _to_dense_cells(observed, name="observed", max_cells=max_cells, random_state=random_state)
    pred = _to_dense_cells(predicted, name="predicted", max_cells=max_cells, random_state=random_state + 1)
    _validate_feature_dimensions((obs, "observed"), (pred, "predicted"))

    sq_xx = _sqeuclidean_gemm(obs, obs)
    sq_yy = _sqeuclidean_gemm(pred, pred)
    sq_xy = _sqeuclidean_gemm(obs, pred)

    if isinstance(bandwidth, str):
        if bandwidth != "median":
            raise ValueError("Only bandwidth='median' is supported for string bandwidth values.")
        bw = _median_bandwidth_from_sq(sq_xx, sq_yy, sq_xy)
    else:
        bw = float(bandwidth)
    if bw <= 0.0:
        raise ValueError("bandwidth must be positive.")

    gamma = 1.0 / (2.0 * bw**2)
    k_xx = np.exp(-gamma * sq_xx)
    k_yy = np.exp(-gamma * sq_yy)
    k_xy = np.exp(-gamma * sq_xy)

    if biased:
        mmd = k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean()
    else:
        n_x = obs.shape[0]
        n_y = pred.shape[0]
        sum_xx = (k_xx.sum() - np.trace(k_xx)) / (n_x * (n_x - 1)) if n_x > 1 else 0.0
        sum_yy = (k_yy.sum() - np.trace(k_yy)) / (n_y * (n_y - 1)) if n_y > 1 else 0.0
        mmd = sum_xx + sum_yy - 2.0 * k_xy.mean()
    return float(max(mmd, 0.0))


def mean_gene_wasserstein(
    observed: Any,
    predicted: Any,
    gene_indices: np.ndarray | None = None,
) -> float:
    obs = _to_dense_cells(observed, name="observed", max_cells=None, random_state=0)
    pred = _to_dense_cells(predicted, name="predicted", max_cells=None, random_state=0)
    _validate_feature_dimensions((obs, "observed"), (pred, "predicted"))

    gene_cols = (
        np.arange(obs.shape[1], dtype=int)
        if gene_indices is None
        else np.asarray(gene_indices, dtype=int).ravel()
    )
    if gene_cols.size == 0:
        raise ValueError("gene_indices must not be empty when provided.")
    if np.any(gene_cols < 0) or np.any(gene_cols >= obs.shape[1]):
        raise ValueError("gene_indices contains out-of-range positions.")

    distances = [wasserstein_distance(obs[:, g], pred[:, g]) for g in gene_cols]
    return float(np.mean(distances))
