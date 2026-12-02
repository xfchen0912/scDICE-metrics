"""Conditional SMI and concatMIG for structured disentanglement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import check_array

from .._factor_encoding import encode_factors
from ._estimators import EstimatorName, _default_classifier, _resolve_n_splits, mi_bits_classifier


def _conditioning_array(
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    conditioning_keys: Sequence[str],
    n_samples: int,
) -> np.ndarray:
    if isinstance(factors, pd.DataFrame):
        source: Mapping[str, np.ndarray] = {col: factors[col].to_numpy() for col in factors.columns}
    else:
        source = factors
    parts: list[np.ndarray] = []
    for key in conditioning_keys:
        if key not in source:
            raise KeyError(f"Conditioning key {key!r} not found in `factors`.")
        values = np.asarray(source[key])
        if len(values) != n_samples:
            raise ValueError("Conditioning variables must align with the number of samples.")
        encoded, _ = pd.factorize(values, sort=True)
        if np.any(encoded < 0):
            raise ValueError("Conditioning variables must not contain missing values.")
        parts.append(encoded.reshape(-1, 1).astype(int))
    if not parts:
        return np.empty((n_samples, 0))
    return np.hstack(parts)


def conditional_entropy_bits(y: np.ndarray, w: np.ndarray) -> float:
    """Empirical :math:`H(Y \\mid W)` in bits for discrete ``y`` and conditioning rows ``w``."""
    y_arr = np.asarray(y).astype(np.int64, copy=False).ravel()
    n = y_arr.shape[0]
    if n == 0:
        return 0.0

    w_arr = np.round(np.asarray(w)).astype(np.int64)
    if w_arr.ndim == 1:
        _, w_codes, w_counts = np.unique(w_arr, return_inverse=True, return_counts=True)
    elif w_arr.shape[1] == 0:
        w_codes = np.zeros(n, dtype=np.int64)
        w_counts = np.array([n], dtype=np.int64)
    else:
        w_c = np.ascontiguousarray(w_arr)
        row_view = w_c.view(np.dtype((np.void, w_c.dtype.itemsize * w_c.shape[1]))).ravel()
        _, w_codes, w_counts = np.unique(row_view, return_inverse=True, return_counts=True)

    y_uniq, y_codes = np.unique(y_arr, return_inverse=True)
    n_y = len(y_uniq)
    if len(w_counts) <= np.iinfo(np.int64).max // max(n_y, 1):
        joint_keys = w_codes * n_y + y_codes
        joint_vals, joint_counts = np.unique(joint_keys, return_counts=True)
        w_idx = joint_vals // n_y
    else:
        pairs = np.column_stack((w_codes, y_codes))
        pair_view = np.ascontiguousarray(pairs).view(np.dtype((np.void, pairs.dtype.itemsize * 2))).ravel()
        _, first_idx, joint_counts = np.unique(pair_view, return_index=True, return_counts=True)
        w_idx = w_codes[first_idx]

    h_cond = -np.sum((joint_counts / n) * np.log2(joint_counts / w_counts[w_idx]))
    return float(h_cond)


def conditional_mi_bits_classifier(
    latent: np.ndarray,
    y: np.ndarray,
    conditioning: np.ndarray,
    *,
    cv_splits: int = 5,
    random_state: int = 94,
    classifier: BaseEstimator | None = None,
) -> float:
    """Classifier CE-difference estimate of :math:`I(Z; Y \\mid W)` in bits."""
    latent = check_array(latent, accept_sparse=False, ensure_2d=True)
    y = np.asarray(y).astype(int, copy=False)
    conditioning = np.asarray(conditioning)
    if conditioning.ndim == 1:
        conditioning = conditioning.reshape(-1, 1)
    if len(latent) != len(y) or len(y) != len(conditioning):
        raise ValueError("`latent`, `y`, and `conditioning` must have equal length.")
    if conditioning.shape[1] == 0:
        return mi_bits_classifier(
            latent,
            y,
            cv_splits=cv_splits,
            random_state=random_state,
            classifier=classifier,
        )

    classifier = classifier or _default_classifier(random_state)
    splitter = StratifiedKFold(
        n_splits=_resolve_n_splits(y, cv_splits),
        shuffle=True,
        random_state=random_state,
    )

    d_z = int(latent.shape[1])
    d_w = int(conditioning.shape[1])
    # Mark discrete conditioning columns as categorical for HistGradientBoostingClassifier
    # (up to its max_bins=255 limit) so arbitrary factorized IDs are not treated as ordinal.
    cat_w_cols = [j for j in range(d_w) if len(np.unique(conditioning[:, j])) <= 255]
    is_default_hgb = (
        isinstance(classifier, HistGradientBoostingClassifier)
        and getattr(classifier, "categorical_features", "from_dtype") == "from_dtype"
        and len(cat_w_cols) > 0
    )

    ce_w_list: list[float] = []
    ce_zw_list: list[float] = []

    for train_idx, test_idx in splitter.split(latent, y):
        w_train, w_test = conditioning[train_idx], conditioning[test_idx]
        zw_train = np.hstack([latent[train_idx], w_train])
        zw_test = np.hstack([latent[test_idx], w_test])

        base = clone(classifier)
        if is_default_hgb:
            base.set_params(categorical_features=cat_w_cols)
        base.fit(w_train, y[train_idx])
        ce_w_list.append(_cross_entropy_bits(base, w_test, y[test_idx]))

        full = clone(classifier)
        if is_default_hgb:
            full.set_params(categorical_features=[d_z + j for j in cat_w_cols])
        full.fit(zw_train, y[train_idx])
        ce_zw_list.append(_cross_entropy_bits(full, zw_test, y[test_idx]))

    return float(np.mean(ce_w_list) - np.mean(ce_zw_list))


def _cross_entropy_bits(estimator: BaseEstimator, x: np.ndarray, y: np.ndarray) -> float:
    proba = estimator.predict_proba(x)
    classes = np.asarray(estimator.classes_, dtype=int)
    y_arr = np.asarray(y, dtype=int)
    order = np.argsort(classes)
    sorted_classes = classes[order]
    pos = np.searchsorted(sorted_classes, y_arr)
    in_bounds = pos < len(sorted_classes)
    valid = np.zeros(len(y_arr), dtype=bool)
    valid[in_bounds] = sorted_classes[pos[in_bounds]] == y_arr[in_bounds]
    if not np.any(valid):
        return float("nan")
    col_idx = order[pos[valid]]
    p_true = np.clip(proba[valid, col_idx], 1e-15, 1.0)
    return float(np.mean(-np.log2(p_true)))


def conditional_smi(
    latent: np.ndarray,
    target: np.ndarray,
    conditioning_keys: Sequence[str],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    *,
    estimator: EstimatorName = "classifier",
    random_state: int = 0,
    cv_splits: int = 5,
    classifier: BaseEstimator | None = None,
) -> dict[str, float]:
    """Conditional scaled MI :math:`I(Z;Y|W)/H(Y|W)`.

    Conditioning sets are user-defined estimands, not causal guarantees. When
    :math:`H(Y \\mid W) \\approx 0`, returns ``c_smi=nan``.
    """
    if estimator != "classifier":
        raise ValueError("conditional_smi currently supports estimator='classifier' only.")

    y = np.asarray(target)
    encoded, _ = pd.factorize(y, sort=True)
    encoded = encoded.astype(int, copy=False)
    if np.any(encoded < 0):
        raise ValueError("`target` must not contain missing values.")

    w = _conditioning_array(factors, conditioning_keys, len(encoded))
    h_cond = conditional_entropy_bits(encoded, w if w.size else np.zeros(len(encoded)))
    if h_cond <= 1e-12:
        return {"c_smi": float("nan"), "c_mi_bits": float("nan"), "h_y_given_w_bits": h_cond}

    c_mi = conditional_mi_bits_classifier(
        latent,
        encoded,
        w,
        cv_splits=cv_splits,
        random_state=random_state,
        classifier=classifier,
    )
    return {
        "c_smi": float(c_mi / h_cond),
        "c_mi_bits": float(c_mi),
        "h_y_given_w_bits": h_cond,
    }


def conditional_concat_mig(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],
    conditioning: Mapping[str, Sequence[str]],
    *,
    random_state: int = 0,
    cv_splits: int = 5,
    classifier: BaseEstimator | None = None,
) -> dict[str, Any]:
    """Conditional concatMIG with per-target conditioning key lists."""
    from ._structured import _coerce_latent_blocks, _concat_blocks

    blocks = _coerce_latent_blocks(latent_blocks)
    encoded = encode_factors(factors)

    block_ids: list[str] = []
    retentions: list[float] = []
    leakages: list[float] = []

    for block_id, factor_name in alignment.items():
        if factor_name not in conditioning:
            raise KeyError(f"Factor {factor_name!r} missing from `conditioning` map.")
        w_keys = conditioning[factor_name]
        target = encoded[factor_name]
        other_keys = [key for key in blocks if key != block_id]
        complement = _concat_blocks(blocks, other_keys)

        r = conditional_smi(
            blocks[block_id],
            target,
            w_keys,
            factors,
            random_state=random_state,
            cv_splits=cv_splits,
            classifier=classifier,
        )["c_smi"]
        if complement.shape[1] == 0:
            l = float("nan")
        else:
            l = conditional_smi(
                complement,
                target,
                w_keys,
                factors,
                random_state=random_state,
                cv_splits=cv_splits,
                classifier=classifier,
            )["c_smi"]

        block_ids.append(block_id)
        retentions.append(float(r))
        leakages.append(float(l))

    R = np.asarray(retentions, dtype=float)
    L = np.asarray(leakages, dtype=float)
    gap = R - L
    return {
        "conditional_concat_mig": float(np.nanmean(gap)),
        "retention_per_target": R,
        "leakage_per_target": L,
        "gap_per_target": gap,
        "block_ids": block_ids,
        "factor_names": [alignment[b] for b in block_ids],
    }