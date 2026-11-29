"""MI and SMI estimators for structured disentanglement metrics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedKFold
from sklearn.utils import check_array

EstimatorName = Literal["histogram", "mixed_ksg", "classifier"]


def _default_classifier(random_state: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=64,
        max_depth=4,
        learning_rate=0.1,
        max_features=0.9,
        random_state=random_state,
    )


def _resolve_n_splits(y: np.ndarray, requested_splits: int) -> int:
    _, counts = np.unique(y, return_counts=True)
    n_splits = min(requested_splits, int(np.min(counts)))
    if n_splits < 2:
        raise ValueError("At least two samples per class are required for stratified cross-validation.")
    return n_splits


def factor_entropy_bits(y: np.ndarray) -> float:
    """Shannon entropy of a discrete factor in bits."""
    y = np.asarray(y)
    _, counts = np.unique(y, return_counts=True)
    probs = counts.astype(float) / counts.sum()
    nz = probs > 0
    return float(-np.sum(probs[nz] * np.log2(probs[nz])))


def mi_bits_histogram(
    latent: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int = 0,
) -> float:
    """Discrete-factor MI in bits via ``mutual_info_classif`` (1D latent only)."""
    latent = check_array(latent, accept_sparse=False, ensure_2d=True)
    y = np.asarray(y)
    if len(latent) != len(y):
        raise ValueError("`latent` and `y` must have the same number of samples.")
    if latent.shape[1] != 1:
        raise ValueError(
            "`mi_bits_histogram` only supports 1D latent arrays of shape (n_samples, 1); "
            f"got {latent.shape}. Use estimator='classifier' or 'mixed_ksg' for multivariate blocks."
        )
    mi_nats = float(
        mutual_info_classif(
            latent,
            y,
            discrete_features=False,
            random_state=random_state,
        )[0]
    )
    return float(mi_nats / np.log(2.0))


def mi_bits_mixed_ksg(latent: np.ndarray, y: np.ndarray, *, k: int = 5) -> float:
    """MI in bits with the mixed continuous–discrete KSG estimator."""
    from .._disentanglement import mixed_ksg_mi

    latent = check_array(latent, accept_sparse=False, ensure_2d=True)
    y = np.asarray(y)
    return mixed_ksg_mi(latent, y, k=k)


def mi_bits_classifier(
    latent: np.ndarray,
    y: np.ndarray,
    *,
    cv_splits: int = 5,
    random_state: int = 94,
    classifier: BaseEstimator | None = None,
) -> float:
    """Variational lower bound on MI using held-out classifier log-probabilities.

    Population value: :math:`H(Y) + \\mathbb{E}[\\log_2 q_\\phi(y \\mid Z)]`.
    Imperfect probes underestimate MI; differences of estimates are not
    guaranteed lower bounds on the true MI difference.
    """
    latent = check_array(latent, accept_sparse=False, ensure_2d=True)
    y = np.asarray(y)
    if len(latent) != len(y):
        raise ValueError("`latent` and `y` must have the same number of samples.")
    if latent.shape[1] == 0:
        return float("nan")

    classifier = classifier or _default_classifier(random_state)
    splitter = StratifiedKFold(
        n_splits=_resolve_n_splits(y, cv_splits),
        shuffle=True,
        random_state=random_state,
    )

    log_term_parts: list[np.ndarray] = []
    for train_idx, test_idx in splitter.split(latent, y):
        estimator = clone(classifier)
        estimator.fit(latent[train_idx], y[train_idx])
        proba = estimator.predict_proba(latent[test_idx])
        classes = np.asarray(estimator.classes_, dtype=int)
        y_te = np.asarray(y[test_idx], dtype=int)
        order = np.argsort(classes)
        sorted_classes = classes[order]
        pos = np.searchsorted(sorted_classes, y_te)
        in_bounds = pos < len(sorted_classes)
        valid = np.zeros(len(y_te), dtype=bool)
        valid[in_bounds] = sorted_classes[pos[in_bounds]] == y_te[in_bounds]
        if np.any(valid):
            col_idx = order[pos[valid]]
            p_true = np.clip(proba[valid, col_idx], 1e-15, 1.0)
            log_term_parts.append(np.log2(p_true))
    if not log_term_parts:
        return float("nan")
    log_terms = np.concatenate(log_term_parts)
    if len(log_terms) == 0:
        return float("nan")
    h_bits = factor_entropy_bits(y)
    return float(h_bits + np.mean(log_terms))


def estimate_mi_bits(
    latent: np.ndarray,
    y: np.ndarray,
    *,
    estimator: EstimatorName = "classifier",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
    classifier: BaseEstimator | None = None,
) -> float:
    """Estimate mutual information in bits between a representation and discrete ``y``."""
    if estimator == "histogram":
        return mi_bits_histogram(latent, y, random_state=random_state)
    if estimator == "mixed_ksg":
        return mi_bits_mixed_ksg(latent, y, k=k)
    if estimator == "classifier":
        return mi_bits_classifier(
            latent,
            y,
            cv_splits=cv_splits,
            random_state=random_state,
            classifier=classifier,
        )
    raise ValueError(f"Unknown estimator {estimator!r}; expected histogram, mixed_ksg, or classifier.")


def smi(
    latent: np.ndarray,
    target: np.ndarray,
    *,
    estimator: EstimatorName = "classifier",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
    classifier: BaseEstimator | None = None,
) -> dict[str, float]:
    """Scaled mutual information :math:`S(Z, Y) = I(Z;Y) / H(Y)` in bits.

    Constant targets (:math:`H(Y)=0`) return ``smi=nan`` and ``mi_bits=nan`` with
    ``h_bits=0``. Values are not clipped to ``[0, 1]``; downstream code may flag
    out-of-range probe estimates.
    """
    y = np.asarray(target)
    encoded, _ = pd.factorize(y, sort=True)
    encoded = encoded.astype(int, copy=False)
    if np.any(encoded < 0):
        raise ValueError("`target` must not contain missing values.")

    h_bits = factor_entropy_bits(encoded)
    if h_bits == 0.0:
        return {"smi": float("nan"), "mi_bits": float("nan"), "h_bits": 0.0}

    mi_bits = estimate_mi_bits(
        latent,
        encoded,
        estimator=estimator,
        random_state=random_state,
        cv_splits=cv_splits,
        k=k,
        classifier=classifier,
    )
    return {"smi": float(mi_bits / h_bits), "mi_bits": float(mi_bits), "h_bits": h_bits}


def smi_from_factors(
    latent: np.ndarray,
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    factor_name: str,
    **kwargs: object,
) -> dict[str, float]:
    """``smi`` for one named factor column in ``factors``."""
    from .._factor_encoding import encode_factors

    encoded = encode_factors(factors)
    if factor_name not in encoded:
        raise KeyError(f"Factor {factor_name!r} not found in `factors`.")
    return smi(latent, encoded[factor_name], **kwargs)  # type: ignore[arg-type]