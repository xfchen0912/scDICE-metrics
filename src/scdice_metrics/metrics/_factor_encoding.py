"""Categorical factor coercion and encoding (no fairness / legacy MIG imports)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _coerce_factors(factors: pd.DataFrame | Mapping[str, np.ndarray]) -> tuple[list[str], list[np.ndarray]]:
    if isinstance(factors, pd.DataFrame):
        factor_names = list(factors.columns)
        factor_arrays = [factors[col].to_numpy() for col in factor_names]
    elif isinstance(factors, Mapping):
        factor_names = list(factors.keys())
        factor_arrays = [np.asarray(factors[name]) for name in factor_names]
    else:
        raise TypeError("`factors` must be a pandas DataFrame or a mapping of factor names to arrays.")

    if len(factor_arrays) == 0:
        raise ValueError("`factors` must contain at least one factor.")

    n_samples = len(factor_arrays[0])
    if any(len(values) != n_samples for values in factor_arrays):
        raise ValueError("All factors must have the same number of samples.")

    return factor_names, factor_arrays


def _encode_factor(values: np.ndarray) -> np.ndarray:
    encoded, _ = pd.factorize(values, sort=True)
    encoded = encoded.astype(int, copy=False)
    if np.any(encoded < 0):
        raise ValueError("Factor values must not contain missing values.")
    return encoded


def encode_factors(factors: pd.DataFrame | Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Encode categorical factors as integer arrays."""
    factor_names, factor_arrays = _coerce_factors(factors)
    return {name: _encode_factor(values) for name, values in zip(factor_names, factor_arrays)}