"""Structured latent-block disentanglement metrics."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.utils import check_array

from ._aggregate import concat_mig_from_components, specificity_gap
from ._estimators import EstimatorName, smi


def _coerce_latent_blocks(latent_blocks: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if len(latent_blocks) == 0:
        raise ValueError("`latent_blocks` must be nonempty.")
    blocks: dict[str, np.ndarray] = {}
    n_samples: int | None = None
    for key, arr in latent_blocks.items():
        mat = check_array(np.asarray(arr), accept_sparse=False, ensure_2d=True)
        if n_samples is None:
            n_samples = len(mat)
        elif len(mat) != n_samples:
            raise ValueError("All latent blocks must have the same number of rows.")
        blocks[str(key)] = mat
    return blocks


def _concat_blocks(blocks: Mapping[str, np.ndarray], keys: Sequence[str]) -> np.ndarray:
    if len(keys) == 0:
        return np.empty((next(iter(blocks.values())).shape[0], 0))
    return np.concatenate([blocks[k] for k in keys], axis=1)


def concat_mig(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],
    *,
    estimator: EstimatorName = "classifier",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
    classifier: BaseEstimator | None = None,
) -> dict[str, Any]:
    """CellDISECT-style concatMIG on predefined latent blocks.

    For each aligned block ``i`` with target factor ``Y_i``:

    - retention ``R_i = S(Z_i, Y_i)``
    - leakage ``L_i = S(Z_{-i}, Y_i)`` on the concatenation of **all other** blocks

    This is **not** the unstructured legacy score returned by
    :func:`~scdice_metrics.mixed_ksg_mig` (greedy per-dimension assignment).

    Parameters
    ----------
    latent_blocks
        Logical block names to latent arrays ``(n_samples, d_i)``.
    factors
        Discrete evaluation factors (DataFrame or mapping).
    alignment
        Maps block id to factor column / key in ``factors``.
    estimator
        ``histogram``, ``mixed_ksg``, or ``classifier`` (default). The same
        estimator is used for every retention/leakage pair in this call.
    """
    from .._factor_encoding import encode_factors

    blocks = _coerce_latent_blocks(latent_blocks)
    encoded = encode_factors(factors)
    if len(alignment) == 0:
        raise ValueError("`alignment` must contain at least one block–factor pair.")

    smi_kwargs = {
        "estimator": estimator,
        "random_state": random_state,
        "cv_splits": cv_splits,
        "k": k,
        "classifier": classifier,
    }

    block_ids: list[str] = []
    retentions: list[float] = []
    leakages: list[float] = []

    for block_id, factor_name in alignment.items():
        if block_id not in blocks:
            raise KeyError(f"Latent block {block_id!r} missing from `latent_blocks`.")
        if factor_name not in encoded:
            raise KeyError(f"Factor {factor_name!r} missing from `factors`.")
        other_keys = [key for key in blocks if key != block_id]
        complement = _concat_blocks(blocks, other_keys)

        target = encoded[factor_name]
        r_score = smi(blocks[block_id], target, **smi_kwargs)["smi"]
        if complement.shape[1] == 0:
            l_score = float("nan")
        else:
            l_score = smi(complement, target, **smi_kwargs)["smi"]

        block_ids.append(block_id)
        retentions.append(float(r_score))
        leakages.append(float(l_score))

    R = np.asarray(retentions, dtype=float)
    L = np.asarray(leakages, dtype=float)
    if np.isfinite(R).all() and np.isfinite(L).all():
        components = concat_mig_from_components(R, L)
    else:
        gap = R - L
        components = {
            "retention_per_target": R,
            "leakage_per_target": L,
            "gap_per_target": gap,
            "concat_mig": float(np.nanmean(gap)),
        }
    return {
        **components,
        "block_ids": block_ids,
        "factor_names": [alignment[b] for b in block_ids],
        "estimator": estimator,
    }


def mi_matrix_smi(
    latent_blocks: Mapping[str, np.ndarray],
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    *,
    block_ids: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
    estimator: EstimatorName = "classifier",
    random_state: int = 0,
    cv_splits: int = 5,
    k: int = 5,
    classifier: BaseEstimator | None = None,
) -> dict[str, Any]:
    """Build a target-normalized MI matrix with one row per latent block.

    Parameters
    ----------
    latent_blocks
        Block id to latent matrix.
    factors
        Evaluation factors.
    block_ids
        Row order (default: sorted block keys present in ``latent_blocks``).
    factor_names
        Column order (default: sorted encoded factor keys).
    """
    from .._factor_encoding import encode_factors

    blocks = _coerce_latent_blocks(latent_blocks)
    encoded = encode_factors(factors)
    row_ids = list(block_ids) if block_ids is not None else sorted(blocks)
    col_names = list(factor_names) if factor_names is not None else sorted(encoded)

    for bid in row_ids:
        if bid not in blocks:
            raise KeyError(f"Latent block {bid!r} missing from `latent_blocks`.")
    for fname in col_names:
        if fname not in encoded:
            raise KeyError(f"Factor {fname!r} missing from `factors`.")

    smi_kwargs = {
        "estimator": estimator,
        "random_state": random_state,
        "cv_splits": cv_splits,
        "k": k,
        "classifier": classifier,
    }

    matrix = np.full((len(row_ids), len(col_names)), np.nan, dtype=float)
    for i, bid in enumerate(row_ids):
        for j, fname in enumerate(col_names):
            matrix[i, j] = smi(blocks[bid], encoded[fname], **smi_kwargs)["smi"]

    return {
        "mi_matrix": matrix,
        "block_ids": row_ids,
        "factor_names": col_names,
        "estimator": estimator,
    }


def aligned_specificity_from_matrix(
    mi_matrix: np.ndarray,
    *,
    block_ids: Sequence[str],
    factor_names: Sequence[str],
    alignment: Mapping[str, str],
) -> dict[str, Any]:
    """NSG on the aligned submatrix induced by ``alignment`` block↔factor pairs.

    The square matrix is built by restricting rows/columns to aligned pairs in
    a deterministic order (sorted block ids of the alignment keys).
    """
    ordered_blocks = sorted(alignment)
    ordered_factors = [alignment[b] for b in ordered_blocks]
    row_index = {b: i for i, b in enumerate(block_ids)}
    col_index = {f: j for j, f in enumerate(factor_names)}
    try:
        rows = [row_index[b] for b in ordered_blocks]
        cols = [col_index[f] for f in ordered_factors]
    except KeyError as exc:
        raise KeyError("Alignment references block or factor missing from the MI matrix axes.") from exc

    submatrix = mi_matrix[np.ix_(rows, cols)]
    nsg = specificity_gap(submatrix)
    return {
        **nsg,
        "aligned_block_ids": ordered_blocks,
        "aligned_factor_names": ordered_factors,
        "aligned_mi_matrix": submatrix,
    }