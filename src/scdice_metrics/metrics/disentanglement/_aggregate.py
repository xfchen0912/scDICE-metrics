"""Pure aggregation for scaled MI matrices and concatMIG components."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _validate_mi_matrix(M: np.ndarray, *, min_rows: int = 2, min_cols: int = 1) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    if M.ndim != 2:
        raise ValueError("`mi_matrix` must be two-dimensional.")
    if M.shape[0] < min_rows or M.shape[1] < min_cols:
        raise ValueError(f"`mi_matrix` must have shape at least ({min_rows}, {min_cols}).")
    if not np.isfinite(M).all():
        raise ValueError("`mi_matrix` contains non-finite values; resolve undefined targets before aggregation.")
    return M


def summarize_mi_matrix(mi_matrix: np.ndarray) -> dict[str, float]:
    """Aggregate MSAS, LMS, and MIG from a target-normalized MI matrix.

    Rows correspond to latent dimensions or subspaces; columns correspond to
    evaluation factors. Entries must already be scaled MI values on a common
    test distribution (see application note §5).

    Parameters
    ----------
    mi_matrix
        Array of shape ``(n_rows, n_factors)``.

    Returns
    -------
    Dictionary with ``MSAS``, ``LMS_matched_mean``, ``LMS_coverage_penalized``,
    and ``MIG`` macro scores.
    """
    M = _validate_mi_matrix(mi_matrix)
    n_rows, n_cols = M.shape

    msas = float(M.max(axis=0).mean())

    row_ind, col_ind = linear_sum_assignment(-M)
    matched_values = M[row_ind, col_ind]
    lms_matched_mean = float(matched_values.mean())
    lms_coverage_penalized = float(matched_values.sum() / n_cols)

    ordered = np.sort(M, axis=0)
    if n_rows < 2:
        mig = float("nan")
    else:
        mig = float((ordered[-1] - ordered[-2]).mean())

    return {
        "MSAS": msas,
        "LMS_matched_mean": lms_matched_mean,
        "LMS_coverage_penalized": lms_coverage_penalized,
        "MIG": mig,
    }


def specificity_gap(mi_matrix: np.ndarray) -> dict[str, Any]:
    """Normalized specificity gap (NSG) on an aligned square MI matrix.

    Row ``i`` is interpreted as the latent block aligned to factor ``i`` (column
    ``i``). This is the proposed NSG convention documented in the structured
    disentanglement application note; it is **not** the ambiguous TarDis Eq. 44
    variant.

    Parameters
    ----------
    mi_matrix
        Square array of shape ``(k, k)`` with ``M[i, i]`` the target-aligned SMI.

    Returns
    -------
    Dictionary with per-row ``NSG_per_subspace`` and macro ``NSG``.
    """
    M = _validate_mi_matrix(mi_matrix, min_rows=2, min_cols=2)
    if M.shape[0] != M.shape[1]:
        raise ValueError("`mi_matrix` for specificity_gap must be square.")

    competitors = M.copy()
    np.fill_diagonal(competitors, -np.inf)
    gap = np.diag(M) - competitors.max(axis=1)
    return {
        "NSG_per_subspace": gap,
        "NSG": float(gap.mean()),
    }


def concat_mig_from_components(
    target_retention: np.ndarray,
    joint_leakage: np.ndarray,
) -> dict[str, Any]:
    """Macro concatMIG from separately estimated retention and leakage SMI values.

    Joint leakage scores must come from multivariate estimation on concatenated
    non-target blocks; they **cannot** be derived from a pairwise MI matrix alone.

    Parameters
    ----------
    target_retention
        Per-target ``R_i = S(Z_i, Y_i)``.
    joint_leakage
        Per-target ``L_i = S(Z_{-i}, Y_i)``.

    Returns
    -------
    Dictionary with per-target arrays and macro ``concat_mig``.
    """
    R = np.asarray(target_retention, dtype=float)
    L = np.asarray(joint_leakage, dtype=float)
    if R.shape != L.shape or R.ndim != 1 or len(R) == 0:
        raise ValueError("`target_retention` and `joint_leakage` must be nonempty, aligned 1D arrays.")
    if not np.isfinite(R).all() or not np.isfinite(L).all():
        raise ValueError("Retention and leakage arrays must be finite.")

    gap = R - L
    return {
        "retention_per_target": R,
        "leakage_per_target": L,
        "gap_per_target": gap,
        "concat_mig": float(gap.mean()),
    }