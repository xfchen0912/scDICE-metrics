# SPDX-License-Identifier: MIT
# Adapted from CONCERT benchmark_evaluation/lfc_scoring.py (MIT).
# Source: tmp/CONCERT @ spatial LFC benchmark migration (see SpaPert THIRD_PARTY notices).

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.stats import spearmanr

EPS = 1e-6


def pseudobulk_lfc(pert: np.ndarray | sparse.spmatrix, ntc: np.ndarray | sparse.spmatrix, eps: float = EPS) -> np.ndarray:
    """log(mean(pert)+eps) - log(mean(ntc)+eps) along gene axis."""
    mp = (
        np.asarray(pert.mean(axis=0)).ravel().astype(np.float64, copy=False)
        if sparse.issparse(pert)
        else np.asarray(pert).mean(axis=0, dtype=np.float64)
    )
    mn = (
        np.asarray(ntc.mean(axis=0)).ravel().astype(np.float64, copy=False)
        if sparse.issparse(ntc)
        else np.asarray(ntc).mean(axis=0, dtype=np.float64)
    )
    return np.log(mp + eps) - np.log(mn + eps)


def score_lfc_agreement(
    model_lfc: np.ndarray,
    obs_lfc: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Spearman + LFC-RMSE between pred and obs vectors; optional gene bootstrap std."""
    nan_result = {
        "spearman": float("nan"),
        "lfc_dist": float("nan"),
        "spearman_boot_std": float("nan"),
        "lfc_dist_boot_std": float("nan"),
    }
    m = np.asarray(model_lfc, dtype=np.float64)
    o = np.asarray(obs_lfc, dtype=np.float64)
    if m.size == 0 or o.size == 0:
        return dict(nan_result)
    mask = np.isfinite(m) & np.isfinite(o)
    if mask.sum() == 0:
        return dict(nan_result)
    m, o = m[mask], o[mask]
    rho = spearmanr(m, o).correlation
    lfc_dist = float(np.sqrt(np.mean((m - o) ** 2)))

    rho_boot = float("nan")
    dist_boot = float("nan")
    n = m.size
    if n >= 3 and n_boot > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        mb, ob = m[idx], o[idx]
        rm = np.argsort(np.argsort(mb, axis=1), axis=1).astype(np.float64)
        ro = np.argsort(np.argsort(ob, axis=1), axis=1).astype(np.float64)
        rm -= rm.mean(axis=1, keepdims=True)
        ro -= ro.mean(axis=1, keepdims=True)
        denom = np.sqrt((rm**2).sum(axis=1) * (ro**2).sum(axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            rhos = (rm * ro).sum(axis=1) / denom
        rhos = rhos[np.isfinite(rhos)]
        if rhos.size > 1:
            rho_boot = float(np.std(rhos, ddof=1))
        dists = np.sqrt(np.mean((mb - ob) ** 2, axis=1))
        dists = dists[np.isfinite(dists)]
        if dists.size > 1:
            dist_boot = float(np.std(dists, ddof=1))

    return {
        "spearman": float(rho) if rho == rho else float("nan"),
        "lfc_dist": lfc_dist,
        "spearman_boot_std": rho_boot,
        "lfc_dist_boot_std": dist_boot,
    }
