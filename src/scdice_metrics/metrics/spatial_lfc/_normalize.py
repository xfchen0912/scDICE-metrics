# SPDX-License-Identifier: MIT
# Adapted from CONCERT benchmark_evaluation/method_inputs.py and evaluate_concert_spacseq.py (MIT).

from __future__ import annotations

import hashlib

import numpy as np

LOG_CP10K_CLIP = 14.5


def raw_counts_to_logcp10k(counts: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Raw counts -> log-CP10K (per-cell library size normalization)."""
    x = np.clip(np.asarray(counts, dtype=np.float64), 0.0, None)
    if x.ndim == 1:
        ls = float(x.sum()) + eps
        return np.log1p(x / ls * 1e4)
    ls = x.sum(axis=1, keepdims=True) + eps
    return np.log1p(x / ls * 1e4)


def preds_concert_to_scoring_space(pred: np.ndarray) -> np.ndarray:
    """CONCERT decoder mean counts -> log-CP10K for LFC scoring."""
    return np.clip(raw_counts_to_logcp10k(pred), 0.0, LOG_CP10K_CLIP)


def poisson_at_observed_depth(
    pred_mean_counts: np.ndarray,
    raw_src_counts: np.ndarray,
    model_gene_columns: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Poisson-sample model genes at each source cell's observed library size (CONCERT cf_output).

    ``pred_mean_counts``: (n_cells, n_model_genes) non-negative means in model gene space.
    ``raw_src_counts``: (n_cells, n_genes_full) raw counts; library size uses ``model_gene_columns``.
    """
    raw = np.asarray(raw_src_counts, dtype=np.float64)
    p = np.asarray(pred_mean_counts, dtype=np.float64)
    cols = np.asarray(model_gene_columns, dtype=int)
    if p.ndim != 2 or raw.ndim != 2:
        raise ValueError("pred_mean_counts and raw_src_counts must be 2-D")
    if p.shape[0] != raw.shape[0]:
        raise ValueError("pred_mean_counts and raw_src_counts row count mismatch")
    if cols.ndim != 1 or cols.size != p.shape[1]:
        raise ValueError("model_gene_columns must match pred_mean_counts width")
    lib_c = raw[:, cols].sum(axis=1)
    p_norm = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    out = raw.copy()
    rng = np.random.default_rng(int(seed))
    out[:, cols] = rng.poisson(p_norm * lib_c[:, None])
    return out.astype(np.float64)


def stable_poisson_seed(
    *,
    protocol_version: str,
    eval_unit_id: str,
    method: str,
    replicate: int = 0,
    cf_poisson_seed_base: int = 0,
) -> int:
    """Deterministic seed (no Python ``hash()``)."""
    payload = f"{protocol_version}|{eval_unit_id}|{method}|{replicate}|{cf_poisson_seed_base}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)
