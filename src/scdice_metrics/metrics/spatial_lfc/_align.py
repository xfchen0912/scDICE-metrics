"""Stable gene-axis alignment for spatial LFC vectors (fail closed)."""

from __future__ import annotations

import numpy as np


class GeneAxisError(ValueError):
    pass


def validate_gene_axis(
    gene_ids: np.ndarray | list[str],
    *,
    context: str = "",
) -> np.ndarray:
    """Return a one-dimensional, non-empty, unique stable-gene axis."""
    raw = np.asarray(gene_ids)
    if raw.ndim != 1:
        raise GeneAxisError(f"{context}gene_ids must be one-dimensional, got shape {raw.shape}")
    g = np.asarray(raw, dtype=str)
    if g.size == 0:
        raise GeneAxisError(f"{context}gene_ids must be non-empty")
    blank = [x for x in g.tolist() if not str(x).strip()]
    if blank:
        raise GeneAxisError(f"{context}blank gene_ids are not allowed")
    unique, counts = np.unique(g, return_counts=True)
    duplicate = unique[counts > 1]
    if duplicate.size:
        raise GeneAxisError(f"{context}duplicate gene_ids e.g. {duplicate[:3].tolist()}")
    return g


def align_vectors_to_gene_ids(
    gene_ids: np.ndarray | list[str],
    values: np.ndarray,
    target_gene_ids: np.ndarray | list[str],
    *,
    context: str = "",
) -> np.ndarray:
    """Map ``values`` ordered like ``gene_ids`` onto ``target_gene_ids``."""
    g_src = validate_gene_axis(gene_ids, context=f"{context}source axis: ")
    g_tgt = validate_gene_axis(target_gene_ids, context=f"{context}target axis: ")
    v = np.asarray(values, dtype=np.float64).ravel()
    if v.size != g_src.size:
        raise GeneAxisError(f"{context}value length {v.size} != gene_ids length {g_src.size}")
    idx = {g: i for i, g in enumerate(g_src)}
    out = np.full(g_tgt.size, np.nan, dtype=np.float64)
    missing: list[str] = []
    for i, g in enumerate(g_tgt):
        j = idx.get(str(g))
        if j is None:
            missing.append(str(g))
        else:
            out[i] = v[j]
    if missing:
        preview = missing[:5]
        raise GeneAxisError(f"{context}unknown genes on target axis ({len(missing)}): {preview}")
    return out
