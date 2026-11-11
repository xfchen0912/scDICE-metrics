"""Cell-level target/reference expression pairs for scorer-side effect readout."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ._readout import DEFAULT_EPS, EffectReadoutSpec, effect_contrast

PAIR_SCHEMA = "cell_expression_pair_v1"
EXPRESSION_SPACE = "log1p_normalized"
ReferenceKind = Literal["decoded_source", "observed_source", "population"]


def gene_axis_hash(gene_ids: np.ndarray | list[str]) -> str:
    genes = [str(g) for g in np.asarray(gene_ids).tolist()]
    payload = json.dumps(genes, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _validate_log1p_matrix(
    cells: np.ndarray,
    *,
    name: str,
    require_nonnegative: bool = True,
) -> np.ndarray:
    arr = np.asarray(cells, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty 2d array.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} requires finite log1p-normalized values.")
    if require_nonnegative and np.any(arr < 0):
        raise ValueError(f"{name} requires finite, nonnegative log1p-normalized values.")
    return arr


@dataclass(frozen=True)
class CellExpressionPair:
    target_log1p: np.ndarray
    reference_log1p: np.ndarray
    gene_ids: np.ndarray
    target_row_ids: np.ndarray
    reference_row_ids: np.ndarray
    metadata: dict[str, Any]


def effect_from_log1p_pair(
    target_log1p: np.ndarray,
    reference_log1p: np.ndarray,
    spec: EffectReadoutSpec,
    *,
    require_nonnegative: bool = True,
) -> np.ndarray:
    """Scorer-side effect vector for one target/reference cell pair."""
    target = _validate_log1p_matrix(
        target_log1p, name="target_log1p", require_nonnegative=require_nonnegative
    )
    reference = _validate_log1p_matrix(
        reference_log1p, name="reference_log1p", require_nonnegative=require_nonnegative
    )
    if target.shape[1] != reference.shape[1]:
        raise ValueError("target and reference must share the gene dimension.")
    return effect_contrast(target, reference, spec)


def write_cell_expression_pair(
    path: str | Path,
    target_log1p: np.ndarray,
    reference_log1p: np.ndarray,
    gene_ids: np.ndarray | list[str],
    target_row_ids: np.ndarray | list[str],
    reference_row_ids: np.ndarray | list[str],
    *,
    method: str,
    task_id: str,
    reference_kind: ReferenceKind,
    row_alignment: str,
    extra_meta: dict[str, Any] | None = None,
    require_nonnegative: bool = True,
) -> dict[str, float | int]:
    """Persist a pair artifact; returns size and write timing for audits."""
    target = _validate_log1p_matrix(
        target_log1p, name="target_log1p", require_nonnegative=require_nonnegative
    )
    reference = _validate_log1p_matrix(
        reference_log1p, name="reference_log1p", require_nonnegative=require_nonnegative
    )
    genes = np.asarray(gene_ids, dtype=str)
    t_ids = np.asarray(target_row_ids, dtype=str)
    r_ids = np.asarray(reference_row_ids, dtype=str)
    if target.shape[1] != len(genes) or reference.shape[1] != len(genes):
        raise ValueError("gene axis length must match matrix columns.")
    if len(set(genes)) != len(genes):
        raise ValueError("gene_ids must be unique.")
    if len(t_ids) != len(target) or len(r_ids) != len(reference):
        raise ValueError("row id counts must match cell matrices.")
    effect_from_log1p_pair(
        target,
        reference,
        EffectReadoutSpec(profile="log_mean_log1p_normalized"),
        require_nonnegative=require_nonnegative,
    )

    meta: dict[str, Any] = {
        "schema": PAIR_SCHEMA,
        "expression_space": EXPRESSION_SPACE,
        "method": str(method),
        "task_id": str(task_id),
        "reference_kind": reference_kind,
        "row_alignment": str(row_alignment),
        "gene_hash": gene_axis_hash(genes),
        "normalization_gene_axis": "same as genes; scorer must not re-normalize",
    }
    if extra_meta:
        meta.update(extra_meta)

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    np.savez_compressed(
        out,
        target_log1p=target.astype(np.float32, copy=False),
        reference_log1p=reference.astype(np.float32, copy=False),
        gene_ids=genes,
        target_row_ids=t_ids,
        reference_row_ids=r_ids,
        metadata=np.asarray(json.dumps(meta)),
    )
    elapsed = time.perf_counter() - begin
    return {"bytes": int(out.stat().st_size), "write_seconds": float(elapsed)}


def load_cell_expression_pair(
    path: str | Path,
    *,
    expected_gene_ids: np.ndarray | list[str] | None = None,
) -> CellExpressionPair:
    with np.load(path, allow_pickle=False) as arrays:
        meta = json.loads(str(arrays["metadata"]))
        if meta.get("schema") != PAIR_SCHEMA:
            raise ValueError(f"unsupported pair schema: {meta.get('schema')!r}")
        if meta.get("expression_space") != EXPRESSION_SPACE:
            raise ValueError(f"unsupported expression_space: {meta.get('expression_space')!r}")
        genes = np.asarray(arrays["gene_ids"], dtype=str)
        if meta.get("gene_hash") != gene_axis_hash(genes):
            raise ValueError("gene_hash does not match embedded gene_ids.")
        if expected_gene_ids is not None:
            expected = np.asarray(expected_gene_ids, dtype=str)
            if not np.array_equal(genes, expected):
                raise ValueError("gene axis mismatch.")
        target = np.asarray(arrays["target_log1p"], dtype=np.float64)
        reference = np.asarray(arrays["reference_log1p"], dtype=np.float64)
        t_ids = np.asarray(arrays["target_row_ids"], dtype=str)
        r_ids = np.asarray(arrays["reference_row_ids"], dtype=str)

    if len(t_ids) != len(target) or len(r_ids) != len(reference):
        raise ValueError("row id counts must match cell matrices.")
    if meta.get("reference_kind") == "decoded_source":
        if len(target) != len(reference) or not np.array_equal(t_ids, r_ids):
            raise ValueError("decoded_source arms are not row-aligned.")

    return CellExpressionPair(
        target_log1p=target,
        reference_log1p=reference,
        gene_ids=genes,
        target_row_ids=t_ids,
        reference_row_ids=r_ids,
        metadata=meta,
    )


def readout_from_pair_file(
    path: str | Path,
    spec: EffectReadoutSpec,
    *,
    expected_gene_ids: np.ndarray | list[str] | None = None,
) -> tuple[np.ndarray, float]:
    """Load a pair artifact and return the effect vector plus read/aggregate seconds."""
    begin = time.perf_counter()
    pair = load_cell_expression_pair(path, expected_gene_ids=expected_gene_ids)
    signed_legacy = pair.metadata.get("log1p_value_policy") == "legacy_signed_npz"
    delta = effect_from_log1p_pair(
        pair.target_log1p,
        pair.reference_log1p,
        spec,
        require_nonnegative=not signed_legacy,
    )
    return delta, time.perf_counter() - begin


def legacy_readout_kind(kind: str, *, epsilon: float = DEFAULT_EPS) -> EffectReadoutSpec:
    """Map pilot keys ``spatial`` / ``pb`` / ``mlog`` to ``EffectReadoutSpec``."""
    if kind == "spatial":
        return EffectReadoutSpec(profile="log_mean_log1p_normalized", epsilon=epsilon)
    if kind == "pb":
        return EffectReadoutSpec(profile="log1p_mean_normalized", epsilon=epsilon)
    if kind == "mlog":
        return EffectReadoutSpec(profile="mean_log1p_normalized", epsilon=epsilon)
    raise ValueError(f"unknown legacy readout kind {kind!r}")
