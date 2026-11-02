"""Spatial perturbation LFC benchmarker (pure arrays, CONCERT-compatible primary metrics)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from scdice_metrics.metrics.spatial_lfc import (
    GeneAxisError,
    align_vectors_to_gene_ids,
    score_lfc_agreement,
    validate_gene_axis,
)

PROTOCOL_PERTURBMAP = "perturbmap_lfc_v1"
PROTOCOL_SPAC = "spacseq_precomputed_lfc_v1"
ALLOWED_PROTOCOLS = frozenset({PROTOCOL_PERTURBMAP, PROTOCOL_SPAC})

REF_DISJOINT_REPORTED = "disjoint_reported"
REF_HARNESS_NICHE = "harness_niche_control"


@dataclass(frozen=True)
class SpatialLFCTask:
    """One eval unit ready for multi-method LFC agreement scoring."""

    task_id: str
    assay_protocol: str
    gene_ids: np.ndarray
    obs_lfc: np.ndarray
    predicted: Mapping[str, np.ndarray]
    gene: str = ""
    slide: str = ""
    niche_key: str = ""
    regime: str = "seen"
    cohort_ids: tuple[str, ...] = ()
    obs_lfc_harness: np.ndarray | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.assay_protocol not in ALLOWED_PROTOCOLS:
            raise ValueError(f"unsupported assay_protocol {self.assay_protocol!r}")
        g = validate_gene_axis(self.gene_ids, context=f"task {self.task_id!r}: ")
        o = np.asarray(self.obs_lfc, dtype=np.float64).ravel()
        if o.size != g.size:
            raise ValueError(f"task {self.task_id!r}: obs_lfc length {o.size} != n_genes {g.size}")
        if not self.predicted:
            raise ValueError(f"task {self.task_id!r}: at least one method prediction required")
        if self.obs_lfc_harness is not None:
            h = np.asarray(self.obs_lfc_harness, dtype=np.float64).ravel()
            if h.size != g.size:
                raise ValueError(f"task {self.task_id!r}: obs_lfc_harness length {h.size} != n_genes {g.size}")
        for method, pred in self.predicted.items():
            if not method:
                raise ValueError("method name must be non-empty")
            p = np.asarray(pred, dtype=np.float64).ravel()
            if p.size != g.size:
                raise ValueError(
                    f"task {self.task_id!r} method {method!r}: pred length {p.size} != n_genes {g.size}"
                )


def _n_scored_genes(pred: np.ndarray, obs: np.ndarray) -> int:
    m = np.asarray(pred, dtype=np.float64).ravel()
    o = np.asarray(obs, dtype=np.float64).ravel()
    mask = np.isfinite(m) & np.isfinite(o)
    return int(mask.sum())


def _align_prediction(
    task: SpatialLFCTask,
    method: str,
    pred: np.ndarray,
    pred_gene_ids: np.ndarray | list[str] | None,
) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64).ravel()
    g_task = np.asarray(task.gene_ids, dtype=str)
    if pred_gene_ids is None:
        if p.size != g_task.size:
            raise GeneAxisError(
                f"task {task.task_id} method {method}: pred size {p.size} != task gene axis {g_task.size}"
            )
        return p
    return align_vectors_to_gene_ids(
        pred_gene_ids,
        p,
        g_task,
        context=f"task {task.task_id} method {method}: ",
    )


@dataclass
class SpatialLFCBenchmarker:
    """Score frozen LFC vectors for multiple methods × eval units."""

    tasks: Sequence[SpatialLFCTask]
    n_boot: int = 200
    seed: int = 0
    prediction_gene_ids: Mapping[str, Mapping[str, np.ndarray | list[str]]] | None = None

    def run(self) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        pred_axes = self.prediction_gene_ids or {}
        for task in self.tasks:
            method_axes = pred_axes.get(task.task_id, {})
            for method, raw_pred in task.predicted.items():
                pred = _align_prediction(task, method, raw_pred, method_axes.get(method))
                for ref_mode, obs in _obs_reference_views(task):
                    sc = score_lfc_agreement(pred, obs, n_boot=self.n_boot, seed=self.seed)
                    rows.append(
                        {
                            "task_id": task.task_id,
                            "method": method,
                            "assay_protocol": task.assay_protocol,
                            "reference_mode": ref_mode,
                            "gene": task.gene,
                            "slide": task.slide,
                            "niche_key": task.niche_key,
                            "regime": task.regime,
                            "cohort_ids": ",".join(task.cohort_ids),
                            "n_scored_genes": _n_scored_genes(pred, obs),
                            "lfc_spearman": sc["spearman"],
                            "lfc_dist": sc["lfc_dist"],
                            "lfc_spearman_boot_std": sc["spearman_boot_std"],
                            "lfc_dist_boot_std": sc["lfc_dist_boot_std"],
                            **dict(task.metadata),
                        }
                    )
        return pd.DataFrame(rows)

    def aggregate_by_gene(self, per_record: pd.DataFrame | None = None) -> pd.DataFrame:
        """Equal-weight mean of record-level metrics per (method, gene, reference_mode)."""
        df = per_record if per_record is not None else self.run()
        if df.empty:
            return df.copy()
        keys = ["method", "gene", "reference_mode", "assay_protocol"]
        agg = (
            df.groupby(keys, dropna=False)[["lfc_spearman", "lfc_dist", "n_scored_genes"]]
            .mean(numeric_only=True)
            .reset_index()
        )
        agg["n_records"] = df.groupby(keys, dropna=False).size().values
        return agg


def _obs_reference_views(task: SpatialLFCTask) -> list[tuple[str, np.ndarray]]:
    out: list[tuple[str, np.ndarray]] = [(REF_DISJOINT_REPORTED, np.asarray(task.obs_lfc, dtype=np.float64))]
    if task.obs_lfc_harness is not None and task.assay_protocol == PROTOCOL_PERTURBMAP:
        out.append((REF_HARNESS_NICHE, np.asarray(task.obs_lfc_harness, dtype=np.float64)))
    return out
