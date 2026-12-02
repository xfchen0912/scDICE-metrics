"""Counterfactual OOD swap benchmarker."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from scdice_metrics.benchmark._progress import iter_progress, print_status
from scdice_metrics.metrics._cellsimbench import (
    DegProfile,
    knn_jaccard_deltapert,
    mae,
    mae_degs,
    mse,
    mse_degs,
    nir_scores,
    pds_scores,
    pearson_deltactrl,
    pearson_deltactrl_degs,
    pearson_deltapert,
    pearson_deltapert_degs,
    r2_deltactrl,
    r2_deltactrl_degs,
    r2_deltapert,
    r2_deltapert_degs,
    weighted_r2_deltactrl,
    weighted_r2_deltapert,
    wmae,
    wmse,
)
from scdice_metrics.metrics._counterfactual import (
    _mean_profile,
    _n_features,
    _validate_feature_dimensions,
    cross_context_residual_delta_metrics,
    delta_cosine,
    delta_mae,
    delta_pearson,
    delta_rmse,
    delta_spearman,
    energy_distance,
    mean_gene_wasserstein,
    mmd_rbf,
    pseudobulk_mae,
    pseudobulk_pearson,
    pseudobulk_rmse,
    pseudobulk_spearman,
    pseudobulk_log1p_delta_metrics,
    pseudobulk_log1p_reference_delta_metrics,
    signed_de_recovery,
    systema_perturbed_centroid_delta_metrics,
    systema_pearson_delta_metrics,
    systema_reference_delta_metrics,
)

MetricType = bool | dict[str, Any]
MetricFn = Callable[..., float | dict[str, float]]

REFERENCE_METRICS = {
    "systema_pearson_delta",
    "systema_reference_delta",
    "cross_context_residual_delta",
    "systema_perturbed_centroid_delta",
    "delta_pearson",
    "delta_spearman",
    "delta_cosine",
    "delta_rmse",
    "delta_mae",
    "signed_de_recovery",
    "pseudobulk_log1p_delta",
    "pseudobulk_log1p_reference_delta",
    "pearson_deltactrl",
    "pearson_deltactrl_degs",
    "pearson_deltapert",
    "pearson_deltapert_degs",
    "r2_deltactrl",
    "r2_deltactrl_degs",
    "r2_deltapert",
    "r2_deltapert_degs",
    "weighted_r2_deltactrl",
    "weighted_r2_deltapert",
    "mse",
    "mae",
    "mse_degs",
    "mae_degs",
    "wmse",
    "wmae",
}

PANEL_METRICS = frozenset({"nir", "pds", "knn_jaccard_deltapert"})

CELLSIMBENCH_TASK_KWARGS_METRICS = frozenset(
    {
        "pearson_deltactrl",
        "pearson_deltactrl_degs",
        "pearson_deltapert",
        "pearson_deltapert_degs",
        "r2_deltactrl",
        "r2_deltactrl_degs",
        "r2_deltapert",
        "r2_deltapert_degs",
        "weighted_r2_deltactrl",
        "weighted_r2_deltapert",
        "mse_degs",
        "mae_degs",
        "wmse",
        "wmae",
        "signed_de_recovery",
    }
)

#: Reference metrics that additionally consume one task-level vector.  Values are
#: ``(CounterfactualTask attribute, metric-function keyword)`` pairs.  Keeping the
#: cross-context template and the absolute Systema reference in separate fields prevents the
#: two estimands from being conflated.
TASK_VECTOR_METRICS = {
    "systema_reference_delta": ("template", "template"),
    "pseudobulk_log1p_reference_delta": ("template_pseudobulk", "template"),
    "cross_context_residual_delta": (
        "cross_context_template",
        "cross_context_template",
    ),
    "systema_perturbed_centroid_delta": (
        "perturbed_centroid_reference",
        "perturbed_centroid_reference",
    ),
}

COUNTERFACTUAL_METRIC_INFO: dict[str, dict[str, Any]] = {
    "pseudobulk_pearson": {
        "display_name": "Pseudobulk Pearson",
        "group": "Expression",
        "higher_is_better": True,
        "requires_reference": False,
        "supports_gene_indices": True,
    },
    "pseudobulk_spearman": {
        "display_name": "Pseudobulk Spearman",
        "group": "Expression",
        "higher_is_better": True,
        "requires_reference": False,
        "supports_gene_indices": True,
    },
    "pseudobulk_rmse": {
        "display_name": "Pseudobulk RMSE",
        "group": "Expression",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": True,
    },
    "pseudobulk_mae": {
        "display_name": "Pseudobulk MAE",
        "group": "Expression",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": True,
    },
    "systema_pearson_delta_all_genes": {
        "display_name": "Systema Pearson-delta (all genes)",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "systema_reference_delta_all_genes": {
        "display_name": "Systema reference Pearson-delta (template-removed)",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "cross_context_residual_delta_all_genes": {
        "display_name": "Cross-context residual Pearson-delta (all genes)",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "systema_perturbed_centroid_delta_all_genes": {
        "display_name": "Systema perturbed-centroid Pearson-delta (all genes)",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "delta_pearson": {
        "display_name": "Delta Pearson",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": True,
    },
    "delta_spearman": {
        "display_name": "Delta Spearman",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": True,
    },
    "delta_cosine": {
        "display_name": "Delta Cosine",
        "group": "Effect fidelity",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": True,
    },
    "delta_rmse": {
        "display_name": "Delta RMSE",
        "group": "Effect fidelity",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": True,
    },
    "delta_mae": {
        "display_name": "Delta MAE",
        "group": "Effect fidelity",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": True,
    },
    "energy_distance": {
        "display_name": "Energy Distance",
        "group": "Distribution",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "mmd_rbf": {
        "display_name": "MMD (RBF)",
        "group": "Distribution",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "mean_gene_wasserstein": {
        "display_name": "Mean Gene Wasserstein",
        "group": "Distribution",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": True,
    },
    "pearson_deltactrl": {
        "display_name": "Pearson (Δ Ctrl)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "pearson_deltactrl_degs": {
        "display_name": "Pearson (Δ Ctrl DEG top-100)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "pearson_deltapert": {
        "display_name": "Pearson (Δ Pert)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "pearson_deltapert_degs": {
        "display_name": "Pearson (Δ Pert DEG top-100)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "r2_deltactrl": {
        "display_name": "R² (Δ Ctrl)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "r2_deltactrl_degs": {
        "display_name": "R² (Δ Ctrl DEG top-100)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "r2_deltapert": {
        "display_name": "R² (Δ Pert)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "r2_deltapert_degs": {
        "display_name": "R² (Δ Pert DEG top-100)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "weighted_r2_deltactrl": {
        "display_name": "Weighted R² (Δ Ctrl)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "weighted_r2_deltapert": {
        "display_name": "Weighted R² (Δ Pert)",
        "group": "CellSimBench effect",
        "higher_is_better": True,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "mse": {
        "display_name": "MSE",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "mae": {
        "display_name": "MAE",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "mse_degs": {
        "display_name": "MSE (DEG top-100)",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "mae_degs": {
        "display_name": "MAE (DEG top-100)",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "wmse": {
        "display_name": "WMSE",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "wmae": {
        "display_name": "WMAE",
        "group": "CellSimBench expression",
        "higher_is_better": False,
        "requires_reference": True,
        "supports_gene_indices": False,
    },
    "nir": {
        "display_name": "NIR",
        "group": "CellSimBench identity",
        "higher_is_better": True,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "pds": {
        "display_name": "PDS",
        "group": "CellSimBench identity",
        "higher_is_better": True,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
    "knn_jaccard_deltapert": {
        "display_name": "KNN Jaccard (Δ Pert)",
        "group": "CellSimBench manifold",
        "higher_is_better": True,
        "requires_reference": False,
        "supports_gene_indices": False,
    },
}

SIGNED_DE_DISPLAY = {
    "precision": "Signed DE Precision",
    "recall": "Signed DE Recall",
    "f1": "Signed DE F1",
    "jaccard": "Signed DE Jaccard",
    "direction_accuracy_true_top": "Signed DE Direction Accuracy",
    "signed_precision": "Signed DE Signed Precision",
    "up_precision": "Signed DE Up Precision",
    "down_precision": "Signed DE Down Precision",
    "topk_overlap": "Independent DE Top-k Overlap",
    "direction_accuracy": "Independent DE Direction Accuracy",
    "lfc_spearman": "Independent DE LFC Rank Correlation",
    "significant_deg_recall": "Independent Significant-DEG Recall",
}

METRIC_FUNCTIONS: dict[str, MetricFn] = {
    "pseudobulk_pearson": pseudobulk_pearson,
    "pseudobulk_spearman": pseudobulk_spearman,
    "pseudobulk_rmse": pseudobulk_rmse,
    "pseudobulk_mae": pseudobulk_mae,
    "systema_pearson_delta": systema_pearson_delta_metrics,
    "systema_reference_delta": systema_reference_delta_metrics,
    "cross_context_residual_delta": cross_context_residual_delta_metrics,
    "systema_perturbed_centroid_delta": systema_perturbed_centroid_delta_metrics,
    "pseudobulk_log1p_delta": pseudobulk_log1p_delta_metrics,
    "pseudobulk_log1p_reference_delta": pseudobulk_log1p_reference_delta_metrics,
    "delta_pearson": delta_pearson,
    "delta_spearman": delta_spearman,
    "delta_cosine": delta_cosine,
    "delta_rmse": delta_rmse,
    "delta_mae": delta_mae,
    "signed_de_recovery": signed_de_recovery,
    "energy_distance": energy_distance,
    "mmd_rbf": mmd_rbf,
    "mean_gene_wasserstein": mean_gene_wasserstein,
    "pearson_deltactrl": pearson_deltactrl,
    "pearson_deltactrl_degs": pearson_deltactrl_degs,
    "pearson_deltapert": pearson_deltapert,
    "pearson_deltapert_degs": pearson_deltapert_degs,
    "r2_deltactrl": r2_deltactrl,
    "r2_deltactrl_degs": r2_deltactrl_degs,
    "r2_deltapert": r2_deltapert,
    "r2_deltapert_degs": r2_deltapert_degs,
    "weighted_r2_deltactrl": weighted_r2_deltactrl,
    "weighted_r2_deltapert": weighted_r2_deltapert,
    "mse": mse,
    "mae": mae,
    "mse_degs": mse_degs,
    "mae_degs": mae_degs,
    "wmse": wmse,
    "wmae": wmae,
}

PARTITION_COLUMNS = ["swap_type", "match_other_factor"]


@dataclass
class CounterfactualTask:
    task_id: str
    observed: Any
    predicted: Mapping[str, Any]
    reference: Any
    gene_names: Any | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    #: Optional per-gene reference shift for ``systema_reference_delta``: the average
    #: response of the *training* items (Systema's perturbed-centroid template). ``None``
    #: makes the template-removed metric degenerate to the plain control-referenced one.
    template: Any | None = None
    #: Same idea as ``template`` but measured in the consistent-aggregation space, for
    #: ``pseudobulk_log1p_reference_delta`` (the two templates are *not* interchangeable:
    #: one lives in ``mean_i log1p``, the other in ``log1p(mean_i)``).
    template_pseudobulk: Any | None = None
    #: Response template estimated from other OOD contexts.  This is not Systema's
    #: perturbed-centroid reference and is consumed only by ``cross_context_residual_delta``.
    cross_context_template: Any | None = None
    #: Absolute equal-weighted mean of eligible training-perturbation centroids, consumed by
    #: ``systema_perturbed_centroid_delta``.
    perturbed_centroid_reference: Any | None = None
    #: Fold-specific dataset mean profile for CellSimBench ``deltapert`` metrics.
    dataset_mean: Any | None = None
    #: GT-half DEG weights and top-gene mask aligned to evaluation genes.
    deg: DegProfile | None = None


@dataclass(frozen=True)
class Counterfactual:
    pseudobulk_pearson: MetricType = True
    pseudobulk_spearman: MetricType = False
    pseudobulk_rmse: MetricType = True
    pseudobulk_mae: MetricType = False

    systema_pearson_delta: MetricType = field(default_factory=lambda: {"top_k": 20})
    #: Reference shifted by ``CounterfactualTask.template`` (Systema's perturbed-centroid
    #: reference). Off by default: it needs a per-task template to be supplied.
    systema_reference_delta: MetricType = False
    #: Historical cross-context template estimand under an explicit, non-Systema name.
    cross_context_residual_delta: MetricType = False
    #: Strict Systema reference built from training perturbation centroids.
    systema_perturbed_centroid_delta: MetricType = False
    delta_pearson: MetricType = False
    delta_spearman: MetricType = True
    delta_cosine: MetricType = False
    delta_rmse: MetricType = True
    delta_mae: MetricType = False

    signed_de_recovery: MetricType = field(default_factory=lambda: {"top_k": 50})

    #: Effect metrics after aggregating both sides identically (``log1p(pseudobulk CPM)``).
    #: Removes the Jensen-gap mismatch between ``mean_i log1p`` (observations) and
    #: ``log1p(mean_i)`` (generative models). See docs §4.3.1.
    pseudobulk_log1p_delta: MetricType = False
    #: The same consistent aggregation with Systema's reference shift applied, i.e. the
    #: ``log1p(pseudobulk) x perturbed-centroid`` cell of the 2x2 in docs §4.7.
    pseudobulk_log1p_reference_delta: MetricType = False

    energy_distance: MetricType = True
    mmd_rbf: MetricType = False
    mean_gene_wasserstein: MetricType = False

    pearson_deltactrl: MetricType = False
    pearson_deltactrl_degs: MetricType = False
    pearson_deltapert: MetricType = False
    pearson_deltapert_degs: MetricType = False
    r2_deltactrl: MetricType = False
    r2_deltactrl_degs: MetricType = False
    r2_deltapert: MetricType = False
    r2_deltapert_degs: MetricType = False
    weighted_r2_deltactrl: MetricType = False
    weighted_r2_deltapert: MetricType = False
    mse: MetricType = False
    mae: MetricType = False
    mse_degs: MetricType = False
    mae_degs: MetricType = False
    wmse: MetricType = False
    wmae: MetricType = False
    nir: MetricType = False
    pds: MetricType = False
    knn_jaccard_deltapert: MetricType = field(default_factory=lambda: {"k": 20})

    @classmethod
    def cellsimbench(cls) -> Counterfactual:
        """Enable the CellSimBench calibration metric set (``METRICS_CONFIG``).

        Covers dual-delta Pearson/R² (all genes and DEG top-100), weighted R²,
        full-spectrum and DEG MSE/MAE, WMSE/WMAE, NIR, and PDS. Also keeps
        ``knn_jaccard_deltapert`` (present in the original engine, not in the
        calibration table). Does not include GSEA ``pathway_recovery_deltapert``.
        """
        return cls(
            pseudobulk_pearson=False,
            pseudobulk_rmse=False,
            pseudobulk_mae=False,
            systema_pearson_delta=False,
            delta_spearman=False,
            delta_rmse=False,
            delta_mae=False,
            signed_de_recovery=False,
            energy_distance=False,
            pearson_deltactrl=True,
            pearson_deltactrl_degs=True,
            pearson_deltapert=True,
            pearson_deltapert_degs=True,
            r2_deltactrl=True,
            r2_deltactrl_degs=True,
            r2_deltapert=True,
            r2_deltapert_degs=True,
            weighted_r2_deltactrl=True,
            weighted_r2_deltapert=True,
            mse=True,
            mae=True,
            mse_degs=True,
            mae_degs=True,
            wmse=True,
            wmae=True,
            nir=True,
            pds=True,
            knn_jaccard_deltapert={"k": 20},
        )


def _n_units(X: Any) -> int:
    shape = getattr(X, "shape", None)
    if shape is None:
        raise TypeError("Input must have a shape attribute.")
    if len(shape) == 1:
        return 1
    if len(shape) == 2:
        return int(shape[0])
    raise ValueError("Input must be one- or two-dimensional.")


def _validate_tasks(tasks: Sequence[CounterfactualTask]) -> None:
    if not tasks:
        raise ValueError("At least one CounterfactualTask is required.")

    seen: set[str] = set()
    for task in tasks:
        if not task.task_id:
            raise ValueError("CounterfactualTask.task_id must be non-empty.")
        if task.task_id in seen:
            raise ValueError(f"Duplicate CounterfactualTask.task_id: {task.task_id}")
        seen.add(task.task_id)
        if task.reference is None:
            raise ValueError(f"CounterfactualTask.reference is required for task {task.task_id!r}.")
        if not task.predicted:
            raise ValueError(f"CounterfactualTask.predicted must contain at least one method for task {task.task_id!r}.")

        n_genes = _n_features(task.observed, name="observed")
        _validate_feature_dimensions(
            (task.observed, "observed"),
            (task.reference, "reference"),
        )
        for method, predicted in task.predicted.items():
            _validate_feature_dimensions((predicted, f"predicted[{method}]"))
            if _n_features(predicted, name=f"predicted[{method}]") != n_genes:
                raise ValueError(f"Feature count mismatch for method {method!r} in task {task.task_id!r}.")

        if task.gene_names is not None and len(task.gene_names) != n_genes:
            raise ValueError(
                f"gene_names length ({len(task.gene_names)}) does not match feature count ({n_genes}) "
                f"for task {task.task_id!r}."
            )

        for field_name in (
            "template",
            "template_pseudobulk",
            "cross_context_template",
            "perturbed_centroid_reference",
        ):
            value = getattr(task, field_name)
            if value is None:
                continue
            vector = np.asarray(value).ravel()
            if vector.size != n_genes:
                raise ValueError(
                    f"{field_name} length ({vector.size}) does not match feature count ({n_genes}) "
                    f"for task {task.task_id!r}."
                )
            if not np.all(np.isfinite(vector)):
                raise ValueError(
                    f"{field_name} contains non-finite values for task {task.task_id!r}."
                )

        if task.dataset_mean is not None:
            _validate_feature_dimensions((task.dataset_mean, "dataset_mean"))
            if _n_features(task.dataset_mean, name="dataset_mean") != n_genes:
                raise ValueError(
                    f"dataset_mean feature count does not match observed for task {task.task_id!r}."
                )

        if task.deg is not None:
            deg = task.deg
            if deg.weights.size != n_genes or deg.top_mask.size != n_genes:
                raise ValueError(f"deg weights/mask length mismatch for task {task.task_id!r}.")
            if task.deg.source == "predictor_half":
                warnings.warn(
                    f"Task {task.task_id!r} uses deg.source='predictor_half'; "
                    "CellSimBench recommends GT-half DEGs for evaluation.",
                    UserWarning,
                    stacklevel=2,
                )


def _metric_kwargs(config: MetricType) -> dict[str, Any]:
    return dict(config) if isinstance(config, dict) else {}


def _iter_enabled_metrics(config: Counterfactual) -> list[tuple[str, dict[str, Any]]]:
    enabled: list[tuple[str, dict[str, Any]]] = []
    for metric_name, use_metric_or_kwargs in asdict(config).items():
        if use_metric_or_kwargs:
            enabled.append((metric_name, _metric_kwargs(use_metric_or_kwargs)))
    return enabled


def _metric_info(metric_key: str) -> dict[str, Any]:
    if metric_key in COUNTERFACTUAL_METRIC_INFO:
        return COUNTERFACTUAL_METRIC_INFO[metric_key]
    if metric_key.startswith("pseudobulk_log1p_delta_"):
        return {
            "display_name": "Pseudobulk-log1p " + metric_key.removeprefix("pseudobulk_log1p_delta_").replace("_", " "),
            "group": "Effect fidelity (consistent aggregation)",
            "higher_is_better": not metric_key.endswith("_rmse"),
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    if metric_key.startswith("pseudobulk_log1p_reference_delta_"):
        return {
            "display_name": "Pseudobulk-log1p reference "
            + metric_key.removeprefix("pseudobulk_log1p_reference_delta_").replace("_", " "),
            "group": "Effect fidelity (consistent aggregation, template-removed)",
            "higher_is_better": not metric_key.endswith("_rmse"),
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    if metric_key.startswith("systema_pearson_delta_top") and metric_key.endswith("_true_effect"):
        return {
            "display_name": "Systema Pearson-delta (top-k true effect)",
            "group": "Effect fidelity",
            "higher_is_better": True,
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    if metric_key.startswith("systema_reference_delta_top") and metric_key.endswith("_true_effect"):
        return {
            "display_name": "Systema reference Pearson-delta (template-removed, top-k true effect)",
            "group": "Effect fidelity",
            "higher_is_better": True,
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    if metric_key.startswith("systema_reference_delta_top") and metric_key.endswith("_specific_effect"):
        return {
            "display_name": "Systema reference Pearson-delta (template-removed, top-k specific effect)",
            "group": "Effect fidelity",
            "higher_is_better": True,
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    explicit_reference_names = {
        "cross_context_residual_delta": "Cross-context residual Pearson-delta",
        "systema_perturbed_centroid_delta": "Systema perturbed-centroid Pearson-delta",
    }
    for prefix, display_name in explicit_reference_names.items():
        if metric_key.startswith(f"{prefix}_top") and metric_key.endswith("_true_effect"):
            return {
                "display_name": f"{display_name} (top-k true effect)",
                "group": "Effect fidelity",
                "higher_is_better": True,
                "requires_reference": True,
                "supports_gene_indices": False,
            }
        if metric_key.startswith(f"{prefix}_top") and metric_key.endswith("_specific_effect"):
            return {
                "display_name": f"{display_name} (top-k specific effect)",
                "group": "Effect fidelity",
                "higher_is_better": True,
                "requires_reference": True,
                "supports_gene_indices": False,
            }
    if metric_key.startswith("signed_de_recovery_"):
        suffix = metric_key.removeprefix("signed_de_recovery_")
        return {
            "display_name": SIGNED_DE_DISPLAY.get(suffix, metric_key),
            "group": "DE recovery",
            "higher_is_better": True,
            "requires_reference": True,
            "supports_gene_indices": False,
        }
    raise KeyError(f"Unknown metric key: {metric_key}")


def _flatten_metric_outputs(metric_name: str, raw: float | dict[str, float], kwargs: dict[str, Any]) -> dict[str, float]:
    if metric_name == "systema_pearson_delta":
        if not isinstance(raw, dict):
            raise TypeError("systema_pearson_delta_metrics must return a dictionary.")
        top_k = int(kwargs.get("top_k", 20))
        top_key = f"top{top_k}_true_effect"
        if top_key not in raw:
            raise KeyError(f"Missing {top_key!r} in systema_pearson_delta output.")
        return {
            "systema_pearson_delta_all_genes": float(raw["all_genes"]),
            f"systema_pearson_delta_top{top_k}_true_effect": float(raw[top_key]),
        }
    explicit_reference_metrics = {
        "systema_reference_delta",
        "cross_context_residual_delta",
        "systema_perturbed_centroid_delta",
    }
    if metric_name in explicit_reference_metrics:
        if not isinstance(raw, dict):
            raise TypeError(f"{metric_name} must return a dictionary.")
        top_k = int(kwargs.get("top_k", 20))
        keys = ("true_effect", "specific_effect")
        missing = [k for k in keys if f"top{top_k}_{k}" not in raw]
        if missing:
            raise KeyError(f"Missing {missing} in {metric_name} output.")
        out = {
            f"{metric_name}_all_genes": float(raw["all_genes"]),
        }
        for key in keys:
            out[f"{metric_name}_top{top_k}_{key}"] = float(raw[f"top{top_k}_{key}"])
        return out
    if metric_name == "signed_de_recovery":
        if not isinstance(raw, dict):
            raise TypeError("signed_de_recovery must return a dictionary.")
        return {f"signed_de_recovery_{key}": float(value) for key, value in raw.items()}
    if metric_name == "pseudobulk_log1p_delta":
        if not isinstance(raw, dict):
            raise TypeError("pseudobulk_log1p_delta_metrics must return a dictionary.")
        return {f"pseudobulk_log1p_delta_{key}": float(value) for key, value in raw.items()}
    if metric_name == "pseudobulk_log1p_reference_delta":
        if not isinstance(raw, dict):
            raise TypeError(
                "pseudobulk_log1p_reference_delta_metrics must return a dictionary."
            )
        return {
            f"pseudobulk_log1p_reference_delta_{key}": float(value)
            for key, value in raw.items()
        }
    if isinstance(raw, dict):
        return {str(key): float(value) for key, value in raw.items()}
    return {metric_name: float(raw)}


_CELL_LEVEL_METRICS = frozenset({"energy_distance", "mmd_rbf", "mean_gene_wasserstein"})
_PB_LOG1P_METRICS = frozenset({"pseudobulk_log1p_delta", "pseudobulk_log1p_reference_delta"})


def _cellsimbench_kwargs(
    task: CounterfactualTask | None,
    *,
    dataset_mean_override: Any = None,
) -> dict[str, Any]:
    if task is None:
        return {}
    ds_mean = dataset_mean_override if dataset_mean_override is not None else task.dataset_mean
    return {"dataset_mean": ds_mean, "deg": task.deg}


def _run_metric(
    metric_name: str,
    observed: Any,
    predicted: Any,
    reference: Any,
    kwargs: dict[str, Any],
    *,
    task: CounterfactualTask | None = None,
    dataset_mean_override: Any = None,
) -> dict[str, float]:
    metric_fn = METRIC_FUNCTIONS[metric_name]
    cs_kwargs = (
        _cellsimbench_kwargs(task, dataset_mean_override=dataset_mean_override)
        if metric_name in CELLSIMBENCH_TASK_KWARGS_METRICS
        else {}
    )
    if metric_name in TASK_VECTOR_METRICS:
        task_field, keyword = TASK_VECTOR_METRICS[metric_name]
        vector = getattr(task, task_field, None) if task is not None else None
        raw = metric_fn(
            observed,
            predicted,
            reference,
            **{keyword: vector},
            **cs_kwargs,
            **kwargs,
        )
    elif metric_name in REFERENCE_METRICS:
        raw = metric_fn(observed, predicted, reference, **cs_kwargs, **kwargs)
    else:
        raw = metric_fn(observed, predicted, **kwargs)
    return _flatten_metric_outputs(metric_name, raw, kwargs)


def _covariate_groups(task_ids: Sequence[str], metadata_rows: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for task_id, meta in zip(task_ids, metadata_rows, strict=True):
        cov = meta.get("covariate", "_all")
        groups.setdefault(str(cov), []).append(task_id)
    return groups


def _append_panel_metric_rows(
    tasks: Sequence[CounterfactualTask],
    enabled: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    precomputed_task_profiles: dict[str, tuple[np.ndarray, np.ndarray | None, dict[str, Any], int, int]] | None = None,
    precomputed_pred_profiles: dict[tuple[str, str], tuple[np.ndarray, int]] | None = None,
) -> None:
    if not enabled:
        return

    methods: set[str] = set()
    for task in tasks:
        methods.update(task.predicted.keys())

    truth_profiles_all: dict[str, np.ndarray] = {}
    ds_means_all: dict[str, np.ndarray | None] = {}
    metadata_all: dict[str, dict[str, Any]] = {}
    n_obs_all: dict[str, int] = {}
    n_ref_all: dict[str, int] = {}

    for task in tasks:
        tid = task.task_id
        if precomputed_task_profiles is not None and tid in precomputed_task_profiles:
            obs_m, ds_m, meta, n_o, n_r = precomputed_task_profiles[tid]
        else:
            obs_m = _mean_profile(task.observed, name="observed")
            ds_m = _mean_profile(task.dataset_mean, name="dataset_mean") if task.dataset_mean is not None else None
            meta = _task_metadata_row(task)
            n_o = _n_units(task.observed)
            n_r = _n_units(task.reference)
        truth_profiles_all[tid] = obs_m
        ds_means_all[tid] = ds_m
        metadata_all[tid] = meta
        n_obs_all[tid] = n_o
        n_ref_all[tid] = n_r

    for method in methods:
        pred_profiles: dict[str, np.ndarray] = {}
        truth_profiles: dict[str, np.ndarray] = {}
        pred_deltamean: dict[str, np.ndarray] = {}
        truth_deltamean: dict[str, np.ndarray] = {}
        task_ids: list[str] = []
        n_pred_map: dict[str, int] = {}

        for task in tasks:
            if method not in task.predicted:
                continue
            tid = task.task_id
            task_ids.append(tid)
            truth_profiles[tid] = truth_profiles_all[tid]
            if precomputed_pred_profiles is not None and (method, tid) in precomputed_pred_profiles:
                pred_m, n_p = precomputed_pred_profiles[(method, tid)]
            else:
                pred_raw = task.predicted[method]
                pred_m = _mean_profile(pred_raw, name="predicted")
                n_p = _n_units(pred_raw)
            pred_profiles[tid] = pred_m
            n_pred_map[tid] = n_p
            ds_m = ds_means_all[tid]
            if ds_m is not None:
                truth_deltamean[tid] = truth_profiles[tid] - ds_m
                pred_deltamean[tid] = pred_m - ds_m

        if len(pred_profiles) < 2:
            continue

        meta_rows = [metadata_all[tid] for tid in task_ids]
        cov_groups = _covariate_groups(task_ids, meta_rows)

        pred_df = pd.DataFrame(np.vstack([pred_profiles[tid] for tid in task_ids]), index=task_ids)
        truth_df = pd.DataFrame(np.vstack([truth_profiles[tid] for tid in task_ids]), index=task_ids)

        panel_scores: dict[str, dict[str, float]] = {}
        if "nir" in enabled:
            panel_scores["nir"] = nir_scores(pred_df, truth_df, covariate_groups=cov_groups)
        if "pds" in enabled:
            panel_scores["pds"] = pds_scores(pred_df, truth_df, covariate_groups=cov_groups)
        if "knn_jaccard_deltapert" in enabled and len(pred_deltamean) >= 2:
            k = int(enabled["knn_jaccard_deltapert"].get("k", 20))
            dm_ids = list(pred_deltamean.keys())
            pred_dm = pd.DataFrame(np.vstack([pred_deltamean[tid] for tid in dm_ids]), index=dm_ids)
            truth_dm = pd.DataFrame(np.vstack([truth_deltamean[tid] for tid in dm_ids]), index=dm_ids)
            panel_scores["knn_jaccard_deltapert"] = knn_jaccard_deltapert(pred_dm, truth_dm, k=k)

        for metric_name, scores in panel_scores.items():
            info = _metric_info(metric_name)
            for tid in task_ids:
                if tid not in scores:
                    continue
                rows.append(
                    {
                        "method": method,
                        "task_id": tid,
                        "metric": metric_name,
                        "display_name": info["display_name"],
                        "metric_group": info["group"],
                        "value": float(scores[tid]),
                        "higher_is_better": info["higher_is_better"],
                        "n_observed": n_obs_all[tid],
                        "n_predicted": n_pred_map[tid],
                        "n_reference": n_ref_all[tid],
                        **metadata_all[tid],
                    }
                )


def _aggregate(values: pd.Series, aggregate: str) -> float:
    if aggregate == "median":
        return float(values.median())
    if aggregate == "mean":
        return float(values.mean())
    raise ValueError("aggregate must be 'mean' or 'median'.")


def _task_metadata_row(task: CounterfactualTask) -> dict[str, Any]:
    row = dict(task.metadata)
    row.setdefault("task_id", task.task_id)
    return row


class CounterfactualBenchmarker:
    """Benchmark counterfactual swap predictions across tasks and methods."""

    def __init__(
        self,
        tasks: list[CounterfactualTask],
        counterfactual_metrics: Counterfactual | None = None,
        *,
        progress_bar: bool = True,
    ) -> None:
        _validate_tasks(tasks)
        self.tasks = tasks
        self.counterfactual_metrics = counterfactual_metrics or Counterfactual()
        self._progress_bar = progress_bar
        self._benchmarked = False
        self._results = pd.DataFrame()

    def benchmark(self) -> None:
        """Run configured metrics for every task and method."""
        if self._benchmarked:
            warnings.warn(
                "The benchmark has already been run. Running it again will overwrite the previous results.",
                UserWarning,
            )

        enabled_metrics = _iter_enabled_metrics(self.counterfactual_metrics)
        per_task_enabled = [(n, k) for n, k in enabled_metrics if n not in PANEL_METRICS]
        panel_enabled = {
            n: k for n, k in enabled_metrics if n in PANEL_METRICS
        }
        rows: list[dict[str, Any]] = []

        need_mean_profile = bool(panel_enabled) or any(
            m not in _CELL_LEVEL_METRICS and m not in _PB_LOG1P_METRICS for m, _ in per_task_enabled
        )
        need_pb_log1p = any(m in _PB_LOG1P_METRICS for m, _ in per_task_enabled)
        precomputed_task_profiles: dict[str, tuple[np.ndarray, np.ndarray | None, dict[str, Any], int, int]] = {}
        precomputed_pred_profiles: dict[tuple[str, str], tuple[np.ndarray, int]] = {}

        print_status("[bold cyan]Running counterfactual benchmark metrics…[/]", disable=not self._progress_bar)
        for task in iter_progress(
            self.tasks,
            description="[cyan]Counterfactual tasks",
            disable=not self._progress_bar,
            total=len(self.tasks),
        ):
            metadata = _task_metadata_row(task)
            n_obs = _n_units(task.observed)
            n_ref = _n_units(task.reference)
            obs_mean = _mean_profile(task.observed, name="observed") if need_mean_profile else None
            ref_mean = (
                _mean_profile(task.reference, name="reference")
                if (need_mean_profile and task.reference is not None)
                else None
            )
            ds_mean = (
                _mean_profile(task.dataset_mean, name="dataset_mean")
                if (need_mean_profile and task.dataset_mean is not None)
                else None
            )
            if obs_mean is not None:
                precomputed_task_profiles[task.task_id] = (obs_mean, ds_mean, metadata, n_obs, n_ref)

            obs_pb = _pseudobulk_log1p_profile(task.observed, name="observed") if need_pb_log1p else None
            ref_pb = (
                _pseudobulk_log1p_profile(task.reference, name="reference")
                if (need_pb_log1p and task.reference is not None)
                else None
            )

            for method, predicted in task.predicted.items():
                n_pred = _n_units(predicted)
                pred_mean = _mean_profile(predicted, name="predicted") if need_mean_profile else None
                if pred_mean is not None:
                    precomputed_pred_profiles[(method, task.task_id)] = (pred_mean, n_pred)
                pred_pb = _pseudobulk_log1p_profile(predicted, name="predicted") if need_pb_log1p else None

                for metric_name, metric_kwargs in per_task_enabled:
                    if metric_name not in METRIC_FUNCTIONS:
                        continue
                    if metric_name in _CELL_LEVEL_METRICS:
                        obs_in, pred_in, ref_in = task.observed, predicted, task.reference
                    elif metric_name in _PB_LOG1P_METRICS:
                        obs_in, pred_in, ref_in = obs_pb, pred_pb, ref_pb
                    else:
                        obs_in, pred_in, ref_in = obs_mean, pred_mean, ref_mean

                    values = _run_metric(
                        metric_name,
                        obs_in,
                        pred_in,
                        ref_in,
                        metric_kwargs,
                        task=task,
                        dataset_mean_override=ds_mean,
                    )
                    for metric_key, metric_value in values.items():
                        info = _metric_info(metric_key)
                        rows.append(
                            {
                                "method": method,
                                "task_id": task.task_id,
                                "metric": metric_key,
                                "display_name": info["display_name"],
                                "metric_group": info["group"],
                                "value": metric_value,
                                "higher_is_better": info["higher_is_better"],
                                "n_observed": n_obs,
                                "n_predicted": n_pred,
                                "n_reference": n_ref,
                                **metadata,
                            }
                        )

        _append_panel_metric_rows(
            self.tasks,
            panel_enabled,
            rows,
            precomputed_task_profiles=precomputed_task_profiles if need_mean_profile else None,
            precomputed_pred_profiles=precomputed_pred_profiles if need_mean_profile else None,
        )

        self._results = pd.DataFrame(rows)
        self._benchmarked = True
        print_status("[bold green]✅ Counterfactual benchmark complete.[/]", disable=not self._progress_bar)

    def _require_results(self) -> pd.DataFrame:
        if not self._benchmarked:
            raise RuntimeError("Call benchmark() before requesting results.")
        return self._results

    def get_results(
        self,
        *,
        long_format: bool = True,
        aggregate: str = "median",
    ) -> pd.DataFrame:
        """Return task-level or aggregated benchmark results."""
        df = self._require_results().copy()
        if long_format:
            return df

        for col in PARTITION_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

        if aggregate not in ("mean", "median"):
            raise ValueError("aggregate must be 'mean' or 'median'.")
        grouped = (
            df.groupby(PARTITION_COLUMNS + ["method", "metric"], dropna=False)["value"]
            .agg(aggregate)
            .reset_index()
        )
        wide = grouped.pivot_table(
            index=PARTITION_COLUMNS + ["method"],
            columns="metric",
            values="value",
            aggfunc="first",
        )
        display_map = df.drop_duplicates("metric").set_index("metric")["display_name"]
        wide = wide.rename(columns=lambda metric: display_map.get(metric, metric))
        return wide.sort_index()

    def get_swap_summary(
        self,
        *,
        by_cell_type: bool = False,
        aggregate: str = "median",
    ) -> pd.DataFrame:
        """Summarize benchmark results with swap-aware partitions."""
        df = self._require_results().copy()
        for col in PARTITION_COLUMNS + ["cell_type"]:
            if col not in df.columns:
                df[col] = np.nan

        if aggregate not in ("mean", "median"):
            raise ValueError("aggregate must be 'mean' or 'median'.")
        if by_cell_type:
            group_cols = PARTITION_COLUMNS + ["method", "cell_type", "metric"]
            summary = (
                df.groupby(group_cols, dropna=False)["value"]
                .agg(aggregate)
                .reset_index()
            )
        else:
            stage1 = (
                df.groupby(PARTITION_COLUMNS + ["method", "cell_type", "metric"], dropna=False)["value"]
                .agg(aggregate)
                .reset_index()
            )
            summary = (
                stage1.groupby(PARTITION_COLUMNS + ["method", "metric"], dropna=False)["value"]
                .agg(aggregate)
                .reset_index()
            )

        display_map = df.drop_duplicates("metric").set_index("metric")["display_name"]
        summary["display_name"] = summary["metric"].map(lambda metric: display_map.get(metric, metric))
        return summary
