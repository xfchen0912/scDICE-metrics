from ._counterfactual import Counterfactual, CounterfactualBenchmarker, CounterfactualTask
from scdice_metrics.metrics._cellsimbench import DegProfile
from ._core import BatchCorrection, Benchmarker, BioConservation, Disentanglement, SpatialClustering
from ._spatial_prepare import (
    SpatialClusteringPrepare,
    build_spatial_neighbors,
    prepare_spatial_clusters,
)
from ._spatial_lfc import (
    ALLOWED_PROTOCOLS,
    PROTOCOL_PERTURBMAP,
    PROTOCOL_SPAC,
    REF_DISJOINT_REPORTED,
    REF_HARNESS_NICHE,
    SpatialLFCBenchmarker,
    SpatialLFCTask,
)
from ._spatial_lfc_io import (
    load_tasks_from_fixture_dir,
    task_from_pm_seen_npz,
    task_from_pm_unseen_npz,
    task_from_spac_seen_npz,
)
from ._spatial_lfc_naive import (
    NAIVE_METHOD_KEYS,
    SpacSeenNaiveInputs,
    augment_task_with_naive,
    naive_predictions_spac_seen,
)
from ._swap import SwapSpec, make_swap_specs, summarize_swap_specs
from ._plot_tables import (
    combine_benchmark_results_for_funkyheatmap,
    combine_wide_benchmark_metrics,
    plot_funkyheatmap_multi_dataset_table,
    plot_multi_dataset_benchmark_table,
    plot_plottable_multi_dataset_table,
    render_funkyheatmap_layout,
    sort_and_select_table_columns,
)
from ._consensus import (
    cross_method_ari,
    cross_method_entropy,
    smoothness_entropy,
    summarize_consensus,
)
from ._templates import BenchmarkMode, BenchmarkTemplate, infer_template

__all__ = [
    "Benchmarker",
    "BioConservation",
    "BatchCorrection",
    "Disentanglement",
    "SpatialClustering",
    "SpatialClusteringPrepare",
    "prepare_spatial_clusters",
    "build_spatial_neighbors",
    "SpatialLFCBenchmarker",
    "SpatialLFCTask",
    "PROTOCOL_PERTURBMAP",
    "PROTOCOL_SPAC",
    "ALLOWED_PROTOCOLS",
    "REF_DISJOINT_REPORTED",
    "REF_HARNESS_NICHE",
    "load_tasks_from_fixture_dir",
    "task_from_pm_seen_npz",
    "task_from_pm_unseen_npz",
    "task_from_spac_seen_npz",
    "SpacSeenNaiveInputs",
    "NAIVE_METHOD_KEYS",
    "naive_predictions_spac_seen",
    "augment_task_with_naive",
    "BenchmarkTemplate",
    "BenchmarkMode",
    "infer_template",
    "SwapSpec",
    "make_swap_specs",
    "summarize_swap_specs",
    "Counterfactual",
    "CounterfactualBenchmarker",
    "CounterfactualTask",
    "DegProfile",
    "combine_benchmark_results_for_funkyheatmap",
    "plot_funkyheatmap_multi_dataset_table",
    "cross_method_ari",
    "smoothness_entropy",
    "cross_method_entropy",
    "summarize_consensus",
]
