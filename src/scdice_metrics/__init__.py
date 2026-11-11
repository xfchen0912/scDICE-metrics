"""scDICE-metrics public package API.

The top-level package deliberately keeps imports lazy. Optional metric families
have different dependency sets, and importing a lightweight public submodule
such as :mod:`scdice_metrics.metrics.spatial_lfc` must not require every extra.
"""

from __future__ import annotations

import logging
import sys
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

__version__ = "0.1.0"
__author__ = "Xufeng Chen"
__email__ = "chenxufeng2022@sinh.ac.cn"

_METRIC_EXPORTS = {
    "cross_context_residual_delta_metrics", "assign_latent_blocks_by_mi",
    "classifier_attribute_gap", "calinski_harabasz", "chaos",
    "cluster_specific_silhouette", "com", "davies_bouldin",
    "domain_specific_f1", "gt_mixture_entropy", "matched_jaccard",
    "matched_mcc", "spatial_ari", "spatial_external_ari", "spatial_nmi",
    "encode_factors", "fairness_leakage", "graph_connectivity", "hom",
    "isolated_labels", "kbet", "kbet_per_label", "clisi_knn", "ilisi_knn",
    "lisi_knn", "mig", "mixed_ksg_mi", "mixed_ksg_mig",
    "nmi_ari_cluster_labels_kmeans", "nmi_ari_cluster_labels_leiden",
    "pcr_comparison", "pas", "spatial_cluster_labels_kmeans",
    "spatial_cluster_labels_leiden", "spatial_cluster_labels_from_spatial_coords",
    "pearson_delta_reference_metrics", "calculate_centroid_accuracies",
    "average_of_perturbation_centroids", "get_perts", "score_centroids",
    "delta_cosine", "delta_mae", "delta_pearson", "delta_profile_metrics",
    "delta_rmse", "delta_spearman", "energy_distance", "mean_gene_wasserstein",
    "mmd_rbf", "pseudobulk_mae", "pseudobulk_pearson", "pseudobulk_rmse",
    "pseudobulk_log1p_delta_metrics", "pseudobulk_log1p_reference_delta_metrics",
    "pseudobulk_spearman", "signed_de_recovery",
    "systema_perturbed_centroid_delta_metrics", "systema_pearson_delta_metrics",
    "systema_reference_delta_metrics", "DegProfile", "deg_weights_from_scores",
    "deg_mask_from_pvals", "interpolated_duplicate", "pearson_deltactrl",
    "pearson_deltapert", "weighted_r2_deltapert", "dynamic_range_fraction",
    "score_relative_to_baselines", "drf_all_versions", "silhouette_batch",
    "silhouette_label", "bras",
}

__all__ = ["utils", "nearest_neighbors", *sorted(_METRIC_EXPORTS), "settings"]


def __getattr__(name: str):
    if name == "utils":
        # nearest_neighbors imports utils, while utils' diffusion helper refers
        # back to nearest_neighbors. Start with the same order as the historic
        # eager package initialization and return partial modules from sys.modules.
        if f"{__name__}.nearest_neighbors" not in sys.modules:
            import_module(".nearest_neighbors", __name__)
        value = sys.modules.get(f"{__name__}.utils")
        if value is None:
            value = import_module(".utils", __name__)
    elif name == "nearest_neighbors":
        full_name = f"{__name__}.{name}"
        value = sys.modules.get(full_name)
        if value is None:
            value = import_module(f".{name}", __name__)
    elif name == "settings":
        value = import_module("._settings", __name__).settings
        value.verbosity = logging.INFO
    elif name in _METRIC_EXPORTS:
        value = getattr(import_module(".metrics", __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


try:
    __version__ = version("scdice-metrics")
except PackageNotFoundError:
    pass


logger = logging.getLogger("scdice_metrics")
logger.propagate = False
