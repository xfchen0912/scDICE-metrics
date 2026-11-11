"""Public metric functions, loaded lazily by dependency family."""

from __future__ import annotations

from importlib import import_module


def _exports(module: str, names: str) -> dict[str, str]:
    return {name: module for name in names.split()}


_EXPORT_MODULES = {
    **_exports("._calibration", "drf_all_versions dynamic_range_fraction score_relative_to_baselines"),
    **_exports(
        "._cellsimbench",
        "DegProfile deg_mask_from_pvals deg_weights_from_scores interpolated_duplicate "
        "knn_jaccard_deltapert mae mae_degs mse mse_degs nir_scores pds_scores "
        "pearson_deltactrl pearson_deltapert r2_deltactrl r2_deltapert "
        "weighted_r2_deltactrl weighted_r2_deltapert wmse wmae",
    ),
    **_exports(
        "._counterfactual",
        "cross_context_residual_delta_metrics delta_cosine delta_mae delta_pearson "
        "delta_profile_metrics delta_rmse delta_spearman energy_distance mean_gene_wasserstein "
        "mmd_rbf pseudobulk_mae pseudobulk_pearson pseudobulk_rmse "
        "pseudobulk_log1p_delta_metrics pseudobulk_log1p_reference_delta_metrics "
        "pseudobulk_spearman signed_de_recovery systema_perturbed_centroid_delta_metrics "
        "systema_pearson_delta_metrics systema_reference_delta_metrics",
    ),
    **_exports(
        "._disentanglement",
        "assign_latent_blocks_by_mi classifier_attribute_gap encode_factors fairness_leakage "
        "mig mixed_ksg_mi mixed_ksg_mig",
    ),
    **_exports("._graph_connectivity", "graph_connectivity"),
    **_exports("._isolated_labels", "isolated_labels"),
    **_exports("._kbet", "kbet kbet_per_label"),
    **_exports("._lisi", "clisi_knn ilisi_knn lisi_knn"),
    **_exports("._nmi_ari", "com hom nmi_ari_cluster_labels_kmeans nmi_ari_cluster_labels_leiden"),
    **_exports("._pcr_comparison", "pcr_comparison"),
    **_exports(
        "._perturbation",
        "average_of_perturbation_centroids calculate_centroid_accuracies get_perts "
        "pearson_delta_reference_metrics score_centroids",
    ),
    **_exports("._silhouette", "bras silhouette_batch silhouette_label"),
    **_exports(
        "._spatial_clustering",
        "chaos pas pas_from_neighbors spatial_cluster_labels_from_spatial_coords "
        "spatial_cluster_labels_kmeans spatial_cluster_labels_leiden",
    ),
    **_exports(
        "._spatial_supervised",
        "domain_specific_f1 gt_mixture_entropy match_predicted_to_ground_truth matched_jaccard "
        "matched_mcc spatial_ari spatial_external_ari spatial_nmi",
    ),
    **_exports(
        "._spatial_unsupervised",
        "calinski_harabasz cluster_specific_silhouette davies_bouldin",
    ),
}

__all__ = sorted(_EXPORT_MODULES)


def __getattr__(name: str):
    module_name = _EXPORT_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
