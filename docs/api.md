# API

## Benchmarking pipeline

Import as:

```
from scdice_metrics.benchmark import Benchmarker
```

```{eval-rst}
.. module:: scdice_metrics.benchmark
.. currentmodule:: scdice_metrics

.. autosummary::
    :toctree: generated

    benchmark.Benchmarker
    benchmark.BenchmarkTemplate
    benchmark.BioConservation
    benchmark.BatchCorrection
    benchmark.SpatialClustering
    benchmark.SpatialClusteringPrepare
    benchmark.prepare_spatial_clusters
    benchmark.infer_template
    benchmark.SwapSpec
    benchmark.make_swap_specs
    benchmark.summarize_swap_specs
    benchmark.CounterfactualTask
    benchmark.Counterfactual
    benchmark.CounterfactualBenchmarker
    benchmark.DegProfile
    benchmark.cross_method_ari
    benchmark.summarize_consensus
```

SACCELERATOR-style spatial metrics (``SpatialClustering.saccelerator()``):

```{eval-rst}
.. autosummary::
    :toctree: generated

    spatial_ari
    spatial_nmi
    gt_mixture_entropy
    domain_specific_f1
    matched_mcc
    matched_jaccard
    calinski_harabasz
    davies_bouldin
    cluster_specific_silhouette
```

CellSimBench-style metrics and calibration (also on ``Counterfactual`` / ``CounterfactualTask``):

```{eval-rst}
.. autosummary::
    :toctree: generated

    DegProfile
    pearson_deltactrl
    pearson_deltapert
    weighted_r2_deltapert
    dynamic_range_fraction
    score_relative_to_baselines
    drf_all_versions
```

Spatial clustering helpers (also importable from ``scdice_metrics``):

```{eval-rst}
.. autosummary::
    :toctree: generated

    spatial_cluster_labels_leiden
    spatial_cluster_labels_kmeans
    spatial_cluster_labels_from_spatial_coords
```

## Metrics

Import as:

```
import scdice_metrics as sm
sm.ilisi_knn(...)
```

```{eval-rst}
.. module:: scdice_metrics
.. currentmodule:: scdice_metrics

.. autosummary::
    :toctree: generated

    isolated_labels
    nmi_ari_cluster_labels_kmeans
    nmi_ari_cluster_labels_leiden
    hom
    com
    pcr_comparison
    silhouette_label
    silhouette_batch
    bras
    ilisi_knn
    clisi_knn
    kbet
    kbet_per_label
    graph_connectivity
    chaos
    pas
    pseudobulk_pearson
    pseudobulk_spearman
    pseudobulk_rmse
    pseudobulk_mae
    systema_pearson_delta_metrics
    cross_context_residual_delta_metrics
    systema_perturbed_centroid_delta_metrics
    delta_pearson
    delta_spearman
    delta_cosine
    delta_rmse
    delta_mae
    delta_profile_metrics
    signed_de_recovery
    energy_distance
    mmd_rbf
    mean_gene_wasserstein
    pearson_delta_reference_metrics
    mig
    mixed_ksg_mig
    mixed_ksg_mi
    classifier_attribute_gap
    fairness_leakage
    assign_latent_blocks_by_mi
    encode_factors
    smi
    concat_mig
    concat_mig_from_components
    concat_mig_scores
    conditional_concat_mig
    conditional_smi
    mi_matrix_smi
    mi_matrix_aggregate_scores
    summarize_mi_matrix
    specificity_gap
    specificity_gap_scores
    aligned_specificity_from_matrix
```

Structured disentanglement helpers live under ``scdice_metrics.metrics.disentanglement``; the symbols above are re-exported at package scope via lazy imports.

```{eval-rst}
.. module:: scdice_metrics.benchmark
.. currentmodule:: scdice_metrics

.. autosummary::
    :toctree: generated

    benchmark.Disentanglement
```

``Disentanglement`` flags ``concat_mig``, ``specificity_gap``, ``mi_matrix_aggregates``, and ``conditional_concat_mig`` require ``Benchmarker(..., disentanglement_layout=\"structured\", ...)``. See the README Disentanglement section and :doc:`KALEIDO_MI_Disentanglement_Metrics` (application note).

## Utils

```{eval-rst}
.. module:: scdice_metrics.utils
.. currentmodule:: scdice_metrics

.. autosummary::
    :toctree: generated

    utils.cdist
    utils.pdist_squareform
    utils.silhouette_samples
    utils.KMeans
    utils.pca
    utils.principal_component_regression
    utils.one_hot
    utils.compute_simpson_index
    utils.convert_knn_graph_to_idx
    utils.check_square
    utils.diffusion_nn
```

### Nearest neighbors

```{eval-rst}
.. module:: scdice_metrics.nearest_neighbors
.. currentmodule:: scdice_metrics

.. autosummary::
    :toctree: generated

    nearest_neighbors.pynndescent
    nearest_neighbors.jax_approx_min_k
    nearest_neighbors.rapids
    nearest_neighbors.NeighborsResults
```

## Settings

An instance of the {class}`~scdice_metrics._settings.ScibConfig` is available as `scdice_metrics.settings` and allows configuring scDICE-metrics.

```{eval-rst}
.. autosummary::
   :toctree: reference/
   :nosignatures:

   _settings.ScibConfig
```
