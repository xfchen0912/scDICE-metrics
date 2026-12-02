import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression

from scdice_metrics.benchmark import (
    BatchCorrection,
    Benchmarker,
    BenchmarkTemplate,
    BioConservation,
    Disentanglement,
    SpatialClustering,
)
from scdice_metrics.nearest_neighbors import jax_approx_min_k
from tests.utils.data import dummy_benchmarker_adata, dummy_disentanglement_benchmarker_adata


def test_benchmarker():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        batch_correction_metrics=BatchCorrection(),
        bio_conservation_metrics=BioConservation(),
    )
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_benchmarker_default():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
    )
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_benchmarker_custom_metric_booleans():
    bioc = BioConservation(
        isolated_labels=False, nmi_ari_cluster_labels_leiden=False, silhouette_label=False, clisi_knn=True
    )
    bc = BatchCorrection(kbet_per_label=False, graph_connectivity=False, ilisi_knn=True)
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys, batch_correction_metrics=bc, bio_conservation_metrics=bioc)
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert isinstance(results, pd.DataFrame)
    assert "isolated_labels" not in results.columns
    assert "nmi_ari_cluster_labels_leiden" not in results.columns
    assert "silhouette_label" not in results.columns
    assert "clisi_knn" in results.columns
    assert "kbet_per_label" not in results.columns
    assert "graph_connectivity" not in results.columns
    assert "ilisi_knn" in results.columns
    assert "bras" in results.columns


def test_benchmarker_custom_metric_callable():
    bioc = BioConservation(clisi_knn={"perplexity": 10})
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad, batch_key, labels_key, emb_keys, bio_conservation_metrics=bioc, batch_correction_metrics=BatchCorrection()
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "clisi_knn" in results.columns


def test_benchmarker_custom_near_neighs():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=BioConservation(),
        batch_correction_metrics=BatchCorrection(),
    )
    bm.prepare(neighbor_computer=jax_approx_min_k)
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


@pytest.mark.parametrize("solver", ["arpack", "randomized"])
def test_benchmarker_different_solvers(solver):
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(ad, batch_key, labels_key, emb_keys, solver=solver)
    bm.benchmark()
    results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    bm.plot_results_table()


def test_benchmarker_disentanglement_metrics():
    ad, emb_keys, batch_key, labels_key = dummy_disentanglement_benchmarker_adata()
    classifier = LogisticRegression(max_iter=200)
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=None,
        batch_correction_metrics=None,
        disentanglement_metrics=Disentanglement(
            mig=True,
            mixed_ksg_mig={"k": 3},
            classifier_attribute_gap={"classifier": classifier, "cv_splits": 3},
            fairness_leakage={"classifier": classifier, "cv_splits": 3},
        ),
        disentanglement_factor_keys=["factor_a", "factor_b"],
        leakage_target_key="response",
        progress_bar=False,
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    clean_results = bm.get_results()
    assert isinstance(results, pd.DataFrame)
    assert "mig_score" in results.columns
    assert "mixed_ksg_mig_max_mig" in results.columns
    assert "classifier_attribute_gap_concat_gap" in results.columns
    assert "fairness_leakage_accuracy" in results.columns
    assert "Disentanglement" in results.columns
    assert "MIG" in clean_results.columns
    assert "Leakage accuracy" in clean_results.columns
    assert "Total" not in clean_results.columns
    assert clean_results.loc["X_good", "Disentanglement"] > clean_results.loc["X_bad", "Disentanglement"]


def test_benchmarker_spatial_clustering_metrics():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    ad.obsm["spatial"] = ad.X[:, :2]
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys[:2],
        bio_conservation_metrics=None,
        batch_correction_metrics=None,
        spatial_clustering_metrics=SpatialClustering(hom=True, com=True),
        spatial_cluster_key=None,
        spatial_obsm_key="spatial",
        compute_neighbors=False,
        progress_bar=False,
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False, display_template="legacy")
    sdmbench_results = bm.get_results(clean_names=False, display_template="sdmbench")
    clean_results = bm.get_results(display_template="sdmbench")
    assert isinstance(results, pd.DataFrame)
    assert "hom" in results.columns
    assert "com" in results.columns
    assert "chaos" in results.columns
    assert "pas" in results.columns
    assert "Accuracy" in sdmbench_results.columns
    assert bm.spatial_cluster_obs_keys[emb_keys[0]] in ad.obs
    assert bm.spatial_cluster_obs_keys[emb_keys[1]] in ad.obs
    assert "Continuity" in sdmbench_results.columns
    assert "HOM" in clean_results.columns
    assert "COM" in clean_results.columns
    assert "CHAOS" in clean_results.columns
    assert "PAS" in clean_results.columns
    assert "Accuracy" in clean_results.columns
    assert "Continuity" in clean_results.columns


def test_benchmarker_spatial_and_bio_label_keys():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    ad.obs["domain"] = (ad.obs[labels_key].astype(int) % 3).astype(str)
    ad.obsm["spatial"] = ad.X[:, :2]

    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys[:1],
        bio_conservation_metrics=BioConservation(
            nmi_ari_cluster_labels_kmeans=True,
            nmi_ari_cluster_labels_leiden=False,
            isolated_labels=False,
            silhouette_label=False,
            clisi_knn=False,
        ),
        batch_correction_metrics=None,
        spatial_clustering_metrics=SpatialClustering(hom=True, com=True, chaos=False, pas=False),
        spatial_label_key="domain",
        spatial_cluster_key=None,
        spatial_obsm_key="spatial",
        compute_neighbors=True,
        progress_bar=False,
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "nmi_ari_cluster_labels_kmeans_nmi" in results.columns
    assert "hom" in results.columns
    assert "com" in results.columns


def test_benchmarker_plot_results_table_funkyheatmap():
    pytest.importorskip("funkyheatmappy")
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        batch_correction_metrics=BatchCorrection(),
        bio_conservation_metrics=BioConservation(),
        progress_bar=False,
    )
    bm.benchmark()
    fig = bm.plot_results_table(style="funkyheatmap", show=False)
    assert isinstance(fig, Figure)
    plt.close(fig)


def test_funkyheatmap_multi_dataset_table():
    pytest.importorskip("funkyheatmappy")
    from scdice_metrics.benchmark._plot_tables import (
        combine_benchmark_results_for_funkyheatmap,
        plot_funkyheatmap_multi_dataset_table,
    )

    metric_type = "Metric Type"
    base = pd.DataFrame(
        {
            "NMI": [0.9, 0.7],
            "ARI": [0.8, 0.6],
            "Bio conservation": [0.85, 0.65],
        },
        index=["m1", "m2"],
    )
    base.loc[metric_type] = ["Bio conservation", "Bio conservation", "Aggregate score"]
    ds_a = base.copy()
    ds_b = base.copy()
    ds_b.loc["m1", "NMI"] = 0.95
    fig = plot_funkyheatmap_multi_dataset_table(
        [("Dataset A", ds_a), ("Dataset B", ds_b)],
        show=False,
        show_legends=False,
    )
    assert isinstance(fig, Figure)
    plt.close(fig)

    _, _, bar, _, _ = combine_benchmark_results_for_funkyheatmap(
        [("Dataset A", ds_a), ("Dataset B", ds_b)],
    )
    assert any(c.startswith("__agg_") for c in bar.columns)


def test_benchmarker_custom_display_template():
    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    ad.obsm["spatial"] = ad.X[:, :2]
    custom = BenchmarkTemplate(
        name="custom_spatial",
        groups={"Label match": ("hom", "com"), "Geometry": ("chaos", "pas")},
        weights={"Label match": 0.6, "Geometry": 0.4},
    )
    bm = Benchmarker(
        ad,
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=None,
        batch_correction_metrics=None,
        spatial_clustering_metrics=SpatialClustering(hom=True, com=True, chaos=True, pas=True),
        spatial_obsm_key="spatial",
        display_template=custom,
        compute_neighbors=False,
        progress_bar=False,
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "Label match" in results.columns
    assert "Geometry" in results.columns
    assert "Total" in results.columns


def test_benchmarker_skips_pca_and_shares_knn_when_appropriate():
    from unittest.mock import patch

    ad, emb_keys, batch_key, labels_key = dummy_benchmarker_adata()
    ad.obsm["spatial"] = ad.X[:, :2]

    # 1) pcr_comparison=False -> scanpy.tl.pca must not run
    bm_no_pca = Benchmarker(
        ad.copy(),
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=BioConservation(isolated_labels=False, silhouette_label=False, clisi_knn=False),
        batch_correction_metrics=BatchCorrection(bras=False, ilisi_knn=False, kbet_per_label=False, pcr_comparison=False),
        progress_bar=False,
    )
    with patch("scanpy.tl.pca") as pca_mock:
        bm_no_pca.prepare()
    assert pca_mock.call_count == 0

    # 2) Both spatial clustering (embedding graph) and bio/batch neighbors enabled -> 1 kNN call per embedding
    calls = []

    def counting_knn(X, k):
        calls.append((X.shape, k))
        return jax_approx_min_k(X, k)

    bm_shared = Benchmarker(
        ad.copy(),
        batch_key,
        labels_key,
        emb_keys,
        bio_conservation_metrics=BioConservation(isolated_labels=False, silhouette_label=False, clisi_knn=True),
        batch_correction_metrics=BatchCorrection(bras=False, ilisi_knn=False, kbet_per_label=False, pcr_comparison=False),
        spatial_clustering_metrics=SpatialClustering(hom=True, com=True, chaos=False, pas=False),
        spatial_obsm_key="spatial",
        progress_bar=False,
    )
    bm_shared.prepare(neighbor_computer=counting_knn)
    assert len(calls) == len(emb_keys)
    assert all(k == 90 for _, k in calls)
