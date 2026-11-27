import anndata
import numpy as np
import pytest

from scdice_metrics.benchmark import Benchmarker, Disentanglement
from tests.utils.data import dummy_disentanglement_data


def _structured_adata():
    latent_good, latent_bad, factors, response = dummy_disentanglement_data()
    adata = anndata.AnnData(latent_good)
    adata.obs["factor_a"] = factors["factor_a"]
    adata.obs["factor_b"] = factors["factor_b"]
    adata.obs["batch"] = factors["factor_b"]
    adata.obs["labels"] = factors["factor_a"]
    adata.obs["response"] = response
    adata.obsm["X_good"] = latent_good
    adata.obsm["X_bad"] = latent_bad
    adata.obsm["block_a"] = latent_good[:, [0]]
    adata.obsm["block_b"] = latent_good[:, [1]]
    return adata


def test_benchmarker_structured_concat_mig_smoke():
    adata = _structured_adata()
    bm = Benchmarker(
        adata,
        batch_key="batch",
        label_key="labels",
        embedding_obsm_keys=["X_good", "X_bad"],
        bio_conservation_metrics=None,
        batch_correction_metrics=None,
        disentanglement_metrics=Disentanglement(
            mig=False,
            mixed_ksg_mig=False,
            classifier_attribute_gap=False,
            concat_mig={"estimator": "histogram", "random_state": 0},
            specificity_gap={"estimator": "histogram", "random_state": 0},
            mi_matrix_aggregates={"estimator": "histogram", "random_state": 0},
        ),
        disentanglement_factor_keys=["factor_a", "factor_b"],
        disentanglement_layout="structured",
        disentanglement_latent_block_obsm_keys={"block_a": "block_a", "block_b": "block_b"},
        disentanglement_block_factor_map={"block_a": "factor_a", "block_b": "factor_b"},
        progress_bar=False,
        compute_neighbors=False,
    )
    bm.benchmark()
    results = bm.get_results(clean_names=False)
    assert "concat_mig_concat_mig" in results.columns
    assert "specificity_gap_specificity_gap" in results.columns
    assert "mi_matrix_aggregates_MSAS" in results.columns
    assert results.loc["X_good", "concat_mig_concat_mig"] > results.loc["X_bad", "concat_mig_concat_mig"]


def test_benchmarker_rejects_structured_metric_without_layout():
    adata = _structured_adata()
    with pytest.raises(ValueError, match="disentanglement_layout='structured'"):
        Benchmarker(
            adata,
            batch_key="batch",
            label_key="labels",
            embedding_obsm_keys=["X_good"],
            bio_conservation_metrics=None,
            batch_correction_metrics=None,
            disentanglement_metrics=Disentanglement(concat_mig=True),
            disentanglement_factor_keys=["factor_a", "factor_b"],
            disentanglement_latent_block_obsm_keys={"block_a": "block_a", "block_b": "block_b"},
            disentanglement_block_factor_map={"block_a": "factor_a", "block_b": "factor_b"},
            compute_neighbors=False,
        )