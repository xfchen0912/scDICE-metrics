"""Gene-axis alignment and CONCERT vs OOD LFC formula separation."""

from __future__ import annotations

import numpy as np
import pytest
from scdice_metrics.metrics.spatial_lfc import (
    GeneAxisError,
    align_vectors_to_gene_ids,
    pseudobulk_lfc,
    validate_gene_axis,
)


def test_align_duplicate_gene_ids_fails() -> None:
    with pytest.raises(GeneAxisError, match="duplicate"):
        align_vectors_to_gene_ids(["A", "A"], [1.0, 2.0], ["A"])


def test_align_duplicate_target_gene_ids_fails() -> None:
    with pytest.raises(GeneAxisError, match="target axis.*duplicate"):
        align_vectors_to_gene_ids(["A", "B"], [1.0, 2.0], ["A", "A"])


@pytest.mark.parametrize("gene_ids", [["A", ""], []])
def test_validate_gene_axis_rejects_blank_or_empty(gene_ids: list[str]) -> None:
    with pytest.raises(GeneAxisError):
        validate_gene_axis(gene_ids)


def test_align_missing_target_gene_fails() -> None:
    with pytest.raises(GeneAxisError, match="unknown genes"):
        align_vectors_to_gene_ids(["A", "B"], [1.0, 2.0], ["A", "C"])


def test_align_reorders_correctly() -> None:
    out = align_vectors_to_gene_ids(["B", "A"], [2.0, 1.0], ["A", "B"])
    np.testing.assert_allclose(out, [1.0, 2.0])


def test_concert_lfc_differs_from_log1p_mean_expm1_delta() -> None:
    """Same counts can yield different effect vectors (must not mix metric keys)."""
    eps = 1e-6
    pert = np.array([[0.0, 10.0, 100.0], [1.0, 20.0, 200.0]])
    ref = np.array([[0.0, 5.0, 50.0], [2.0, 10.0, 100.0]])
    concert = pseudobulk_lfc(pert, ref, eps=eps)
    mp = pert.mean(axis=0)
    mr = ref.mean(axis=0)
    ood_style = np.log1p(mp) - np.log1p(mr)
    assert not np.allclose(concert, ood_style, rtol=0, atol=1e-3)
    assert np.max(np.abs(concert - ood_style)) > 0.05
