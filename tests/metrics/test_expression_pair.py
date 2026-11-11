"""Cell expression pair sidecar roundtrip and readout contracts."""

from __future__ import annotations

import numpy as np
import pytest

from scdice_metrics.metrics.effect import (
    effect_contrast,
    effect_from_log1p_pair,
    legacy_readout_kind,
    load_cell_expression_pair,
    readout_from_pair_file,
    write_cell_expression_pair,
)


def test_roundtrip_and_readout_kinds(tmp_path):
    rng = np.random.default_rng(8)
    target = np.log1p(rng.poisson(2, (527, 9))).astype(np.float32)
    reference = np.log1p(rng.poisson(3, (527, 9))).astype(np.float32)
    genes = [str(i) for i in range(9)]
    row_ids = [str(i) for i in range(527)]
    path = tmp_path / "pair.npz"
    write_cell_expression_pair(
        path,
        target,
        reference,
        genes,
        row_ids,
        row_ids,
        method="fixture",
        task_id="one",
        reference_kind="decoded_source",
        row_alignment="verified",
    )
    for kind in ("spatial", "pb", "mlog"):
        spec = legacy_readout_kind(kind)
        restored, _ = readout_from_pair_file(path, spec, expected_gene_ids=genes)
        expected = effect_from_log1p_pair(target, reference, spec)
        np.testing.assert_allclose(restored, expected, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match="gene axis"):
        readout_from_pair_file(path, legacy_readout_kind("spatial"), expected_gene_ids=genes[::-1])


def test_domain_and_row_contract(tmp_path):
    with pytest.raises(ValueError, match="nonnegative"):
        effect_from_log1p_pair(
            np.array([[-1.0, 1.0]]),
            np.ones((1, 2)),
            legacy_readout_kind("spatial"),
        )
    path = tmp_path / "misaligned.npz"
    write_cell_expression_pair(
        path,
        np.ones((2, 2)),
        np.ones((2, 2)),
        ["a", "b"],
        ["1", "2"],
        ["2", "1"],
        method="fixture",
        task_id="one",
        reference_kind="decoded_source",
        row_alignment="verified",
    )
    with pytest.raises(ValueError, match="not row-aligned"):
        load_cell_expression_pair(path)


def test_legacy_signed_npz_pair_roundtrip(tmp_path):
    """CellFlow-style signed log1p matrices still roundtrip with explicit policy metadata."""
    target = np.array([[-0.5, 1.0], [0.2, 2.0]], dtype=np.float32)
    reference = np.array([[-0.3, 0.8], [0.1, 1.5]], dtype=np.float32)
    genes = ["g0", "g1"]
    row_ids = ["a", "b"]
    path = tmp_path / "signed.npz"
    write_cell_expression_pair(
        path,
        target,
        reference,
        genes,
        row_ids,
        row_ids,
        method="cellflow",
        task_id="t",
        reference_kind="decoded_source",
        row_alignment="verified",
        extra_meta={"log1p_value_policy": "legacy_signed_npz"},
        require_nonnegative=False,
    )
    spec = legacy_readout_kind("spatial")
    restored, _ = readout_from_pair_file(path, spec, expected_gene_ids=genes)
    expected = effect_from_log1p_pair(target, reference, spec, require_nonnegative=False)
    np.testing.assert_allclose(restored, expected, rtol=0, atol=1e-12)


def test_matches_effect_contrast_direct():
    rng = np.random.default_rng(3)
    a = np.log1p(rng.poisson(4, (12, 5)))
    b = np.log1p(rng.poisson(2, (12, 5)))
    for kind in ("spatial", "pb"):
        spec = legacy_readout_kind(kind)
        np.testing.assert_allclose(
            effect_from_log1p_pair(a, b, spec),
            effect_contrast(a, b, spec),
            rtol=0,
            atol=1e-12,
        )
