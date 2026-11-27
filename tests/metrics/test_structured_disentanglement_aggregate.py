import numpy as np
import pytest

import scdice_metrics


def test_summarize_mi_matrix_application_note_5_4():
    """Golden values from docs/KALEIDO_MI_Disentanglement_Metrics.md §5.4."""
    M = np.array(
        [
            [0.9, 0.9, 0.2],
            [0.3, 0.2, 0.8],
            [0.2, 0.3, 0.2],
        ],
        dtype=float,
    )
    scores = scdice_metrics.summarize_mi_matrix(M)
    assert scores["MSAS"] == pytest.approx(0.867, abs=1e-3)
    assert scores["LMS_matched_mean"] == pytest.approx(0.667, abs=1e-3)
    assert scores["MIG"] == pytest.approx(0.600, abs=1e-3)


def test_specificity_gap_perfect_identity():
    k = 3
    M = np.eye(k, dtype=float)
    out = scdice_metrics.specificity_gap(M)
    assert out["NSG"] == pytest.approx(1.0)
    np.testing.assert_allclose(out["NSG_per_subspace"], np.ones(k))


def test_specificity_gap_all_entangled():
    M = np.ones((3, 3), dtype=float)
    out = scdice_metrics.specificity_gap(M)
    assert out["NSG"] == pytest.approx(0.0)


def test_specificity_gap_mixed_one_third():
    M = np.array(
        [
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    out = scdice_metrics.specificity_gap(M)
    assert out["NSG"] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_concat_mig_from_components_application_note_8():
    """Scenario rows from docs/KALEIDO_MI_Disentanglement_Metrics.md §8."""
    cases = [
        (np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]), 1.0),
        (np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]), 0.0),
        (np.array([1.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0]), 1.0 / 3.0),
        (np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 0.0),
    ]
    for R, L, expected in cases:
        out = scdice_metrics.concat_mig_from_components(R, L)
        assert out["concat_mig"] == pytest.approx(expected, abs=1e-6)


def test_summarize_mi_matrix_rejects_nonfinite():
    M = np.array([[0.5, np.nan], [0.1, 0.2]])
    with pytest.raises(ValueError, match="non-finite"):
        scdice_metrics.summarize_mi_matrix(M)


def test_concat_mig_from_components_shape_mismatch():
    with pytest.raises(ValueError, match="aligned"):
        scdice_metrics.concat_mig_from_components(np.array([1.0]), np.array([0.0, 0.0]))


def test_specificity_gap_requires_square():
    with pytest.raises(ValueError, match="square"):
        scdice_metrics.specificity_gap(np.array([[0.5, 0.1], [0.2, 0.3], [0.1, 0.0]]))