"""Structured and aggregated mutual-information disentanglement metrics.

Submodules are loaded through :mod:`scdice_metrics.metrics` lazy exports so that
aggregation-only imports do not require optional disentanglement dependencies.
"""

__all__ = [
    "EstimatorName",
    "aligned_specificity_from_matrix",
    "concat_mig",
    "concat_mig_from_components",
    "estimate_mi_bits",
    "factor_entropy_bits",
    "mi_bits_classifier",
    "mi_bits_histogram",
    "mi_bits_mixed_ksg",
    "mi_matrix_smi",
    "smi",
    "smi_from_factors",
    "specificity_gap",
    "summarize_mi_matrix",
]