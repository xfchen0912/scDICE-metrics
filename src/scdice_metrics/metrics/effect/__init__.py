"""Unified effect readouts (LR-ML1, ΔL1M) for scoring and KALEIDO training contracts."""

from ._expression_pair import (
    PAIR_SCHEMA,
    CellExpressionPair,
    effect_from_log1p_pair,
    gene_axis_hash,
    legacy_readout_kind,
    load_cell_expression_pair,
    readout_from_pair_file,
    write_cell_expression_pair,
)
from ._readout import (
    EffectReadoutSpec,
    contrast_delta_l1m,
    contrast_lr_ml1,
    counts_to_log1p_normalized,
    effect_contrast,
    legacy_profile_kind,
    profile_l1m,
    profile_ml1,
)

__all__ = [
    "PAIR_SCHEMA",
    "CellExpressionPair",
    "EffectReadoutSpec",
    "contrast_delta_l1m",
    "contrast_lr_ml1",
    "counts_to_log1p_normalized",
    "effect_contrast",
    "effect_from_log1p_pair",
    "gene_axis_hash",
    "legacy_profile_kind",
    "legacy_readout_kind",
    "load_cell_expression_pair",
    "profile_l1m",
    "profile_ml1",
    "readout_from_pair_file",
    "write_cell_expression_pair",
]
