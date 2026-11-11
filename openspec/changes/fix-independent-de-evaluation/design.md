## Context

OOD target cells are already split deterministically into two disjoint halves. The current implementation uses `ground_truth_mask` both to estimate DEGs and to score models, while `technical_duplicate_mask` is used only as the positive-control prediction.

## Goals / Non-Goals

- Goals: separate DEG selection from model scoring; keep the existing two-half split and calibration controls; reduce redundant DE evidence.
- Non-Goals: introduce replicate-aware pseudobulk DE, change task masks, alter non-DE metrics, or remove the legacy standalone API.

## Decisions

- Use `technical_duplicate_mask` as the independent DEG-selection half and positive-control half; keep `ground_truth_mask` as the scoring half.
- Extend `DegProfile` with optional independent effects, directions, and significance masks aligned to evaluation genes.
- When a `DegProfile` is present, `signed_de_recovery` returns four non-redundant measures. Without it, the existing fixed-k output remains available for API compatibility.
- Disable legacy full-target signed-DE scoring in the formal pipeline and enable the independent variant only in calibrated GT-half evaluation.

## Risks / Trade-offs

- The positive-control half also supplies DEG selection, so its ceiling can be optimistic; model scoring remains independent, which is the P2-1 requirement. A three-way or replicate-aware split remains future work.
- Small target blocks yield noisy DE selection; calibration metadata continues to expose half sizes and strata.

## Migration Plan

Existing callers without `DegProfile` keep their prior behavior. Formal pipeline consumers should use the new calibrated metric names and treat old full-target precision/recall/F1 as legacy diagnostics only.

