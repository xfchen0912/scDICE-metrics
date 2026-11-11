# Change: Fix independent DE evaluation

## Why

The OOD calibration path currently estimates DEG masks and weights from the same target half used as observed ground truth. This reuses sampling noise for feature selection and scoring, while the legacy fixed-k precision/recall/F1 outputs duplicate the same overlap evidence.

## What Changes

- Estimate DEG masks, directions, and log-fold-change effects from the target half that is independent of the scoring half.
- Make calibrated signed-DE recovery consume the task-level independent `DegProfile`.
- Report top-k overlap, direction accuracy, LFC rank correlation, and significant-DEG recall instead of redundant fixed-k precision/recall/F1 in the formal pipeline.
- Retain legacy direct metric behavior when no external `DegProfile` is supplied.

## Impact

- Affected capability: `counterfactual-benchmark`
- Affected code: `scDICE-metrics` counterfactual task/metrics and `scDICE-pipeline` OOD calibration/configuration/reporting

