# Change: Add explicit split semantics metadata

## Why

The current OOD swap masks remove one context-by-target block, while the legacy
`split_type: target_out` label can be read as globally unseen-target prediction. The
benchmark needs machine-readable semantics that match the existing masks without changing
training, prediction, scoring, task IDs, or artifact paths.

## What Changes

- Add canonical `split_scope`, `generalization_axis`, and display-name metadata.
- Record whether and how many target-level observations remain visible in the training set.
- Propagate the semantics through task metadata, exports, manifests, score summaries, and
  aggregate outputs while preserving legacy fields and old artifact compatibility.
- Update panel wording and documentation to describe context-held-out transfer accurately.

## Impact

- Affected specs: `counterfactual-benchmark`
- Affected code: `scDICE-metrics` swap metadata and `scDICE-pipeline` OOD metadata/configuration
- Numerical behavior: none; masks, predictions, metrics, ranking inputs, task IDs, and paths
  remain unchanged.
