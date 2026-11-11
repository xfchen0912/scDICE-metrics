# Change: Add explicit Systema reference modes

## Why

The OOD benchmark currently publishes one `systema_reference_delta` name for two
different estimands: a cross-context residual when other panel tasks exist and a
control-referenced delta when they do not. Standard Perturb-seq panels such as
SPAC-seq and Replogle contain many training perturbations and can instead use
Systema's original perturbed-centroid reference without target leakage.

## What Changes

- Add an explicit `cross_context_residual_delta` metric for removing the response
  shared by other contexts of the same target perturbation.
- Add an explicit `systema_perturbed_centroid_delta` metric whose reference is the
  equal-weighted mean of training-perturbation centroids in the evaluated context.
- Make both explicit modes return unavailable/NA when their required reference is
  absent; neither mode may silently fall back to the control centroid.
- Preserve the existing `systema_reference_delta` entry as a compatibility alias,
  while new pipeline configurations use the explicit names.
- Route SPAC-seq and Replogle condition panels to the strict Systema reference and
  record the reference scope, context, included perturbation count, exclusions,
  and expression space in task metadata.
- Keep centroid-accuracy panel restructuring out of this minimal change; it requires
  multi-target evaluation folds and will be handled separately.

## Impact

- Affected specs: `counterfactual-benchmark`
- Affected code: `scDICE-metrics` counterfactual task/metric registry and
  `scDICE-pipeline` OOD reference construction, configuration, and scoring metadata
- Compatibility: existing callers of `systema_reference_delta` continue to work;
  only new explicit metric names have strict no-fallback behavior

