## Context

Systema defines its perturbed-centroid reference from training data by first taking
one expression centroid per non-control perturbation and then averaging those
centroids with equal perturbation weight. The current pipeline instead estimates a
cross-context response template from other tasks carrying the same target. Both are
useful, but they answer different scientific questions and must not share a result
name or fallback behavior.

SPAC-seq and Replogle provide many perturbations in a target context. They therefore
support the original reference construction even when the current evaluation panel
contains only one held-out target.

## Goals / Non-Goals

- Goals:
  - make the two estimands explicit and independently selectable;
  - construct the strict Systema reference from training perturbations only;
  - prevent silent fallback to a control-referenced metric;
  - preserve the old API as a compatibility path;
  - make every strict reference auditable through metadata.
- Non-Goals:
  - redesign model training splits;
  - create multi-target folds for centroid accuracy;
  - change existing CellSimBench calibration behavior;
  - claim that spatial composition confounding is removed from SPAC-seq.

## Decisions

- Decision: represent the strict Systema reference as an absolute per-gene centroid
  on `CounterfactualTask`, rather than overloading the existing control-relative
  template field.
  - Rationale: the absolute reference matches the paper and avoids ambiguity when
    different contexts have different control centroids.
- Decision: construct the strict reference within the evaluated context, using only
  rows allowed by the task training mask.
  - Rationale: each Replogle cell line or SPAC-seq cell type acts as the dataset
    context whose perturbation-specific effect is being evaluated.
- Decision: average perturbation centroids equally, not cells.
  - Rationale: this matches Systema and prevents abundant perturbations from
    dominating the reference.
- Decision: exclude the control label, held-out target, and configured sentinel
  labels such as `unassigned`; enforce a configurable minimum cell count per
  reference perturbation.
- Decision: explicit metrics with missing references produce NA/unavailable results.
  - Rationale: changing reference points changes the estimand; fallback would make
    cross-panel aggregation invalid.
- Decision: retain `systema_reference_delta` unchanged as a compatibility alias but
  stop enabling it in the formal OOD configuration.

## Risks / Trade-offs

- A reference based on few training perturbations can be unstable. Mitigation:
  record the number of included perturbations and enforce a minimum.
- SPAC-seq contains spatial and composition structure. Mitigation: construct within
  cell type and label the result as context-conditioned Systema; do not mix cell
  types into one reference.
- Existing dashboards may not recognize the new metric names. Mitigation: additive
  registry entries and compatibility preservation for the legacy name.

## Migration Plan

1. Add explicit task fields and metric registry entries in `scDICE-metrics`.
2. Add strict and cross-context reference builders in `scDICE-pipeline`.
3. Switch formal configuration from the legacy name to explicit modes, routing
   Perturb-seq-family panels to strict Systema.
4. Keep historical outputs readable under the legacy metric key.

## Open Questions

- Multi-target fold design and centroid accuracy are intentionally deferred.

