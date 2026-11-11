## ADDED Requirements

### Requirement: Explicit counterfactual reference modes

The counterfactual benchmark SHALL expose separate metric names for a
cross-context residual reference and for Systema's perturbed-centroid reference.
Each explicit metric SHALL require its corresponding reference and SHALL return an
unavailable/NA result rather than silently substituting the control centroid.

#### Scenario: Cross-context reference is available
- **WHEN** a task provides the response template estimated from other contexts of the same target
- **THEN** `cross_context_residual_delta` scores the target after removing that template

#### Scenario: Strict Systema reference is available
- **WHEN** a task provides an absolute perturbed-centroid reference derived from training perturbations
- **THEN** `systema_perturbed_centroid_delta` scores observed and predicted target profiles relative to that reference

#### Scenario: Required reference is unavailable
- **WHEN** either explicit metric is enabled without its required task reference
- **THEN** the metric result is unavailable/NA and does not fall back to a control-referenced score

### Requirement: Strict Systema reference construction

For condition-perturbation tasks, the pipeline SHALL be able to construct the
Systema reference within the evaluated context from training observations only. It
SHALL compute one centroid per eligible non-control training perturbation and take
their equal-weighted mean. The held-out target, control label, configured sentinel
labels, and perturbations below the configured cell threshold SHALL be excluded.

#### Scenario: Replogle context-transfer task
- **WHEN** one cell-line-by-gene block is held out and other perturbations are observed in that cell line
- **THEN** the reference is the equal-weighted mean of eligible training-perturbation centroids from the held-out cell line

#### Scenario: SPAC-seq cell-type task
- **WHEN** one gene perturbation is held out in a cell type with other eligible perturbation arms
- **THEN** the reference is constructed from those other arms within that cell type and excludes `NTC`, `unassigned`, and the held-out gene

### Requirement: Reference provenance

Every explicit reference-mode result SHALL expose enough metadata to distinguish its
estimand and audit its construction, including reference mode, construction scope,
context field and value, expression space, number of contributing perturbations,
and excluded labels.

#### Scenario: Aggregating heterogeneous panels
- **WHEN** results from context-transfer and Perturb-seq panels are combined
- **THEN** their metadata and metric names unambiguously prevent the two reference definitions from being treated as the same estimand

### Requirement: Legacy Systema compatibility

The existing `systema_reference_delta` metric SHALL remain available for historical
callers, while formal configurations SHALL use the new explicit metric names.

#### Scenario: Existing caller uses legacy name
- **WHEN** an existing caller enables `systema_reference_delta`
- **THEN** the benchmark continues to accept and evaluate that metric without requiring immediate migration
