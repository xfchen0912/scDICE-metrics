## ADDED Requirements

### Requirement: Canonical split semantics

The counterfactual benchmark SHALL label the current context-by-target mask construction as
`split_scope=block_out` and SHALL expose a generalization axis and user-facing task name
without changing the masks, task identifiers, or scoring behavior.

#### Scenario: Existing context-transfer task

- **WHEN** a task removes only one context-by-target block
- **THEN** its canonical split scope is `block_out`
- **AND** its panel metadata identifies the relevant context-transfer axis

### Requirement: Observed target visibility

The benchmark SHALL derive target-level training visibility from the realized training mask
and observed target labels rather than assuming visibility from the panel name.

#### Scenario: Target remains in another context

- **WHEN** target-level observations remain inside the task training mask
- **THEN** `target_level_seen_in_train` is true
- **AND** `n_target_level_train` reports their count

#### Scenario: Target is absent from training observations

- **WHEN** no target-level observations remain inside the task training mask
- **THEN** `target_level_seen_in_train` is false
- **AND** `n_target_level_train` is zero

### Requirement: Semantic provenance propagation

The pipeline SHALL propagate canonical split semantics to task exports, panel manifests,
score summaries, and aggregate outputs while retaining compatibility with artifacts that
only contain legacy split fields.

#### Scenario: New artifact

- **WHEN** an OOD task or summary is newly written
- **THEN** it contains the canonical split semantics and target-visibility provenance

#### Scenario: Legacy artifact

- **WHEN** an artifact lacks the canonical fields
- **THEN** the reader supplies non-breaking compatibility defaults

### Requirement: Evidence-bound terminology

User-facing panel labels and documentation SHALL distinguish context-held-out transfer from
globally unseen or zero-shot perturbation prediction.

#### Scenario: Current benchmark result

- **WHEN** a current block-out panel is displayed or documented
- **THEN** it is described using its context-transfer display name
- **AND** it is not presented as globally unseen-target prediction
