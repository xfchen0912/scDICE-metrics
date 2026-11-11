## ADDED Requirements

### Requirement: Independent DE feature selection and scoring

The counterfactual benchmark SHALL support selecting DEG masks, directions, and effects from a target-cell subset that is disjoint from the target subset used to score model predictions.

#### Scenario: Independent half selection

- **WHEN** an OOD target block is split into a DEG-selection half and an evaluation half
- **THEN** the DEG profile is derived only from the selection half and model scores are computed only against the evaluation half

#### Scenario: Independent DEG outputs

- **WHEN** signed-DE recovery receives an independent task-level DEG profile
- **THEN** it reports top-k overlap, direction accuracy, LFC rank correlation, and significant-DEG recall without emitting fixed-k precision, recall, and F1 as separate evidence

#### Scenario: Legacy direct-call compatibility

- **WHEN** signed-DE recovery is called without an external DEG profile
- **THEN** its existing fixed-k output remains available for backward compatibility

