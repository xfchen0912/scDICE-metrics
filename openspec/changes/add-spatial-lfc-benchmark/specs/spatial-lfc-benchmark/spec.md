## ADDED Requirements

### Requirement: Pure metrics boundary

Spatial LFC scoring SHALL run entirely inside `scDICE-metrics` on in-memory arrays and typed tasks. The package SHALL NOT read NAS paths, AnnData files, CONCERT directory layouts, or invoke CONCERT scoring scripts as subprocesses at runtime.

#### Scenario: Pipeline supplies arrays only

- **WHEN** a caller scores a spatial LFC unit
- **THEN** inputs are NumPy (or equivalent) arrays plus explicit `gene_ids`, cell-set metadata, and protocol fields
- **AND** no file I/O occurs inside the benchmarker or core LFC functions

#### Scenario: CI does not depend on CONCERT repo

- **WHEN** continuous integration runs spatial LFC tests without NAS mounts
- **THEN** git-hosted golden fixtures under `tests/spatial_lfc/fixtures/` suffice to validate scoring math
- **AND** NAS-only smoke tests are optional markers, not hard CI dependencies

### Requirement: Public spatial LFC benchmark API

The spatial LFC task, benchmarker, protocol constants, fixture loaders, and supported naive-baseline helpers SHALL be importable from `scdice_metrics.benchmark`. Pipeline consumers and tests MUST use normal package imports and MUST NOT fabricate `scdice_metrics` modules or load implementation files with `spec_from_file_location`.

#### Scenario: Pipeline imports the benchmarker

- **WHEN** the pipeline constructs or scores a spatial LFC task
- **THEN** it obtains `SpatialLFCTask`, `SpatialLFCBenchmarker`, and fixture loaders from `scdice_metrics.benchmark`
- **AND** the imported objects retain their real package module identity
- **AND** no synthetic entries are written into `sys.modules`

### Requirement: Primary CONCERT-compatible LFC formula

The primary spatial LFC protocol SHALL use pseudobulk log-mean difference: `log(mean(X_pert)+eps) - log(mean(X_ref)+eps)` on the protocol-declared scoring space, with `lfc_dist = sqrt(mean((pred_lfc - obs_lfc)^2))` and Spearman correlation on aligned gene vectors.

#### Scenario: Distinct from OOD log1p delta metrics

- **WHEN** both primary spatial LFC and optional `pseudobulk_log1p_delta_*` metrics are reported
- **THEN** they use different protocol IDs, metric keys, and golden fixtures
- **AND** implementations MUST NOT substitute log1p-mean aggregation for the primary CONCERT formula

### Requirement: Assay protocol identifiers

Each scored unit SHALL declare an `assay_protocol` of `perturbmap_lfc_v1` or `spacseq_precomputed_lfc_v1` (or a future versioned ID documented in the bundle manifest). Protocol ID determines reference construction and prediction artifact semantics. A protocol that accepts per-cell predictions and applies stochastic depth normalization SHALL use a distinct future ID rather than reusing the precomputed-vector protocol.

#### Scenario: Perturb-map dual reference columns

- **WHEN** `assay_protocol` is `perturbmap_lfc_v1` and reference mode is primary leaderboard
- **THEN** reported disjoint reference defines the primary `lfc_spearman` / `lfc_dist`
- **AND** harness niche-control reference MAY be computed as a diagnostic column with distinct metric key suffix or metadata flag

#### Scenario: SPAC precomputed LFC predictions

- **WHEN** `assay_protocol` is `spacseq_precomputed_lfc_v1`
- **THEN** canonical scoring accepts an aligned one-dimensional LFC vector artifact
- **AND** the artifact declares `prediction_space=spacseq_poisson_depth_logcp10k_lfc_v1` plus producer provenance
- **AND** the scorer MUST NOT imply that it applied the producer-side Poisson-depth transform

### Requirement: Stable gene axis alignment

Scorers SHALL align prediction and observation vectors by stable gene identifiers. Unknown genes, duplicate IDs, or order mismatch without explicit alignment metadata SHALL fail closed.

#### Scenario: Reordered genes same IDs

- **WHEN** `pred_lfc` and `obs_lfc` share the same gene ID multiset but different orders
- **THEN** the scorer reorders to a canonical axis before computing agreement
- **AND** missing genes follow the bundle `missingness_policy` (default: record unavailable, no silent fill)

### Requirement: Split and leakage invariants

Benchmark bundles SHALL document train, source, ground-truth, and reference cell sets with stable IDs and content hashes. Verification SHALL enforce pairwise disjointness required by the assay protocol before any method receives data views.

The verifier SHALL validate the formal JSON Schema, verify referenced file hashes and an external manifest SHA-256 lock for frozen bundles, derive stable cell IDs from the referenced artifacts, and fail closed on missing required sets, count drift, duplicate IDs, or non-zero required intersections.

#### Scenario: Unseen perturb-map holdout

- **WHEN** regime is unseen cross-slide for Perturb-map
- **THEN** target-slide KO ground-truth cells are disjoint from the training manifest used for that unit
- **AND** overlap count MUST be zero for verified smoke units (e.g. `local_smoke_2`)

### Requirement: Frozen cohorts and gene panels

Primary leaderboard cohorts (e.g. `local_smoke_2`, `paper_27`) and gene panels SHALL be declared in the spatial bundle manifest before method execution. Adding or removing methods MUST NOT change the frozen eval_unit set or gene panel for an existing cohort name.

#### Scenario: Smoke cohort naming

- **WHEN** a cohort is named `local_smoke_*`
- **THEN** it MUST NOT be presented as full paper reproduction
- **AND** `protocol_version` MUST document patch/panel differences from published counts

### Requirement: Golden fixture parity

The repository SHALL maintain vector golden fixtures that lock primary metric scalars (and optionally full vectors) against one-time CONCERT smoke exports. Fixture manifests SHALL record source artifact paths, SHA-256 hashes, and freeze timestamps.

#### Scenario: PM smoke parity

- **WHEN** `tests/spatial_lfc/fixtures/pm_smoke/` is present
- **THEN** recomputing agreement from frozen `pred_lfc` and `obs_lfc` arrays matches manifest scalars within documented tolerances

#### Scenario: SPAC smoke parity

- **WHEN** `tests/spatial_lfc/fixtures/spac_smoke/` is present
- **THEN** recomputing agreement from frozen arrays matches manifest `lfc_spearman` and `lfc_dist` within documented tolerances

### Requirement: Third-party notice for CONCERT-derived code

Files adapted from CONCERT `benchmark_evaluation` SHALL retain MIT SPDX headers and the repository SHALL include a `THIRD_PARTY_NOTICES` entry with the upstream copyright, permission text, and pinned CONCERT commit used for parity documentation.

#### Scenario: New spatial_lfc module

- **WHEN** code is ported from CONCERT Python sources
- **THEN** the file header cites the upstream path and license
- **AND** the notice file lists the commit hash used for golden generation
