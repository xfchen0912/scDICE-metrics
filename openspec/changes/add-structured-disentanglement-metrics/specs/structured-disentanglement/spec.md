## ADDED Requirements

### Requirement: Unstructured disentanglement backward compatibility

The package SHALL retain existing unstructured metrics (`mig`, `mixed_ksg_mig`, `classifier_attribute_gap`, `fairness_leakage`, `assign_latent_blocks_by_mi`) with unchanged default behavior on `Benchmarker` when no structured layout is configured.

#### Scenario: Default Benchmarker disentanglement run

- **WHEN** a caller enables `Disentanglement()` with default flags and provides only `disentanglement_factor_keys`
- **THEN** metrics consume `ad.X` as a single latent matrix and `uns["disentanglement_factors"]`
- **AND** results match pre-change behavior within numerical tolerance on existing tests

#### Scenario: Legacy concat_mig naming

- **WHEN** documentation refers to unstructured concatenation gap
- **THEN** it identifies `mixed_ksg_mig` output key `concat_mig` as unstructured legacy
- **AND** it SHALL NOT equate that value with structured `concat_mig()` on predefined blocks

### Requirement: Target-normalized mutual information (SMI)

For discrete factor \(Y\), the package SHALL expose scaled MI \(S(Z,Y) = I(Z;Y) / H(Y)\) using base-2 entropy for \(H(Y)\).

#### Scenario: Constant factor

- **WHEN** \(H(Y) = 0\) on the evaluation distribution
- **THEN** SMI for that target is recorded as NA (not an arbitrary numeric fill)
- **AND** downstream aggregations exclude NA targets or document macro averaging policy

#### Scenario: Multivariate latent block

- **WHEN** \(Z\) is a multidimensional block
- **THEN** the implementation uses a declared multivariate estimator (e.g. classifier or mixed KSG)
- **AND** it MUST NOT approximate joint MI by summing per-dimension MI values

### Requirement: MI matrix aggregation (DRVI-style)

Given a finite matrix \(M_{ij} = S(\text{row}_i, Y_j)\) with consistent normalization, the package SHALL compute MSAS, LMS (injective matching when \(D \ge K\)), and MIG (top-1 minus top-2 per column) as defined in the application note §5.

#### Scenario: Toy matrix golden

- **WHEN** the matrix from application note §5.4 is supplied
- **THEN** MSAS, LMS, and MIG equal the documented illustrative values within floating tolerance

### Requirement: Structured concatMIG

For an aligned list of latent blocks \(\{Z_i\}\) and discrete targets \(\{Y_i\}\), the package SHALL compute per-target retention \(R_i = S(Z_i, Y_i)\), joint leakage \(L_i = S(Z_{-i}, Y_i)\) where \(Z_{-i}\) is the concatenation of all non-\(i\) blocks (including declared residual blocks unless explicitly excluded), and gap \(G_i = R_i - L_i\), plus macro-average concatMIG.

#### Scenario: Perfect block assignment

- **WHEN** each block encodes only its aligned factor on synthetic data
- **THEN** \(R_i \approx 1\), \(L_i \approx 0\), and macro concatMIG is near 1

#### Scenario: Leakage dominates assigned block

- **WHEN** non-target blocks jointly encode target factor better than the assigned block
- **THEN** \(G_i\) MAY be negative
- **AND** the implementation still returns separate \(R_i\) and \(L_i\)

#### Scenario: Pairwise matrix insufficient

- **WHEN** a caller supplies only a pairwise MI matrix between individual blocks and factors
- **THEN** structured concatMIG SHALL NOT be inferred from that matrix alone
- **AND** joint leakage requires an explicit concatenated representation estimate

### Requirement: Specificity gap (NSG)

For a square aligned matrix \(M\) where row \(i\) corresponds to the latent block aligned to factor \(i\), the package SHALL compute \(\mathrm{NSG}_i = M_{ii} - \max_{j \ne i} M_{ij}\) and macro-average NSG.

#### Scenario: Distinct from TarDis maxMIG

- **WHEN** API documentation describes `specificity_gap`
- **THEN** it states the metric is the proposed NSG convention
- **AND** it does not claim parity with unpublished or ambiguous TarDis Equation 44 variants

### Requirement: AnnData structured layout contract

When `Benchmarker` is configured with structured disentanglement layout, `prepare()` SHALL populate embedding AnnData objects with:

- `uns["scdice_latent_blocks"]`: `dict[str, ndarray]` keyed by logical block id
- `uns["scdice_disentanglement_alignment"]`: `dict[str, str]` mapping block id to factor column name
- optional `uns["scdice_disentanglement_conditioning"]`: `dict[str, list[str]]`

#### Scenario: Missing obsm block

- **WHEN** a declared `disentanglement_latent_block_obsm_keys` entry is absent from `adata.obsm`
- **THEN** preparation fails closed with an explicit error

#### Scenario: Unstructured layout ignores block keys

- **WHEN** `disentanglement_layout` is `unstructured` (default)
- **THEN** structured-only metrics remain disabled even if block keys are accidentally provided
- **AND** the benchmarker MAY warn and ignore block keys

### Requirement: Disentanglement metric flags

The `Disentanglement` dataclass SHALL add optional flags for structured metrics, defaulting to `False`: at minimum `concat_mig`, `specificity_gap`, and `mi_matrix_aggregates`.

#### Scenario: Structured flag without layout

- **WHEN** a structured-only flag is `True` but layout is `unstructured`
- **THEN** the benchmarker raises a clear configuration error at construction or prepare time

### Requirement: Estimator consistency

For a single reported structured evaluation (one matrix or one concatMIG run), all MI estimates SHALL use the same estimator configuration and the same held-out cell index set.

#### Scenario: Mixed estimators forbidden

- **WHEN** a caller attempts to combine precomputed SMI values from incompatible estimators into `concat_mig`
- **THEN** the high-level API validates metadata or documents that inputs must share estimator provenance

### Requirement: Conditional MI (optional v1)

If implemented in v1, conditional SMI and conditional concatMIG SHALL accept an explicit conditioning column list per target factor and SHALL document that conditioning sets are user-defined estimands (not causal guarantees).

#### Scenario: Near-zero conditional entropy

- **WHEN** \(H(Y \mid W)\) is effectively zero on the evaluation split
- **THEN** conditional normalized scores are NA with a documented overlap limitation

## MODIFIED Requirements

### Requirement: Disentanglement documentation surface

Package documentation SHALL describe two layouts — unstructured (legacy MIG path) and structured (block concatMIG / NSG) — and reference the application note `docs/KALEIDO_MI_Disentanglement_Metrics.md` as an example benchmark specification, not as normative API naming.

#### Scenario: README metric table

- **WHEN** a user reads the Disentanglement section of the README
- **THEN** structured metrics are listed with model-agnostic descriptions
- **AND** counterfactual validity remains documented under `CounterfactualBenchmarker`, not merged into a single disentanglement composite score