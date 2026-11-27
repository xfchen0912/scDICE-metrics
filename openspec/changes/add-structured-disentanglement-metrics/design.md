# Design: Structured disentanglement metrics

## Problem

Two evaluation geometries share the same biological question (“is factor information assigned to the right representation?”) but differ in **inputs**:

| Mode | Latent input | Alignment | Typical methods |
|------|--------------|-----------|-----------------|
| **Unstructured** | `(n, d)` concatenated `ad.X` | Test-time `assign_latent_blocks_by_mi` | flat scVI, PCA+ICA, legacy MIG bench |
| **Structured** | `Mapping[block_id, (n, d_i)]` | User-declared block ↔ factor map | CellDISECT, multi-covariate VAEs, named subspace exports |

Today only unstructured paths are wired into `Benchmarker`. Structured scores must not be approximated by reusing `mixed_ksg_mig['concat_mig']`, which uses **greedy dimension assignment**, not \(Z_i\) vs \(Z_{-i}\) concatenation.

## Goals / Non-Goals

**Goals**

- Model-agnostic **structured** MI metrics aligned with [`KALEIDO_MI_Disentanglement_Metrics.md`](../../../docs/KALEIDO_MI_Disentanglement_Metrics.md) §3–§9 (math), without model-specific naming.
- Reuse existing primitives: `encode_factors`, `mixed_ksg_mi`, classifier probes (same family as `classifier_attribute_gap`).
- Optional integration into existing `Benchmarker` + `Disentanglement` via a documented `uns` contract.
- Golden tests on **aggregation only** (no estimator variance) plus minimal estimator smokes.

**Non-Goals**

- Causal identification claims; conditional metrics are **defined estimands** with user-supplied conditioning sets.
- High-dimensional neural MI estimators (Gowri et al.) in v1 — classifier + kNN/histogram paths first.
- Changing counterfactual harness or spatial LFC track.

## Metric catalog (v1 public API)

| Public name | Symbol / source | Structured required? | Notes |
|-------------|-----------------|----------------------|-------|
| `scaled_mi` / `smi` | \(I(Z;Y)/H(Y)\) | No | NA when \(H(Y)=0\); bits variant `smi_bits` optional |
| `mi_matrix_smi` | \(M_{ij}=S(Z_i,Y_j)\) | Rows = dims or blocks (caller declares) | Joint multivariate rows need multivariate estimator |
| `summarize_mi_matrix` | MSAS, LMS, MIG | No | Pure aggregation on finished matrix |
| `concat_mig` | CellDISECT | **Yes** | Returns `retention`, `leakage`, `gap`, macro `concat_mig` |
| `specificity_gap` | Proposed NSG | **Yes** (square aligned matrix) | Not TarDis Eq44 |
| `conditional_smi` | C-SMI | Optional W | Classifier CE difference protocol |
| `conditional_concat_mig` | Proposed | **Yes** | Per-target conditioning map |

**Legacy (unchanged names)**

- `mig`, `mixed_ksg_mig`, `classifier_attribute_gap`, `fairness_leakage`, `assign_latent_blocks_by_mi`

README SHALL state that `mixed_ksg_mig.concat_mig` is **unstructured legacy** and is not interchangeable with `concat_mig` on structured blocks.

## Estimators (v1)

| Estimator key | Use case | Implementation sketch |
|---------------|----------|------------------------|
| `histogram` | 1D latent × discrete Y | `mutual_info_classif` (DRVI-style) |
| `mixed_ksg` | Low-dim continuous block × discrete Y | existing `mixed_ksg_mi` |
| `classifier` | Multi-dim block × discrete Y | `HistGradientBoostingClassifier`, \(H(Y)+\mathbb E[\log q(y|z)]\) in bits; matched CV to `classifier_attribute_gap` |
| `classifier_conditional` | CMI | nested models on W vs Z,W |

Rules:

- Same estimator family and CV budget for all cells of one reported matrix or one `concat_mig` run.
- Differences of classifier MI bounds are **not** guaranteed bounds on true MI differences (document in docstrings).
- Multivariate block MI MUST NOT be computed as sum of per-dimension MI.

## Structured data contract (`AnnData` / `Benchmarker`)

### Direct API

```python
concat_mig(
    latent_blocks: Mapping[str, np.ndarray],  # block_id -> (n, d_i)
    factors: pd.DataFrame | Mapping[str, np.ndarray],
    alignment: Mapping[str, str],             # block_id -> factor column name
    residual_block_ids: Sequence[str] | None = None,  # default: all blocks not in alignment values
    estimator: str = "classifier",
    ...
) -> dict[str, float | np.ndarray]
```

- For each aligned pair \((i, Y_i)\): \(R_i = S(Z_i, Y_i)\), \(L_i = S(\mathrm{concat}(Z_{-i}), Y_i)\), \(G_i = R_i - L_i\).
- \(Z_{-i}\) includes **all other blocks** plus declared residual blocks (default: every block not assigned a dedicated target, e.g. generic `residual` / `u`).

### `Benchmarker` wiring

New optional constructor fields (names frozen at implementation):

| Field | Purpose |
|-------|---------|
| `disentanglement_layout: Literal["unstructured", "structured"]` | Default `"unstructured"` |
| `disentanglement_latent_block_obsm_keys: dict[str, str] \| None` | `block_id -> adata.obsm key` (same `n_obs` as parent) |
| `disentanglement_block_factor_map: dict[str, str] \| None` | `block_id -> obs column` |
| `disentanglement_conditioning: dict[str, list[str]] \| None` | `factor column -> obs columns for W` |

`prepare()` when `layout=="structured"`:

1. Validate keys exist; stack nothing into `ad.X` for structured metrics.
2. Store in each embedding sub-AnnData: `uns["scdice_latent_blocks"]` = `dict[str, ndarray]`.
3. Store `uns["scdice_disentanglement_alignment"]` and optional `uns["scdice_disentanglement_conditioning"]`.
4. Keep existing `uns["disentanglement_factors"]` from `disentanglement_factor_keys` (superset of aligned factors allowed for NSG / full matrix).

`Disentanglement` dataclass additions (all default `False`):

- `concat_mig`, `specificity_gap`, `mi_matrix_aggregates`, `scaled_mi_summary`, `conditional_concat_mig`

Unstructured flags remain default-on as today; structured flags require `layout=="structured"` or direct API calls.

### Alignment learning (out of v1 Benchmarker scope)

When a method has no declared map, callers MAY:

1. Run `assign_latent_blocks_by_mi` on concatenated dims **on validation only**, freeze map, then evaluate structured metrics on test — documented recipe, not automatic in `Benchmarker` v1.

## Output shape

- Scalar metrics: same pattern as existing `mig()` → `dict` with macro score + per-target arrays where useful.
- Optional long-form helper `structured_disentanglement_report(...) -> pd.DataFrame` with columns compatible with application note §13.4 (`model`, `dataset`, `latent_scope`, `target`, `metric`, `value`, …) — **generic**, no model column semantics.

## Module layout (post-approval)

```
scdice_metrics/metrics/disentanglement/
  __init__.py          # re-export; lazy from parent metrics/__init__.py
  _estimators.py
  _aggregate.py        # summarize_mi_matrix, specificity_gap
  _structured.py       # concat_mig, mi_matrix_smi (blocks)
  _conditional.py
```

Keep `metrics/_disentanglement.py` as legacy unstructured entry until a later refactor; new code may import shared helpers from subpackage.

## Testing strategy

1. **Aggregation goldens** — fixed `M` from doc §5.4 / §8; assert MSAS, LMS, MIG, NSG, `concat_mig` from precomputed R/L.
2. **Structured concat** — synthetic blocks: perfect assignment vs entangled vs XOR-style joint leakage (manual expected ordering).
3. **Benchmarker** — minimal `AnnData` with multiple `obsm` keys; ensure legacy runs unchanged when structured flags off.
4. **Regression** — existing `test_disentanglement_metrics` and `test_benchmarker_disentanglement_metrics` unchanged.

## Risks / trade-offs

- Classifier probes on high-dimensional blocks may underestimate MI → sensitivity flag in results metadata.
- Correlated factors inflate concatMIG leakage; conditioning API is P1 within this change if timeboxed, else Phase 1.5.
- Naming collision `concat_mig` vs `mixed_ksg_mig['concat_mig']` — mitigate via API names (`concat_mig` function vs dict key `legacy_concat_mig` in docs only unless we alias in code).

## Migration

- No changes required for existing users.
- New users set structured layout + obsm map; application note remains the narrative spec for spatial multi-branch case studies.