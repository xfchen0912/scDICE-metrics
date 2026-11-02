# Design: Spatial LFC benchmark

## Scope split (frozen for Phase 0)

| Layer | Repository | Responsibility |
|-------|------------|----------------|
| Scoring math | `scDICE-metrics` | LFC, reference, alignment, agreement, bootstrap, naive prediction **functions**; `SpatialLFCTask` / `SpatialLFCBenchmarker` |
| I/O & splits | `scDICE-pipeline` | Canonical dataset, spatial bundle manifest, cell-set hashes, importers, method runners |
| Legacy CONCERT | `tmp/CONCERT` + mintflow | **Optional** train/infer only; never subprocess scoring in CI or primary pipeline |

Metrics code MUST NOT import torch CONCERT, read NAS paths, or parse `model_lfc.json`. Pipeline MUST NOT reimplement `pseudobulk_lfc` for the primary leaderboard.

`scdice_metrics.benchmark` is the supported package boundary for `SpatialLFCTask`, `SpatialLFCBenchmarker`, protocol constants, fixture loaders, and naive-baseline helpers. The sibling pipeline checkout may add `scDICE-metrics/src` to `sys.path` in a source-tree deployment, but it must then perform ordinary public imports; synthetic package modules and file-spec execution are forbidden.

## Assay protocols (primary metrics)

| Protocol ID | Dataset | Regimes | Obs LFC construction (summary) |
|-------------|---------|---------|--------------------------------|
| `perturbmap_lfc_v1` | Perturb-map | seen, unseen | Pseudobulk over GT KO vs reference cells; **reported** = disjoint niche reference; **harness** = niche-control diagnostic |
| `spacseq_precomputed_lfc_v1` | SPAC-seq subQ | seen, unseen | Precomputed aligned LFC vectors whose producer declares `spacseq_poisson_depth_logcp10k_lfc_v1`; scorer performs agreement only |

Primary metric keys: `lfc_spearman`, `lfc_dist` (LFC-RMSE). Optional secondary track may use `pseudobulk_log1p_delta_*` with **different** protocol ID and fixtures.

## Task typing (target API)

**Perturb-map unit task** (arrays):

- `pred_lfc`, `obs_lfc` aligned on `gene_ids` (stable IDs, same order)
- Optional dual obs: `obs_lfc_reported`, `obs_lfc_harness`
- Metadata: `eval_unit_id`, `assay_protocol`, `reference_mode`, `n_boot`, `seed`

**SPAC unit task** (current formal path, arrays):

- `pred_lfc` and `obs_lfc` vectors aligned on stable `gene_ids`
- Artifact metadata pins `assay_protocol` and `prediction_space`; pipeline rejects a mismatch before scoring
- Poisson-depth helpers remain producer-side utilities. A future per-cell scoring artifact requires a new protocol ID and schema before entering the formal pipeline.

## Cohorts

- `local_smoke_*`: engineering smoke (current PM 2 cross-slide units; SPAC slide 1-1 patches).
- `paper_*`: frozen eval_unit lists for publication parity; MUST NOT be renamed from smoke cohorts.
- Primary leaderboard cohort and gene panel are fixed in bundle manifest before any method run.

## Split invariants (bundle verify)

1. `train_cells ∩ ground_truth_cells = ∅`
2. `source_cells ∩ reference_cells = ∅`, `ground_truth_cells ∩ reference_cells = ∅`
3. Perturb-map reported reference excludes role-1/2 cells per CONCERT policy
4. Cell sets referenced by stable IDs + content SHA-256 in manifest
5. Frozen profiles pin the entire manifest with an external SHA-256; verifier validates JSON Schema and reports every executed pairwise overlap count

## Pre-experiment baseline (2026-10-28)

| Artifact | Location |
|----------|----------|
| PM golden | `tests/spatial_lfc/fixtures/pm_smoke/` (3 seen slices, harness + reported) |
| SPAC golden | `tests/spatial_lfc/fixtures/spac_smoke/` (3 seen slices, slide 1-1) |
| PM split check | `notebooks/datasets/SpatialPerturb/fixtures/pm_split_smoke_draft.json` |
| Core math | `metrics/spatial_lfc/_core.py`, `_perturbmap_ref.py`, `_align.py` |

Phase 1 extends coverage (PM unseen vectors, SPAC full ref module, naive, e2e mini-bundle).

## CONCERT lineage

Pinned reference commit for parity documentation: `52d6ab560361fed2016ad8257a44a6b4a14e427b` (`tmp/CONCERT`). See `scDICE-metrics/THIRD_PARTY_NOTICES.md`.
