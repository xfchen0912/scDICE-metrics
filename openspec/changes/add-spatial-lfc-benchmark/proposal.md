# Change: Add spatial perturbation LFC benchmark (CONCERT-compatible)

## Why

SpaPert needs a **spatial LFC benchmark track** (Perturb-map + SPAC-seq) that is **parallel to OOD counterfactual**, with CONCERT paper-compatible primary metrics (`pseudobulk_lfc`, Spearman, LFC-RMSE) implemented **once in scDICE-metrics**. Pre-experiment (2026-10-28) validated golden parity for PM/SPAC smoke slices via `tests/spatial_lfc/`; Phase 0 freezes contracts before `SpatialLFCTask` / pipeline wiring.

## What Changes (Phase 0 — specification only)

- New capability spec: **spatial-lfc-benchmark** (metrics boundary, task types, protocols, golden rules).
- Cross-repo Phase 0 docs under `scDICE-pipeline/docs/spatial_lfc/` (canonical + bundle manifest examples, SPAC vs PM appendix).
- **THIRD_PARTY_NOTICES** entry for CONCERT MIT lineage and pinned source commit.
- **No Phase 1 code** in this change until proposal is approved (`SpatialLFCBenchmarker`, full `_spac_ref`, naive, pipeline importers).

## What Changes (Phase 1+ — after approval)

- Complete `metrics/spatial_lfc/` and `benchmark/spatial_lfc.py`.
- PM seen/unseen + SPAC Poisson-depth scoring paths; naive baselines; end-to-end mini-bundle goldens.
- Pipeline: verify bundle, task builder, `run_spatial_lfc_score` (see migration plan M1/M2).

## Impact

- Affected specs: new `spatial-lfc-benchmark`
- Affected code (post-approval): `scdice_metrics/metrics/spatial_lfc/*`, new benchmark module, `tests/spatial_lfc/*`
- Pipeline: read-only dependency on metrics API; I/O stays in `scDICE-pipeline`
- Non-breaking: OOD counterfactual track unchanged

## References

- [Spatial LFC migration plan](../../../../scDICE-pipeline/docs/spatial_perturb_lfc_concert_benchmark_plan_2026-10-22.md)
- Pre-experiment hub: `notebooks/datasets/SpatialPerturb/README.md`
