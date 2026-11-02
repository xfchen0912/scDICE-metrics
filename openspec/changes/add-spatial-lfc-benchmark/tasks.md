# Tasks: add-spatial-lfc-benchmark

## Phase 0 — specification (this PR)

- [x] Scaffold OpenSpec change (`proposal`, `design`, spec delta)
- [x] Phase 0 docs: `scDICE-pipeline/docs/spatial_lfc/` (index, appendix, example manifests)
- [x] Record CONCERT MIT notice + pinned commit in `THIRD_PARTY_NOTICES.md`
- [ ] Review and approve proposal (gate — no Phase 1 implementation before this)
- [ ] Migration plan §7 Phase 0 checklist sign-off (schema v1, control enums, statistical contract)

## Phase 1 — scDICE-metrics (after approval)

- [x] `SpatialLFCTask` + validation (gene axis, shapes, protocol ID)
- [x] `SpatialLFCBenchmarker` → per-record DataFrame (+ `aggregate_by_gene`); golden via `test_benchmarker.py`
- [x] Export spatial LFC benchmark/task/I/O/naive helpers from `scdice_metrics.benchmark`; remove synthetic-module loaders from pipeline and tests
- [x] PM seen harness column policy (via `SpatialLFCBenchmarker`)
- [x] PM unseen vector golden (`fixtures/pm_unseen_smoke/`, `freeze-pm-unseen-golden --with-obs`)
- [x] SPAC `_spac_ref.py` + Poisson-depth transform in `_normalize.py` + `spac_seen_lfc_from_per_cell`
- [x] SPAC vector golden formalized as `spacseq_precomputed_lfc_v1`; artifact pins producer prediction space
- [x] Naive helpers (`_naive.py`, partial)
- [x] Naive baselines (`_naive.py`, `augment_task_with_naive` for SPAC seen) without GT leakage
- [ ] End-to-end mini-bundle goldens (PM/SPAC × seen/unseen ≥1 unit each)
- [ ] Extend `tests/spatial_lfc/`; CI without CONCERT subprocess

## Phase 2 — scDICE-pipeline (separate change / PR)

- [x] `spatial_perturb_manifest` JSON Schema, manifest lock, referenced cell-set hashes, and disjointness verification
- [x] `load_tasks_from_fixture_dir` + draft `run_spatial_lfc_score.py` (golden fixtures only)
- [x] `build_spatial_lfc_tasks` from canonical bundle + protocol-constrained prediction artifacts
- [x] optional `import_concert_model_lfc`
- [x] Snakemake profile + `config/spatial_perturb_lfc.yaml`
