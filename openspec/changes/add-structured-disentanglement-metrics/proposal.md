# Change: Add structured disentanglement metrics (MI / concatMIG / specificity gap)

## Why

`scDICE-metrics` already scores **unstructured** latents via per-dimension MI assignment (`mig`, `mixed_ksg_mig`, `classifier_attribute_gap`). Methods with **predefined latent blocks** (CellDISECT, TarDis-style layouts, multi-branch VAEs, spatial models with named subspaces) need **subspace-level** scores: target-normalized MI (SMI), joint leakage against concatenated non-target blocks (`concatMIG`), row-wise specificity gap (NSG), optional conditional variants, and DRVI-style matrix aggregates (MSAS / LMS / MIG).

Design reference: [`docs/KALEIDO_MI_Disentanglement_Metrics.md`](../../../docs/KALEIDO_MI_Disentanglement_Metrics.md) (application note only — **no KALEIDO-specific API names**).

## What Changes (Phase 0 — this change)

- New capability spec: **structured-disentanglement** (AnnData/`uns` contract, metric semantics, estimator rules, backward compatibility).
- OpenSpec artifacts: `proposal`, `design`, spec delta, `tasks`.
- **No implementation** until proposal review (gate).

## What Changes (Phase 1+ — after approval)

- New metric modules under `scdice_metrics/metrics/disentanglement/` (or equivalent flat split): estimators, matrix aggregates, structured `concat_mig` / `specificity_gap`, optional conditional helpers.
- Extend `benchmark.Disentanglement` and `Benchmarker` with **optional structured mode** (`latent_block_keys`, `block_factor_map`, `conditioning`) while preserving default unstructured behavior.
- Tests: toy MI matrices (doc §5.4, §8), synthetic structured latents, `Benchmarker` smoke with `uns` blocks.
- README / `docs/api.md`: distinguish **unstructured legacy** vs **structured** metrics; link application note.

## Non-Goals (this change)

- Neural / Gowri-style noise-scaling benchmark harness (multi-depth retrain protocol) — future script or pipeline change.
- TarDis `maxMIG` Eq44 replication — implement **NSG** only, documented as distinct.
- Mandatory `drvi` package dependency — optional contrib wrapper only.
- Merging MI scores with counterfactual benchmarks into one composite leaderboard score.

## Impact

- Affected capability: `structured-disentanglement` (+ extensions to existing `Disentanglement` collection in `benchmark/_core.py`)
- Affected code (post-approval): `scdice_metrics/metrics/disentanglement/*`, `benchmark/_core.py`, `tests/metrics/test_structured_disentanglement*.py`, `tests/benchmark/test_benchmarker_structured_disentanglement.py`
- **Non-breaking**: existing `Disentanglement` defaults (`mig`, `mixed_ksg_mig`, `classifier_attribute_gap`) unchanged; new metrics default **off**.

## References

- Application note: `scDICE-metrics/docs/KALEIDO_MI_Disentanglement_Metrics.md`
- Existing unstructured API: `scdice_metrics/metrics/_disentanglement.py`
- CellDISECT concatMIG; DRVI SMI / LMS / MSAS / MIG; β-TCVAE MIG