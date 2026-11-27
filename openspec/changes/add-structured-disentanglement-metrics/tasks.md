# Tasks: add-structured-disentanglement-metrics

## Phase 0 — specification (this change)

- [x] Scaffold OpenSpec change (`proposal`, `design`, spec delta, `tasks`)
- [ ] Review and approve proposal (gate — no Phase 1 implementation before sign-off)
- [x] Align application note header with “structured disentanglement (case study)” wording (docs-only, optional in same PR as approval)

## Phase 1 — metrics core (after approval)

- [x] Add `scdice_metrics/metrics/disentanglement/_aggregate.py`: `summarize_mi_matrix`, `specificity_gap`
- [x] Golden tests: application note §5.4 matrix + §8 toy entanglement table (aggregation-only fixtures)
- [x] Add `_estimators.py`: `smi`, `smi_bits`, shared factor encoding; wire `histogram` / `mixed_ksg` / `classifier`
- [x] Add `_structured.py`: `concat_mig`, `mi_matrix_smi` for block rows
- [x] Register lazy exports in `metrics/__init__.py`
- [x] Docstrings: NA policy, legacy vs structured `concat_mig`, estimator lower-bound caveat

## Phase 1b — conditional (same milestone or fast follow)

- [x] Add `_conditional.py`: `conditional_smi`, `conditional_concat_mig`
- [x] Tests: synthetic correlated factors with known ordering of unconditional vs conditional gap

## Phase 2 — Benchmarker integration

- [x] Extend `Benchmarker` constructor: `disentanglement_layout`, block obsm map, block–factor map, conditioning
- [x] `prepare()`: populate `uns["scdice_latent_blocks"]`, alignment, conditioning
- [x] Extend `Disentanglement` dataclass flags + `MetricAnnDataAPI` entries
- [x] Extend `_DISPLAY` / template labels for new scalar outputs (no change to default template weights)
- [x] `tests/benchmark/test_benchmarker_structured_disentanglement.py` smoke
- [ ] Confirm existing `test_benchmarker_disentanglement_metrics` unchanged (requires Python ≥3.10 env)

## Phase 3 — documentation

- [x] README Disentanglement section: unstructured vs structured table
- [x] `docs/api.md` autosummary for new public functions
- [x] Cross-link `KALEIDO_MI_Disentanglement_Metrics.md` as application note §13 case study

## Phase 4 — out of scope (track separately)

- [ ] Noise scaling / UMI90 multi-depth harness (`scripts/` or pipeline)
- [ ] Optional `drvi` contrib wrapper for `DiscreteDisentanglementBenchmark`
- [ ] `total_correlation` diagnostic (P2)
- [ ] Long-form `structured_disentanglement_report` → CSV schema §13.4

## Acceptance checklist

- [ ] All Phase 0 spec scenarios covered by tests or explicit deferral in design
- [ ] `pixi run test-metrics` or project-equivalent passes in `scDICE-metrics` CI
- [ ] No new required dependencies beyond existing sklearn/scipy stack for v1