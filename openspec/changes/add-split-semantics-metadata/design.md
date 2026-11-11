## Context

The benchmark currently implements block-held-out tasks with `train_mask = ~target_mask`.
Target-level observations may remain in another cellular context. Existing artifacts label
the split as `target_out`, which overstates the generalization claim.

## Goals / Non-Goals

- Goals: expose accurate, auditable split semantics everywhere results are consumed; retain
  old artifacts and code paths.
- Non-goals: change masks, add a true target-level-out split, rename task IDs or panels,
  recompute predictions, or alter metrics and rankings.

## Decisions

- `split_scope` is the canonical structural label and is `block_out` for current tasks.
- `generalization_axis` and `display_name` are panel-level semantics.
- `target_level_seen_in_train` and `n_target_level_train` are computed from masks and observed
  target labels, not inferred from a panel name.
- Legacy `split_type` and `context_mode` remain available for compatibility.
- New readers provide conservative fallbacks for old artifacts.

## Risks / Trade-offs

- Existing result trees lack the new fields. Readers derive compatibility defaults, while
  regenerating discovery/summary metadata is sufficient to materialize the canonical fields;
  model prediction and metric recomputation are unnecessary.

## Migration Plan

Add fields additively, retain old keys, and avoid renaming any cache-addressing identifiers.
