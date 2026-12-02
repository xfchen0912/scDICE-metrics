"""Load SpatialLFCTask instances from golden fixture manifests (pipeline-facing)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ._spatial_lfc import PROTOCOL_PERTURBMAP, PROTOCOL_SPAC, SpatialLFCTask


def _placeholder_gene_ids(n: int) -> np.ndarray:
    return np.array([f"g{i}" for i in range(n)], dtype=str)


def task_from_pm_seen_npz(
    npz_path: Path,
    *,
    record: dict[str, Any],
    cohort_ids: tuple[str, ...] = ("local_smoke_pm",),
) -> SpatialLFCTask:
    with np.load(npz_path) as arrays:
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        obs_r = np.asarray(arrays["obs_lfc_reported"], dtype=np.float64)
        obs_h = np.asarray(arrays["obs_lfc_harness"], dtype=np.float64)
    gene_ids = _placeholder_gene_ids(pred.size)
    task_id = f"{record['gene']}__slide_{record['slide']}__{record['niche_key']}"
    return SpatialLFCTask(
        task_id=task_id,
        assay_protocol=PROTOCOL_PERTURBMAP,
        gene_ids=gene_ids,
        obs_lfc=obs_r,
        obs_lfc_harness=obs_h,
        predicted={"concert": pred},
        gene=str(record["gene"]),
        slide=str(record["slide"]),
        niche_key=str(record["niche_key"]),
        regime="seen",
        cohort_ids=cohort_ids,
        metadata={"fixture_npz": npz_path.name},
    )


def task_from_spac_seen_npz(
    npz_path: Path,
    *,
    record: dict[str, Any],
    method: str = "concert_seen",
    cohort_ids: tuple[str, ...] = ("local_smoke_spac_1-1",),
) -> SpatialLFCTask:
    with np.load(npz_path) as arrays:
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        obs = np.asarray(arrays["obs_lfc"], dtype=np.float64)
    gene_ids = _placeholder_gene_ids(pred.size)
    task_id = f"{record['gene']}__slide_{record['slide']}__niche_{record['niche_key']}"
    return SpatialLFCTask(
        task_id=task_id,
        assay_protocol=PROTOCOL_SPAC,
        gene_ids=gene_ids,
        obs_lfc=obs,
        predicted={method: pred},
        gene=str(record["gene"]),
        slide=str(record["slide"]),
        niche_key=str(record["niche_key"]),
        regime="seen",
        cohort_ids=cohort_ids,
        metadata={"fixture_npz": npz_path.name},
    )


def task_from_pm_unseen_npz(
    npz_path: Path,
    *,
    record: dict[str, Any],
    cohort_ids: tuple[str, ...] = ("local_smoke_2",),
) -> SpatialLFCTask:
    with np.load(npz_path) as arrays:
        pred = np.asarray(arrays["pred_lfc"], dtype=np.float64)
        obs = np.asarray(arrays["obs_lfc"], dtype=np.float64)
    gene_ids = _placeholder_gene_ids(pred.size)
    task_id = f"{record['gene']}__slide_{record['slide']}__unseen"
    return SpatialLFCTask(
        task_id=task_id,
        assay_protocol=PROTOCOL_PERTURBMAP,
        gene_ids=gene_ids,
        obs_lfc=obs,
        predicted={"concert": pred},
        gene=str(record["gene"]),
        slide=str(record["slide"]),
        niche_key=str(record.get("niche_key", "")),
        regime="unseen",
        cohort_ids=cohort_ids,
        metadata={"fixture_npz": npz_path.name},
    )


def load_tasks_from_fixture_dir(fixture_dir: Path) -> list[SpatialLFCTask]:
    """Load all tasks described by a golden ``manifest.json`` under ``fixture_dir``."""
    manifest_path = fixture_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    protocol = manifest.get("protocol_id", "")
    tasks: list[SpatialLFCTask] = []

    for item in manifest.get("seen_record_slices", []):
        rec = item["record"]
        npz_name = item.get("obs_npz")
        if not npz_name:
            continue
        npz = fixture_dir / npz_name
        if not npz.is_file():
            continue
        if protocol.startswith("spacseq") or rec.get("method", "").startswith("concert_seen"):
            tasks.append(task_from_spac_seen_npz(npz, record=rec))
        else:
            tasks.append(task_from_pm_seen_npz(npz, record=rec))

    for item in manifest.get("unseen_record_slices", []):
        rec = item["record"]
        npz_name = item.get("obs_npz")
        if not npz_name:
            continue
        npz = fixture_dir / npz_name
        if npz.is_file():
            tasks.append(task_from_pm_unseen_npz(npz, record=rec))

    return tasks
