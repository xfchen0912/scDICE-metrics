#!/usr/bin/env python3
"""Batch neighbors + UMAP on existing ``AnnData.obsm`` embeddings (e.g. ``X_scarches``).

Supports **scanpy** (CPU) or **rapids_singlecell** (GPU), matching the pattern used in
``scDICE-pipeline/workflow/scripts/compute_umaps.py`` and RAPIDS detection in this repo.

Typical use after HCA transfer with ``--no-umap`` (only latent in ``obsm['X_scarches']``)::

    # CPU
    python batch_h5ad_umap.py --inputs 'path/to/*.h5ad' --use-rep X_scarches --backend scanpy

    # GPU (requires CUDA + rapids_singlecell + cupy)
    CUDA_VISIBLE_DEVICES=0 python batch_h5ad_umap.py -i a.h5ad b.h5ad --backend rapids

Default output: same directory as input, suffix ``_umap.h5ad`` unless ``--in-place`` or
``--output`` / ``--output-dir`` is set.

See also ``scdice_metrics.nearest_neighbors.rapids`` for RAPIDS KNN primitives used in tests.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

import anndata as ad
import numpy as np
from scipy import sparse


VALID_BACKENDS = ("auto", "rapids", "scanpy")

_RAPIDS_ANNDATA_PATCHED = False


def _patch_rapids_anndata_gpu_helpers() -> None:
    """Monkey-patch rapids_singlecell: ``isinstance(X, Union[...])`` breaks on Python 3.9."""
    global _RAPIDS_ANNDATA_PATCHED
    if _RAPIDS_ANNDATA_PATCHED:
        return
    import warnings  # noqa: PLC0415

    import cupy as cp  # noqa: PLC0415
    import rapids_singlecell as rsc  # noqa: PLC0415
    from cupyx.scipy.sparse import csc_matrix as csc_matrix_gpu  # noqa: PLC0415
    from cupyx.scipy.sparse import csr_matrix as csr_matrix_gpu  # noqa: PLC0415
    from scipy.sparse import isspmatrix_csc as isspmatrix_csc_cpu  # noqa: PLC0415
    from scipy.sparse import isspmatrix_csr as isspmatrix_csr_cpu  # noqa: PLC0415

    mod = rsc.get._anndata

    def X_to_GPU_fixed(X, warning: str = "X"):  # noqa: ANN001
        if isinstance(X, (cp.ndarray, csr_matrix_gpu, csc_matrix_gpu)):
            pass
        elif isspmatrix_csr_cpu(X):
            X = csr_matrix_gpu(X)
        elif isspmatrix_csc_cpu(X):
            X = csc_matrix_gpu(X)
        elif isinstance(X, np.ndarray):
            X = cp.asarray(X)
        else:
            warnings.warn(
                f"{warning} not supported for GPU conversion returning {warning}",
                stacklevel=2,
            )
        return X

    def X_to_CPU_fixed(X):  # noqa: ANN001
        if isinstance(X, (cp.ndarray, csr_matrix_gpu, csc_matrix_gpu)):
            return X.get()
        return X

    mod.X_to_GPU = X_to_GPU_fixed
    mod.X_to_CPU = X_to_CPU_fixed
    _RAPIDS_ANNDATA_PATCHED = True


def rapids_available() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip() in {"", "-1"}:
        return False
    try:
        import cupy as cp  # noqa: PLC0415
        import rapids_singlecell as rsc  # noqa: F401, PLC0415

        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:  # noqa: BLE001
        return False


def resolve_backend(requested: str) -> str:
    r = str(requested or "auto").lower()
    if r not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of: {VALID_BACKENDS}")
    if r == "scanpy":
        return "scanpy"
    if r == "rapids":
        if not rapids_available():
            raise RuntimeError("backend=rapids but rapids_singlecell/CUDA is unavailable.")
        return "rapids"
    return "rapids" if rapids_available() else "scanpy"


def init_rapids_memory(*, managed_memory: bool = False, pool_allocator: bool = False) -> None:
    """Match pipeline RMM setup for stable GPU memory (see ``compute_umaps.py``)."""
    import cupy as cp  # noqa: PLC0415
    import rmm  # noqa: PLC0415
    from rmm.allocators.cupy import rmm_cupy_allocator  # noqa: PLC0415

    rmm.reinitialize(
        managed_memory=managed_memory,
        pool_allocator=pool_allocator,
        devices=0,
    )
    cp.cuda.set_allocator(rmm_cupy_allocator)


def _neighbors_umap_scanpy(
    adata: ad.AnnData,
    *,
    use_rep: str,
    key_added: str,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
) -> None:
    import scanpy as sc  # noqa: PLC0415

    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=int(n_neighbors))
    sc.tl.umap(adata, key_added=key_added, min_dist=float(min_dist), random_state=int(random_state))


def _neighbors_umap_rapids(
    adata: ad.AnnData,
    *,
    use_rep: str,
    key_added: str,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
) -> None:
    import rapids_singlecell as rsc  # noqa: PLC0415

    _patch_rapids_anndata_gpu_helpers()

    # Older rapids_singlecell builds use isinstance(X, cupy.ndarray[float32]) on AnnData.X;
    # SciPy 2 / AnnData 0.11+ can expose matrix types that break that check (TypeError).
    X = adata.X
    if sparse.issparse(X):
        adata.X = sparse.csr_matrix(X, dtype=np.float32)
    else:
        adata.X = np.asarray(X, dtype=np.float32)

    rsc.get.anndata_to_GPU(adata)
    try:
        rsc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=int(n_neighbors))
        try:
            rsc.tl.umap(
                adata,
                key_added=key_added,
                min_dist=float(min_dist),
                random_state=int(random_state),
            )
        except TypeError:
            rsc.tl.umap(adata, key_added=key_added)
    finally:
        rsc.get.anndata_to_CPU(adata, convert_all=True)


def compute_umap_once(
    adata: ad.AnnData,
    *,
    use_rep: str,
    key_added: str,
    backend: str,
    n_neighbors: int,
    min_dist: float,
    random_state: int,
) -> str:
    """Mutates ``adata`` in place. Returns backend used (``rapids`` or ``scanpy``)."""
    if use_rep not in adata.obsm:
        raise KeyError(f"obsm[{use_rep!r}] missing; have {list(adata.obsm.keys())}")
    arr = np.asarray(adata.obsm[use_rep])
    if arr.ndim != 2 or arr.shape[0] != adata.n_obs:
        raise ValueError(f"obsm[{use_rep!r}] shape {arr.shape} != n_obs={adata.n_obs}")

    if backend == "rapids":
        _neighbors_umap_rapids(
            adata,
            use_rep=use_rep,
            key_added=key_added,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            random_state=random_state,
        )
        return "rapids"
    _neighbors_umap_scanpy(
        adata,
        use_rep=use_rep,
        key_added=key_added,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        random_state=random_state,
    )
    return "scanpy"


def expand_inputs(paths: Iterable[str], globs: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        p = Path(p).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        out.append(p)
    for g in globs:
        base = Path(g).expanduser()
        parent = base.parent if base.parent != Path("") else Path(".")
        pat = base.name
        found = sorted(parent.glob(pat))
        if not found:
            raise FileNotFoundError(f"glob matched nothing: {g!r}")
        out.extend(Path(p).resolve() for p in found)
    # de-dup preserve order
    seen: set[Path] = set()
    uniq: list[Path] = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Batch UMAP from an existing obsm embedding (Scanpy or RAPIDS)."
    )
    p.add_argument(
        "-i",
        "--input",
        action="append",
        default=[],
        metavar="PATH",
        help="One or more .h5ad paths (repeat -i).",
    )
    p.add_argument(
        "--glob",
        action="append",
        default=[],
        metavar="PATTERN",
        help="Glob for .h5ad (e.g. '/data/**/*.h5ad'). Repeat for multiple.",
    )
    p.add_argument("--inputs-file", type=Path, help="Text file: one path per line.")
    p.add_argument(
        "--use-rep",
        default="X_scarches",
        help="obsm key for neighbors/UMAP (default: X_scarches).",
    )
    p.add_argument(
        "--key-added",
        default="",
        help="obsm key for UMAP coords (default: X_umap_<use_rep>, e.g. X_umap_X_scarches).",
    )
    p.add_argument("--backend", choices=VALID_BACKENDS, default="auto")
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--min-dist", type=float, default=0.5)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite input path when writing (use with care).",
    )
    p.add_argument(
        "--output",
        type=Path,
        help="Single output path (only when exactly one input).",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        help="Write outputs here with stem + suffix (default _umap.h5ad).",
    )
    p.add_argument(
        "--suffix",
        default="_umap",
        help="Output stem suffix when not --in-place (default: _umap -> foo_umap.h5ad).",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="If key-added already in obsm, skip file.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if key-added exists (drops old neighbors/umap from adata first).",
    )
    return p.parse_args(argv)


def _output_path_for(
    inp: Path,
    *,
    args: argparse.Namespace,
    key_added: str,
) -> Path:
    if args.in_place:
        return inp
    if args.output:
        return Path(args.output).expanduser().resolve()
    if args.output_dir:
        d = Path(args.output_dir).expanduser().resolve()
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{inp.stem}{args.suffix}.h5ad"
    return inp.with_name(f"{inp.stem}{args.suffix}.h5ad")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths: list[str] = list(args.input)
    if args.inputs_file:
        lines = args.inputs_file.read_text(encoding="utf-8").strip().splitlines()
        paths.extend(ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#"))
    if not paths and not args.glob:
        print("Provide --input, --glob, and/or --inputs-file.", file=sys.stderr, flush=True)
        return 2

    inputs = expand_inputs(paths, args.glob)
    key_added = args.key_added or f"X_umap_{args.use_rep.strip().replace(' ', '_')}"

    if args.output is not None and len(inputs) != 1:
        print("--output requires exactly one input file.", file=sys.stderr, flush=True)
        return 2

    resolved = resolve_backend(args.backend)
    if resolved == "rapids":
        try:
            init_rapids_memory()
        except Exception as exc:  # noqa: BLE001
            if args.backend == "rapids":
                print(f"RAPIDS init failed: {exc}", file=sys.stderr, flush=True)
                return 1
            print(f"RAPIDS init failed, using scanpy: {exc}", file=sys.stderr, flush=True)
            resolved = "scanpy"

    n_ok = 0
    n_skip = 0
    n_err = 0
    for inp in inputs:
        outp = _output_path_for(inp, args=args, key_added=key_added)
        try:
            adata = ad.read_h5ad(inp)
            if key_added in adata.obsm and args.skip_existing and not args.overwrite:
                print(f"skip (exists {key_added}): {inp}", flush=True)
                n_skip += 1
                continue
            if args.overwrite:
                if "neighbors" in adata.uns:
                    del adata.uns["neighbors"]
                for k in ("connectivities", "distances"):
                    if k in adata.obsp:
                        del adata.obsp[k]
                if key_added in adata.obsm:
                    del adata.obsm[key_added]

            used = compute_umap_once(
                adata,
                use_rep=args.use_rep,
                key_added=key_added,
                backend=resolved,
                n_neighbors=args.n_neighbors,
                min_dist=args.min_dist,
                random_state=args.random_state,
            )
            outp.parent.mkdir(parents=True, exist_ok=True)
            adata.write_h5ad(outp)
            print(f"ok [{used}] {inp} -> {outp} ({key_added})", flush=True)
            n_ok += 1
        except Exception as exc:  # noqa: BLE001
            if resolved == "rapids" and args.backend == "auto":
                try:
                    adata = ad.read_h5ad(inp)
                    if args.overwrite:
                        if "neighbors" in adata.uns:
                            del adata.uns["neighbors"]
                        for k in ("connectivities", "distances"):
                            if k in adata.obsp:
                                del adata.obsp[k]
                        if key_added in adata.obsm:
                            del adata.obsm[key_added]
                    compute_umap_once(
                        adata,
                        use_rep=args.use_rep,
                        key_added=key_added,
                        backend="scanpy",
                        n_neighbors=args.n_neighbors,
                        min_dist=args.min_dist,
                        random_state=args.random_state,
                    )
                    outp.parent.mkdir(parents=True, exist_ok=True)
                    adata.write_h5ad(outp)
                    print(f"ok [scanpy,fallback] {inp} -> {outp} ({key_added})", flush=True)
                    n_ok += 1
                    continue
                except Exception as exc2:  # noqa: BLE001
                    print(f"err {inp}: {exc2}", file=sys.stderr, flush=True)
                    n_err += 1
            else:
                print(f"err {inp}: {exc}", file=sys.stderr, flush=True)
                n_err += 1

    print(f"done ok={n_ok} skip={n_skip} err={n_err} backend_resolved={resolved}", flush=True)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
