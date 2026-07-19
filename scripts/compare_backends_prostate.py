"""Compare the inferCNV and CopyKAT backends of InSituCNV on a Xenium sample.

Point ``--data`` at a Xenium output directory containing an InSituCNV working
object at ``sdata_cached.zarr/adata_cnv_cache.h5ad`` (sparse ``raw_counts`` layer,
genomic positions in ``var``, spatial coords, and a cell-type column
``cluster_labels_leiden_r1.0``). Both backends run on an identical stratified
subsample with ``--reference`` cell type(s) as the normal baseline, producing
per-backend heatmaps/spatial plots, a head-to-head comparison, and a bonus
full-dataset inferCNV run.

Stages (``--stage``):
  A   extract a consistent snapshot from the (volatile) cnv cache + subsample
  BCD run both backends on the subsample + per-backend plots
  E   comparison stats/plots
  F   bonus inferCNV on the full dataset
  all A -> BCD -> E (F run separately as it is heavy)

Read-only w.r.t. the data folder; all output goes to ``--out``.

Example:
  python scripts/compare_backends_prostate.py --stage all \
    --data /path/to/xenium_output --reference "Benign epithelium" \
    --out test_backend_comparison
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from scipy import sparse

# Set from CLI args in main(); no dataset path is baked into the source.
DATA = None
CACHE = None

CELLTYPE_KEY = "cell_type"          # our renamed copy of cluster_labels_leiden_r1.0
SRC_CELLTYPE = "cluster_labels_leiden_r1.0"
SRC_CLUSTER = "clustering_leiden_r1.0"
REFERENCE_CATEGORIES = []           # set from --reference in main()
# Regex (case-insensitive) marking malignant cell types as "tumor" for the
# comparison summary. Catches PCa (Region 2) and cancer/NEPC (Region 4).
TUMOR_PATTERN = r"pca|cancer|carcinoma|tumou?r|malignant|nepc"
CLUSTER_RES = 0.2
SEED = 0

# InSituCNV parameters mirrored from the existing inferCNV run on this dataset.
SMOOTHING_NEIGHBORS = 20
WINDOW_SIZE = 60
STEP = 10
LFC_CLIP = 4.0


# --------------------------------------------------------------------------- #
# Stage A: extract a consistent snapshot + stratified subsample
# --------------------------------------------------------------------------- #
def _read_snapshot():
    """Read one consistent snapshot from the volatile cnv cache."""
    import h5py
    from anndata.io import read_elem

    with h5py.File(CACHE, "r", locking=False) as f:
        raw = read_elem(f["layers/raw_counts"])
        var = read_elem(f["var"])
        spatial = read_elem(f["obsm/spatial"])
        obs_index = read_elem(f["obs/_index"])
        celltype = read_elem(f[f"obs/{SRC_CELLTYPE}"])
        cluster = read_elem(f[f"obs/{SRC_CLUSTER}"]) if SRC_CLUSTER in f["obs"] else None
        cell_id = read_elem(f["obs/cell_id"]) if "cell_id" in f["obs"] else obs_index

    n = raw.shape[0]
    for name, obj in [("var", var), ("spatial", spatial), ("obs_index", obs_index), ("celltype", celltype)]:
        length = obj.shape[0] if hasattr(obj, "shape") else len(obj)
        if name == "var":
            length = var.shape[0]
            if length != raw.shape[1]:
                raise RuntimeError(f"Inconsistent snapshot: var {length} != n_genes {raw.shape[1]} (file mid-write?)")
            continue
        if length != n:
            raise RuntimeError(f"Inconsistent snapshot: {name} {length} != n_obs {n} (file mid-write?)")
    return raw, var, spatial, obs_index, celltype, cluster, cell_id


def stage_a(out: Path, target_cells: int, cap_per_type: int):
    import anndata as ad

    print(f">> Stage A: reading snapshot from {CACHE}", flush=True)
    raw, var, spatial, obs_index, celltype, cluster, cell_id = _read_snapshot()
    n = raw.shape[0]
    print(f"   snapshot: {n} cells x {raw.shape[1]} genes (consistent)", flush=True)

    obs = pd.DataFrame(index=pd.Index([str(x) for x in obs_index], name=None))
    obs[CELLTYPE_KEY] = pd.Categorical([str(x) for x in celltype])
    if cluster is not None:
        obs["transcriptomic_cluster"] = pd.Categorical([str(x) for x in cluster])
    obs["cell_id"] = [str(x) for x in cell_id]

    adata = ad.AnnData(X=raw.astype(np.float32), obs=obs, var=var)
    adata.layers["raw_counts"] = adata.X.copy()
    adata.obsm["spatial"] = np.asarray(spatial)

    out.mkdir(parents=True, exist_ok=True)
    full_path = out / "adata_epithelial_full.h5ad"
    print(f"   writing full snapshot -> {full_path}", flush=True)
    adata.write(full_path, compression="gzip")

    # Stratified subsample: min(count, cap) per cell type.
    rng = np.random.default_rng(SEED)
    counts = adata.obs[CELLTYPE_KEY].value_counts()
    idx_keep = []
    for ct, cnt in counts.items():
        pos = np.where(adata.obs[CELLTYPE_KEY].to_numpy() == ct)[0]
        take = min(len(pos), cap_per_type)
        idx_keep.append(rng.choice(pos, size=take, replace=False))
    idx_keep = np.sort(np.concatenate(idx_keep))
    sub = adata[idx_keep].copy()

    print(f"   subsample: {sub.n_obs} cells (cap {cap_per_type}/type)", flush=True)
    print(sub.obs[CELLTYPE_KEY].value_counts().to_string(), flush=True)
    sub_path = out / "adata_subsample.h5ad"
    sub.write(sub_path, compression="gzip")
    print(f"   wrote {sub_path}", flush=True)
    return sub_path


# --------------------------------------------------------------------------- #
# Shared preprocessing
# --------------------------------------------------------------------------- #
def _gene_reference(adata) -> pd.DataFrame:
    ref = adata.var[["chromosome", "start", "end"]].copy()
    ref["gene_name"] = adata.var_names.astype(str)
    for col in ("gene_id", "symbol", "ensg"):
        if col in adata.var.columns:
            ref[col] = adata.var[col].to_numpy()
    return ref


def _prepare(adata):
    """Shared: neighbor graph + InSituCNV normalize/smooth/log with the panel's own gene positions."""
    import scanpy as sc
    from insitucnv.tl import prepare_cnv_input

    adata.X = adata.layers["raw_counts"].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=50)
    sc.pp.neighbors(adata, n_neighbors=15)

    adata = prepare_cnv_input(
        adata,
        raw_layer="raw_counts",
        target_sum=1e4,
        smoothing_neighbors=SMOOTHING_NEIGHBORS,
        gene_reference=_gene_reference(adata),
        drop_unmapped_genes=True,
        copy=False,
    )
    return adata


def _per_cell_cnv_magnitude(adata) -> np.ndarray:
    x = adata.obsm["X_cnv"]
    if sparse.issparse(x):
        return np.asarray(np.abs(x).mean(axis=1)).ravel()
    return np.abs(np.asarray(x)).mean(axis=1)


def _cluster_key(res: float) -> str:
    return f"cnv_leiden_res{res:g}"


# --------------------------------------------------------------------------- #
# Per-backend plots
# --------------------------------------------------------------------------- #
def _backend_plots(adata, backend: str, out: Path):
    from insitucnv.pl import plot_chromosome_heatmap, plot_spatial

    out.mkdir(parents=True, exist_ok=True)
    ckey = _cluster_key(CLUSTER_RES)

    plot_chromosome_heatmap(adata, groupby=CELLTYPE_KEY, output_path=out / f"{backend}_heatmap_by_celltype.png")
    if ckey in adata.obs:
        plot_chromosome_heatmap(adata, groupby=ckey, output_path=out / f"{backend}_heatmap_by_cnvcluster.png")

    plot_spatial(adata, color=CELLTYPE_KEY, output_path=out / f"{backend}_spatial_celltype.png",
                 point_size=6, title=f"{backend}: cell type")
    if ckey in adata.obs:
        plot_spatial(adata, color=ckey, output_path=out / f"{backend}_spatial_cnvcluster.png",
                     point_size=6, title=f"{backend}: CNV cluster")
    plot_spatial(adata, color="cnv_magnitude", output_path=out / f"{backend}_spatial_cnvmagnitude.png",
                 point_size=6, title=f"{backend}: CNV magnitude")
    if backend == "copykat" and "cnv_status" in adata.obs:
        plot_spatial(adata, color="cnv_status", output_path=out / "copykat_spatial_status.png",
                     point_size=6, title="CopyKAT tumor/normal")


def run_backend(prep, backend: str, out: Path, n_cores: int):
    from insitucnv.tl import (
        cluster_cnv_resolutions,
        compute_cnv_neighbors,
        run_copykat,
        run_infercnv,
    )

    adata = prep.copy()
    print(f">> running backend={backend}", flush=True)
    if backend == "infercnv":
        run_infercnv(
            adata,
            reference_key=CELLTYPE_KEY,
            reference_categories=REFERENCE_CATEGORIES,
            window_size=WINDOW_SIZE,
            step=STEP,
            lfc_clip=LFC_CLIP,
        )
    else:
        run_copykat(
            adata,
            reference_key=CELLTYPE_KEY,
            reference_categories=REFERENCE_CATEGORIES,
            input_layer="M",
            genome="hg20",
            min_gene_per_cell=5,
            n_cores=n_cores,
            sam_name=f"prostate_{backend}",
            seed=SEED,
            output_dir=str(out / "copykat_raw"),
        )

    compute_cnv_neighbors(adata)
    cluster_cnv_resolutions(adata, [CLUSTER_RES])
    adata.obs["cnv_magnitude"] = _per_cell_cnv_magnitude(adata)

    _backend_plots(adata, backend, out)
    save_path = out / f"adata_{backend}.h5ad"
    adata.write(save_path, compression="gzip")
    print(f"   {backend} done -> {save_path}", flush=True)
    return adata


def stage_bcd(out: Path, n_cores: int):
    import scanpy as sc

    sub_path = out / "adata_subsample.h5ad"
    adata = sc.read_h5ad(sub_path)
    adata.obs[CELLTYPE_KEY] = adata.obs[CELLTYPE_KEY].astype("category")
    prep = _prepare(adata)
    prep.write(out / "adata_prepared_subsample.h5ad", compression="gzip")

    run_backend(prep, "infercnv", out / "infercnv", n_cores)
    run_backend(prep, "copykat", out / "copykat", n_cores)


# --------------------------------------------------------------------------- #
# Stage E: comparison
# --------------------------------------------------------------------------- #
def stage_e(out: Path):
    import matplotlib.pyplot as plt
    import scanpy as sc
    from scipy.stats import spearmanr

    comp = out / "comparison"
    comp.mkdir(parents=True, exist_ok=True)

    ai = sc.read_h5ad(out / "infercnv" / "adata_infercnv.h5ad")
    ac = sc.read_h5ad(out / "copykat" / "adata_copykat.h5ad")

    # Align by cell (both derive from the same subsample; obs_names identical).
    common = ai.obs_names.intersection(ac.obs_names)
    ai, ac = ai[common].copy(), ac[common].copy()

    ct = ai.obs[CELLTYPE_KEY].astype(str)
    mag_i = ai.obs["cnv_magnitude"].to_numpy()
    mag_c = ac.obs["cnv_magnitude"].to_numpy()
    pred = ac.obs["copykat_pred"].astype(str) if "copykat_pred" in ac.obs else pd.Series("NA", index=ac.obs_names)
    status = ac.obs["cnv_status"].astype(str) if "cnv_status" in ac.obs else pred

    df = pd.DataFrame(
        {"cell_type": ct.to_numpy(), "infercnv_mag": mag_i, "copykat_mag": mag_c,
         "copykat_pred": pred.to_numpy(), "copykat_status": status.to_numpy()},
        index=common,
    )
    ref_label = REFERENCE_CATEGORIES[0]
    # "tumor" = malignant cell types (regex); never the reference itself.
    df["is_tumor"] = df["cell_type"].str.contains(TUMOR_PATTERN, case=False, regex=True) & (df["cell_type"] != ref_label)
    df["is_ref"] = df["cell_type"] == ref_label
    # CopyKAT's binary call lives in copykat_pred (aneuploid/diploid/not.defined).
    pred_l = df["copykat_pred"].str.lower()
    df["is_aneuploid"] = pred_l.str.contains("aneuploid")
    df["is_diploid"] = pred_l.str.contains("diploid")

    # Per-cell-type concordance table.
    conc = df.groupby("cell_type").apply(
        lambda g: pd.Series({
            "n_cells": len(g),
            "copykat_pct_aneuploid": 100.0 * g["is_aneuploid"].mean(),
            "copykat_pct_diploid": 100.0 * g["is_diploid"].mean(),
            "copykat_mean_mag": g["copykat_mag"].mean(),
            "infercnv_mean_mag": g["infercnv_mean_mag"].mean() if "infercnv_mean_mag" in g else g["infercnv_mag"].mean(),
        }), include_groups=False,
    ).sort_values("infercnv_mean_mag", ascending=False)
    conc.to_csv(comp / "concordance.csv")
    print("=== concordance by cell type ===")
    print(conc.to_string())

    # Spearman correlation of per-cell CNV magnitude.
    rho, pval = spearmanr(mag_i, mag_c)

    # Cross-tab CopyKAT call vs tumor/reference truth.
    truth = np.where(df["is_tumor"], "tumor", np.where(df["is_ref"], ref_label, "other"))
    ctab = pd.crosstab(truth, df["copykat_pred"])
    ctab.to_csv(comp / "crosstab_truth_vs_copykat.csv")
    print("\n=== crosstab truth vs CopyKAT call ===")
    print(ctab.to_string())

    summary = {
        "n_cells_compared": int(len(df)),
        "reference_label": ref_label,
        "copykat_pred_counts": {k: int(v) for k, v in df["copykat_pred"].value_counts().items()},
        "spearman_magnitude_infercnv_vs_copykat": {"rho": float(rho), "p": float(pval)},
        "pct_tumor_called_aneuploid": float(100.0 * df.loc[df.is_tumor, "is_aneuploid"].mean()) if df.is_tumor.any() else None,
        "pct_reference_called_diploid": float(100.0 * df.loc[df.is_ref, "is_diploid"].mean()) if df.is_ref.any() else None,
        "infercnv_mag_tumor_vs_reference": {
            "tumor_mean": float(df.loc[df.is_tumor, "infercnv_mag"].mean()) if df.is_tumor.any() else None,
            "reference_mean": float(df.loc[df.is_ref, "infercnv_mag"].mean()) if df.is_ref.any() else None,
        },
    }
    (comp / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))

    # Plot 1: inferCNV magnitude split by CopyKAT call.
    fig, ax = plt.subplots(figsize=(6, 5))
    groups = [g["infercnv_mag"].to_numpy() for _, g in df.groupby("copykat_pred")]
    labels = list(df.groupby("copykat_pred").groups.keys())
    ax.boxplot(groups, labels=labels, showfliers=False)
    ax.set_ylabel("inferCNV per-cell CNV magnitude")
    ax.set_xlabel("CopyKAT call")
    ax.set_title("inferCNV signal vs CopyKAT call")
    plt.xticks(rotation=30, ha="right")
    fig.savefig(comp / "infercnv_mag_by_copykat_call.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: scatter per-cell magnitude, colored by tumor/reference.
    fig, ax = plt.subplots(figsize=(6, 6))
    for label, sub in [("tumor", df[df.is_tumor]), (ref_label, df[df.is_ref]),
                       ("other", df[~df.is_tumor & ~df.is_ref])]:
        ax.scatter(sub["infercnv_mag"], sub["copykat_mag"], s=4, alpha=0.4, label=label)
    ax.set_xlabel("inferCNV magnitude"); ax.set_ylabel("CopyKAT magnitude")
    ax.set_title(f"Per-cell CNV magnitude (Spearman rho={rho:.2f})")
    ax.legend(markerscale=3)
    fig.savefig(comp / "scatter_magnitude.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: side-by-side spatial tumor signal.
    coords = ai.obsm["spatial"]
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    axes[0].scatter(coords[:, 0], coords[:, 1], c=df["is_tumor"].map({True: "crimson", False: "lightgray"}), s=5, linewidths=0)
    axes[0].set_title("cell type: tumor (red)")
    sc0 = axes[1].scatter(coords[:, 0], coords[:, 1], c=mag_i, cmap="viridis", s=5, linewidths=0)
    axes[1].set_title("inferCNV magnitude"); fig.colorbar(sc0, ax=axes[1], shrink=0.7)
    axes[2].scatter(coords[:, 0], coords[:, 1], c=df["is_aneuploid"].map({True: "crimson", False: "lightgray"}), s=5, linewidths=0)
    axes[2].set_title("CopyKAT aneuploid (red)")
    for ax in axes:
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(comp / "spatial_side_by_side.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\ncomparison written -> {comp}")


# --------------------------------------------------------------------------- #
# Stage F: bonus inferCNV on the full 135k
# --------------------------------------------------------------------------- #
def stage_f(out: Path):
    import scanpy as sc
    from insitucnv.tl import cluster_cnv_resolutions, compute_cnv_neighbors, run_infercnv

    fout = out / "infercnv_full"
    fout.mkdir(parents=True, exist_ok=True)
    adata = sc.read_h5ad(out / "adata_epithelial_full.h5ad")
    adata.obs[CELLTYPE_KEY] = adata.obs[CELLTYPE_KEY].astype("category")
    print(f">> Stage F: full inferCNV on {adata.n_obs} cells", flush=True)

    prep = _prepare(adata)
    run_infercnv(prep, reference_key=CELLTYPE_KEY, reference_categories=REFERENCE_CATEGORIES,
                 window_size=WINDOW_SIZE, step=STEP, lfc_clip=LFC_CLIP)
    compute_cnv_neighbors(prep)
    cluster_cnv_resolutions(prep, [CLUSTER_RES])
    prep.obs["cnv_magnitude"] = _per_cell_cnv_magnitude(prep)
    _backend_plots(prep, "infercnv_full", fout)
    prep.write(fout / "adata_infercnv_full.h5ad", compression="gzip")
    print(f"   Stage F done -> {fout}", flush=True)


# --------------------------------------------------------------------------- #
# Optional: propagate the subsampled CopyKAT labels to every cell (opt-in).
# --------------------------------------------------------------------------- #
def stage_propagate(out: Path, method: str):
    import matplotlib.pyplot as plt
    import scanpy as sc
    from insitucnv.tl import propagate_cnv_labels

    full = sc.read_h5ad(out / "adata_epithelial_full.h5ad")
    labeled = sc.read_h5ad(out / "copykat" / "adata_copykat.h5ad")
    print(f">> propagating CopyKAT labels ({method}) from {labeled.n_obs} -> {full.n_obs} cells", flush=True)

    if method == "knn":
        # Put both objects in ONE PCA space (labeled is a subset of full), then kNN-vote.
        full.X = full.layers["raw_counts"].copy()
        sc.pp.normalize_total(full, target_sum=1e4); sc.pp.log1p(full); sc.pp.pca(full, n_comps=50)
        mask = full.obs_names.isin(labeled.obs_names)
        lab_view = full[mask].copy()
        for key in ("cnv_status", "copykat_pred"):
            lab_view.obs[key] = labeled.obs.loc[lab_view.obs_names, key].to_numpy()
        result = propagate_cnv_labels(full, lab_view, method="knn", embedding="X_pca")
    else:
        result = propagate_cnv_labels(full, labeled, method="cluster", cluster_key="transcriptomic_cluster")

    comp = out / "comparison"; comp.mkdir(parents=True, exist_ok=True)
    result.write(comp / "propagated_full.h5ad", compression="gzip")
    print("   coverage:", result.uns["insitucnv"]["label_propagation"]["coverage"], flush=True)

    col = "cnv_status_propagated"
    if col in result.obs and "spatial" in result.obsm:
        coords = np.asarray(result.obsm["spatial"])
        aneu = result.obs["copykat_pred_propagated"].astype(str).str.lower().str.contains("aneuploid") \
            if "copykat_pred_propagated" in result.obs else (result.obs[col].astype(str) == "tumor")
        fig, ax = plt.subplots(figsize=(9, 8))
        ax.scatter(coords[:, 0], coords[:, 1], c=aneu.map({True: "crimson", False: "lightgray"}), s=3, linewidths=0)
        ax.set_title(f"Propagated CopyKAT aneuploid ({method}) — all {result.n_obs} cells")
        ax.set_aspect("equal"); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
        fig.savefig(comp / f"spatial_propagated_{method}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    print(f"   propagation written -> {comp}", flush=True)


def main():
    global DATA, CACHE, REFERENCE_CATEGORIES, TUMOR_PATTERN
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test_backend_comparison", help="output folder (in repo)")
    ap.add_argument("--data", required=True, help="Xenium dataset output dir containing sdata_cached.zarr")
    ap.add_argument("--reference", required=True,
                    help="comma-separated normal reference cell type name(s) from cluster_labels_leiden_r1.0")
    ap.add_argument("--tumor-pattern", default=TUMOR_PATTERN,
                    help="case-insensitive regex marking malignant cell types as 'tumor' in the summary")
    ap.add_argument("--stage", default="all", choices=["A", "BCD", "E", "F", "all"])
    ap.add_argument("--cap-per-type", type=int, default=1250, help="max cells per cell type in subsample")
    ap.add_argument("--target-cells", type=int, default=10000)
    ap.add_argument("--n-cores", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--propagate", choices=["cluster", "knn"], default=None,
                    help="OPTIONAL: after Stage E, copy the subsampled CopyKAT calls to ALL cells "
                         "by transcriptomic cluster majority (cluster) or kNN. Off by default. "
                         "Note: propagated labels are copied, not per-cell inferred CNV.")
    args = ap.parse_args()

    DATA = args.data
    CACHE = f"{DATA}/sdata_cached.zarr/adata_cnv_cache.h5ad"
    REFERENCE_CATEGORIES = [c.strip() for c in args.reference.split(",") if c.strip()]
    TUMOR_PATTERN = args.tumor_pattern
    out = Path(args.out).resolve()
    print(f"DATA={DATA}\nREFERENCE={REFERENCE_CATEGORIES}\nOUT={out}", flush=True)

    if args.stage in ("A", "all"):
        stage_a(out, args.target_cells, args.cap_per_type)
    if args.stage in ("BCD", "all"):
        stage_bcd(out, args.n_cores)
    if args.stage in ("E", "all"):
        stage_e(out)
    if args.stage == "F":
        stage_f(out)
    if args.propagate and args.stage in ("E", "all"):
        stage_propagate(out, args.propagate)


if __name__ == "__main__":
    main()
