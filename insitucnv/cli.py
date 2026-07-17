from __future__ import annotations

import argparse
from pathlib import Path

from insitucnv.pipeline import annotate_cell_types, load_xenium_dataset, preprocess_expression
from insitucnv.workflow import run_insitucnv


def _float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def _str_list(value: str | None) -> list[str] | None:
    if value is None or value.strip() == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run InSituCNV on a prepared AnnData or Xenium output directory.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", help="Xenium output directory with cell_feature_matrix.h5 and cells.csv.gz.")
    group.add_argument("--input-h5ad", help="Prepared AnnData file.")
    parser.add_argument("--sample-id", help="Sample name to write into adata.obs['sample'].")
    parser.add_argument("--output-dir", required=True, help="Directory where outputs will be written.")
    parser.add_argument("--annotation-csv", help="Optional CSV with external cell-type annotations.")
    parser.add_argument("--reference-key", default="cell_type", help="obs column used as CNV reference labels.")
    parser.add_argument("--reference-categories", help="Comma-separated reference categories. Auto-detected if omitted.")
    parser.add_argument("--backend", choices=["infercnv", "copykat"], default="infercnv", help="CNV-calling engine.")
    parser.add_argument("--copykat-use-raw-counts", action="store_true", help="Feed CopyKAT raw counts instead of the smoothed layer.")
    parser.add_argument("--copykat-genome", default="hg20", help="CopyKAT genome (hg20 or mm10).")
    parser.add_argument("--copykat-win-size", type=int, default=25, help="CopyKAT win.size (genes per segment).")
    parser.add_argument("--copykat-ks-cut", type=float, default=0.1, help="CopyKAT KS.cut segmentation sensitivity.")
    parser.add_argument("--copykat-min-gene-per-cell", type=int, default=5, help="CopyKAT min.gene.per.cell (relaxed for small panels).")
    parser.add_argument("--copykat-n-cores", type=int, default=1, help="CopyKAT n.cores.")
    parser.add_argument("--raw-layer", default="raw_counts", help="Layer containing raw counts.")
    parser.add_argument("--target-sum", type=float, default=1e4, help="Target sum for normalization.")
    parser.add_argument("--min-counts", type=int, default=20, help="Minimum counts per cell during Xenium preprocessing.")
    parser.add_argument("--min-genes", type=int, default=10, help="Minimum detected genes per cell during Xenium preprocessing.")
    parser.add_argument("--neighbors", type=int, default=15, help="Neighbors for expression graph construction.")
    parser.add_argument("--smooth-neighbors", type=int, default=100, help="Neighbors used for smoothing before inferCNV.")
    parser.add_argument("--window-size", type=int, default=60, help="infercnvpy window size.")
    parser.add_argument("--step", type=int, default=10, help="infercnvpy step size.")
    parser.add_argument("--lfc-clip", type=float, default=4.0, help="infercnvpy lfc_clip value.")
    parser.add_argument("--chunksize", type=int, default=1000, help="infercnvpy chunksize.")
    parser.add_argument("--cluster-resolutions", default="0.1,0.2,0.3", help="Comma-separated Leiden resolutions.")
    parser.add_argument("--primary-resolution", type=float, help="Resolution reported as the primary CNV clustering.")
    parser.add_argument("--select-resolution-by-metrics", action="store_true", help="Select primary resolution by quality metrics.")
    parser.add_argument("--evaluate-resolution-metrics", action="store_true", help="Save quality metrics for all resolutions.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None):
    args = parse_args(argv)
    sample_id = args.sample_id

    if args.input_dir:
        adata = load_xenium_dataset(args.input_dir, sample_id=sample_id)
        adata = preprocess_expression(
            adata,
            min_counts=args.min_counts,
            min_genes=args.min_genes,
            n_neighbors=args.neighbors,
        )
        adata = annotate_cell_types(
            adata,
            annotation_csv=args.annotation_csv,
            cluster_key="leiden",
            output_key=args.reference_key,
        )
    else:
        import scanpy as sc

        adata = sc.read_h5ad(args.input_h5ad)
        if sample_id is not None:
            adata.obs["sample"] = sample_id
        if "cell_id" not in adata.obs:
            adata.obs["cell_id"] = adata.obs_names.astype(str)
        if args.raw_layer not in adata.layers:
            adata.layers[args.raw_layer] = adata.X.copy()

    copykat_kwargs = None
    if args.backend == "copykat":
        copykat_kwargs = {
            "use_raw_counts": args.copykat_use_raw_counts,
            "genome": args.copykat_genome,
            "win_size": args.copykat_win_size,
            "ks_cut": args.copykat_ks_cut,
            "min_gene_per_cell": args.copykat_min_gene_per_cell,
            "n_cores": args.copykat_n_cores,
        }

    run_insitucnv(
        adata,
        output_dir=Path(args.output_dir),
        reference_key=args.reference_key,
        reference_categories=_str_list(args.reference_categories),
        backend=args.backend,
        copykat_kwargs=copykat_kwargs,
        raw_layer=args.raw_layer,
        target_sum=args.target_sum,
        smoothing_neighbors=args.smooth_neighbors,
        window_size=args.window_size,
        step=args.step,
        lfc_clip=args.lfc_clip,
        chunksize=args.chunksize,
        cluster_resolutions=_float_list(args.cluster_resolutions),
        primary_resolution=args.primary_resolution,
        select_resolution_by_metrics=args.select_resolution_by_metrics,
        evaluate_resolution_metrics=args.evaluate_resolution_metrics,
    )


if __name__ == "__main__":
    main()
