"""CopyKAT backend for InSituCNV.

This module provides :func:`run_copykat`, a drop-in alternative to
:func:`insitucnv.tl.run_infercnv` that calls the R package
`CopyKAT <https://github.com/navinlabcode/copykat>`_ in-process via ``rpy2`` and
maps its output back into the AnnData object using the same keys that
``infercnvpy`` populates (``adata.obsm["X_cnv"]`` and
``adata.uns["cnv"]["chr_pos"]``). Because of that, the standard InSituCNV
downstream steps (``compute_cnv_neighbors``, ``cluster_cnv_resolutions`` and the
``pl.*`` plots) work unchanged regardless of which backend produced the CNV
profile.

Notes on Xenium / image-based data
----------------------------------
CopyKAT was designed for scRNA-seq with thousands of genes and its defaults are
tuned for that setting. Two of its filters matter for sparse spatial panels:

* ``min.gene.per.cell`` (default 200) drops cells with fewer detected genes. For
  panels smaller than ~200 genes this would drop every cell, so ``run_copykat``
  exposes ``min_gene_per_cell`` with a relaxed default.
* ``LOW.DR`` / ``UP.DR`` gene detection-rate filters. InSituCNV's spatial
  smoothing (the default ``input_layer="M"``) fills in most zeros, so genes
  comfortably pass these filters; feeding raw counts (``use_raw_counts=True``)
  is closer to CopyKAT's native expectation but keeps the panel sparse.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any
import os
import warnings

import numpy as np
import pandas as pd
from scipy import sparse


def _resolve_input_layer(use_raw_counts: bool, input_layer: str | None, raw_layer: str) -> str | None:
    """Pick the layer fed to CopyKAT (``None`` means ``adata.X``)."""
    if use_raw_counts:
        return raw_layer
    return input_layer


def _dense_cells_by_genes(adata, layer: str | None) -> np.ndarray:
    """Return a dense (cells x genes) float matrix from ``adata`` / a layer."""
    if layer is None:
        matrix = adata.X
    elif layer in adata.layers:
        matrix = adata.layers[layer]
    else:
        raise KeyError(f"Layer '{layer}' not found. Available layers: {list(adata.layers.keys())}")
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    matrix = np.asarray(matrix, dtype=float)
    if not np.all(np.isfinite(matrix)):
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    matrix[matrix < 0] = 0.0
    return matrix


def _normal_cell_names(
    adata,
    reference_key: str,
    reference_categories: Sequence[str] | None,
) -> list[str]:
    """Barcodes of cells whose ``reference_key`` label is a reference category."""
    if reference_categories is None or reference_key not in adata.obs:
        return []
    wanted = {str(cat) for cat in reference_categories}
    labels = adata.obs[reference_key].astype(str)
    mask = labels.isin(wanted).to_numpy()
    return list(adata.obs_names[mask].astype(str))


def _chr_pos_from_chroms(chroms: Sequence[int]) -> dict[str, int]:
    """Map ``chr<N>`` -> index of the first bin on that chromosome (genomic order)."""
    chr_pos: dict[str, int] = {}
    for idx, chrom in enumerate(chroms):
        key = f"chr{int(chrom)}"
        if key not in chr_pos:
            chr_pos[key] = idx
    return chr_pos


def _call_copykat_r(
    matrix_genes_by_cells: np.ndarray,
    gene_names: Sequence[str],
    safe_cell_names: Sequence[str],
    normal_safe_names: Sequence[str],
    *,
    id_type: str,
    cell_line: str,
    ngene_chr: int,
    min_gene_per_cell: int,
    low_dr: float,
    up_dr: float,
    win_size: int,
    ks_cut: float,
    sam_name: str,
    distance: str,
    output_seg: bool,
    plot_genes: bool,
    genome: str,
    n_cores: int,
    work_dir: Path,
):
    """Invoke ``copykat::copykat`` via rpy2 and return (prediction_df, chroms, cell_names, values).

    ``values`` is a (bins x cells) numpy array; ``chroms`` is the per-bin
    chromosome vector; ``cell_names`` are the (safe) barcodes of the cells that
    survived CopyKAT's QC, in the column order of ``values``.
    """
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter

    with localconverter(ro.default_converter + numpy2ri.converter) as cv:
        r_mat = cv.py2rpy(np.ascontiguousarray(matrix_genes_by_cells, dtype=float))

    env = ro.globalenv
    env["mat"] = r_mat
    env["gene_names"] = ro.StrVector([str(g) for g in gene_names])
    env["cell_names"] = ro.StrVector([str(c) for c in safe_cell_names])
    env["norm_cells"] = ro.StrVector([str(c) for c in normal_safe_names]) if normal_safe_names else ro.StrVector([""])
    env["work_dir"] = ro.StrVector([str(work_dir)])

    r_script = f"""
    suppressMessages(library(copykat))
    rownames(mat) <- gene_names
    colnames(mat) <- cell_names
    old_wd <- getwd()
    setwd(work_dir)
    res <- tryCatch(
        copykat(
            rawmat = mat,
            id.type = "{id_type}",
            cell.line = "{cell_line}",
            ngene.chr = {ngene_chr},
            min.gene.per.cell = {min_gene_per_cell},
            LOW.DR = {low_dr},
            UP.DR = {up_dr},
            win.size = {win_size},
            norm.cell.names = norm_cells,
            KS.cut = {ks_cut},
            sam.name = "{sam_name}",
            distance = "{distance}",
            output.seg = "{str(output_seg).upper()}",
            plot.genes = "{str(plot_genes).upper()}",
            genome = "{genome}",
            n.cores = {n_cores}
        ),
        finally = setwd(old_wd)
    )
    pred <- res$prediction
    cna <- as.data.frame(res$CNAmat)
    chrom_vec <- as.integer(cna[, 1])
    cell_cols <- as.character(colnames(cna)[4:ncol(cna)])
    cna_vals <- as.matrix(cna[, 4:ncol(cna)])
    # Coerce prediction columns to character so factors don't leak integer codes.
    pred_cells <- as.character(pred[["cell.names"]])
    pred_calls <- as.character(pred[["copykat.pred"]])
    """
    ro.r(r_script)

    with localconverter(ro.default_converter + numpy2ri.converter) as cv:
        chroms = np.asarray(cv.rpy2py(ro.globalenv["chrom_vec"]), dtype=int).ravel()
        cna_vals = np.asarray(cv.rpy2py(ro.globalenv["cna_vals"]), dtype=float)
    cell_cols = [str(c) for c in ro.globalenv["cell_cols"]]

    pred_df = pd.DataFrame(
        {
            "cell.names": [str(c) for c in ro.globalenv["pred_cells"]],
            "copykat.pred": [str(c) for c in ro.globalenv["pred_calls"]],
        }
    )
    return pred_df, chroms, cell_cols, cna_vals


def run_copykat(
    adata,
    reference_key: str,
    reference_categories: Sequence[str] | None = None,
    *,
    input_layer: str | None = "M",
    use_raw_counts: bool = False,
    raw_layer: str = "raw_counts",
    id_type: str = "S",
    cell_line: str = "no",
    ngene_chr: int = 5,
    min_gene_per_cell: int = 5,
    low_dr: float = 0.05,
    up_dr: float = 0.1,
    win_size: int = 25,
    ks_cut: float = 0.1,
    distance: str = "euclidean",
    genome: str = "hg20",
    n_cores: int = 1,
    sam_name: str = "insitucnv",
    output_seg: bool = False,
    plot_genes: bool = False,
    output_dir: str | Path | None = None,
    pred_key: str = "copykat_pred",
    status_key: str = "cnv_status",
    tumor_label: str = "tumor",
    normal_label: str = "normal",
    undefined_label: str = "not.defined",
    copy: bool = False,
    **kwargs: Any,
):
    """Run CopyKAT and store the result like ``infercnvpy`` does.

    This mirrors :func:`insitucnv.tl.run_infercnv` so it can be swapped in behind
    the same workflow. CopyKAT is called through ``rpy2`` on a genes-by-cells
    matrix built from ``input_layer`` (the spatially-smoothed layer ``"M"`` by
    default; set ``use_raw_counts=True`` to use raw counts instead).

    Results written back into ``adata``:

    * ``adata.obsm["X_cnv"]`` -- sparse (cells x genomic-bins) CNV matrix, cell
      order aligned to ``adata.obs_names``; cells CopyKAT dropped are zero-filled.
    * ``adata.uns["cnv"]["chr_pos"]`` -- ``{"chr<N>": first_bin_index}``, the
      structure expected by ``infercnvpy``'s heatmap / PCA / neighbor helpers.
    * ``adata.obs[pred_key]`` -- raw CopyKAT call (``aneuploid`` / ``diploid`` /
      ``not.defined``).
    * ``adata.obs[status_key]`` -- ``aneuploid`` -> ``tumor``, ``diploid`` ->
      ``normal`` (compatible with ``mean_cnv_per_gene`` and the plotting code).
    * ``adata.uns["insitucnv"]["copykat"]`` -- parameters and bin annotation.

    Parameters
    ----------
    reference_key, reference_categories
        As in ``run_infercnv``: cells whose ``reference_key`` label is in
        ``reference_categories`` are passed to CopyKAT as ``norm.cell.names`` to
        seed its diploid baseline. If ``reference_categories`` is ``None``,
        CopyKAT auto-detects normal cells.
    input_layer, use_raw_counts, raw_layer
        Source of the expression matrix fed to CopyKAT.
    min_gene_per_cell
        Relaxed from CopyKAT's default of 200 because image-based panels are
        small; raise it for large (e.g. whole-transcriptome) panels.
    output_dir
        Directory CopyKAT writes its side-effect files into. Defaults to the
        current working directory.
    """
    if kwargs:
        warnings.warn(f"run_copykat ignoring unexpected kwargs: {sorted(kwargs)}", RuntimeWarning, stacklevel=2)

    out = adata.copy() if copy else adata

    layer = _resolve_input_layer(use_raw_counts, input_layer, raw_layer)
    matrix = _dense_cells_by_genes(out, layer)  # cells x genes

    gene_names = list(out.var_names.astype(str))
    original_cells = list(out.obs_names.astype(str))
    # Rename cells to syntactic-safe placeholders so R never mangles barcodes; map back afterwards.
    safe_cells = [f"cell{i}" for i in range(out.n_obs)]
    safe_to_original = dict(zip(safe_cells, original_cells))

    normal_original = _normal_cell_names(out, reference_key, reference_categories)
    original_to_safe = dict(zip(original_cells, safe_cells))
    normal_safe = [original_to_safe[c] for c in normal_original if c in original_to_safe]

    work_dir = Path(output_dir) if output_dir is not None else Path(os.getcwd())
    work_dir.mkdir(parents=True, exist_ok=True)

    pred_df, chroms, result_safe_cells, cna_vals = _call_copykat_r(
        matrix.T,  # genes x cells
        gene_names,
        safe_cells,
        normal_safe,
        id_type=id_type,
        cell_line=cell_line,
        ngene_chr=ngene_chr,
        min_gene_per_cell=min_gene_per_cell,
        low_dr=low_dr,
        up_dr=up_dr,
        win_size=win_size,
        ks_cut=ks_cut,
        sam_name=sam_name,
        distance=distance,
        output_seg=output_seg,
        plot_genes=plot_genes,
        genome=genome,
        n_cores=n_cores,
        work_dir=work_dir,
    )

    kept_original = [safe_to_original.get(c, c) for c in result_safe_cells]
    pred_original = [safe_to_original.get(str(name), str(name)) for name in pred_df["cell.names"]]
    n_cells_kept = len(set(kept_original) & set(original_cells))

    _apply_copykat_result(
        out,
        chroms=chroms,
        kept_cells=kept_original,
        cna_vals=cna_vals,
        pred_cells=pred_original,
        pred_calls=[str(c) for c in pred_df["copykat.pred"]],
        pred_key=pred_key,
        status_key=status_key,
        tumor_label=tumor_label,
        normal_label=normal_label,
        undefined_label=undefined_label,
    )

    out.uns.setdefault("insitucnv", {})["copykat"] = {
        "reference_key": reference_key,
        "reference_categories": list(reference_categories) if reference_categories is not None else None,
        "input_layer": layer,
        "use_raw_counts": use_raw_counts,
        "n_normal_cells": len(normal_safe),
        "n_cells_kept": int(n_cells_kept),
        "n_bins": int(cna_vals.shape[0]),
        "genome": genome,
        "win_size": win_size,
        "ks_cut": ks_cut,
        "ngene_chr": ngene_chr,
        "min_gene_per_cell": min_gene_per_cell,
        "low_dr": low_dr,
        "up_dr": up_dr,
        "distance": distance,
        "output_dir": str(work_dir),
    }
    return out


def _copykat_call_to_status(call: str, tumor_label: str, normal_label: str, undefined_label: str) -> str:
    low = call.lower()
    if "aneuploid" in low:
        return tumor_label
    if "diploid" in low:
        return normal_label
    return undefined_label


def _apply_copykat_result(
    adata,
    *,
    chroms: Sequence[int],
    kept_cells: Sequence[str],
    cna_vals: np.ndarray,
    pred_cells: Sequence[str],
    pred_calls: Sequence[str],
    pred_key: str = "copykat_pred",
    status_key: str = "cnv_status",
    tumor_label: str = "tumor",
    normal_label: str = "normal",
    undefined_label: str = "not.defined",
):
    """Write a parsed CopyKAT result into ``adata`` using infercnvpy-compatible keys.

    Pure (no R) so the mapping can be unit-tested. ``cna_vals`` is a
    (bins x kept-cells) array whose columns are ``kept_cells``; predictions are
    given as parallel ``pred_cells`` / ``pred_calls`` sequences. Cell names are
    original ``adata.obs_names``; cells absent from ``kept_cells`` are zero-filled
    in ``X_cnv`` and labelled ``undefined_label``.
    """
    original_cells = list(adata.obs_names.astype(str))
    n_bins = cna_vals.shape[0]
    col_lookup = {cell: j for j, cell in enumerate(kept_cells)}

    x_cnv = np.zeros((adata.n_obs, n_bins), dtype=np.float32)
    kept_mask = np.zeros(adata.n_obs, dtype=bool)
    for i, cell in enumerate(original_cells):
        j = col_lookup.get(cell)
        if j is not None:
            x_cnv[i, :] = cna_vals[:, j]
            kept_mask[i] = True

    adata.obsm["X_cnv"] = sparse.csr_matrix(x_cnv)
    adata.uns["cnv"] = {"chr_pos": _chr_pos_from_chroms(chroms)}

    pred_lookup = {str(cell): str(call) for cell, call in zip(pred_cells, pred_calls)}
    raw_pred = pd.Series(
        [pred_lookup.get(cell, undefined_label) for cell in original_cells],
        index=adata.obs_names,
        dtype="object",
    )
    adata.obs[pred_key] = pd.Categorical(raw_pred)

    status = raw_pred.map(lambda c: _copykat_call_to_status(c, tumor_label, normal_label, undefined_label))
    status[~kept_mask] = undefined_label
    categories = [normal_label, tumor_label]
    if undefined_label in set(status):
        categories.append(undefined_label)
    adata.obs[status_key] = pd.Categorical(status, categories=categories)
    return adata
