"""Tests for the CopyKAT backend.

The pure-Python output-mapping logic is tested without R. A full integration
test that actually runs ``copykat::copykat`` is skipped unless ``rpy2`` and the R
``copykat`` package are importable.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from insitucnv.tl import run_copykat  # exported alongside run_infercnv
from insitucnv.tl.copykat import (
    _apply_copykat_result,
    _chr_pos_from_chroms,
    _copykat_call_to_status,
    _dense_cells_by_genes,
    _normal_cell_names,
    _resolve_input_layer,
)


def _adata():
    obs = pd.DataFrame(
        {"cell_type": ["T_cells", "Epithelial", "Epithelial", "B_cells"]},
        index=["c1", "c2", "c3", "c4"],
    )
    var = pd.DataFrame(index=["G1", "G2", "G3"])
    x = np.arange(12, dtype=float).reshape(4, 3)
    data = ad.AnnData(X=x, obs=obs, var=var)
    data.layers["raw_counts"] = x.copy()
    data.layers["M"] = (x + 0.5)
    return data


def test_run_copykat_exported():
    assert callable(run_copykat)


def test_resolve_input_layer():
    assert _resolve_input_layer(False, "M", "raw_counts") == "M"
    assert _resolve_input_layer(True, "M", "raw_counts") == "raw_counts"
    assert _resolve_input_layer(False, None, "raw_counts") is None


def test_dense_cells_by_genes_clips_and_densifies():
    data = _adata()
    data.layers["M"] = sparse.csr_matrix(data.layers["M"])
    mat = _dense_cells_by_genes(data, "M")
    assert mat.shape == (4, 3)
    assert not sparse.issparse(mat)
    assert (mat >= 0).all()


def test_normal_cell_names_from_reference():
    data = _adata()
    names = _normal_cell_names(data, "cell_type", ["T_cells", "B_cells"])
    assert names == ["c1", "c4"]
    assert _normal_cell_names(data, "cell_type", None) == []


def test_chr_pos_first_bin_index_per_chromosome():
    chr_pos = _chr_pos_from_chroms([1, 1, 1, 2, 2, 10])
    assert chr_pos == {"chr1": 0, "chr2": 3, "chr10": 5}


def test_copykat_call_to_status_mapping():
    assert _copykat_call_to_status("aneuploid", "tumor", "normal", "nd") == "tumor"
    assert _copykat_call_to_status("diploid", "tumor", "normal", "nd") == "normal"
    assert _copykat_call_to_status("not.defined", "tumor", "normal", "nd") == "nd"


def test_apply_copykat_result_maps_into_anndata():
    data = _adata()  # cells c1..c4
    # CopyKAT kept c1, c3, c4 (c2 dropped by QC); 5 genomic bins on chr1/chr2.
    chroms = [1, 1, 1, 2, 2]
    kept_cells = ["c1", "c3", "c4"]
    cna_vals = np.array(
        [  # bins x kept-cells
            [0.1, 0.3, 0.5],
            [0.1, 0.3, 0.5],
            [0.1, 0.3, 0.5],
            [-0.2, 0.4, 0.6],
            [-0.2, 0.4, 0.6],
        ]
    )
    _apply_copykat_result(
        data,
        chroms=chroms,
        kept_cells=kept_cells,
        cna_vals=cna_vals,
        pred_cells=["c1", "c3", "c4"],
        pred_calls=["diploid", "aneuploid", "diploid"],
        undefined_label="not.defined",
    )

    assert data.obsm["X_cnv"].shape == (4, 5)
    dense = data.obsm["X_cnv"].toarray()
    # c1 is the first kept column.
    np.testing.assert_allclose(dense[0], cna_vals[:, 0])
    # c2 was dropped -> zero-filled and undefined.
    np.testing.assert_allclose(dense[1], np.zeros(5))
    assert data.obs["cnv_status"]["c2"] == "not.defined"
    assert data.obs["copykat_pred"]["c2"] == "not.defined"
    # Predictions mapped to status.
    assert data.obs["cnv_status"]["c1"] == "normal"
    assert data.obs["cnv_status"]["c3"] == "tumor"
    assert data.uns["cnv"]["chr_pos"] == {"chr1": 0, "chr2": 3}


# --- Integration (requires R + copykat) ---

def _copykat_available() -> bool:
    try:
        import rpy2.robjects as ro  # noqa: F401
        from rpy2.robjects.packages import importr

        importr("copykat")
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _copykat_available(), reason="rpy2 + R copykat not available")
def test_run_copykat_integration_smoke():
    import infercnvpy as cnv
    import scanpy as sc

    adata = cnv.datasets.maynard2020_3k()
    rng = np.random.default_rng(0)
    idx = rng.choice(adata.n_obs, size=300, replace=False)
    adata = adata[idx].copy()
    adata.layers["raw_counts"] = adata.X.copy()
    adata.layers["M"] = adata.X.copy()

    run_copykat(
        adata,
        reference_key="cell_type",
        reference_categories=["T_cells", "B_cells"] if "T_cells" in set(adata.obs["cell_type"]) else None,
        input_layer="M",
        min_gene_per_cell=5,
        n_cores=4,
        sam_name="pytest",
    )
    assert "X_cnv" in adata.obsm
    assert adata.obsm["X_cnv"].shape[0] == adata.n_obs
    assert "chr_pos" in adata.uns["cnv"]
    assert "copykat_pred" in adata.obs
    assert "cnv_status" in adata.obs
