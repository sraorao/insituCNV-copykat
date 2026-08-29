# Changelog

All notable changes to this fork of InSituCNV are documented here.

## [0.3.0] — 2026-08-29

### Packaging
- **Published to PyPI as `insitucnv-copykat`.** The distribution is renamed because
  `insitucnv` on PyPI is upstream's; the *import* name stays `insitucnv`, so no code
  changes. Installing both distributions into one environment would have them fight over
  that import — pick one.
- Project URLs point at this fork, with upstream linked as "Upstream project".
  `maintainers` names the fork maintainer; `authors` still names upstream, who wrote the
  method and nearly all of the code.
- The version jumps 0.1.0 → 0.3.0 rather than 0.2.0: `v0.2.0` is already a git tag on
  this repo, pinned by a consumer as `insitucnv @ git+…@v0.2.0`, and that tag still
  installs a distribution called `insitucnv`. Reusing the number for a differently-named
  distribution would make one version string mean two things.

### Performance & coverage
- `run_copykat(skip_internal_plots=True)` (default): no-ops CopyKAT's internal
  `heatmap.3` for the duration of the call, skipping the full cell×cell
  `parallelDist` + `hclust` it runs only to draw a jpeg InSituCNV never uses
  (InSituCNV renders its own heatmap from `X_cnv`). Cuts ~30% of CopyKAT wall-time
  with byte-identical `prediction`/`CNAmat`/`X_cnv`. Set `False` to restore the
  native heatmap. CopyKAT cost is ~O(cells²), so the biggest lever remains using
  fewer cells; `n_cores` speeds the `parallelDist` passes (not `hclust`).
- `run_copykat(seed=...)`: sets the R RNG seed before `copykat()` for reproducible
  runs (CopyKAT's MCMC segmentation is otherwise stochastic). The comparison script
  seeds both backends. `None` (default) keeps CopyKAT's native non-deterministic
  behaviour.
- New optional `insitucnv.tl.propagate_cnv_labels(adata_full, adata_labeled, ...)`:
  extends a subsampled CopyKAT/inferCNV run's calls to every cell by transcriptomic
  cluster majority (`method="cluster"`) or kNN (`method="knn"`). These are copied
  cluster/neighbour labels, **not** per-cell inferred CNV (no `X_cnv` is fabricated).
  Exposed as an opt-in `--propagate cluster|knn` flag in
  `scripts/compare_backends_prostate.py` (off by default).

### Added — CopyKAT backend
- Forked [Moldia/InSituCNV](https://github.com/Moldia/InSituCNV) and added an
  alternative CNV-calling backend based on the R package
  [CopyKAT](https://github.com/navinlabcode/copykat), selectable alongside the
  original `infercnvpy` backend.
- `insitucnv/tl/copykat.py`: new `run_copykat()` — a drop-in alternative to
  `run_infercnv()`. It calls `copykat::copykat` in-process via `rpy2` on a
  genes-by-cells matrix built from the spatially-smoothed layer (`"M"`, default)
  or raw counts (`use_raw_counts=True`), then maps CopyKAT's output back into the
  AnnData object using the same keys `infercnvpy` uses:
  - `adata.obsm["X_cnv"]` (cells × genomic bins, cell order aligned to
    `obs_names`, dropped cells zero-filled),
  - `adata.uns["cnv"]["chr_pos"]` (`{"chr<N>": first_bin_index}`),
  - `adata.obs["copykat_pred"]` (raw aneuploid/diploid call) and
    `adata.obs["cnv_status"]` (aneuploid→tumor, diploid→normal).
  Because those keys match, the existing `compute_cnv_neighbors`,
  `cluster_cnv_resolutions` and `pl.*` plotting steps work unchanged.
- Reference cells (from `reference_key`/`reference_categories`) are passed to
  CopyKAT as `norm.cell.names` to seed its diploid baseline.
- Relaxed `min_gene_per_cell` default (5 vs CopyKAT's 200) so small image-based
  panels are not entirely filtered out; documented the LOW.DR/UP.DR caveats.
- `backend="infercnv"|"copykat"` routing added to `run_insitucnv` (workflow.py)
  and `run_xenium_cnv_protocol` (pipeline.py); CopyKAT options passed via
  `copykat_kwargs`.
- CLI (`insitucnv/cli.py`): `--backend` plus `--copykat-*` options.
- `scripts/run_insitucnv_copykat.py`: convenience wrapper that forces the
  CopyKAT backend.
- `insitucnv_copykat.yml`: new conda environment (Python InSituCNV stack + `rpy2`
  + R and CopyKAT's CRAN dependencies). CopyKAT itself is installed post-create
  with `remotes::install_github("navinlabcode/copykat", dependencies=FALSE)`.

### Environment notes
- Pinned `matplotlib>=3.8,<3.9`: upstream InSituCNV's palette helper calls
  `matplotlib.cm.get_cmap`, which was removed in matplotlib 3.9 (affects both
  backends).
- `libopenblas` is required so the R `dlm` package (a CopyKAT dependency) can load
  its shared library; add it if the conda solver selects an MKL-only BLAS.
- Note: `smooth_data_for_cnv` builds a `scipy.sparse` matrix, which rejects
  `float16` inputs — store counts as `float32`/`float64` (real Xenium `.h5ad`
  data already is; only affects some bundled example datasets).
