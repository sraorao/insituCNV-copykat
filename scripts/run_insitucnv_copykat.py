#!/usr/bin/env python
"""Run the InSituCNV workflow with the CopyKAT backend.

Thin convenience wrapper around ``insitucnv.cli`` that forces
``--backend copykat``. All other InSituCNV CLI options are accepted and
forwarded unchanged, e.g.::

    python scripts/run_insitucnv_copykat.py \
        --input-dir /path/to/xenium_output \
        --output-dir results/sample1 \
        --reference-key cell_type \
        --copykat-genome hg20 \
        --copykat-min-gene-per-cell 5

Use ``--copykat-use-raw-counts`` to feed CopyKAT raw counts instead of the
spatially-smoothed layer (the default). See ``insitucnv/tl/copykat.py`` for the
full set of CopyKAT parameters and the Xenium small-panel caveats.
"""

from __future__ import annotations

import sys

from insitucnv.cli import main

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--backend" not in argv:
        argv = ["--backend", "copykat", *argv]
    main(argv)
