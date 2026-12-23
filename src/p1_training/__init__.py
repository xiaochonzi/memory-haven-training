"""Self-contained P1 FLAME-bound dynamic 3DGS training pipeline."""

from __future__ import annotations

import os

# Colab injects an ipykernel-only backend that matplotlib rejects in plain processes.
os.environ["MPLBACKEND"] = "Agg"

__all__ = ["__version__"]
__version__ = "0.2.0"
