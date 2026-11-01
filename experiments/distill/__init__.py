"""Distillation experiment package."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow ``python -m experiments.distill.*`` to import the local package without
# requiring an editable install.
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
