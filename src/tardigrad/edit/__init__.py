"""Teacher-free weight edits guided by mechanistic localization.

The track scores attention heads, MLP blocks, and layers, finds behavior
directions, and writes those edits into the weights. It does not use a
teacher. Fitting uses train and validation items only.
"""

from tardigrad.edit.accounting import PassLedger, estimate_edit_gpu_hours
from tardigrad.edit.components import Component, iter_components, parameter_count

__all__ = [
    "Component",
    "PassLedger",
    "estimate_edit_gpu_hours",
    "iter_components",
    "parameter_count",
]
