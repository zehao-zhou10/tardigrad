"""Global sparse mask probing over all patchable units."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from tardigrad.edit.accounting import PassLedger
from tardigrad.edit.localize import TokenBatch
from tardigrad.circuits.patching import unit_patch_effect
from tardigrad.circuits.structures import CircuitStructure
from tardigrad.circuits.units import CircuitUnit


class MaskProbe(nn.Module):
    """Differentiable gates aligned to precomputed unit effects (global subnetwork probe)."""

    def __init__(self, effects: Tensor) -> None:
        super().__init__()
        self.register_buffer("effects", effects.detach().clone())
        self.logits = nn.Parameter(torch.zeros(int(effects.numel())))

    def gates(self) -> Tensor:
        return torch.sigmoid(self.logits)

    def objective(self) -> Tensor:
        return (self.gates() * self.effects).sum()

    def sparsity_penalty(self) -> Tensor:
        return self.gates().sum()


def discover_mask_global(
    model: nn.Module,
    items: list[TokenBatch],
    units: list[CircuitUnit],
    ledger: PassLedger,
    *,
    budget: int,
    steps: int,
    lr: float,
    sparsity: float,
    seed: int,
    neuron_group_size: int,
    left_effects: dict[str, float] | None = None,
    progress=None,
    progress_every: int = 10,
) -> tuple[CircuitStructure, dict]:
    """Jointly optimize a global mask with an L1-style sparsity penalty."""
    torch.manual_seed(int(seed))
    names = [unit.name for unit in units if unit.kind in ("head", "mlp", "mlp_group")]
    unit_list = [unit for unit in units if unit.name in names]
    effects_list: list[float] = []
    cached = left_effects or {}
    for index, unit in enumerate(unit_list):
        if unit.name in cached:
            effects_list.append(float(cached[unit.name]))
        else:
            vals = [
                unit_patch_effect(model, item, unit, units, ledger, neuron_group_size=neuron_group_size)
                for item in items
            ]
            effects_list.append(sum(vals) / max(1, len(vals)))
        if progress is not None and index % max(1, progress_every) == 0:
            progress("discovery_mask_effects", unit=index + 1, n_units=len(unit_list))
    effects = torch.tensor(effects_list, dtype=torch.float32)
    probe = MaskProbe(effects)
    opt = torch.optim.Adam(probe.parameters(), lr=float(lr))
    losses: list[float] = []
    for _step in range(max(1, int(steps))):
        opt.zero_grad(set_to_none=True)
        loss = -probe.objective() + float(sparsity) * probe.sparsity_penalty()
        loss.backward()
        opt.step()
        ledger.optimizer_steps += 1
        losses.append(float(loss.detach().cpu()))
    gates = {name: float(probe.gates()[index].detach()) for index, name in enumerate(names)}
    ranked = sorted(gates.items(), key=lambda pair: pair[1], reverse=True)
    keep = dict(ranked[: max(1, min(int(budget), len(ranked)))])
    structure = CircuitStructure(
        "neuron_mask",
        mask=keep,
        meta={"steps": int(steps), "sparsity": float(sparsity), "n_units": len(names)},
    )
    return structure, {"losses": losses, "gates": gates, "effects": effects_list}


def masked_unit_names(structure: CircuitStructure) -> list[str]:
    return sorted(name for name, value in structure.mask.items() if float(value) > 0.5)
